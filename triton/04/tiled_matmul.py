"""Task 04: Tiled GEMM, L2 Swizzling, Software Pipelining, Autotuning & Fused Epilogues.

Demonstrates:
  1. 1D launch grid with L2-friendly grouped CTA swizzling (`GROUP_SIZE_M`)
  2. `@triton.autotune` + `@triton.heuristics` (`EVEN_K` fast path without K-loop masks)
  3. Optional fused bias + LeakyReLU epilogue in registers before storing to HBM
  4. `tl.dot` precision modes on fp32 (`tf32` vs `ieee`)
  5. TFLOP/s comparison against `torch.matmul` (cuBLAS)
"""

import torch
import triton
import triton.language as tl


def get_matmul_configs():
    return [
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_stages=4,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_stages=4,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_stages=4,
            num_warps=4,
        ),
    ]


@triton.autotune(
    configs=get_matmul_configs(),
    key=["M", "N", "K"],
)
@triton.heuristics(
    {
        # When K is an exact multiple of BLOCK_K, omit inner-loop K bounds predicates!
        "EVEN_K": lambda args: args["K"] % args["BLOCK_K"]
        == 0,
    }
)
@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    HAS_BIAS: tl.constexpr,
    ACTIVATION: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # ------------------------------------------------------------------
    # 1. Map 1D program ID -> (pid_m, pid_n) in L2-friendly super-groups
    # ------------------------------------------------------------------
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ------------------------------------------------------------------
    # 2. Setup initial A and B tile pointers + compiler alignment hints
    # ------------------------------------------------------------------
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # ------------------------------------------------------------------
    # 3. Main K-loop: software-pipelined `cp.async` loads + `mma.sync`
    # ------------------------------------------------------------------
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_remaining = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # ------------------------------------------------------------------
    # 4. Fused epilogue in registers (zero extra DRAM read/write!)
    # ------------------------------------------------------------------
    if HAS_BIAS:
        offs_cn_bias = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        bias = tl.load(bias_ptr + offs_cn_bias, mask=offs_cn_bias < N, other=0.0).to(tl.float32)
        accumulator += bias[None, :]

    if ACTIVATION == "leaky_relu":
        accumulator = tl.where(accumulator >= 0, accumulator, 0.01 * accumulator)
    elif ACTIVATION == "relu":
        accumulator = tl.maximum(accumulator, 0.0)

    c = accumulator.to(c_ptr.dtype.element_ty)

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def dot_precision_demo_kernel(a_ptr, b_ptr, c_ptr, PRECISION: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offs[:, None] * BLOCK + offs[None, :])
    b = tl.load(b_ptr + offs[:, None] * BLOCK + offs[None, :])
    c = tl.dot(a, b, input_precision=PRECISION)
    tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], c)


def triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str = "none",
) -> torch.Tensor:
    assert a.shape[1] == b.shape[0], "Incompatible K dimensions"
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    matmul_kernel[grid](
        a,
        b,
        c,
        bias if bias is not None else c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        HAS_BIAS=bias is not None,
        ACTIVATION=activation,
    )
    return c


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify both EVEN_K and odd-(M, N, K) + fused bias + leaky_relu epilogue.
    for M, N, K in [(256, 256, 256), (313, 419, 277)]:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((K, N), device="cuda", dtype=torch.float16)
        bias = torch.randn((N,), device="cuda", dtype=torch.float16)

        got = triton_matmul(a, b, bias=bias, activation="leaky_relu")
        ref = torch.nn.functional.leaky_relu(a @ b + bias, negative_slope=0.01)
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    # 2. Show `tl.dot` fp32 precision trade-off: `tf32` (Tensor Core) vs `ieee` (SIMT FFMA).
    a32 = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    b32 = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    c_tf32 = torch.empty_like(a32)
    c_ieee = torch.empty_like(a32)
    dot_precision_demo_kernel[(1,)](a32, b32, c_tf32, PRECISION="tf32", BLOCK=32)
    dot_precision_demo_kernel[(1,)](a32, b32, c_ieee, PRECISION="ieee", BLOCK=32)
    ref32 = torch.matmul(a32.double(), b32.double()).float()
    print("[Task 04] Correctness verified (even & odd K, fused bias + leaky_relu).")
    print(
        f"  fp32 tl.dot max error vs fp64 -> tf32: {(c_tf32 - ref32).abs().max().item():.2e} | "
        f"ieee: {(c_ieee - ref32).abs().max().item():.2e}"
    )

    # 3. Benchmark autotuned FP16 GEMM vs cuBLAS (`torch.matmul`).
    M = N = K = 2048
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    bias = torch.randn((N,), device="cuda", dtype=torch.float16)

    # Warm up autotuner once before timing.
    _ = triton_matmul(a, b)
    best_cfg = matmul_kernel.best_config
    print(f"  Best autotuned config for {M}x{N}x{K}: {best_cfg}")

    flops = 2.0 * M * N * K
    tri_ms = triton.testing.do_bench(lambda: triton_matmul(a, b), warmup=25, rep=100)
    cub_ms = triton.testing.do_bench(lambda: torch.matmul(a, b), warmup=25, rep=100)
    tri_fused_ms = triton.testing.do_bench(
        lambda: triton_matmul(a, b, bias=bias, activation="leaky_relu"), warmup=25, rep=100
    )
    eager_unfused_ms = triton.testing.do_bench(
        lambda: torch.nn.functional.leaky_relu(a @ b + bias, negative_slope=0.01),
        warmup=25,
        rep=100,
    )

    print(
        f"  Pure GEMM      : Triton={tri_ms:.3f} ms ({flops / (tri_ms * 1e-3) / 1e12:.2f} TFLOP/s) | "
        f"cuBLAS={cub_ms:.3f} ms ({flops / (cub_ms * 1e-3) / 1e12:.2f} TFLOP/s)"
    )
    print(
        f"  GEMM+Bias+LReLU: Triton fused={tri_fused_ms:.3f} ms | "
        f"PyTorch unfused={eager_unfused_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()
