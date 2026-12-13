"""Task 06 Exercise: Per-Token Dynamic `W8A16` Symmetric Quantize + Fused Dequant-GEMM.

Goal:
  Implement BOTH:
    1. `per_channel_w8_quant_kernel`: Quantize row/column weights `W` `[K, N]` (`fp16`) per output
       channel `n` into symmetric `int8` `qw` `[K, N]` + `w_scale` `[N]` (`fp32`):
           scale[n] = max_k(|W[k, n]|) / 127.0
           qw[k, n] = round(W[k, n] / scale[n])  clamped to [-127, 127]
    2. `w8a16_gemm_kernel`: Compute `C = A @ dequant(qw, w_scale)` where `qw` (`int8`) is loaded
       from DRAM, cast to `fp16` in registers, multiplied by `A` (`fp16`) in `tl.dot(a, qw.to(tl.float16), acc)`,
       and scaled **once** after the K-loop (`acc * w_scale[None, :]`)!
       (Notice why channel-wise symmetric quantization is faster than groupwise: scaling moves out
       of the inner K-loop into the epilogue!)

Run:
  make run SCRIPT=triton/06/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def w8a16_gemm_kernel(
    a_ptr,
    qw_ptr,
    w_scale_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wk,
    stride_wn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # TODO(Task 06):
    # 1. Tile `(pid_m, pid_n)` over `(M, N)`.
    # 2. Loop `k_start` in `range(0, K, BLOCK_K)`: load `a` (`fp16`) and `qw` (`int8`),
    #    cast `qw.to(tl.float16)`, accumulate `acc = tl.dot(a, qw_fp16, acc)`.
    # 3. After K-loop, load `w_scale` (`[BLOCK_N]`, `fp32`), multiply `acc * w_scale[None, :]`,
    #    and store to `c_ptr`.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def solution_w8a16_gemm_kernel(
    a_ptr,
    qw_ptr,
    w_scale_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wk,
    stride_wn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
            other=0.0,
        )
        qw = tl.load(
            qw_ptr + k_idx[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=(k_idx[:, None] < K) & (offs_n[None, :] < N),
            other=0,
        )
        acc = tl.dot(a, qw.to(tl.float16), acc)

    scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
    out = (acc * scale[None, :]).to(c_ptr.dtype.element_ty)

    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, out, mask=c_mask)


def quantize_per_channel_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = w.float().abs().amax(dim=0).clamp(min=1e-6) / 127.0
    qw = torch.round(w.float() / scale[None, :]).clamp(-127, 127).to(torch.int8)
    return qw, scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = solution_w8a16_gemm_kernel if args.check_solution else w8a16_gemm_kernel
    torch.manual_seed(0)

    M, K, N = 48, 1024, 768
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    w = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
    qw, scale = quantize_per_channel_int8(w)

    c = torch.empty((M, N), device="cuda", dtype=torch.float16)
    BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    kernel[grid](
        a,
        qw,
        scale,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        qw.stride(0),
        qw.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    ref = (a.float() @ (qw.float() * scale[None, :])).to(torch.float16)
    torch.testing.assert_close(c, ref, atol=2e-2, rtol=1e-2)
    print("[Task 06 Exercise] W8A16 Epilogue-Scaled GEMM passed!")


if __name__ == "__main__":
    main()
