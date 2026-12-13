"""Task 06: Low-Bit Quantization — Fused W4A16 Groupwise Dequant-GEMM & Compiler Hints.

Demonstrates:
  1. Packing FP16 weights into asymmetric groupwise `uint4` (`8 x int4` per `int32`)
  2. In-register bitwise unpacking (`>>` and `& 0xF`) + scale/zero-point fused directly into `tl.dot`
  3. `tl.max_contiguous` and `tl.multiple_of` compiler vectorization hints
  4. Latency & memory footprint comparison: Unfused Dequant+Matmul vs Fused Triton W4A16 vs FP16 cuBLAS
"""

import torch
import triton
import triton.language as tl


def quantize_w4_groupwise(
    w_fp16: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `w_fp16` `[K, N]` into packed `qweight` `[K // 8, N]` (`int32`),
    `scales` `[K // group_size, N]` (`fp16`), and `zeros` `[K // group_size, N]` (`fp16`).
    """
    K, N = w_fp16.shape
    assert K % group_size == 0 and K % 8 == 0
    w_groups = w_fp16.float().reshape(K // group_size, group_size, N)

    w_min = w_groups.amin(dim=1)
    w_max = w_groups.amax(dim=1)
    scales = ((w_max - w_min).clamp(min=1e-5) / 15.0).to(torch.float16)
    zeros = (-w_min / scales.float()).round().clamp(0.0, 15.0).to(torch.float16)

    q = (
        torch.round(w_groups / scales.float()[:, None, :] + zeros.float()[:, None, :])
        .clamp(0, 15)
        .to(torch.int32)
        .reshape(K, N)
    )

    # Pack 8 consecutive K rows into one int32: [K // 8, 8, N] -> [K // 8, N]
    q_reshaped = q.reshape(K // 8, 8, N)
    shifts = (torch.arange(8, device=w_fp16.device, dtype=torch.int32) * 4)[None, :, None]
    qweight = torch.zeros((K // 8, N), device=w_fp16.device, dtype=torch.int32)
    for r in range(8):
        qweight |= (q_reshaped[:, r, :] & 0xF) << (4 * r)
    del shifts
    return qweight, scales, zeros


def dequantize_w4_reference(
    qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    K_packed, N = qweight.shape
    K = K_packed * 8
    shifts = (torch.arange(8, device=qweight.device, dtype=torch.int32) * 4)[None, :, None]
    unpacked = ((qweight[:, None, :] >> shifts) & 0xF).reshape(K, N).to(torch.float16)
    s_exp = scales.repeat_interleave(group_size, dim=0)
    z_exp = zeros.repeat_interleave(group_size, dim=0)
    return (unpacked - z_exp) * s_exp


@triton.jit
def w4a16_gemm_kernel(
    a_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_qwk,
    stride_qwn,
    stride_sk,
    stride_sn,
    stride_cm,
    stride_cn,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    # Compiler hint: prove to CoalescePass that `offs_n` is contiguous modulo N!
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    offs_k = tl.arange(0, BLOCK_K)
    shifts = ((offs_k % 8) * 4)[:, None]  # [BLOCK_K, 1] constant bit shifts: 0, 4, ..., 28

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_cur = k_start + offs_k
        a_mask = (offs_m[:, None] < M) & (k_cur[None, :] < K)
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + k_cur[None, :] * stride_ak,
            mask=a_mask,
            other=0.0,
        )

        # Load packed int32 weights [BLOCK_K, BLOCK_N] (each 8 rows share packed index k // 8)
        packed = tl.load(
            qw_ptr + (k_cur[:, None] // 8) * stride_qwk + offs_n[None, :] * stride_qwn,
            mask=k_cur[:, None] < K,
            other=0,
        )
        w_u4 = (packed >> shifts) & 0xF

        # Load per-group scales and zeros (when BLOCK_K <= GROUP_SIZE, k_start // GROUP_SIZE is scalar!)
        group_idx = k_cur[:, None] // GROUP_SIZE
        scales = tl.load(
            scales_ptr + group_idx * stride_sk + offs_n[None, :] * stride_sn,
            mask=k_cur[:, None] < K,
            other=1.0,
        )
        zeros = tl.load(
            zeros_ptr + group_idx * stride_sk + offs_n[None, :] * stride_sn,
            mask=k_cur[:, None] < K,
            other=0.0,
        )

        w_fp16 = (w_u4.to(tl.float16) - zeros) * scales
        acc = tl.dot(a, w_fp16, acc)

    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_mask = (offs_m[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_cn[None, :] * stride_cn,
        acc.to(c_ptr.dtype.element_ty),
        mask=c_mask,
    )


def triton_w4a16_matmul(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    M, K = a.shape
    K_packed, N = qweight.shape
    assert K == K_packed * 8 and N % 64 == 0
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    BLOCK_M = 16 if M <= 16 else (32 if M <= 32 else 64)
    BLOCK_N = 64
    BLOCK_K = 64
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    w4a16_gemm_kernel[grid](
        a,
        qweight,
        scales,
        zeros,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        c.stride(0),
        c.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return c


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify exact match against reference dequantize + FP16 matmul (small M decoding & larger M).
    K, N, group_size = 2048, 2048, 128
    w_orig = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.05
    qweight, scales, zeros = quantize_w4_groupwise(w_orig, group_size=group_size)
    w_deq_ref = dequantize_w4_reference(qweight, scales, zeros, group_size=group_size)

    for M in [4, 16, 128]:
        x = torch.randn((M, K), device="cuda", dtype=torch.float16)
        got = triton_w4a16_matmul(x, qweight, scales, zeros, group_size=group_size)
        ref = x @ w_deq_ref
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    fp16_mb = w_orig.numel() * w_orig.element_size() / (1024**2)
    w4_mb = (qweight.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2) / (1024**2)
    print(
        f"[Task 06] W4A16 Fused Dequant-GEMM verified! Weight memory: "
        f"FP16={fp16_mb:.2f} MiB -> W4={w4_mb:.2f} MiB ({fp16_mb / w4_mb:.2f}x smaller)."
    )

    # 2. Benchmark small-batch LLM decoding regime (M=16, K=4096, N=4096).
    M_dec, K_dec, N_dec = 16, 4096, 4096
    x_dec = torch.randn((M_dec, K_dec), device="cuda", dtype=torch.float16)
    w_dec = torch.randn((K_dec, N_dec), device="cuda", dtype=torch.float16) * 0.02
    qw_dec, s_dec, z_dec = quantize_w4_groupwise(w_dec, group_size=128)

    unfused_ms = triton.testing.do_bench(
        lambda: x_dec @ dequantize_w4_reference(qw_dec, s_dec, z_dec, 128), warmup=25, rep=100
    )
    fused_w4_ms = triton.testing.do_bench(
        lambda: triton_w4a16_matmul(x_dec, qw_dec, s_dec, z_dec, 128), warmup=25, rep=100
    )
    fp16_cublas_ms = triton.testing.do_bench(lambda: x_dec @ w_dec, warmup=25, rep=100)

    print(f"\nLLM Decode Matmul (M={M_dec}, K={K_dec}, N={N_dec}):")
    print(f"  Unfused PyTorch dequant + matmul : {unfused_ms:.4f} ms")
    print(f"  Fused Triton W4A16 dequant-GEMM  : {fused_w4_ms:.4f} ms")
    print(f"  Full FP16 cuBLAS (3.8x RAM cost) : {fp16_cublas_ms:.4f} ms")


if __name__ == "__main__":
    main()
