"""Task 05: FlashAttention-2 Forward Kernel (Non-Causal & Causal Two-Phase Online Softmax).

Demonstrates:
  1. Register/SRAM-resident Q tile + streaming K/V tiles (`O(N)` HBM memory)
  2. Online Softmax output accumulator rescaling (`acc = acc * alpha[:, None] + tl.dot(p, v)`)
  3. Base-2 `tl.math.exp2` with `sm_scale * log2(e)` hardware optimization
  4. Two-phase causal loop (unmasked off-diagonal tiles + masked diagonal tiles, skipping upper half)
  5. Comparison against PyTorch `F.scaled_dot_product_attention` and naive materialized attention
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    k_base_ptr,
    v_base_ptr,
    stride_kn,
    stride_kd,
    stride_vn,
    stride_vd,
    start_m,
    seq_len,
    qk_scale_log2e,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    lo,
    hi,
):
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < seq_len

        # Load K^T directly as [HEAD_DIM, BLOCK_N] so tl.dot(q, k_t) needs no extra transpose!
        k_t_ptrs = k_base_ptr + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kn
        k_t = tl.load(k_t_ptrs, mask=kv_mask[None, :], other=0.0)

        qk = tl.dot(q, k_t) * qk_scale_log2e

        if MASK_CAUSAL:
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < seq_len)
            qk = tl.where(causal_mask, qk, -float("inf"))
        else:
            qk = tl.where(offs_n[None, :] < seq_len, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        # Guard `-inf - (-inf) == NaN` when an entire query row is masked (not triggered in standard causal).
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base_ptr + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)

        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def flash_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_oz,
    stride_oh,
    stride_om,
    stride_od,
    num_heads,
    seq_len,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_zh = tl.program_id(1)
    off_z = off_zh // num_heads
    off_h = off_zh % num_heads

    q_base = q_ptr + off_z * stride_qz + off_h * stride_qh
    k_base = k_ptr + off_z * stride_kz + off_h * stride_kh
    v_base = v_ptr + off_z * stride_vz + off_h * stride_vh
    o_base = o_ptr + off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    # Load Q_i once into SRAM/registers; remains live across all K/V blocks.
    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < seq_len, other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    # Fold log2(e) into attention scale so inner loop uses single-instruction exp2!
    qk_scale_log2e = sm_scale * 1.4426950408889634

    if IS_CAUSAL:
        # Phase 1: blocks strictly left of the causal diagonal (no causal mask needed).
        diag_start = start_m * BLOCK_M
        lo_unmasked = 0
        hi_unmasked = (diag_start // BLOCK_N) * BLOCK_N
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            k_base,
            v_base,
            stride_kn,
            stride_kd,
            stride_vn,
            stride_vd,
            start_m,
            seq_len,
            qk_scale_log2e,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            MASK_CAUSAL=False,
            lo=lo_unmasked,
            hi=hi_unmasked,
        )
        # Phase 2: blocks intersecting the causal diagonal.
        hi_diag = tl.minimum(seq_len, (start_m + 1) * BLOCK_M)
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            k_base,
            v_base,
            stride_kn,
            stride_kd,
            stride_vn,
            stride_vd,
            start_m,
            seq_len,
            qk_scale_log2e,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            MASK_CAUSAL=True,
            lo=hi_unmasked,
            hi=hi_diag,
        )
    else:
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            k_base,
            v_base,
            stride_kn,
            stride_kd,
            stride_vn,
            stride_vd,
            start_m,
            seq_len,
            qk_scale_log2e,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            MASK_CAUSAL=False,
            lo=0,
            hi=seq_len,
        )

    out = acc / l_i[:, None]
    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < seq_len)


def triton_flash_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True
) -> torch.Tensor:
    assert q.ndim == 4 and q.shape == k.shape == v.shape
    B, H, N, D = q.shape
    assert D in (32, 64, 128), "HEAD_DIM must be 32, 64, or 128"
    o = torch.empty_like(q)
    BLOCK_M = 64
    BLOCK_N = 64 if D <= 64 else 32
    sm_scale = 1.0 / math.sqrt(D)

    grid = (triton.cdiv(N, BLOCK_M), B * H)
    flash_attn_fwd_kernel[grid](
        q,
        k,
        v,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        H,
        N,
        sm_scale,
        IS_CAUSAL=is_causal,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
        num_warps=4,
        num_stages=2,
    )
    return o


def naive_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True
) -> torch.Tensor:
    D = q.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
    if is_causal:
        N = q.shape[-2]
        mask = torch.tril(torch.ones((N, N), device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, v)


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify against PyTorch SDPA on both power-of-2 and awkward sequence lengths!
    for N in [128, 307]:
        for is_causal in (False, True):
            q = torch.randn(2, 4, N, 64, device="cuda", dtype=torch.float16)
            k = torch.randn(2, 4, N, 64, device="cuda", dtype=torch.float16)
            v = torch.randn(2, 4, N, 64, device="cuda", dtype=torch.float16)

            got = triton_flash_attention(q, k, v, is_causal=is_causal)
            ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
            torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)

    print("[Task 05] FlashAttention correctness verified (causal & non-causal, odd seq_len=307).")

    # 2. Benchmark latency & peak memory delta vs Naive N^2 materialized attention.
    B, H, N, D = 2, 8, 2048, 64
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    _ = naive_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    naive_peak_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    _ = triton_flash_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    flash_peak_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)

    naive_ms = triton.testing.do_bench(lambda: naive_attention(q, k, v, True), warmup=20, rep=60)
    flash_ms = triton.testing.do_bench(
        lambda: triton_flash_attention(q, k, v, True), warmup=20, rep=60
    )
    sdpa_ms = triton.testing.do_bench(
        lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True),
        warmup=20,
        rep=60,
    )

    # Causal attention effective FLOPs = 0.5 * (4 * B * H * N^2 * D)
    causal_flops = 2.0 * B * H * N * N * D
    print(f"\nCausal Attention benchmark (B={B}, H={H}, N={N}, D={D}, fp16):")
    print(f"  Naive N^2 PyTorch : {naive_ms:6.3f} ms | peak extra HBM: {naive_peak_mb:6.1f} MiB")
    print(
        f"  Triton FlashAttn  : {flash_ms:6.3f} ms | peak extra HBM: {flash_peak_mb:6.1f} MiB "
        f"({causal_flops / (flash_ms * 1e-3) / 1e12:.2f} TFLOP/s)"
    )
    print(f"  PyTorch F.sdpa    : {sdpa_ms:6.3f} ms")


if __name__ == "__main__":
    main()
