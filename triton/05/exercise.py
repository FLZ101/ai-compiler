"""Task 05 Exercise: Grouped-Query Sliding-Window Causal FlashAttention (`GQA` + `WINDOW_SIZE`).

Goal:
  Modern LLMs (Mistral, Gemma-2, Qwen) combine two attention extensions:
    1. **Grouped-Query Attention (GQA)**: `num_q_heads` query heads share `num_kv_heads` K/V heads
       (`kv_head = q_head // (num_q_heads // num_kv_heads)`).
    2. **Sliding-Window Causal Mask**: Query position `m` only attends to key positions `n` satisfying:
           (n <= m)  AND  (m - n < window_size)

  Key optimization: Instead of starting `start_n` at `0`, a sliding-window query tile starting at
  `q_tile_min = start_m * BLOCK_M` NEVER attends to keys `< max(0, q_tile_min - window_size + 1)`!
  Align `lo = (max(0, q_tile_min - window_size + 1) // BLOCK_N) * BLOCK_N` and end at
  `hi = min(seq_len, (start_m + 1) * BLOCK_M)` so O(N * window_size) work is done instead of O(N^2)!

Run:
  make run SCRIPT=triton/05/exercise.py -- --check-solution
"""

import argparse
import math
import torch
import triton
import triton.language as tl


@triton.jit
def gqa_sliding_window_attn_kernel(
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
    num_q_heads,
    kv_group_size,
    seq_len,
    window_size,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # TODO(Task 05):
    # 1. Map `off_qh = off_zh % num_q_heads` -> `off_kvh = off_qh // kv_group_size`.
    # 2. Compute tightened loop bounds `[lo, hi)` using `window_size` and causal upper bound.
    # 3. Apply `valid = (offs_n[None, :] <= offs_m[:, None]) & ((offs_m[:, None] - offs_n[None, :]) < window_size) & (offs_n[None, :] < seq_len)`.
    # 4. Maintain online `(m_i, l_i, acc)` and store `acc / l_i[:, None]`.
    start_m = tl.program_id(0)
    off_zh = tl.program_id(1)
    off_z = off_zh // num_q_heads
    off_qh = off_zh % num_q_heads
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    o_ptrs = (
        o_ptr
        + off_z * stride_oz
        + off_qh * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        tl.zeros((BLOCK_M, HEAD_DIM), dtype=o_ptr.dtype.element_ty),
        mask=offs_m[:, None] < seq_len,
    )


@triton.jit
def solution_gqa_sliding_window_attn_kernel(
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
    num_q_heads,
    kv_group_size,
    seq_len,
    window_size,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_zh = tl.program_id(1)
    off_z = off_zh // num_q_heads
    off_qh = off_zh % num_q_heads
    off_kvh = off_qh // kv_group_size

    q_base = q_ptr + off_z * stride_qz + off_qh * stride_qh
    k_base = k_ptr + off_z * stride_kz + off_kvh * stride_kh
    v_base = v_ptr + off_z * stride_vz + off_kvh * stride_vh
    o_base = o_ptr + off_z * stride_oz + off_qh * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < seq_len,
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    qk_scale_log2e = sm_scale * 1.4426950408889634

    q_min = start_m * BLOCK_M
    raw_lo = tl.maximum(0, q_min - window_size + 1)
    lo = (raw_lo // BLOCK_N) * BLOCK_N
    hi = tl.minimum(seq_len, (start_m + 1) * BLOCK_M)

    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < seq_len
        k_t = tl.load(
            k_base + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kn,
            mask=kv_mask[None, :],
            other=0.0,
        )
        qk = tl.dot(q, k_t) * qk_scale_log2e
        win_mask = (
            (offs_n[None, :] <= offs_m[:, None])
            & ((offs_m[:, None] - offs_n[None, :]) < window_size)
            & (offs_n[None, :] < seq_len)
        )
        qk = tl.where(win_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        # For out-of-bounds tail query rows where m_ij == -inf, keep safe_m finite so exp2 != NaN.
        safe_m_ij = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        safe_m_i = tl.where(m_i == -float("inf"), 0.0, m_i)
        p = tl.math.exp2(qk - safe_m_ij[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(safe_m_i - safe_m_ij))

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    out = acc / tl.where(l_i[:, None] == 0.0, 1.0, l_i[:, None])
    tl.store(
        o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        out.to(o_ptr.dtype.element_ty),
        mask=offs_m[:, None] < seq_len,
    )


def run_gqa_swa(
    kernel, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window_size: int
) -> torch.Tensor:
    B, H_q, N, D = q.shape
    H_kv = k.shape[1]
    assert H_q % H_kv == 0
    o = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(N, BLOCK_M), B * H_q)
    kernel[grid](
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
        H_q,
        H_q // H_kv,
        N,
        window_size,
        1.0 / math.sqrt(D),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
    )
    return o


def reference_gqa_swa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window_size: int
) -> torch.Tensor:
    _, H_q, N, D = q.shape
    H_kv = k.shape[1]
    k_rep = k.repeat_interleave(H_q // H_kv, dim=1)
    v_rep = v.repeat_interleave(H_q // H_kv, dim=1)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(D)
    idx = torch.arange(N, device=q.device)
    valid = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) < window_size)
    scores = scores.masked_fill(~valid, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep.float()).to(q.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = (
        solution_gqa_sliding_window_attn_kernel
        if args.check_solution
        else gqa_sliding_window_attn_kernel
    )
    torch.manual_seed(0)

    B, H_q, H_kv, N, D = 2, 8, 2, 275, 64
    q = torch.randn(B, H_q, N, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H_kv, N, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H_kv, N, D, device="cuda", dtype=torch.float16)

    got = run_gqa_swa(kernel, q, k, v, window_size=96)
    ref = reference_gqa_swa(q, k, v, window_size=96)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)
    print("[Task 05 Exercise] GQA Sliding-Window FlashAttention passed!")


if __name__ == "__main__":
    main()
