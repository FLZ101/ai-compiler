"""Task 18: `F.scaled_dot_product_attention` (`sdpa_kernel`) & Compiled `flex_attention`."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def time_cuda_ms(fn, warmup: int = 4, rep: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / rep


def demo_sdpa_backends() -> None:
    print(
        "=== 1. `F.scaled_dot_product_attention` Backend Selection (`FLASH` vs `EFFICIENT` vs `MATH`) ==="
    )
    torch.manual_seed(0)
    B, H, S, D = 4, 8, 512, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)

    with sdpa_kernel(SDPBackend.MATH):
        out_math = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ms_math = time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out_flash = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ms_flash = time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        out_eff = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ms_eff = time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))

    torch.testing.assert_close(out_flash, out_math, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_eff, out_math, rtol=1e-2, atol=1e-2)
    print(
        f"  Causal SDPA ({B}x{H}x{S}x{D} FP16): MATH={ms_math:.3f} ms | "
        f"EFFICIENT={ms_eff:.3f} ms | FLASH={ms_flash:.3f} ms ({ms_math / ms_flash:.2f}x over MATH)"
    )


def demo_flex_attention_softcap_and_sliding_window() -> None:
    print(
        "\n=== 2. `FlexAttention`: Logit Softcap `score_mod` + Sliding-Window Causal `BlockMask` ==="
    )
    torch.manual_seed(0)
    B, H, S, D = 2, 4, 512, 64
    WINDOW = 128
    SOFTCAP = 30.0

    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, requires_grad=True)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, requires_grad=True)

    def sliding_causal_mask(b, h, q_idx, kv_idx):
        del b, h
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < WINDOW)

    def tanh_softcap_score_mod(score, b, h, q_idx, kv_idx):
        del b, h, q_idx, kv_idx
        return SOFTCAP * torch.tanh(score / SOFTCAP)

    block_mask = create_block_mask(
        sliding_causal_mask, B=None, H=None, Q_LEN=S, KV_LEN=S, device="cuda"
    )
    compiled_flex = torch.compile(flex_attention)
    out_flex = compiled_flex(q, k, v, score_mod=tanh_softcap_score_mod, block_mask=block_mask)
    out_flex.sum().backward()

    # Eager math reference for verification
    q_r = q.detach().float().requires_grad_(True)
    k_r = k.detach().float().requires_grad_(True)
    v_r = v.detach().float().requires_grad_(True)
    scores = (q_r @ k_r.transpose(-2, -1)) / math.sqrt(D)
    scores = SOFTCAP * torch.tanh(scores / SOFTCAP)
    idx = torch.arange(S, device="cuda")
    dense_keep = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < WINDOW)
    scores = scores.masked_fill(~dense_keep, float("-inf"))
    out_ref = torch.softmax(scores, dim=-1) @ v_r
    out_ref.sum().backward()

    torch.testing.assert_close(out_flex.float(), out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q.grad.float(), q_r.grad, rtol=2e-2, atol=2e-2)
    sparsity = block_mask.sparsity()
    print(
        f"  FlexAttention forward+backward matched dense reference! "
        f"BlockMask skipped {sparsity:.1f}% of KV tiles."
    )


def main() -> None:
    demo_sdpa_backends()
    demo_flex_attention_softcap_and_sliding_window()


if __name__ == "__main__":
    main()
