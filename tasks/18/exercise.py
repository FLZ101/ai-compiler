"""Exercise 18: Implement Compiled Causal ALiBi Attention Using `flex_attention` + `create_block_mask`.

Run:
  make run SCRIPT=tasks/18/exercise.py
  make run SCRIPT=tasks/18/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import math
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def dense_causal_alibi_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_slopes: torch.Tensor
) -> torch.Tensor:
    """Exact O(S^2) eager reference: `score[b, h, q_i, kv_i] + head_slopes[h] * (kv_i - q_i)` for `q_i >= kv_i`."""
    _, _, s, d = q.shape
    scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(d)
    idx = torch.arange(s, device=q.device)
    rel_pos = (idx[None, :] - idx[:, None]).float()  # kv_idx - q_idx <= 0 on causal lower triangle
    scores = scores + head_slopes[None, :, None, None].float() * rel_pos[None, None, :, :]
    causal = idx[:, None] >= idx[None, :]
    scores = scores.masked_fill(~causal, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return (probs @ v.float()).to(q.dtype)


def starter_compiled_alibi_flex_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_slopes: torch.Tensor
) -> torch.Tensor:
    """Compute causal ALiBi attention using `create_block_mask` + `torch.compile(flex_attention)`.

    Requirements:
      1. Define `causal_mask(b, h, q_idx, kv_idx)` returning `q_idx >= kv_idx` and build a `BlockMask`
         via `create_block_mask(..., B=None, H=None, Q_LEN=S, KV_LEN=S, device=q.device)`.
      2. Define `alibi_score_mod(score, b, h, q_idx, kv_idx)` returning
         `score + head_slopes[h] * (kv_idx - q_idx)`.
      3. Run `torch.compile(flex_attention)(q, k, v, score_mod=alibi_score_mod, block_mask=block_mask)`.
    """
    # TODO: Implement causal BlockMask + ALiBi score_mod and invoke compiled `flex_attention`.
    del k, v, head_slopes
    return torch.zeros_like(q)


def solution_compiled_alibi_flex_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_slopes: torch.Tensor
) -> torch.Tensor:
    s = q.shape[-2]

    def causal_mask(b, h, q_idx, kv_idx):
        del b, h
        return q_idx >= kv_idx

    def alibi_score_mod(score, b, h, q_idx, kv_idx):
        del b
        return score + head_slopes[h] * (kv_idx - q_idx).to(score.dtype)

    block_mask = create_block_mask(causal_mask, B=None, H=None, Q_LEN=s, KV_LEN=s, device=q.device)
    compiled_fn = torch.compile(flex_attention)
    return compiled_fn(q, k, v, score_mod=alibi_score_mod, block_mask=block_mask)


def verify(use_solution: bool) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    B, H, S, D = 2, 4, 256, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, requires_grad=True)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, requires_grad=True)
    slopes = torch.tensor([0.5, 0.25, 0.125, 0.0625], device="cuda", dtype=torch.float32)

    fn = (
        solution_compiled_alibi_flex_attention
        if use_solution
        else starter_compiled_alibi_flex_attention
    )
    out = fn(q, k, v, slopes)
    out.sum().backward()

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    ref = dense_causal_alibi_reference(q_r, k_r, v_r, slopes)
    ref.sum().backward()

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q.grad, q_r.grad, rtol=2e-2, atol=2e-2)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 18 verified: compiled causal ALiBi FlexAttention forward & backward match reference"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 18 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
