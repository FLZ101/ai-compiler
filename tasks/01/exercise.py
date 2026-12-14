"""Exercise 01: TorchDynamo Graph Breaks, Guards, and Zero-Break Rewrites.

Run:
  make run SCRIPT=tasks/01/exercise.py
  make run SCRIPT=tasks/01/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch


def broken_gated_scale(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Graph-breaking eager function: `.item()` forces a GPU->CPU sync and Python branch."""
    y = torch.nn.functional.silu(x)
    if y.mean().item() > threshold:
        return y * 2.0
    return y * 0.5


def starter_traceable_gated_scale(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Rewrite `broken_gated_scale` so Dynamo captures a SINGLE FX graph (`graph_break_count == 0`).

    Requirements:
      - Exact numerical match with `broken_gated_scale(x, threshold)` for any tensor `x`.
      - Zero graph breaks under `torch._dynamo.explain(...)` and `torch.compile(..., fullgraph=True)`.
    """
    # TODO: Replace Python `if ... .item()` with tensor predicate ops (`torch.where`).
    # Status: Finished.
    y = torch.nn.functional.silu(x)
    # In the original branch, .item() converts the already-computed mean to
    # a Python float. Python compares two floats, so PyTorch's dtype rules
    # do not round the threshold. .item() does not recover precision lost
    # while computing the mean; it preserves the value stored in the tensor.

    # Without the cast, PyTorch rounds threshold to the mean's dtype. For a
    # float16 mean of 1.0, threshold=0.9999 rounds to 1.0, so the strict `>`
    # flips from true to false and selects 0.5 instead of 2.0.
    # Widen the scalar after the reduction to preserve the original comparison.

    # The predicate is a scalar bool tensor. where picks a scale on-device,
    # avoiding the GPU-to-CPU sync and Python branch that break Dynamo's graph.
    scale = torch.where(y.mean().to(torch.float64) > threshold, 2.0, 0.5)
    return y * scale  # Broadcast the selected scalar across y.


def solution_traceable_gated_scale(x: torch.Tensor, threshold: float) -> torch.Tensor:
    y = torch.nn.functional.silu(x)
    scale = torch.where(y.mean() > threshold, 2.0, 0.5)
    return y * scale


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    fn = solution_traceable_gated_scale if use_solution else starter_traceable_gated_scale

    x_pos = torch.randn(64, 64, device="cuda") + 1.5
    x_neg = torch.randn(64, 64, device="cuda") - 1.5

    exp_broken = torch._dynamo.explain(broken_gated_scale)(x_pos, 0.0)
    assert exp_broken.graph_break_count >= 1

    exp_candidate = torch._dynamo.explain(fn)(x_pos, 0.0)
    assert (
        exp_candidate.graph_break_count == 0 and exp_candidate.graph_count == 1
    ), f"Expected 1 graph with 0 breaks, got graphs={exp_candidate.graph_count}, breaks={exp_candidate.graph_break_count}"

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for sample in (x_pos, x_neg, torch.randn(96, 64, device="cuda")):
        ref = broken_gated_scale(sample, 0.1)
        out = compiled(sample, 0.1)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 01 verified: graphs={exp_candidate.graph_count}, "
        f"breaks={exp_candidate.graph_break_count}, dynamic fullgraph parity OK"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 01 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
