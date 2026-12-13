"""Exercise 10: Build a Zero-Allocation FLOP-Counting `TorchDispatchMode` with `FakeTensorMode`.

Run:
  make run SCRIPT=tasks/10/exercise.py
  make run SCRIPT=tasks/10/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import math
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

aten = torch.ops.aten


class StarterFlopCounterMode(TorchDispatchMode):
    """Count exact GEMM FLOPs (`2 * M * N * K` for `mm`/`addmm`, `2 * B * M * N * K` for `bmm`)."""

    def __init__(self) -> None:
        super().__init__()
        self.total_flops = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        # TODO: Intercept `aten.mm.default`, `aten.addmm.default`, and `aten.bmm.default`
        # and accumulate `2 * M * N * K` (or `2 * B * M * N * K` for bmm) into `self.total_flops`.
        return func(*args, **kwargs)


class SolutionFlopCounterMode(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.total_flops = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        if func is aten.mm.default:
            a, b = args[0], args[1]
            m = math.prod(a.shape[:-1])
            k = a.shape[-1]
            n = b.shape[-1]
            self.total_flops += 2 * m * n * k
        elif func is aten.addmm.default:
            a, b = args[1], args[2]
            m, k = a.shape
            n = b.shape[1]
            self.total_flops += 2 * m * n * k
        elif func is aten.bmm.default:
            a, b = args[0], args[1]
            batch, m, k = a.shape
            n = b.shape[2]
            self.total_flops += 2 * batch * m * n * k
        return func(*args, **kwargs)


def estimate_flops_zero_memory(mode_cls, batch: int, seq: int, dim: int) -> tuple[int, int]:
    """Run a 2-layer MLP + attention BMM inside `FakeTensorMode` so 0 GPU bytes are allocated."""
    alloc_before = torch.cuda.memory_allocated()
    with FakeTensorMode():
        x = torch.randn(batch * seq, dim, device="cuda", dtype=torch.float16)
        w1 = torch.randn(dim, 4 * dim, device="cuda", dtype=torch.float16)
        b1 = torch.randn(4 * dim, device="cuda", dtype=torch.float16)
        w2 = torch.randn(4 * dim, dim, device="cuda", dtype=torch.float16)
        q = torch.randn(batch, seq, dim, device="cuda", dtype=torch.float16)
        k = torch.randn(batch, dim, seq, device="cuda", dtype=torch.float16)

        with mode_cls() as flop_counter:
            h = torch.addmm(b1, x, w1)
            _ = torch.relu(h) @ w2
            _ = torch.bmm(q, k)
    alloc_delta = torch.cuda.memory_allocated() - alloc_before
    return flop_counter.total_flops, alloc_delta


def verify(use_solution: bool) -> None:
    B, S, D = 8, 512, 1024
    M = B * S
    expected_flops = (
        2 * M * (4 * D) * D + 2 * M * D * (4 * D) + 2 * B * S * S * D  # addmm  # mm  # bmm
    )

    mode_cls = SolutionFlopCounterMode if use_solution else StarterFlopCounterMode
    got_flops, alloc_delta = estimate_flops_zero_memory(mode_cls, B, S, D)

    assert alloc_delta == 0, f"Expected 0 bytes allocated in FakeTensorMode, got {alloc_delta}"
    assert (
        got_flops == expected_flops
    ), f"Expected {expected_flops:,} FLOPs, got {got_flops:,} FLOPs"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 10 verified: {got_flops / 1e9:.2f} GFLOPs counted in 0 GPU bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 10 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
