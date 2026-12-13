"""Exercise 13: Functionalize View/Slice Mutation & Inspect Inductor Buffer Reuse.

Run:
  make run SCRIPT=tasks/13/exercise.py
  make run SCRIPT=tasks/13/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import re
import torch
from torch._inductor.utils import run_and_get_code


def mutated_gated_block(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Eager code with slice mutation that complicates fusion if written clumsily."""
    out = x.clone()
    half = out.shape[-1] // 2
    out[:, :half].mul_(2.0)
    h1 = torch.relu(out @ w1)
    h2 = torch.relu(h1 @ w2)
    return h2


def starter_functional_and_count_reused_buffers(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, int, int]:
    """Rewrite `mutated_gated_block` purely functionally, compile it, and count buffer allocations/reuses.

    Requirements:
      1. Compute `scaled_x` functionally (e.g. `torch.cat([x[:, :half] * 2.0, x[:, half:]], dim=-1)`
         or multiplying by a scale vector) with NO `.clone()` or in-place `mul_`.
      2. Compile with `torch.compile(..., fullgraph=True)` via `run_and_get_code`.
      3. Parse `codes[0]` and return `(out, num_empty_strided_allocs, num_buf_reuse_aliases)`, where:
         - `num_empty_strided_allocs` counts occurrences of `empty_strided_cuda(` in `codes[0]`
         - `num_buf_reuse_aliases` counts lines matching `buf<A> = buf<B>` (or `reinterpret_tensor(buf...`)
    """
    # TODO: Implement the pure functional forward, run `run_and_get_code`, and count allocations & reuses.
    del w1, w2
    return torch.zeros_like(x), 99, -1


def solution_functional_and_count_reused_buffers(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, int, int]:
    def pure_fn(inp: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        half = inp.shape[-1] // 2
        scaled = torch.cat([inp[:, :half] * 2.0, inp[:, half:]], dim=-1)
        h1 = torch.relu(scaled @ u1)
        return torch.relu(h1 @ u2)

    compiled = torch.compile(pure_fn, fullgraph=True)
    out, codes = run_and_get_code(compiled, x, w1, w2)
    wrapper = codes[0]
    allocs = wrapper.count("empty_strided_cuda(")
    reuses = len(
        re.findall(r"^\s*buf\d+\s*=\s*(?:buf\d+|reinterpret_tensor\(buf\d+)", wrapper, re.M)
    )
    return out, allocs, reuses


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(512, 256, device="cuda", dtype=torch.float16)
    w1 = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    w2 = torch.randn(256, 256, device="cuda", dtype=torch.float16)

    ref = mutated_gated_block(x, w1, w2)
    fn = (
        solution_functional_and_count_reused_buffers
        if use_solution
        else starter_functional_and_count_reused_buffers
    )
    out, allocs, reuses = fn(x, w1, w2)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    assert 1 <= allocs <= 3, f"Expected compact buffer allocations (1..3), got {allocs}"
    assert reuses >= 1, f"Expected Inductor to reuse at least 1 intermediate buffer, got {reuses}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 13 verified: empty_strided_cuda={allocs}, reused_buffers={reuses}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 13 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
