"""Exercise 12: Zero-Recompile Variable-Batch/Sequence Compilation with `mark_dynamic`.

Run:
  make run SCRIPT=tasks/12/exercise.py
  make run SCRIPT=tasks/12/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch
from torch._inductor.compile_fx import compile_fx


def rotary_like_block(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """`x`: `[B, S, D]`, `w`: `[D, D]` (static hidden dim `D`), `scale`: 0-D CUDA tensor."""
    return torch.nn.functional.gelu((x @ w) * scale)


def starter_prepare_and_compile_single_graph(
    w: torch.Tensor,
    batches_and_seqs: list[tuple[int, int]],
) -> tuple[int, list[torch.Tensor]]:
    """Run `rotary_like_block` across all `(B, S)` shapes compiling AT MOST ONE FX graph!

    Requirements:
      - `D = w.shape[0]` is static (`128`), while `B` (dim 0) and `S` (dim 1) vary across calls (`>= 2`).
      - Mark `x`'s batch (dim 0) and sequence (dim 1) dimensions dynamic BEFORE calling the compiled fn,
        keep `D` static, and pass `scale` as a 0-D CUDA tensor so changing its value never recompiles.
      - Return `(num_compiled_graphs, outputs)`.
    """
    compile_count = 0

    def counting_backend(gm: torch.fx.GraphModule, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return torch.compile(gm, backend="inductor")(example_inputs) if False else gm.forward

    compiled = torch.compile(rotary_like_block, backend=counting_backend, fullgraph=True)
    outputs: list[torch.Tensor] = []
    for step, (b, s) in enumerate(batches_and_seqs):
        x = torch.ones((b, s, w.shape[0]), device="cuda", dtype=w.dtype) * (step + 1) * 0.1
        scale = torch.tensor(0.5 + 0.1 * step, device="cuda", dtype=w.dtype)
        # TODO: Mark dims 0 and 1 of `x` dynamic (`min=2`) so `compiled` traces only ONCE!
        outputs.append(compiled(x, w, scale))
    return compile_count, outputs


def solution_prepare_and_compile_single_graph(
    w: torch.Tensor,
    batches_and_seqs: list[tuple[int, int]],
) -> tuple[int, list[torch.Tensor]]:
    compile_count = 0

    def counting_backend(gm: torch.fx.GraphModule, _example_inputs):
        nonlocal compile_count
        compile_count += 1
        return compile_fx(gm, _example_inputs)

    compiled = torch.compile(rotary_like_block, backend=counting_backend, fullgraph=True)
    outputs: list[torch.Tensor] = []
    for step, (b, s) in enumerate(batches_and_seqs):
        x = torch.ones((b, s, w.shape[0]), device="cuda", dtype=w.dtype) * (step + 1) * 0.1
        scale = torch.tensor(0.5 + 0.1 * step, device="cuda", dtype=w.dtype)
        torch._dynamo.mark_dynamic(x, 0, min=2, max=64)
        torch._dynamo.mark_dynamic(x, 1, min=2, max=2048)
        outputs.append(compiled(x, w, scale))
    return compile_count, outputs


def verify(use_solution: bool) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    w = torch.randn(128, 128, device="cuda", dtype=torch.float16)
    shapes = [(2, 32), (4, 64), (6, 96), (3, 128), (8, 48)]

    fn = (
        solution_prepare_and_compile_single_graph
        if use_solution
        else starter_prepare_and_compile_single_graph
    )
    compile_count, outputs = fn(w, shapes)

    for step, ((b, s), got) in enumerate(zip(shapes, outputs)):
        x = torch.ones((b, s, w.shape[0]), device="cuda", dtype=w.dtype) * (step + 1) * 0.1
        scale = torch.tensor(0.5 + 0.1 * step, device="cuda", dtype=w.dtype)
        ref = rotary_like_block(x, w, scale)
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    assert (
        compile_count == 1
    ), f"Expected exactly 1 compiled graph across {len(shapes)} shapes, got {compile_count}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 12 verified: {len(shapes)} (B, S) shapes executed with compile_count={compile_count}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 12 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
