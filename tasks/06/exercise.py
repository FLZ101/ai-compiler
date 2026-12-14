"""Exercise 06: Safe CUDA Graph Output Lifetimes (`cudagraph_mark_step_begin` & Static Inputs).

Run:
  make run SCRIPT=tasks/06/exercise.py
  .venv/bin/python tasks/06/exercise.py --check-solution
"""

from __future__ import annotations

import argparse
import torch


def tiny_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x @ w1) @ w2


def starter_run_cudagraph_step_history(
    compiled_fn, xs: list[torch.Tensor], w1: torch.Tensor, w2: torch.Tensor
) -> list[torch.Tensor]:
    """Run `compiled_fn` (compiled with `mode='reduce-overhead'`) across `xs` and retain every output!

    Mark each step explicitly and clone graph-owned outputs before another step can reuse their
    storage. Marking a step boundary alone does not preserve previous outputs.
    """
    # TODO: Mark step boundaries and clone outputs that are stored in a list across steps.
    outputs: list[torch.Tensor] = []
    for x in xs:
        # Tell PyTorch this forward starts a new step instead of relying on its heuristic.
        torch.compiler.cudagraph_mark_step_begin()
        out = compiled_fn(x, w1, w2)

        # Appending out directly would only save a reference to the graph's output buffer.
        # A later replay may overwrite that buffer. Clone outside the compiled call so
        # each history entry has its own storage and keeps this step's values.
        outputs.append(out.clone())
    return outputs


def solution_run_cudagraph_step_history(
    compiled_fn, xs: list[torch.Tensor], w1: torch.Tensor, w2: torch.Tensor
) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for x in xs:
        torch.compiler.cudagraph_mark_step_begin()
        out = compiled_fn(x, w1, w2)
        outputs.append(out.clone())
    return outputs


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    w1 = torch.randn(64, 128, device="cuda")
    w2 = torch.randn(128, 64, device="cuda")
    xs = [torch.randn(16, 64, device="cuda") for _ in range(4)]

    compiled = torch.compile(tiny_mlp, mode="reduce-overhead", fullgraph=True)
    # Warmup
    for _ in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        _ = compiled(xs[0], w1, w2)

    runner = (
        solution_run_cudagraph_step_history if use_solution else starter_run_cudagraph_step_history
    )
    history = runner(compiled, xs, w1, w2)

    for step, (x, got) in enumerate(zip(xs, history)):
        ref = tiny_mlp(x, w1, w2)
        torch.testing.assert_close(
            got,
            ref,
            rtol=1e-4,
            atol=1e-4,
            msg=f"Step {step} output corrupted or overwritten by later CUDA Graph replay!",
        )

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 06 verified: {len(history)} CUDA-graphed step outputs preserved cleanly")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 06 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
