"""Exercise 19: Export a Dynamic-Batch Module & Compile/Load an AOTInductor `.pt2` Package.

Run:
  make run SCRIPT=tasks/19/exercise.py
  make run SCRIPT=tasks/19/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import torch
import torch.nn as nn
from torch.export import Dim, export


class ResidualMLP(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


def starter_export_and_package_aoti(
    model: nn.Module,
    example_x: torch.Tensor,
    pt2_path: str,
    min_batch: int = 2,
    max_batch: int = 64,
):
    """Export `model` with dynamic dim 0 `[min_batch, max_batch]`, compile `.pt2`, and return loaded runner.

    Requirements:
      1. Create `batch_dim = Dim("batch", min=min_batch, max=max_batch)`.
      2. Call `ep = export(model, (example_x,), dynamic_shapes={"x": {0: batch_dim}})`.
      3. Call `torch._inductor.aoti_compile_and_package(ep, package_path=pt2_path)`.
      4. Load and return `torch._inductor.aoti_load_package(pt2_path)`.
    """
    # TODO: Export `model` with dynamic batch `Dim`, package via AOTInductor to `pt2_path`, and return runner.
    del model, example_x, pt2_path, min_batch, max_batch
    return lambda t: torch.zeros_like(t)


def solution_export_and_package_aoti(
    model: nn.Module,
    example_x: torch.Tensor,
    pt2_path: str,
    min_batch: int = 2,
    max_batch: int = 64,
):
    batch_dim = Dim("batch", min=min_batch, max=max_batch)
    ep = export(model, (example_x,), dynamic_shapes={"x": {0: batch_dim}})
    saved = torch._inductor.aoti_compile_and_package(ep, package_path=pt2_path)
    return torch._inductor.aoti_load_package(saved)


def verify(use_solution: bool) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = ResidualMLP(128).cuda().half().eval()
    example_x = torch.randn(8, 128, device="cuda", dtype=torch.float16)

    fn = solution_export_and_package_aoti if use_solution else starter_export_and_package_aoti
    with tempfile.TemporaryDirectory() as tmpdir:
        pt2_file = str(Path(tmpdir) / "residual_mlp.pt2")
        runner = fn(model, example_x, pt2_file, min_batch=2, max_batch=64)
        assert Path(pt2_file).is_file(), f"Expected packaged `.pt2` file at {pt2_file}"

        for bsz in (2, 12, 37, 64):
            inp = torch.randn(bsz, 128, device="cuda", dtype=torch.float16)
            with torch.no_grad():
                ref = model(inp)
            got = runner(inp)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 19 verified: AOTInductor `.pt2` exported, packaged, and executed across batch sizes 2..64"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 19 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
