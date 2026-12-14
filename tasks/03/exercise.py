"""Exercise 03: Programmatic Inductor IR & Generated Wrapper Inspection.

Run:
  make run SCRIPT=tasks/03/exercise.py
  make run SCRIPT=tasks/03/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import re
import torch
from torch._inductor.utils import run_and_get_code


def workload(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    y = (x + b).relu()
    return y.sum(dim=-1) * 0.5


def starter_inspect_inductor_codegen(fn, *args) -> dict[str, object]:
    """Compile `fn(*args)` via `run_and_get_code` and summarize generated Triton kernels.

    Return a dict with:
      - `"out"`: tensor result of `compiled(*args)`
      - `"kernel_names"`: list of `@triton.jit def triton_...` function names in the generated Python wrapper
      - `"has_extern_mm"`: bool indicating whether `extern_kernels.` is called in the wrapper
    """
    # TODO: Call `run_and_get_code(torch.compile(fn), *args)` and parse `codes[0]`.
    # Status: Finished.
    # torch.compile creates a wrapper. Dynamo traces on the first call with
    # inputs; later calls can reuse the compiled graph if its guards pass.
    compiled = torch.compile(fn, fullgraph=True)

    # run_and_get_code resets Dynamo's cache and calls the wrapper to capture
    # Inductor's source and get the result. get_code also triggers tracing but
    # skips executing the generated kernel, so it only returns source code.
    out, codes = run_and_get_code(compiled, *args)
    wrapper_src = codes[0]
    return {
        "out": out,
        "kernel_names": re.findall(r"\bdef (triton_\w+)\(", wrapper_src),
        "has_extern_mm": bool(re.search(r"\bextern_kernels\.\w+\s*\(", wrapper_src)),
    }


def solution_inspect_inductor_codegen(fn, *args) -> dict[str, object]:
    compiled = torch.compile(fn, fullgraph=True)
    out, codes = run_and_get_code(compiled, *args)
    wrapper_src = codes[0]
    kernel_names = re.findall(r"def (triton_[a-z0-9_]+)\(", wrapper_src)
    has_extern_mm = "extern_kernels." in wrapper_src
    return {
        "out": out,
        "kernel_names": kernel_names,
        "has_extern_mm": has_extern_mm,
    }


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(256, 512, device="cuda")
    b = torch.randn(512, device="cuda")

    inspect_fn = (
        solution_inspect_inductor_codegen if use_solution else starter_inspect_inductor_codegen
    )
    report = inspect_fn(workload, x, b)
    ref = workload(x, b)

    assert report["out"].shape == ref.shape, "Output tensor shape mismatch"
    torch.testing.assert_close(report["out"], ref, rtol=1e-4, atol=1e-4)
    assert len(report["kernel_names"]) == 1, (
        f"Expected Inductor to fuse add+relu+sum+mul into 1 Triton reduction kernel, "
        f"got {report['kernel_names']}"
    )
    assert report["has_extern_mm"] is False

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 03 verified: fused into single kernel {report['kernel_names'][0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 03 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
