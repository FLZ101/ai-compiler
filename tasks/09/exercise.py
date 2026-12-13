"""Exercise 09: Trace Compiler Symbol Locations in Installed PyTorch Source.

Run:
  make run SCRIPT=tasks/09/exercise.py
  make run SCRIPT=tasks/09/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import torch._dynamo.output_graph as output_graph_mod
import torch._functorch.aot_autograd as aot_mod
import torch._inductor.scheduler as scheduler_mod
import torch._inductor.codegen.triton as triton_codegen_mod


def starter_locate_compiler_symbols() -> dict[str, tuple[str, int]]:
    """Return `{symbol_name: (relative_torch_path, line_number)}` for 4 core PT2 compiler classes/fns.

    Required keys:
      1. `"OutputGraph"` (`torch._dynamo.output_graph.OutputGraph`)
      2. `"aot_function"` (`torch._functorch.aot_autograd.aot_function`)
      3. `"FusedSchedulerNode"` (`torch._inductor.scheduler.FusedSchedulerNode`)
      4. `"TritonKernel"` (`torch._inductor.codegen.triton.TritonKernel`)

    `relative_torch_path` should be POSIX-formatted relative to `Path(torch.__file__).resolve().parent`
    (for example `"_inductor/scheduler.py"`).
    """
    # TODO: Use `inspect.getsourcelines` and `inspect.getsourcefile` to locate each symbol dynamically.
    return {}


def solution_locate_compiler_symbols() -> dict[str, tuple[str, int]]:
    import torch

    torch_root = Path(torch.__file__).resolve().parent
    targets = {
        "OutputGraph": output_graph_mod.OutputGraph,
        "aot_function": aot_mod.aot_function,
        "FusedSchedulerNode": scheduler_mod.FusedSchedulerNode,
        "TritonKernel": triton_codegen_mod.TritonKernel,
    }
    out: dict[str, tuple[str, int]] = {}
    for name, obj in targets.items():
        src_file = Path(inspect.getsourcefile(obj) or "").resolve()
        _, lineno = inspect.getsourcelines(obj)
        out[name] = (src_file.relative_to(torch_root).as_posix(), lineno)
    return out


def verify(use_solution: bool) -> None:
    fn = solution_locate_compiler_symbols if use_solution else starter_locate_compiler_symbols
    locs = fn()

    expected_files = {
        "OutputGraph": "_dynamo/output_graph.py",
        "aot_function": "_functorch/aot_autograd.py",
        "FusedSchedulerNode": "_inductor/scheduler.py",
        "TritonKernel": "_inductor/codegen/triton.py",
    }
    for sym, expected_rel in expected_files.items():
        assert sym in locs, f"Missing symbol {sym}"
        rel_path, lineno = locs[sym]
        assert rel_path == expected_rel, f"Expected {expected_rel} for {sym}, got {rel_path}"
        assert lineno > 0, f"Invalid line number {lineno} for {sym}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 09 verified: {locs}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 09 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
