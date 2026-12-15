"""Trace the end-to-end PyTorch 2 + Triton compiler route in installed source code.

Resolves both the ordered source-file route and live `file:line` definitions across
`site-packages/torch` and `site-packages/triton` using Python's `inspect` module.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch
import torch._dynamo.eval_frame as eval_frame_mod
import torch._dynamo.guards as guards_mod
import torch._dynamo.output_graph as output_graph_mod
import torch._dynamo.symbolic_convert as symbolic_convert_mod
import torch._dynamo.variables.base as variables_base_mod
import torch._functorch.aot_autograd as aot_autograd_mod
import torch._functorch.partitioners as partitioners_mod
import torch._inductor.codegen.triton as triton_codegen_mod
import torch._inductor.codegen.wrapper as wrapper_codegen_mod
import torch._inductor.compile_fx as compile_fx_mod
import torch._inductor.graph as inductor_graph_mod
import torch._inductor.scheduler as scheduler_mod
import triton
import triton.compiler.compiler as triton_compiler_mod
import triton.runtime.jit as triton_jit_mod


def resolve_location(obj: Any, pkg_root: Path, pkg_prefix: str) -> str:
    src_file = inspect.getsourcefile(obj)
    assert src_file is not None, f"Could not resolve source file for {obj}"
    rel = Path(src_file).resolve().relative_to(pkg_root).as_posix()
    _, lineno = inspect.getsourcelines(obj)
    return f"{pkg_prefix}/{rel}:{lineno}"


def main() -> None:
    torch_root = Path(torch.__file__).resolve().parent
    triton_root = Path(triton.__file__).resolve().parent

    print(f"torch version:  {torch.__version__} ({torch_root})")
    print(f"triton version: {triton.__version__} ({triton_root})")

    # Ordered compiler source files from Python frame interception to Triton JIT.
    route_files = [
        ("torch", torch_root, "_dynamo/eval_frame.py"),
        ("torch", torch_root, "_dynamo/symbolic_convert.py"),
        ("torch", torch_root, "_dynamo/output_graph.py"),
        ("torch", torch_root, "_dynamo/guards.py"),
        ("torch", torch_root, "_functorch/aot_autograd.py"),
        ("torch", torch_root, "_functorch/partitioners.py"),
        ("torch", torch_root, "_inductor/compile_fx.py"),
        ("torch", torch_root, "_inductor/graph.py"),
        ("torch", torch_root, "_inductor/scheduler.py"),
        ("torch", torch_root, "_inductor/codegen/triton.py"),
        ("torch", torch_root, "_inductor/codegen/wrapper.py"),
        ("triton", triton_root, "runtime/jit.py"),
        ("triton", triton_root, "compiler/compiler.py"),
    ]

    print("\n=== 1. Ordered Compiler Source Files ===")
    for pkg_name, root, relative in route_files:
        path = root / relative
        assert path.exists(), f"Missing expected compiler source file: {path}"
        print(f"  [ok] {pkg_name}/{relative}")

    # Key classes and entry functions along the 6-stage compilation route.
    route_symbols: list[tuple[str, str, Any, Path, str]] = [
        (
            "Stage 1 · Dynamo",
            "_optimize_catch_errors",
            eval_frame_mod._optimize_catch_errors,
            torch_root,
            "torch",
        ),
        (
            "Stage 1 · Dynamo",
            "InstructionTranslator",
            symbolic_convert_mod.InstructionTranslator,
            torch_root,
            "torch",
        ),
        (
            "Stage 1 · Dynamo",
            "VariableTracker",
            variables_base_mod.VariableTracker,
            torch_root,
            "torch",
        ),
        (
            "Stage 1 · Dynamo",
            "OutputGraph",
            output_graph_mod.OutputGraph,
            torch_root,
            "torch",
        ),
        (
            "Stage 1 · Dynamo",
            "GuardBuilder",
            guards_mod.GuardBuilder,
            torch_root,
            "torch",
        ),
        (
            "Stage 2 · AOTAutograd",
            "aot_function",
            aot_autograd_mod.aot_function,
            torch_root,
            "torch",
        ),
        (
            "Stage 2 · AOTAutograd",
            "min_cut_rematerialization_partition",
            partitioners_mod.min_cut_rematerialization_partition,
            torch_root,
            "torch",
        ),
        (
            "Stage 3 · Lowering",
            "compile_fx",
            compile_fx_mod.compile_fx,
            torch_root,
            "torch",
        ),
        (
            "Stage 3 · Lowering",
            "GraphLowering.run_node",
            inductor_graph_mod.GraphLowering.run_node,
            torch_root,
            "torch",
        ),
        (
            "Stage 4 · Scheduler",
            "Scheduler.fuse_nodes",
            scheduler_mod.Scheduler.fuse_nodes,
            torch_root,
            "torch",
        ),
        (
            "Stage 4 · Scheduler",
            "SchedulerNode",
            scheduler_mod.SchedulerNode,
            torch_root,
            "torch",
        ),
        (
            "Stage 4 · Scheduler",
            "FusedSchedulerNode",
            scheduler_mod.FusedSchedulerNode,
            torch_root,
            "torch",
        ),
        (
            "Stage 5 · Codegen",
            "TritonKernel",
            triton_codegen_mod.TritonKernel,
            torch_root,
            "torch",
        ),
        (
            "Stage 5 · Codegen",
            "TritonOverrides.dot",
            triton_codegen_mod.TritonOverrides.dot,
            torch_root,
            "torch",
        ),
        (
            "Stage 5 · Codegen",
            "TritonKernel.codegen_kernel",
            triton_codegen_mod.TritonKernel.codegen_kernel,
            torch_root,
            "torch",
        ),
        (
            "Stage 5 · Wrapper",
            "PythonWrapperCodegen.generate",
            wrapper_codegen_mod.PythonWrapperCodegen.generate,
            torch_root,
            "torch",
        ),
        (
            "Stage 6 · Triton",
            "JITFunction",
            triton_jit_mod.JITFunction,
            triton_root,
            "triton",
        ),
        (
            "Stage 6 · Triton",
            "compile",
            triton_compiler_mod.compile,
            triton_root,
            "triton",
        ),
    ]

    print("\n=== 2. Resolved Symbol Locations (active .venv) ===")
    for stage, label, obj, pkg_root, pkg_prefix in route_symbols:
        loc = resolve_location(obj, pkg_root, pkg_prefix)
        print(f"  {stage:21s} | {label:35s} -> {loc}")


if __name__ == "__main__":
    main()
