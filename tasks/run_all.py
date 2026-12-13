"""Sequential runner for the complete 20-task PyTorch & `torch.compile` curriculum (`tasks/00` .. `tasks/19`).

Runs every representative demonstration script and every reference solution (`exercise.py --check-solution`)
and prints a concise timing & verification summary.

Usage:
  make run SCRIPT=tasks/run_all.py
  .venv/bin/python tasks/run_all.py --only 00 10 18 19
  .venv/bin/python tasks/run_all.py --check-starters-fail
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

TUTORIAL_TASKS = [
    (
        "00",
        ["baseline.py", "tensor_storage_streams.py"],
        "Eager vs Compiled Baseline, Storage, Views & CUDA Streams",
    ),
    ("01", ["dynamo_fx.py"], "TorchDynamo FX Graph Capture, Guards & Graph Breaks"),
    ("02", ["aotautograd.py"], "AOTAutograd Joint Graph, Decompositions & Partitioning"),
    ("03", ["fusion_example.py"], "TorchInductor Lowering, Scheduler IR & Fusion"),
    ("04", ["generated_triton_kernels.py"], "Annotated Inductor-Generated Triton Kernels"),
    ("05", ["fusion_matrix.py"], "Horizontal/Vertical Fusion & Scheduling Matrix"),
    ("06", ["compile_modes.py"], "Compile Modes, CUDA Graphs & Autotuning"),
    ("07", ["transformer_block.py"], "Transformer Block Profiling (PyTorch / Nsight)"),
    ("08", ["triton_handwritten.py"], "Hand-Written Triton GEMM vs TorchInductor"),
    ("09", ["source_trace.py"], "Compiler Source-Code Trace Across PyTorch & Triton"),
    (
        "10",
        ["tensor_dispatcher_internals.py"],
        "C10 Dispatcher, TorchDispatchMode, FakeTensor & Subclasses",
    ),
    (
        "11",
        ["autograd_engine_internals.py"],
        "Autograd Engine, Saved-Tensor Hooks, Checkpointing & Compiled AD",
    ),
    (
        "12",
        ["dynamic_shapes_and_symint.py"],
        "Dynamic Shapes, ShapeEnv / SymInt & Recompile Diagnostics",
    ),
    (
        "13",
        ["functionalization_and_memory.py"],
        "Functionalization, Reinplacing & Buffer Reuse Planning",
    ),
    (
        "14",
        ["custom_ops_and_control_flow.py"],
        "Custom Operators (torch.library) & torch.cond Control Flow",
    ),
    ("15", ["fx_passes_and_graph_opt.py"], "FX Graph Passes (CSE/DCE/Rewriter) & CustomGraphPass"),
    ("16", ["cudagraphs_and_training.py"], "Manual CUDAGraphs, Compiled Training + AdamW & Timer"),
    (
        "17",
        ["precision_and_quantization.py"],
        "TF32, AMP + GradScaler, FP8 & Compiled W8A8 _int_mm",
    ),
    ("18", ["attention_sdpa_and_flex.py"], "SDPA Backends (Flash/Efficient/Math) & FlexAttention"),
    (
        "19",
        ["export_and_aot_inductor.py"],
        "torch.export, Freezing, AOTInductor (.pt2) & PTX/Cubin",
    ),
]


def run_step(cmd: list[str], label: str, expect_fail: bool = False) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    output = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    ok = (proc.returncode != 0) if expect_fail else (proc.returncode == 0)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label:<68} ({elapsed:5.2f}s)")
    if not ok:
        print("-" * 86)
        print(output)
        print("-" * 86)
    return ok, elapsed, output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="Optional task IDs to run (e.g. 00 10 18)")
    parser.add_argument("--exercises-only", action="store_true", help="Run only exercise checks")
    parser.add_argument(
        "--check-starters-fail",
        action="store_true",
        help="Also verify unedited starter exercises fail assertions by default",
    )
    parser.add_argument("--verbose", action="store_true", help="Print stdout of passing scripts")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    selected = set(args.only) if args.only else {tid for tid, _, _ in TUTORIAL_TASKS}

    total_start = time.perf_counter()
    failures = 0

    for tid, demo_files, title in TUTORIAL_TASKS:
        if tid not in selected:
            continue

        if not args.exercises_only:
            for demo_file in demo_files:
                demo_path = root / tid / demo_file
                ok_demo, _, out_demo = run_step(
                    [sys.executable, str(demo_path)],
                    f"Task {tid} Demo ({demo_file}): {title}"[:68],
                )
                if ok_demo and args.verbose:
                    print(out_demo + "\n")
                failures += int(not ok_demo)

        ex_path = root / tid / "exercise.py"
        ok_ex, _, out_ex = run_step(
            [sys.executable, str(ex_path), "--check-solution"],
            f"Task {tid} Exercise : {tid}/exercise.py --check-solution",
        )
        if ok_ex and args.verbose:
            print(out_ex + "\n")
        failures += int(not ok_ex)

        if args.check_starters_fail:
            ok_st, _, _ = run_step(
                [sys.executable, str(ex_path)],
                f"Task {tid} Starter  : {tid}/exercise.py (expects TODO failure)",
                expect_fail=True,
            )
            failures += int(not ok_st)

    total_s = time.perf_counter() - total_start
    if failures:
        print(f"\nCompleted with {failures} failure(s) in {total_s:.1f}s.")
        sys.exit(1)
    print(f"\nAll selected PyTorch & torch.compile tasks passed in {total_s:.1f}s!")


if __name__ == "__main__":
    main()
