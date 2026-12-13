"""Sequential runner for the entire 10-task OpenAI Triton tutorial (`triton/00` .. `triton/09`).

Runs every demonstration script (`<topic>.py`) and every reference solution (`exercise.py --check-solution`)
and prints a concise timing & verification summary.

Usage:
  make run SCRIPT=triton/run_all.py
  .venv/bin/python triton/run_all.py --only 04 05
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

TUTORIAL_TASKS = [
    ("00", "vector_add.py", "SPMD Vector Add, Masking & Grid-Stride Loops"),
    ("01", "memory_2d.py", "2D Pointers, Block Pointers, Descriptors & Coalesced Transpose"),
    ("02", "fused_softmax.py", "Fused Softmax, Online Softmax, Tuple Reduce & Scans"),
    ("03", "layernorm_autograd.py", "LayerNorm Forward/Backward Autograd & Seeded Philox Dropout"),
    ("04", "tiled_matmul.py", "Tiled GEMM, L2 Swizzling, Autotuning & Fused Epilogue"),
    ("05", "flash_attention.py", "FlashAttention-2 Forward (Online Softmax + Causal Tiling)"),
    ("06", "quantized_gemm.py", "W4A16 Fused Groupwise Dequant-GEMM & Alignment Hints"),
    ("07", "compiler_internals.py", "Compiler Internals: Specialization, MLIR Layouts & IRSource"),
    ("08", "debugging_profiling.py", "Debugging (TRITON_INTERPRET, Asserts), Bench & Roofline"),
    ("09", "pytorch_integration.py", "PyTorch `torch.compile` (`@triton_op`) & Persistent Kernels"),
]


def run_step(cmd: list[str], label: str) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    output = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    ok = proc.returncode == 0
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label:<62} ({elapsed:5.2f}s)")
    if not ok:
        print("-" * 80)
        print(output)
        print("-" * 80)
    return ok, elapsed, output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="Optional task IDs to run (e.g. 00 04 07)")
    parser.add_argument("--verbose", action="store_true", help="Print stdout of passing scripts")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    selected = set(args.only) if args.only else {tid for tid, _, _ in TUTORIAL_TASKS}

    total_start = time.perf_counter()
    failures = 0

    for tid, demo_file, title in TUTORIAL_TASKS:
        if tid not in selected:
            continue
        demo_path = root / tid / demo_file
        ex_path = root / tid / "exercise.py"

        ok_demo, _, out_demo = run_step(
            [sys.executable, str(demo_path)], f"Task {tid} Demo     : {title}"
        )
        if ok_demo and args.verbose:
            print(out_demo + "\n")
        failures += int(not ok_demo)

        ok_ex, _, out_ex = run_step(
            [sys.executable, str(ex_path), "--check-solution"],
            f"Task {tid} Exercise : {tid}/exercise.py --check-solution",
        )
        if ok_ex and args.verbose:
            print(out_ex + "\n")
        failures += int(not ok_ex)

    total_s = time.perf_counter() - total_start
    if failures:
        print(f"\nCompleted with {failures} failure(s) in {total_s:.1f}s.")
        sys.exit(1)
    print(f"\nAll selected Triton tutorial demos & exercises passed in {total_s:.1f}s!")


if __name__ == "__main__":
    main()
