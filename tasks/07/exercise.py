"""Exercise 07: Programmatic `torch.profiler` Bottleneck Extraction.

Run:
  make run SCRIPT=tasks/07/exercise.py
  make run SCRIPT=tasks/07/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch
from torch.profiler import ProfilerActivity, profile


def starter_top_cuda_events(fn, *args, active_iters: int = 5) -> list[tuple[str, float]]:
    """Profile `fn(*args)` on CPU+CUDA and return `(event_key, device_time_total_us)` sorted descending.

    Requirements:
      1. Warm up `fn(*args)` 3 times and `torch.cuda.synchronize()` before entering `profile(...)`.
      2. Profile `active_iters` iterations with `[ProfilerActivity.CPU, ProfilerActivity.CUDA]`.
      3. Filter `prof.key_averages()` to events with `device_time_total > 0` (or `self_device_time_total > 0`),
         sort descending by `self_device_time_total`, and return `(evt.key, evt.self_device_time_total)`.
    """
    # TODO: Run warmup + torch.profiler.profile and extract sorted CUDA kernel/op timings.
    del fn, args, active_iters
    return []


def solution_top_cuda_events(fn, *args, active_iters: int = 5) -> list[tuple[str, float]]:
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(active_iters):
            fn(*args)
        torch.cuda.synchronize()

    events = [
        (evt.key, float(evt.self_device_time_total))
        for evt in prof.key_averages()
        if evt.self_device_time_total > 0
    ]
    events.sort(key=lambda item: item[1], reverse=True)
    return events


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    w = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    compiled = torch.compile(lambda a, b: torch.nn.functional.gelu(a @ b))

    profiler_fn = solution_top_cuda_events if use_solution else starter_top_cuda_events
    top = profiler_fn(compiled, x, w, active_iters=5)

    assert len(top) >= 1, "Profiler returned no device events!"
    assert top[0][1] > 0.0
    if len(top) >= 2:
        assert top[0][1] >= top[1][1], "Events must be sorted descending by self_device_time_total"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 07 verified: top CUDA event = {top[0][0]} ({top[0][1]:.1f} us)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 07 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
