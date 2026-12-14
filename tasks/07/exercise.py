"""Exercise 07: Programmatic `torch.profiler` Bottleneck Extraction.

Run:
  make run SCRIPT=tasks/07/exercise.py
  .venv/bin/python tasks/07/exercise.py --check-solution
"""

from __future__ import annotations

import argparse
import torch
from torch.profiler import ProfilerActivity, profile


def starter_top_cuda_events(fn, *args, active_iters: int = 5) -> list[tuple[str, float]]:
    """Return `(event_key, self_device_time_total_us)` pairs, highest time first.

    Warm up three times before profiling `active_iters` calls on CPU and CUDA. Keep only
    events with positive self device time, which excludes time attributed to child events.
    """
    # TODO: Run warmup + torch.profiler.profile and extract sorted CUDA kernel/op timings.
    # Keep one-time compilation and warmup GPU work out of the measured region.
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(active_iters):
            fn(*args)
        # CUDA launches are asynchronous; finish the work before closing the trace.
        torch.cuda.synchronize()

    events = [
        (evt.key, float(evt.self_device_time_total))
        for evt in prof.key_averages()
        if evt.self_device_time_total > 0
    ]
    events.sort(key=lambda item: item[1], reverse=True)
    return events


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
