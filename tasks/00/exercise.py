"""Exercise 00: Tensor Storage, Strides, Views, and CUDA Event Timing.

Run:
  make run SCRIPT=tasks/00/exercise.py
  make run SCRIPT=tasks/00/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch


def starter_extract_2d_patches_zero_copy(
    x: torch.Tensor, patch_h: int, patch_w: int, stride_h: int, stride_w: int
) -> torch.Tensor:
    """Return a zero-copy 4D view `[num_h, num_w, patch_h, patch_w]` over 2D `x [H, W]`.

    Requirements:
      - Must NOT allocate new storage (`out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()`).
      - Use `torch.as_strided(x, size=..., stride=...)` computed from `x.stride()`.
    """
    # TODO: Compute (num_h, num_w) and the 4D strides from x.stride(0), x.stride(1),
    # then return torch.as_strided(x, size=..., stride=...).
    # Status: Finished.
    h, w = x.shape
    row_stride, col_stride = x.stride()
    num_h = (h - patch_h) // stride_h + 1
    num_w = (w - patch_w) // stride_w + 1
    return torch.as_strided(
        x,
        size=(num_h, num_w, patch_h, patch_w),
        stride=(stride_h * row_stride, stride_w * col_stride, row_stride, col_stride),
    )


def solution_extract_2d_patches_zero_copy(
    x: torch.Tensor, patch_h: int, patch_w: int, stride_h: int, stride_w: int
) -> torch.Tensor:
    H, W = x.shape
    s_h, s_w = x.stride()
    num_h = (H - patch_h) // stride_h + 1
    num_w = (W - patch_w) // stride_w + 1
    return torch.as_strided(
        x,
        size=(num_h, num_w, patch_h, patch_w),
        stride=(s_h * stride_h, s_w * stride_w, s_h, s_w),
    )


def starter_time_cuda_callable_ms(fn, *args, warmup: int = 5, rep: int = 20) -> float:
    """Measure average GPU execution time (ms) of `fn(*args)` using CUDA events.

    Requirements:
      1. Run `warmup` unmeasured iterations so JIT compilation / allocator warmup finishes.
      2. Synchronize/record `torch.cuda.Event(enable_timing=True)` start & end on the active stream.
      3. Synchronize the device before calling `start.elapsed_time(end)` and divide by `rep`.
    """
    # TODO: Implement accurate CUDA-event benchmarking excluding warmup.
    # Status: Finished.
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep


def solution_time_cuda_callable_ms(fn, *args, warmup: int = 5, rep: int = 20) -> float:
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    extract_fn = (
        solution_extract_2d_patches_zero_copy
        if use_solution
        else starter_extract_2d_patches_zero_copy
    )
    timer_fn = solution_time_cuda_callable_ms if use_solution else starter_time_cuda_callable_ms

    base = torch.arange(12 * 16, device="cuda", dtype=torch.float32).reshape(12, 16)
    # Test on a non-contiguous transposed slice to ensure x.stride() is respected!
    x = base.t()[1:13, 2:12]  # shape [12, 10], non-row-major strides

    patches = extract_fn(x, patch_h=4, patch_w=3, stride_h=2, stride_w=2)
    ref = x.unfold(0, 4, 2).unfold(1, 3, 2)

    assert patches.shape == ref.shape, f"Expected shape {ref.shape}, got {patches.shape}"
    assert (
        patches.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    ), "Patch extraction allocated new storage instead of returning a zero-copy view!"
    torch.testing.assert_close(patches, ref)

    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    compiled_mm = torch.compile(lambda u, v: torch.relu(u @ v))
    ms = timer_fn(compiled_mm, a, b, warmup=3, rep=10)
    assert 0.005 < ms < 100.0, f"Implausible GPU timing: {ms:.4f} ms"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 00 verified: zero-copy strided patches OK, CUDA event timing={ms:.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 00 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
