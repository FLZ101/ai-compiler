"""Task 00 Exercise: Fused Clipped Swish (SiLU) Residual Kernel.

Goal:
  Implement `fused_silu_residual_kernel` that computes, in a single memory pass:
      out[i] = clamp(silu(x[i]) + alpha * residual[i], -clip_val, clip_val)
  where silu(x) = x * sigmoid(x) = x / (1 + exp(-x)).

  Note: `tl.sigmoid` requires fp32 or fp64 inputs, so cast `x` and `residual` to `tl.float32`
  for the math, then cast back to `out_ptr.dtype.element_ty` before storing.

Run:
  make run SCRIPT=triton/00/exercise.py
  make run SCRIPT=triton/00/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def fused_silu_residual_kernel(
    x_ptr,
    residual_ptr,
    out_ptr,
    alpha,
    clip_val,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # TODO(Task 00):
    # 1. Compute 1D `offsets` from `tl.program_id(0)` and `tl.arange(0, BLOCK_SIZE)`.
    # 2. Build `mask = offsets < n_elements`.
    # 3. Load `x` and `residual` with `mask=mask, other=0.0`, cast to `tl.float32`.
    # 4. Compute `silu = x * tl.sigmoid(x)`, add `alpha * residual`, and clamp to
    #    `[-clip_val, clip_val]` using `tl.clamp(val, -clip_val, clip_val)`.
    # 5. Store back to `out_ptr + offsets` under `mask`.
    #
    # Starter placeholder (stores zeros until implemented):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(out_ptr + offsets, tl.zeros((BLOCK_SIZE,), dtype=out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def solution_fused_silu_residual_kernel(
    x_ptr,
    residual_ptr,
    out_ptr,
    alpha,
    clip_val,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    val = tl.clamp(x * tl.sigmoid(x) + alpha * res, -clip_val, clip_val)
    tl.store(out_ptr + offsets, val.to(out_ptr.dtype.element_ty), mask=mask)


def run_kernel(
    kernel, x: torch.Tensor, residual: torch.Tensor, alpha: float, clip_val: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    n = out.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    kernel[grid](x, residual, out, alpha, clip_val, n, BLOCK_SIZE=1024)
    return out


def reference(
    x: torch.Tensor, residual: torch.Tensor, alpha: float, clip_val: float
) -> torch.Tensor:
    val = torch.nn.functional.silu(x.float()) + alpha * residual.float()
    return torch.clamp(val, -clip_val, clip_val).to(x.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = (
        solution_fused_silu_residual_kernel if args.check_solution else fused_silu_residual_kernel
    )
    torch.manual_seed(0)
    for n in [13, 511, 4096, 65_539]:
        for dtype in (torch.float16, torch.float32):
            x = torch.randn(n, device="cuda", dtype=dtype) * 3.0
            res = torch.randn(n, device="cuda", dtype=dtype)
            got = run_kernel(kernel, x, res, alpha=0.5, clip_val=2.5)
            exp = reference(x, res, alpha=0.5, clip_val=2.5)
            atol = 1e-3 if dtype == torch.float16 else 1e-5
            torch.testing.assert_close(got, exp, atol=atol, rtol=atol)

    print("[Task 00 Exercise] All checks passed!")


if __name__ == "__main__":
    main()
