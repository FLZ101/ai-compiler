"""Task 08 Exercise: Find & Fix 3 Classic Production Bugs in a Fused Residual-RMSNorm Kernel!

Scenario:
  A teammate wrote `buggy_residual_rmsnorm_kernel` to compute:
      h = x + residual          (in fp16/bf16, shape [M, N], possibly non-contiguous rows!)
      y = (h / sqrt(mean(h^2) + eps)) * weight
  It passes on a toy `N=128` contiguous unit-normal tensor, yet FAILS badly in production when:
    - `x` is a non-contiguous slice (`stride_xm != N`),
    - `N = 700` is NOT a power of 2 (`BLOCK_N = 1024` has 324 masked-out padding lanes), AND
    - activations `h` have magnitude ~`300.0` (common in pre-norm LLM hidden states!).

  Find and fix all **3 bugs** in `buggy_residual_rmsnorm_kernel` (tip: try running with
  `TRITON_INTERPRET=1` or inspect each line against the 3 failure modes above!):
    - Bug 1: Row pointer arithmetic ignores `stride_xm` / `stride_rm` / `stride_ym` (`row * N` hardcoded!).
    - Bug 2: `tl.load(..., mask=mask)` omits `other=0.0` (or uses nonzero `other`), polluting `tl.sum(h * h)`
             on padded columns `cols >= N`!
    - Bug 3: `h * h` is computed in `fp16` BEFORE casting to `fp32`, overflowing `fp16` max (`65504`)
             to `inf` -> `rstd = 0` -> zeros/NaNs when `|h| >= 256`!

Run:
  make run SCRIPT=triton/08/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def buggy_residual_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    stride_xm,
    stride_rm,
    stride_ym,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    # TODO(Task 08): Fix all 3 bugs in this kernel!
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # BUG 1: hardcoded `row * N` instead of row strides!
    # BUG 2: `other=1.0` on masked lanes adds `324 * 4.0` to sum of squares when N < BLOCK_N!
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=1.0)
    r = tl.load(res_ptr + row * N + cols, mask=mask, other=1.0)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0)

    # BUG 3: squaring `h` in fp16 overflows to `inf` when |h| > 256!
    h = x + r
    sq = (h * h).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(sq, axis=0) / N + eps)

    out = h.to(tl.float32) * rstd * w.to(tl.float32)
    tl.store(y_ptr + row * N + cols, out.to(y_ptr.dtype.element_ty), mask=mask)
    del stride_xm, stride_rm, stride_ym


@triton.jit
def solution_residual_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    stride_xm,
    stride_rm,
    stride_ym,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Fix 1 & 2: Use actual row strides + `other=0.0` so masked tail lanes contribute 0 to sum(h^2)!
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # Fix 3: Upcast to fp32 BEFORE adding/squaring so |h| ~ 300 (`h^2 ~ 90000`) never overflows fp16!
    h = (x + r).to(x_ptr.dtype.element_ty).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / N + eps)

    out = h * rstd * w
    tl.store(y_ptr + row * stride_ym + cols, out.to(y_ptr.dtype.element_ty), mask=mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = (
        solution_residual_rmsnorm_kernel if args.check_solution else buggy_residual_rmsnorm_kernel
    )
    torch.manual_seed(0)

    M, N = 97, 700  # N=700 < BLOCK_N=1024 (tests padded mask lanes)
    # Non-contiguous slice (`stride(0) == 1024 != 700`) + large activation magnitudes (~300.0)!
    x_full = torch.randn((M, 1024), device="cuda", dtype=torch.float16) * 200.0
    r_full = torch.randn((M, 1024), device="cuda", dtype=torch.float16) * 200.0
    x = x_full[:, :N]
    res = r_full[:, :N]
    w = torch.randn((N,), device="cuda", dtype=torch.float16)
    y = torch.empty((M, N), device="cuda", dtype=torch.float16)

    BLOCK_N = triton.next_power_of_2(N)
    kernel[(M,)](
        x,
        res,
        w,
        y,
        x.stride(0),
        res.stride(0),
        y.stride(0),
        N,
        1e-5,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    h_ref = (x + res).float()
    rstd_ref = torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ref = (h_ref * rstd_ref * w.float()).half()

    assert not torch.isnan(y).any() and not torch.isinf(y).any(), "Output contains NaN or Inf!"
    torch.testing.assert_close(y, ref, atol=5e-3, rtol=5e-3)
    print("[Task 08 Exercise] All 3 bugs fixed — non-contiguous large-magnitude RMSNorm passed!")


if __name__ == "__main__":
    main()
