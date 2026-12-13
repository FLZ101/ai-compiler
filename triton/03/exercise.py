"""Task 03 Exercise: Fused RMSNorm Forward & Backward (`torch.autograd.Function`).

Goal:
  Modern LLMs (LLaMA, Qwen, Mistral) replace LayerNorm with **RMSNorm** (no mean subtraction,
  no bias):
      rstd = 1 / sqrt( (1/N) * sum_j x_j^2 + eps )
      y_j  = x_j * rstd * w_j

  Derive and implement BOTH `rmsnorm_fwd_kernel` and `rmsnorm_bwd_kernel`:
    Forward:
      Save `rstd` per row (`[M]` fp32).
    Backward (given `dy`):
      Let `x_hat = x * rstd` and `wdy = w * dy`.
      Then:
        c1   = (1 / N) * sum_j (x_hat_j * wdy_j)
        dx_j = rstd * (wdy_j - x_hat_j * c1)
        dw_j = sum_rows (dy_j * x_hat_j)   (accumulate via `tl.atomic_add` into `GROUP_M` slots!)

Run:
  make run SCRIPT=triton/03/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, stride_xm, stride_ym, N, eps, BLOCK_N: tl.constexpr
):
    # TODO(Task 03): compute rstd = rsqrt(mean(x^2) + eps), store rstd, store y = x * rstd * w.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    tl.store(rstd_ptr + row, 1.0)
    tl.store(
        y_ptr + row * stride_ym + cols,
        tl.zeros((BLOCK_N,), dtype=y_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def rmsnorm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    stride_dym,
    stride_xm,
    stride_dxm,
    stride_pm,
    N,
    GROUP_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # TODO(Task 03): compute dx and atomically accumulate dw into `dw_partial_ptr[row % GROUP_M]`.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    tl.store(
        dx_ptr + row * stride_dxm + cols,
        tl.zeros((BLOCK_N,), dtype=dx_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def solution_rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, stride_xm, stride_ym, N, eps, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(ms + eps)
    tl.store(rstd_ptr + row, rstd)

    y = x * rstd * w
    tl.store(y_ptr + row * stride_ym + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def solution_rmsnorm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    stride_dym,
    stride_xm,
    stride_dxm,
    stride_pm,
    N,
    GROUP_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    x_hat = tl.where(mask, x * rstd, 0.0)
    wdy = tl.where(mask, w * dy, 0.0)
    c1 = tl.sum(x_hat * wdy, axis=0) / N
    dx = rstd * (wdy - x_hat * c1)
    tl.store(dx_ptr + row * stride_dxm + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    group_id = row % GROUP_M
    tl.atomic_add(dw_partial_ptr + group_id * stride_pm + cols, dy * x_hat, mask=mask)


def make_autograd_fn(fwd_k, bwd_k):
    class _RMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            M, N = x.shape
            y = torch.empty_like(x)
            rstd = torch.empty(M, device=x.device, dtype=torch.float32)
            block_n = triton.next_power_of_2(N)
            fwd_k[(M,)](x, w, y, rstd, x.stride(0), y.stride(0), N, eps, BLOCK_N=block_n)
            ctx.save_for_backward(x, w, rstd)
            ctx.block_n = block_n
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x, w, rstd = ctx.saved_tensors
            M, N = x.shape
            dx = torch.empty_like(x)
            group_m = min(64, M)
            dw_partial = torch.zeros((group_m, N), device=x.device, dtype=torch.float32)
            bwd_k[(M,)](
                dy,
                x,
                w,
                rstd,
                dx,
                dw_partial,
                dy.stride(0),
                x.stride(0),
                dx.stride(0),
                dw_partial.stride(0),
                N,
                GROUP_M=group_m,
                BLOCK_N=ctx.block_n,
            )
            return dx, dw_partial.sum(dim=0).to(w.dtype), None

    return _RMSNormFn.apply


def reference_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * w.float()).to(x.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    fn = (
        make_autograd_fn(solution_rmsnorm_fwd_kernel, solution_rmsnorm_bwd_kernel)
        if args.check_solution
        else make_autograd_fn(rmsnorm_fwd_kernel, rmsnorm_bwd_kernel)
    )

    torch.manual_seed(0)
    M, N = 193, 1024
    x_ref = (torch.randn(M, N, device="cuda", dtype=torch.float32) * 0.7).requires_grad_(True)
    w_ref = torch.randn(N, device="cuda", dtype=torch.float32, requires_grad=True)
    dy = torch.randn(M, N, device="cuda", dtype=torch.float32) * 0.2

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)

    y_ref = reference_rmsnorm(x_ref, w_ref)
    y_ref.backward(dy)

    y_tri = fn(x_tri, w_tri, 1e-6)
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=1e-4, rtol=1e-4)
    print("[Task 03 Exercise] All checks passed!")


if __name__ == "__main__":
    main()
