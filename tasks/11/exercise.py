"""Exercise 11: Custom Differentiable `RMSNorm` Autograd Function + `gradcheck` + `torch.compile`.

Run:
  make run SCRIPT=tasks/11/exercise.py
  make run SCRIPT=tasks/11/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch


class StarterRMSNormFunction(torch.autograd.Function):
    """Differentiable RMSNorm: `y = x * rrms * weight`, where `rrms = rsqrt(mean(x^2, dim=-1, keepdim=True) + eps)`.

    Analytical backward for row vector `x` of length `D`, `x_hat = x * rrms`, `dy_w = grad_out * weight`:
      - `grad_weight = sum(grad_out * x_hat)` over all leading dimensions
      - `grad_x = rrms * (dy_w - x_hat * mean(dy_w * x_hat, dim=-1, keepdim=True))`
      - `grad_eps = None`
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # TODO: Compute rrms, save minimal tensors via `ctx.save_for_backward(...)`, and return `x * rrms * weight`.
        del ctx, eps
        return torch.zeros_like(x) * weight

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # TODO: Compute `(grad_x, grad_weight, None)` analytically without calling autograd inside backward.
        del ctx
        return torch.zeros_like(grad_out), None, None


class SolutionRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        rrms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, rrms, weight)
        return x * rrms * weight

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, rrms, weight = ctx.saved_tensors
        x_hat = x * rrms
        dy_w = grad_out * weight
        reduce_dims = tuple(range(grad_out.ndim - 1))
        grad_weight = (grad_out * x_hat).sum(dim=reduce_dims)
        proj = (dy_w * x_hat).mean(dim=-1, keepdim=True)
        grad_x = rrms * (dy_w - x_hat * proj)
        return grad_x, grad_weight, None


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    fn_cls = SolutionRMSNormFunction if use_solution else StarterRMSNormFunction

    # 1. Exact FP64 finite-difference Jacobian verification via gradcheck
    x64 = torch.randn(4, 5, 12, device="cuda", dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(12, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda u, v: fn_cls.apply(u, v, 1e-6), (x64, w64), eps=1e-6, atol=1e-4
    )

    # 2. Verify forward + backward under torch.compile
    x = torch.randn(16, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    compiled = torch.compile(lambda u, v: fn_cls.apply(u, v, 1e-6).pow(2).sum())
    loss = compiled(x, w)
    loss.backward()

    loss_ref = torch.nn.functional.rms_norm(x_ref, (64,), w_ref, eps=1e-6).pow(2).sum()
    loss_ref.backward()

    torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w.grad, w_ref.grad, rtol=1e-4, atol=1e-4)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 11 verified: custom RMSNorm passed FP64 gradcheck and compiled backward")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 11 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
