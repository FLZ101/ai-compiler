"""Exercise 14: Register a Custom Operator (`register_fake` + `register_autograd`) & Route with `torch.cond`.

Run:
  make run SCRIPT=tasks/14/exercise.py
  make run SCRIPT=tasks/14/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch


@torch.library.custom_op("tutorial14_ex::softsign_scale", mutates_args=())
def softsign_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """`y = scale * x / (1 + |x|)`."""
    return (scale * x) / (1.0 + x.abs())


# Starter leaves fake & autograd incomplete or toggled by `USE_SOLUTION`
_USE_SOLUTION = False


@softsign_scale.register_fake
def _(x: torch.Tensor, scale: float) -> torch.Tensor:
    del scale
    if not _USE_SOLUTION:
        # TODO: Return an empty FakeTensor matching `x`'s metadata (`torch.empty_like(x)`).
        return torch.empty((1,), device=x.device, dtype=x.dtype)
    return torch.empty_like(x)


def _setup_ctx(ctx, inputs, output):
    del output
    x, scale = inputs
    ctx.save_for_backward(x)
    ctx.scale = scale


def _backward(ctx, grad_out: torch.Tensor):
    (x,) = ctx.saved_tensors
    if not _USE_SOLUTION:
        # TODO: Analytical derivative of `scale * x / (1 + |x|)` w.r.t. `x` is `scale / (1 + |x|)^2`.
        return torch.zeros_like(grad_out), None
    denom = 1.0 + x.abs()
    return grad_out * (ctx.scale / (denom * denom)), None


softsign_scale.register_autograd(_backward, setup_context=_setup_ctx)


def starter_dynamic_branch(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """If `(flag > 0)` run `softsign_scale(x, 2.0)`, else `softsign_scale(x, 0.5)` with ZERO graph breaks."""
    # TODO: Replace `.item()` branching with `torch.cond(flag > 0, true_fn, false_fn, (x,))`.
    if flag.item() > 0:
        return softsign_scale(x, 2.0)
    return softsign_scale(x, 0.5)


def solution_dynamic_branch(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    return torch.cond(
        flag > 0,
        lambda t: softsign_scale(t, 2.0).contiguous(),
        lambda t: softsign_scale(t, 0.5).contiguous(),
        (x,),
    )


def verify(use_solution: bool) -> None:
    global _USE_SOLUTION
    _USE_SOLUTION = use_solution
    torch._dynamo.reset()
    torch.manual_seed(0)

    x = torch.randn(32, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.tutorial14_ex.softsign_scale.default, (x, 2.0))

    branch_fn = solution_dynamic_branch if use_solution else starter_dynamic_branch
    compiled = torch.compile(branch_fn, fullgraph=True)

    for sign_val, expected_scale in ((1.0, 2.0), (-1.0, 0.5)):
        inp = x.detach().clone().requires_grad_(True)
        inp_ref = x.detach().clone().requires_grad_(True)
        flag = torch.tensor(sign_val, device="cuda")

        out = compiled(inp, flag)
        out.sum().backward()

        ref = (expected_scale * inp_ref) / (1.0 + inp_ref.abs())
        ref.sum().backward()

        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(inp.grad, inp_ref.grad, rtol=1e-5, atol=1e-5)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 14 verified: custom_op passed opcheck and torch.cond compiled fullgraph")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 14 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
