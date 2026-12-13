"""Task 14: `torch.library.custom_op` (`opcheck`, fake, autograd) & `torch.cond` Higher-Order Ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_swish_add_kernel(x_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = x + b
    sig = 1.0 / (1.0 + tl.exp(-z))
    out = z * sig
    tl.store(out_ptr + offs, out.to(x_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op("tutorial14::swish_add", mutates_args=())
def swish_add(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert x.shape == b.shape and x.is_cuda and b.is_cuda
    x_c = x.contiguous()
    b_c = b.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    _fused_swish_add_kernel[(triton.cdiv(n, 256),)](x_c, b_c, out, n, BLOCK=256)
    return out


@swish_add.register_fake
def _(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert x.shape == b.shape
    return torch.empty_like(x.contiguous())


def _swish_add_setup_context(ctx, inputs, output):
    del output
    x, b = inputs
    ctx.save_for_backward(x, b)


def _swish_add_backward(ctx, grad_out: torch.Tensor):
    x, b = ctx.saved_tensors
    z = x + b
    sig = torch.sigmoid(z)
    grad_z = grad_out * sig * (1.0 + z * (1.0 - sig))
    return grad_z, grad_z


swish_add.register_autograd(_swish_add_backward, setup_context=_swish_add_setup_context)


def demo_custom_op_and_opcheck() -> None:
    print("=== 1. `torch.library.custom_op` + `opcheck` + `torch.compile(fullgraph=True)` ===")
    x = torch.randn(64, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(64, 128, device="cuda", dtype=torch.float32, requires_grad=True)

    # Validate schema, FakeTensor meta rule, autograd registration, and AOTAutograd tracing!
    torch.library.opcheck(torch.ops.tutorial14.swish_add.default, (x, b))
    print("  `torch.library.opcheck` passed all schema / FakeTensor / Autograd / AOT tests!")

    compiled = torch.compile(lambda u, v: (swish_add(u, v) * 2.0).sum(), fullgraph=True)
    loss = compiled(x, b)
    loss.backward()

    x_ref = x.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    (torch.nn.functional.silu(x_ref + b_ref) * 2.0).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    print("  Custom Triton op compiled with 0 graph breaks and exact backward gradients.")


def demo_torch_cond_hop() -> None:
    print("\n=== 2. Data-Dependent Branching Without Graph Breaks via `torch.cond` ===")
    w_heavy = torch.randn(256, 256, device="cuda")
    w_light = torch.randn(256, 256, device="cuda")

    def routed_step(x: torch.Tensor, gate_logit: torch.Tensor) -> torch.Tensor:
        pred = gate_logit.sum() > 0.0

        def heavy_branch(inp: torch.Tensor, wh: torch.Tensor, wl: torch.Tensor) -> torch.Tensor:
            del wl
            h = torch.nn.functional.gelu(inp @ wh)
            return (h @ wh).contiguous()

        def light_branch(inp: torch.Tensor, wh: torch.Tensor, wl: torch.Tensor) -> torch.Tensor:
            del wh
            return torch.relu(inp @ wl).contiguous()

        return torch.cond(pred, heavy_branch, light_branch, (x, w_heavy, w_light))

    x = torch.randn(32, 256, device="cuda")
    exp = torch._dynamo.explain(routed_step)(x, torch.tensor(1.0, device="cuda"))
    compiled = torch.compile(routed_step, fullgraph=True)

    out_pos = compiled(x, torch.tensor(2.0, device="cuda"))
    out_neg = compiled(x, torch.tensor(-2.0, device="cuda"))
    torch.testing.assert_close(
        out_pos, torch.nn.functional.gelu(x @ w_heavy) @ w_heavy, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(out_neg, torch.relu(x @ w_light), rtol=1e-4, atol=1e-4)
    print(
        f"  `torch.cond` captured in {exp.graph_count} graph with {exp.graph_break_count} breaks; "
        f"both heavy & light runtime paths verified."
    )


def main() -> None:
    demo_custom_op_and_opcheck()
    demo_torch_cond_hop()


if __name__ == "__main__":
    main()
