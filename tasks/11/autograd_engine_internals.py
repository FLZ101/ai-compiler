"""Task 11: Autograd DAG, Version Counters, Saved-Tensor Hooks, Checkpointing & Compiled Autograd."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def demo_autograd_dag_and_version_guard() -> None:
    print("=== 1. Autograd `grad_fn` DAG & In-Place `_version` Safety Check ===")
    x = torch.randn(4, 4, device="cuda", requires_grad=True)
    w = torch.randn(4, 4, device="cuda", requires_grad=True)
    y = torch.sigmoid(x @ w)
    loss = y.sum()

    print(f"  loss.grad_fn          : {loss.grad_fn}")
    print(f"  y.grad_fn             : {y.grad_fn}")
    print(f"  y.grad_fn.next_funcs  : {y.grad_fn.next_functions}")

    # Demonstrate _version mutation detection on saved tensor `y`
    print(f"  y._version before add_: {y._version}")
    y.data  # safe read
    y_bad = torch.sigmoid(x.detach().requires_grad_(True))
    bad_loss = y_bad.sum()
    # Mutating y_bad in-place increments _version; sigmoid backward saved y_bad!
    with torch.no_grad():
        y_bad.mul_(2.0)
    print(f"  y_bad._version after  : {y_bad._version}")
    try:
        bad_loss.backward()
    except RuntimeError as exc:
        print(f"  Caught expected version-counter error: {str(exc).splitlines()[0][:85]}...")

    loss.backward()
    assert x.grad is not None and w.grad is not None


def demo_saved_tensors_int8_compression() -> None:
    print("\n=== 2. `saved_tensors_hooks`: Transparent INT8 Activation Compression ===")
    packed_bytes = 0
    raw_bytes = 0

    def pack_to_int8(t: torch.Tensor):
        nonlocal packed_bytes, raw_bytes
        if t.dtype in (torch.float16, torch.float32) and t.numel() >= 1024:
            raw_bytes += t.numel() * t.element_size()
            scale = t.abs().amax().clamp(min=1e-6) / 127.0
            q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
            packed_bytes += q.numel() * q.element_size() + scale.numel() * scale.element_size()
            return (q, scale, t.dtype)
        return t

    def unpack_from_int8(packed):
        if isinstance(packed, tuple):
            q, scale, orig_dtype = packed
            return q.to(orig_dtype) * scale.to(orig_dtype)
        return packed

    torch.manual_seed(0)
    mlp = nn.Sequential(
        nn.Linear(512, 1024),
        nn.GELU(),
        nn.Linear(1024, 512),
    ).cuda()
    x_ref = torch.randn(64, 512, device="cuda", requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)

    mlp(x_ref).sum().backward()
    grad_ref = x_ref.grad.clone()
    mlp.zero_grad()

    with torch.autograd.graph.saved_tensors_hooks(pack_to_int8, unpack_from_int8):
        loss_cmp = mlp(x_cmp).sum()
    loss_cmp.backward()

    cos_sim = torch.nn.functional.cosine_similarity(
        grad_ref.flatten(), x_cmp.grad.flatten(), dim=0
    ).item()
    print(
        f"  Saved activations compressed: {raw_bytes / 1024:.1f} KiB -> {packed_bytes / 1024:.1f} KiB "
        f"({raw_bytes / packed_bytes:.2f}x) | grad cosine_sim={cos_sim:.6f}"
    )


class CustomSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        return torch.nn.functional.silu(gate) * up

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        sig = torch.sigmoid(gate)
        silu = gate * sig
        dsilu = sig * (1.0 + gate * (1.0 - sig))
        return grad_out * up * dsilu, grad_out * silu


def demo_gradcheck_checkpoint_and_compiled_autograd() -> None:
    print("\n=== 3. `gradcheck`, Activation Checkpointing & `compiled_autograd` ===")
    g64 = torch.randn(6, 8, device="cuda", dtype=torch.float64, requires_grad=True)
    u64 = torch.randn(6, 8, device="cuda", dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(CustomSwiGLUFn.apply, (g64, u64), eps=1e-6, atol=1e-4)
    print(f"  FP64 numerical Jacobian `gradcheck` passed: {ok}")

    # Measure peak activation memory with and without non-reentrant checkpointing
    layers = nn.ModuleList(
        [nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512)) for _ in range(6)]
    ).cuda()
    x = torch.randn(128, 512, device="cuda", requires_grad=True)

    def run_stack(use_ckpt: bool) -> tuple[float, torch.Tensor]:
        for m in layers:
            m.zero_grad(set_to_none=True)
        inp = x.detach().clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        h = inp
        for block in layers:
            if use_ckpt:
                h = h + checkpoint(block, h, use_reentrant=False)
            else:
                h = h + block(h)
        h.sum().backward()
        torch.cuda.synchronize()
        peak_mib = (torch.cuda.max_memory_allocated() - base) / (1024**2)
        return peak_mib, inp.grad

    peak_no_ckpt, g_no_ckpt = run_stack(use_ckpt=False)
    peak_ckpt, g_ckpt = run_stack(use_ckpt=True)
    torch.testing.assert_close(g_ckpt, g_no_ckpt, rtol=1e-4, atol=1e-4)
    print(
        f"  6-layer MLP peak activation delta: standard={peak_no_ckpt:.2f} MiB -> "
        f"checkpointed={peak_ckpt:.2f} MiB"
    )

    # Compiled Autograd: compile the entire C++ backward pass
    captured_bw_graphs = 0

    def counting_bw_compiler(gm: torch.fx.GraphModule):
        nonlocal captured_bw_graphs
        captured_bw_graphs += 1
        return torch.compile(gm, backend="inductor")

    x_ca = torch.randn(32, 512, device="cuda", requires_grad=True)
    out_ca = layers[0](x_ca).sum()
    with torch._dynamo.compiled_autograd._enable(counting_bw_compiler):
        out_ca.backward()
    assert x_ca.grad is not None
    print(f"  `compiled_autograd` captured whole-backward FX graphs: {captured_bw_graphs}")


def main() -> None:
    demo_autograd_dag_and_version_guard()
    demo_saved_tensors_int8_compression()
    demo_gradcheck_checkpoint_and_compiled_autograd()


if __name__ == "__main__":
    main()
