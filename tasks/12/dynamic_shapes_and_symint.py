"""Task 12: Dynamic Shapes, `ShapeEnv` / `SymInt`, `mark_dynamic` & Recompile Diagnostics."""

from __future__ import annotations

import re
import torch
import torch._dynamo.utils as dynamo_utils
from torch._inductor.utils import run_and_get_code


def rms_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return torch.nn.functional.silu(normed @ w1) @ w2


def demo_symint_fx_capture() -> None:
    print("=== 1. Inspecting `SymInt` (`s0`) in Dynamo FX Graph & Inductor Wrapper ===")
    captured_graphs: list[torch.fx.GraphModule] = []

    def capture_backend(gm: torch.fx.GraphModule, _example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    w1 = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    w2 = torch.randn(256, 128, device="cuda", dtype=torch.float16)

    compiled_fx = torch.compile(rms_mlp, backend=capture_backend, fullgraph=True)
    for seq_len in (64, 96, 160, 224):
        x = torch.randn(4, seq_len, 128, device="cuda", dtype=torch.float16)
        torch._dynamo.mark_dynamic(x, 1, min=2, max=2048)
        _ = compiled_fx(x, w1, w2)

    assert len(captured_graphs) == 1, f"Expected 1 symbolic graph, got {len(captured_graphs)}"
    sym_nodes = [
        n.name
        for n in captured_graphs[0].graph.nodes
        if isinstance(n.meta.get("val"), torch.SymInt)
    ]
    print(
        f"  4 distinct sequence lengths compiled in {len(captured_graphs)} FX graph; SymInt nodes={sym_nodes}"
    )

    # Inspect parametric launch formula in Inductor codegen
    x_dyn = torch.randn(4, 112, 128, device="cuda", dtype=torch.float16)
    torch._dynamo.mark_dynamic(x_dyn, 1, min=2, max=2048)
    _, codes = run_and_get_code(torch.compile(rms_mlp, fullgraph=True), x_dyn, w1, w2)
    sym_args = re.findall(r"s\d+", codes[0])
    print(f"  Inductor wrapper symbolic shape variables: {sorted(set(sym_args))[:6]}")


def demo_python_scalar_recompile_trap() -> None:
    print("\n=== 2. Recompilation Trap: Changing Python Float vs 0-D Tensor Scalar ===")
    torch._dynamo.reset()
    dynamo_utils.counters.clear()

    def bad_scaled_silu(x: torch.Tensor, temperature: float) -> torch.Tensor:
        # Python float argument specializes as a compile-time constant by default unless promoted!
        if temperature > 0.0:
            return torch.nn.functional.silu(x / temperature)
        return torch.zeros_like(x)

    def good_scaled_silu(x: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        # 0-D tensor + torch.where avoids Python control-flow & scalar guard specialization!
        safe_t = torch.where(temperature > 0.0, temperature, torch.ones_like(temperature))
        return torch.where(temperature > 0.0, torch.nn.functional.silu(x / safe_t), 0.0)

    x = torch.randn(128, 128, device="cuda")

    comp_bad = torch.compile(bad_scaled_silu)
    for t in (0.5, -1.0, 0.7, -2.0):
        _ = comp_bad(x, t)
    bad_frames = dict(dynamo_utils.counters["frames"])

    dynamo_utils.counters.clear()
    comp_good = torch.compile(good_scaled_silu, fullgraph=True)
    for t in (0.5, -1.0, 0.7, -2.0, 1.5, 2.5):
        _ = comp_good(x, torch.tensor(t, device="cuda"))
    good_frames = dict(dynamo_utils.counters["frames"])

    print(f"  Python branch/float frame stats : {bad_frames}")
    print(f"  0-D Tensor + where frame stats  : {good_frames}")


def main() -> None:
    demo_symint_fx_capture()
    demo_python_scalar_recompile_trap()


if __name__ == "__main__":
    main()
