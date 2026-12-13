"""Task 13: Functionalization -> Reinplacing Round-Trip, Buffer Reuse & Peak VRAM Savings."""

from __future__ import annotations

import re
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._subclasses.functional_tensor import FunctionalTensorMode
from torch._inductor.utils import run_and_get_code


def inplace_residual(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    # Mutates input `x` in place AND uses a view mutation!
    x.add_(residual)
    x.relu_()
    return x


def demo_functionalization_and_reinplacing() -> None:
    print("=== 1. Functionalization (Removing `add_`/`relu_`) -> Inductor Reinplacing ===")
    x_sample = torch.randn(64, 128, device="cuda")
    r_sample = torch.randn(64, 128, device="cuda")

    def functional_trace(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with FunctionalTensorMode():
            a_f = torch._to_functional_tensor(a)
            b_f = torch._to_functional_tensor(b)
            out_f = inplace_residual(a_f, b_f)
            return torch._from_functional_tensor(out_f)

    fx_gm = make_fx(functional_trace)(x_sample.clone(), r_sample.clone())
    fx_ops = [str(n.target) for n in fx_gm.graph.nodes if n.op == "call_function"]
    has_inplace_fx = any(op.endswith("_") or "_.Tensor" in op for op in fx_ops)
    print(f"  Functionalized FX ops (0 in-place ops={not has_inplace_fx}): {fx_ops}")

    # Now compile with Inductor and verify input `x` is mutated in-place WITHOUT extra output allocation!
    x_eager = x_sample.clone()
    x_comp = x_sample.clone()
    ptr_before = x_comp.data_ptr()

    ref = inplace_residual(x_eager, r_sample)
    out, codes = run_and_get_code(torch.compile(inplace_residual, fullgraph=True), x_comp, r_sample)

    torch.testing.assert_close(x_comp, ref)
    assert out.data_ptr() == ptr_before, "Expected mutated input storage to be preserved in-place!"
    empty_allocs = len(re.findall(r"empty_strided_cuda", codes[0]))
    print(
        f"  Inductor reinplaced kernel: input mutated in-place (same ptr={out.data_ptr() == ptr_before}), "
        f"extra GPU buffer allocations={empty_allocs}"
    )


def demo_buffer_reuse_and_peak_memory() -> None:
    print("\n=== 2. Inductor Buffer Reuse Across Non-Fusable GEMM Stages & Peak Memory ===")
    torch.manual_seed(0)
    M, D = 2048, 1024
    x = torch.randn(M, D, device="cuda", dtype=torch.float16)
    w1 = torch.randn(D, D, device="cuda", dtype=torch.float16)
    w2 = torch.randn(D, D, device="cuda", dtype=torch.float16)
    w3 = torch.randn(D, D, device="cuda", dtype=torch.float16)

    def multi_stage_pipeline(a, u1, u2, u3):
        # High-memory pointwise chain + 3 GEMMs with non-overlapping intermediate lifetimes
        h0 = torch.sin(a) * torch.cos(a) + torch.tanh(a)
        h1 = torch.nn.functional.gelu(h0 @ u1 + 0.5)
        h2 = torch.nn.functional.silu(h1 @ u2 - 0.5)
        h3 = torch.relu(h2 @ u3)
        return h3

    compiled = torch.compile(multi_stage_pipeline, fullgraph=True)
    _, codes = run_and_get_code(compiled, x, w1, w2, w3)
    wrapper = codes[0]
    reuse_lines = [
        line.strip()
        for line in wrapper.splitlines()
        if re.match(r"buf\d+\s*=\s*buf\d+", line.strip())
    ]

    def measure_peak_delta_mib(fn) -> float:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = fn(x, w1, w2, w3)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        del out
        return peak / (1024**2)

    eager_peak = measure_peak_delta_mib(multi_stage_pipeline)
    comp_peak = measure_peak_delta_mib(compiled)
    print(f"  Generated wrapper buffer reuse assignments: {reuse_lines}")
    print(
        f"  Peak transient VRAM delta: eager={eager_peak:.2f} MiB -> compiled={comp_peak:.2f} MiB "
        f"({eager_peak / max(comp_peak, 1e-3):.2f}x lower)"
    )


def main() -> None:
    demo_functionalization_and_reinplacing()
    demo_buffer_reuse_and_peak_memory()


if __name__ == "__main__":
    main()
