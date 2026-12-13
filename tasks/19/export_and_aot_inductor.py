"""Task 19: `torch.export` (`Dim`), Freezing, AOTInductor `.pt2` Packaging & PTX/SASS Inspection."""

from __future__ import annotations

from pathlib import Path
import tempfile
import zipfile

import torch
import torch.nn as nn
import torch._inductor.config as inductor_config
from torch.export import Dim, export
import triton
import triton.language as tl


class SwiGLUProjection(nn.Module):
    def __init__(self, d_in: int = 128, d_hidden: int = 256, d_out: int = 128) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_in, d_hidden, bias=False)
        self.w_up = nn.Linear(d_in, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(gated)


def demo_export_and_aot_inductor() -> None:
    print("=== 1. `torch.export.export` (Dynamic `Dim`) -> AOTInductor `.pt2` Package & Reload ===")
    torch.manual_seed(0)
    model = SwiGLUProjection().cuda().half().eval()
    example_x = torch.randn(8, 128, device="cuda", dtype=torch.float16)

    batch_dim = Dim("batch", min=2, max=64)
    ep = export(model, (example_x,), dynamic_shapes={"x": {0: batch_dim}})
    print(
        f"  ExportedProgram inputs={len(ep.graph_signature.input_specs)}, "
        f"params={len(ep.graph_signature.parameters)}, range_constraints={ep.range_constraints}"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        pt2_path = str(Path(tmpdir) / "swiglu_model.pt2")
        built_path = torch._inductor.aoti_compile_and_package(ep, package_path=pt2_path)
        with zipfile.ZipFile(built_path, "r") as zf:
            so_entries = [n for n in zf.namelist() if n.endswith((".so", ".cubin", ".json"))]

        aoti_runner = torch._inductor.aoti_load_package(built_path)
        for bsz in (4, 16, 48):
            test_x = torch.randn(bsz, 128, device="cuda", dtype=torch.float16)
            with torch.no_grad():
                ref = model(test_x)
            got = aoti_runner(test_x)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

        print(f"  Packaged `.pt2` archive artifacts sample: {so_entries[:4]}")
        print("  Loaded AOTInductor runner verified across dynamic batch sizes (4, 16, 48)!")


def demo_freezing_and_ptx_inspection() -> None:
    print("\n=== 2. Inference Weight `freezing` & Triton PTX / Cubin Hardware Inspection ===")
    torch.manual_seed(0)
    conv_bn = (
        nn.Sequential(
            nn.Linear(128, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        .cuda()
        .eval()
    )

    x = torch.randn(32, 128, device="cuda")
    with torch.no_grad(), inductor_config.patch({"freezing": True}):
        frozen_fn = torch.compile(conv_bn, fullgraph=True)
        out = frozen_fn(x)
        ref = conv_bn(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    print("  Inference `inductor_config.freezing=True` folded BatchNorm parameters cleanly.")

    @triton.jit
    def _tiny_fma_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        a = tl.load(x_ptr + offs, mask=m)
        b = tl.load(y_ptr + offs, mask=m)
        tl.store(o_ptr + offs, a * b + 1.0, mask=m)

    u = torch.randn(256, device="cuda", dtype=torch.float32)
    v = torch.randn(256, device="cuda", dtype=torch.float32)
    o = torch.empty_like(u)
    compiled_kernel = _tiny_fma_kernel[(1,)](u, v, o, 256, BLOCK=256)

    ptx_text = compiled_kernel.asm.get("ptx", "")
    cubin_bytes = compiled_kernel.asm.get("cubin", b"")
    fma_lines = [ln.strip() for ln in ptx_text.splitlines() if "fma.rn.f32" in ln]
    print(
        f"  Compiled Triton kernel asm keys={sorted(compiled_kernel.asm.keys())} | "
        f"cubin={len(cubin_bytes)} bytes | PTX FMA instruction: {fma_lines[0] if fma_lines else 'n/a'}"
    )


def main() -> None:
    demo_export_and_aot_inductor()
    demo_freezing_and_ptx_inspection()


if __name__ == "__main__":
    main()
