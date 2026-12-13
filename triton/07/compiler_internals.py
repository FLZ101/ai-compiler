"""Task 07: Triton Compiler Internals — Specialization, Cache, MLIR Layouts & `IRSource`.

Demonstrates:
  1. Inspecting runtime specialization cache keys (`% 16 == 0`, `== 1`, generic) vs `do_not_specialize`
  2. Standalone compilation via `triton.compile(ASTSource(...))` & compilation stage timing listener
  3. Inspecting `TTIR` -> `TTGIR` (`#blocked`, `#mma`, `#swizzled_shared`) -> `LLIR` -> `PTX` -> `SASS`
  4. Round-tripping modified MLIR (`TTIR`) back into an executable GPU kernel via `IRSource`!
  5. Register pressure & shared-memory footprint inspection (`n_regs`, `n_spills`, `metadata.shared`)
"""

import tempfile
from pathlib import Path
import torch
import triton
import triton.language as tl
from triton.compiler import ASTSource


@triton.jit
def specialized_scale_kernel(x_ptr, y_ptr, stride, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs * stride, mask=mask)
    tl.store(y_ptr + offs * stride, x * 2.0, mask=mask)


@triton.jit(do_not_specialize=["n"])
def unspecialized_n_kernel(x_ptr, y_ptr, stride, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs * stride, mask=mask)
    tl.store(y_ptr + offs * stride, x * 2.0, mask=mask)


@triton.jit
def tiny_gemm_ir_demo(a_ptr, b_ptr, c_ptr, K, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k0 in range(0, K, BLOCK):
        k_offs = k0 + offs
        a = tl.load(a_ptr + offs[:, None] * K + k_offs[None, :])
        b = tl.load(b_ptr + k_offs[:, None] * BLOCK + offs[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], acc)


def demo_specialization() -> None:
    print("=== 1. Runtime Argument Specialization (`% 16 == 0`, `== 1`, `do_not_specialize`) ===")
    buf = torch.randn(1024, device="cuda", dtype=torch.float32)
    out = torch.empty_like(buf)

    for n_val in [256, 255, 1]:
        specialized_scale_kernel[(triton.cdiv(n_val, 128),)](buf, out, 1, n_val, BLOCK=128)
        unspecialized_n_kernel[(triton.cdiv(n_val, 128),)](buf, out, 1, n_val, BLOCK=128)

    dev = torch.cuda.current_device()
    spec_cache = specialized_scale_kernel.device_caches[dev][0]
    unspec_cache = unspecialized_n_kernel.device_caches[dev][0]

    print(f"  Default `@triton.jit` compiled {len(spec_cache)} variants for n in [256, 255, 1]:")
    for key, ck in spec_cache.items():
        sig_line = next(l.strip() for l in ck.asm["ttir"].splitlines() if "tt.func" in l)
        print(f"    key={key}")
        print(f"      -> {sig_line}")
    print(f"  `@triton.jit(do_not_specialize=['n'])` compiled only {len(unspec_cache)} variant(s)!")


def demo_ir_pipeline_and_layouts() -> None:
    print("\n=== 2. Compiler Stage Timings & TTGIR/PTX/SASS Inspection ===")
    recorded_events = []

    def listener(*, src, metadata, metadata_group, times, cache_hit):
        del src, metadata_group
        recorded_events.append((metadata["name"], cache_hit, times))

    prev_listener = triton.knobs.compilation.listener
    prev_always = triton.knobs.compilation.always_compile
    try:
        triton.knobs.compilation.listener = listener
        triton.knobs.compilation.always_compile = True

        src = ASTSource(
            fn=tiny_gemm_ir_demo,
            signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32", "K": "i32"},
            constexprs={"BLOCK": 32},
            attrs={
                (0,): [["tt.divisibility", 16]],
                (1,): [["tt.divisibility", 16]],
                (3,): [["tt.divisibility", 16]],
            },
        )
        ck = triton.compile(src, options={"num_warps": 4, "num_stages": 3})
        # Note: `triton.compile` defers CUDA module loading (`cuModuleLoadData`) until first launch
        # or `_init_handles()`, which populates `ck.n_regs` and `ck.n_spills` from the driver!
        ck._init_handles()
    finally:
        triton.knobs.compilation.listener = prev_listener
        triton.knobs.compilation.always_compile = prev_always

    name, cache_hit, times = recorded_events[-1]
    stage_str = ", ".join(f"{ext}={us / 1e3:.1f}ms" for ext, us in times.lowering_stages)
    print(
        f"  Compiled `{name}` (cache_hit={cache_hit}): ast->ttir={times.ir_initialization / 1e3:.1f}ms, "
        f"{stage_str}"
    )
    print(
        f"  Hardware usage: shared_mem={ck.metadata.shared} B, "
        f"n_regs={ck.n_regs}/thread, n_spills={ck.n_spills}"
    )

    print("  TTGIR layout encodings emitted by CUDABackend:")
    for line in ck.asm["ttgir"].splitlines():
        if line.startswith("#") and not line.startswith("#loc"):
            print(f"    {line}")

    ptx_Async = [
        l.strip() for l in ck.asm["ptx"].splitlines() if "cp.async" in l or "mma.sync" in l
    ]
    print("  Key PTX instructions (`cp.async` software pipeline + `mma.sync` Tensor Core):")
    for insn in ptx_Async[:4]:
        print(f"    {insn}")

    sass_mma = [
        l.strip()
        for l in ck.asm["sass"].splitlines()
        if "HMMA" in l or "LDGSTS" in l or "LDSM" in l
    ]
    print("  Key SASS machine instructions (`LDGSTS` / `LDSM` / `HMMA`):")
    for insn in sass_mma[:4]:
        print(f"    {insn}")


def demo_ir_surgery_roundtrip() -> None:
    print("\n=== 3. MLIR Surgery: Modifying TTIR Text and Compiling via `IRSource` ===")
    x = torch.ones(256, device="cuda", dtype=torch.float32) * 3.0
    y = torch.empty_like(x)
    ck = specialized_scale_kernel[(2,)](x, y, 1, 256, BLOCK=128)
    torch.testing.assert_close(y, torch.full_like(x, 6.0))

    # Replace constant multiplier 2.0 -> 5.0 directly inside the dumped TTIR MLIR text!
    orig_ttir = ck.asm["ttir"]
    patched_ttir = orig_ttir.replace("2.000000e+00", "5.000000e+00")
    assert patched_ttir != orig_ttir, "Expected literal 2.000000e+00 in TTIR"

    with tempfile.TemporaryDirectory() as tmpdir:
        ttir_path = Path(tmpdir) / "patched_scale.ttir"
        ttir_path.write_text(patched_ttir)
        patched_ck = triton.compile(str(ttir_path))

        y_patched = torch.empty_like(x)
        # Launch the IR-compiled kernel directly on GPU!
        patched_ck[(2, 1, 1)](x, y_patched, 256)
        torch.cuda.synchronize()
        torch.testing.assert_close(y_patched, torch.full_like(x, 15.0))
        print(
            f"  Successfully edited TTIR (`* 2.0` -> `* 5.0`), compiled `{type(patched_ck.src).__name__}`, and ran on GPU!"
        )


def main() -> None:
    demo_specialization()
    demo_ir_pipeline_and_layouts()
    demo_ir_surgery_roundtrip()


if __name__ == "__main__":
    main()
