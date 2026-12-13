"""Task 07 Exercise: Static Compiler Inspection — Diagnosing Vectorization & Shared Memory Usage.

Goal:
  Write `analyze_compiled_kernel(compiled_kernel)` that inspects a `triton.compiler.CompiledKernel`
  and extracts key hardware/compiler diagnostics from its `metadata` and `asm` dictionary:
    - `num_warps`: integer warps per CTA
    - `shared_bytes`: static + pipelined shared memory bytes (`metadata.shared`)
    - `n_regs`: registers per thread
    - `n_spills`: register spill bytes/count
    - `has_vectorized_ldg_v4`: `True` iff PTX contains a 128-bit vector global load (`ld.global.v4`)
    - `has_tensor_core_mma`: `True` iff TTGIR contains `#ttg.nvidia_mma` (or PTX contains `mma.sync` / `wgmma`)
    - `num_cp_async`: count of `cp.async` instructions in PTX (software pipelining indicator)

Run:
  make run SCRIPT=triton/07/exercise.py -- --check-solution
"""

import argparse
import triton
import triton.language as tl
from triton.compiler import ASTSource


@triton.jit
def aligned_vec_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1.0, mask=mask)


@triton.jit
def pipelined_mma_kernel(a_ptr, b_ptr, c_ptr, K, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k0 in range(0, K, BLOCK):
        ko = k0 + offs
        a = tl.load(a_ptr + offs[:, None] * K + ko[None, :])
        b = tl.load(b_ptr + ko[:, None] * BLOCK + offs[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], acc)


def analyze_compiled_kernel(ck) -> dict:
    # TODO(Task 07): Extract the 7 fields listed in the docstring from `ck.metadata`, `ck.n_regs`,
    # `ck.n_spills` (remember `ck._init_handles()` if compiled offline via `triton.compile`!),
    # `ck.asm["ttgir"]`, and `ck.asm["ptx"]`.
    del ck
    return {}


def solution_analyze_compiled_kernel(ck) -> dict:
    ck._init_handles()
    ptx = ck.asm["ptx"]
    ttgir = ck.asm["ttgir"]
    cp_async_count = sum(1 for line in ptx.splitlines() if "cp.async" in line)
    return {
        "num_warps": ck.metadata.num_warps,
        "shared_bytes": ck.metadata.shared,
        "n_regs": ck.n_regs,
        "n_spills": ck.n_spills,
        "has_vectorized_ldg_v4": "ld.global.v4" in ptx,
        "has_tensor_core_mma": ("#ttg.nvidia_mma" in ttgir)
        or ("mma.sync" in ptx)
        or ("wgmma" in ptx),
        "num_cp_async": cp_async_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    analyzer = solution_analyze_compiled_kernel if args.check_solution else analyze_compiled_kernel

    # Case 1: 16-byte aligned vs unaligned vector kernel.
    ck_aligned = triton.compile(
        ASTSource(
            fn=aligned_vec_kernel,
            signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"},
            constexprs={"BLOCK": 512},
            attrs={
                (0,): [["tt.divisibility", 16]],
                (1,): [["tt.divisibility", 16]],
                (2,): [["tt.divisibility", 16]],
            },
        ),
        options={"num_warps": 4},
    )
    ck_unaligned = triton.compile(
        ASTSource(
            fn=aligned_vec_kernel,
            signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"},
            constexprs={"BLOCK": 512},
            attrs={},  # no 16B alignment guarantee -> cannot emit ld.global.v4!
        ),
        options={"num_warps": 4},
    )

    # Case 2: Pipelined FP16 Tensor Core GEMM.
    ck_mma = triton.compile(
        ASTSource(
            fn=pipelined_mma_kernel,
            signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32", "K": "i32"},
            constexprs={"BLOCK": 32},
            attrs={
                (0,): [["tt.divisibility", 16]],
                (1,): [["tt.divisibility", 16]],
                (2,): [["tt.divisibility", 16]],
                (3,): [["tt.divisibility", 16]],
            },
        ),
        options={"num_warps": 4, "num_stages": 3},
    )

    rep_aligned = analyzer(ck_aligned)
    rep_unaligned = analyzer(ck_unaligned)
    rep_mma = analyzer(ck_mma)

    assert rep_aligned.get("has_vectorized_ldg_v4") is True, f"Expected v4 load: {rep_aligned}"
    assert (
        rep_unaligned.get("has_vectorized_ldg_v4") is False
    ), f"Unaligned ptr should not emit v4 load: {rep_unaligned}"
    assert rep_aligned.get("has_tensor_core_mma") is False
    assert rep_mma.get("has_tensor_core_mma") is True
    assert rep_mma.get("shared_bytes", 0) > 0, "Expected shared memory for pipelined MMA"
    assert rep_mma.get("num_cp_async", 0) > 0, "Expected cp.async in 3-stage SM80+ GEMM"
    assert rep_mma.get("n_regs", 0) > 0 and rep_mma.get("n_spills") == 0

    print("[Task 07 Exercise] All static IR/PTX diagnostics passed!")
    print(f"  Aligned vec   : {rep_aligned}")
    print(f"  Unaligned vec : {rep_unaligned}")
    print(f"  Pipelined MMA : {rep_mma}")


if __name__ == "__main__":
    main()
