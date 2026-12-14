"""Exercise 05: Horizontal & Vertical Fusion Rewrite (QKV Projection + Gated MLP).

Run:
  make run SCRIPT=tasks/05/exercise.py
  make run SCRIPT=tasks/05/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import re
import torch
from torch._inductor.utils import run_and_get_code


def unfused_qkv_and_swiglu(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3 separate GEMMs with identical input `x` -> 3 `extern_kernels.mm` launches."""
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v
    gated = torch.nn.functional.silu(q) * k
    return gated, v


def pack_qkv_weights(w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor) -> torch.Tensor:
    return torch.cat([w_q, w_k, w_v], dim=-1).contiguous()


def starter_horizontally_fused_qkv_and_swiglu(
    x: torch.Tensor, w_qkv: torch.Tensor, d_out: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(silu(q) * k, v)` using ONE packed GEMM `x @ w_qkv` + split epilogue.

    Requirements:
      - `w_qkv` has shape `[D_in, 3 * d_out]`.
      - Under `torch.compile`, Inductor should issue only ONE `extern_kernels.mm` call
        followed by a fused Triton pointwise kernel for `silu(q) * k`.
    """
    # TODO: Perform a single GEMM `x @ w_qkv`, split along the last dim into `(q, k, v)`,
    # and return `(torch.nn.functional.silu(q) * k, v)`.
    # Status: Finished.

    # Horizontal fusion: Q, K, and V share x. Their weights are already packed
    # along the output dimension, so one GEMM computes all three projections.
    qkv = x @ w_qkv

    # Each chunk is a view of a different column range in qkv's storage.
    # The split neither copies data nor launches a GPU kernel.
    q, k, v = qkv.split(d_out, dim=-1)

    # Vertical fusion: Inductor can combine SiLU and multiply in one pointwise
    # kernel, separate from the external GEMM. V is returned unchanged.
    return torch.nn.functional.silu(q) * k, v


def solution_horizontally_fused_qkv_and_swiglu(
    x: torch.Tensor, w_qkv: torch.Tensor, d_out: int
) -> tuple[torch.Tensor, torch.Tensor]:
    qkv = x @ w_qkv
    q, k, v = qkv.split(d_out, dim=-1)
    return torch.nn.functional.silu(q) * k, v


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    M, D_in, D_out = 512, 256, 256
    x = torch.randn(M, D_in, device="cuda", dtype=torch.float16)
    w_q = torch.randn(D_in, D_out, device="cuda", dtype=torch.float16)
    w_k = torch.randn(D_in, D_out, device="cuda", dtype=torch.float16)
    w_v = torch.randn(D_in, D_out, device="cuda", dtype=torch.float16)
    w_qkv = pack_qkv_weights(w_q, w_k, w_v)

    ref_gated, ref_v = unfused_qkv_and_swiglu(x, w_q, w_k, w_v)
    _, unfused_codes = run_and_get_code(torch.compile(unfused_qkv_and_swiglu), x, w_q, w_k, w_v)
    unfused_mm_calls = len(re.findall(r"extern_kernels\.mm\(", unfused_codes[0]))

    fn = (
        solution_horizontally_fused_qkv_and_swiglu
        if use_solution
        else starter_horizontally_fused_qkv_and_swiglu
    )
    (out_gated, out_v), fused_codes = run_and_get_code(torch.compile(fn), x, w_qkv, D_out)
    fused_mm_calls = len(re.findall(r"extern_kernels\.mm\(", fused_codes[0]))

    # Check both outputs against the unfused reference and verify that the
    # generated code goes from three external GEMM calls to one. This isn't a benchmark.
    torch.testing.assert_close(out_gated, ref_gated, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_v, ref_v, rtol=1e-2, atol=1e-2)
    assert (
        fused_mm_calls == 1 and unfused_mm_calls == 3
    ), f"Expected horizontal fusion to drop mm calls from 3 -> 1, got {unfused_mm_calls} -> {fused_mm_calls}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 05 verified: extern_kernels.mm calls reduced {unfused_mm_calls} -> {fused_mm_calls}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 05 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
