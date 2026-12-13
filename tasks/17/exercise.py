"""Exercise 17: Implement Compiled W8A8 Dynamic Quantized Linear (`torch._int_mm`) with Bias + SiLU.

Run:
  make run SCRIPT=tasks/17/exercise.py
  make run SCRIPT=tasks/17/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch
from torch._inductor.utils import run_and_get_code


def quantize_weight_per_channel(weight_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline quantize `[N, K]` weight into `(w_int8_t [K, N], w_scale [1, N] fp32)`."""
    w_f = weight_nk.float()
    w_scale = (w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0).t().contiguous()
    w_q_t = torch.clamp(torch.round(w_f.t() / w_scale), -127, 127).to(torch.int8)
    return w_q_t, w_scale


def starter_w8a8_silu_linear(
    x: torch.Tensor, w_q_t: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Compute `silu(dequant(int_mm(quant(x), w_q_t)) + bias)` in `x.dtype` (`bfloat16`).

    Requirements (`M > 16`, `K % 8 == 0`, `N % 8 == 0`):
      1. Dynamically quantize `x` (`[M, K]`) per-row into symmetric `int8` (`[-127, 127]`):
         `x_scale = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0`
         `x_q = torch.clamp(torch.round(x.float() / x_scale), -127, 127).to(torch.int8)`
      2. Call `torch._int_mm(x_q, w_q_t)` -> `int32` accumulator `[M, N]`.
      3. Rescale `acc.float() * (x_scale * w_scale) + bias.float()`, apply `F.silu`, and cast to `x.dtype`.
    """
    # TODO: Implement dynamic per-token INT8 activation quantization + `torch._int_mm` + fused SiLU epilogue.
    del w_q_t, w_scale
    return torch.zeros((x.shape[0], bias.shape[0]), device=x.device, dtype=x.dtype)


def solution_w8a8_silu_linear(
    x: torch.Tensor, w_q_t: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    x_f = x.float()
    x_scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    x_q = torch.clamp(torch.round(x_f / x_scale), -127, 127).to(torch.int8)
    acc = torch._int_mm(x_q, w_q_t)
    dequant = acc.float() * (x_scale * w_scale) + bias.float()
    return torch.nn.functional.silu(dequant).to(x.dtype)


def verify(use_solution: bool) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    M, K, N = 128, 256, 192
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.2
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1

    w_q_t, w_scale = quantize_weight_per_channel(w)
    fn = solution_w8a8_silu_linear if use_solution else starter_w8a8_silu_linear

    compiled = torch.compile(fn, fullgraph=True)
    out, codes = run_and_get_code(compiled, x, w_q_t, w_scale, bias)
    ref = torch.nn.functional.silu(
        torch.nn.functional.linear(x.float(), w.float(), bias.float())
    ).to(torch.bfloat16)

    assert "int_mm" in codes[0], "Generated Inductor wrapper did not lower `torch._int_mm`!"
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"Expected cosine similarity > 0.999 against BF16 reference, got {cos:.6f}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 17 verified: compiled W8A8 SiLU linear cosine_sim={cos:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 17 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
