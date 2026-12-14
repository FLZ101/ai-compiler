"""Exercise 04: Classify Inductor-Generated Triton Kernels (`poi`, `red`, `per`).

Run:
  make run SCRIPT=tasks/04/exercise.py
  make run SCRIPT=tasks/04/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import re
import torch
from torch._inductor.utils import run_and_get_code


def starter_classify_generated_kernel(wrapper_code: str) -> dict[str, object]:
    """Parse an Inductor `output_code.py` string and extract Triton kernel traits.

    Return a dict with:
      - `"kinds"`: set of kernel categories found among `{"poi", "red", "per"}` from `def triton_<kind>_fused_...`
      - `"uses_evict_last"`: bool (`eviction_policy='evict_last'` present)
      - `"uses_online_welford_or_reduce"`: bool (`triton_helpers.welford` or `tl.sum` present)
    """
    # TODO: Extract kernel kind prefixes (`poi`, `red`, `per`) and memory/reduction idioms.
    # Status: Finished.
    kinds = set(re.findall(r"\bdef\s+triton_(poi|red|per)_fused_", wrapper_code))
    uses_evict_last = bool(re.search(r"\beviction_policy\s*=\s*['\"]evict_last['\"]", wrapper_code))
    uses_online_welford_or_reduce = bool(
        re.search(r"\b(?:triton_helpers\.(?:welford\w*|max2)|tl\.sum)\s*\(", wrapper_code)
    )
    return {
        "kinds": kinds,
        "uses_evict_last": uses_evict_last,
        "uses_online_welford_or_reduce": uses_online_welford_or_reduce,
    }


def solution_classify_generated_kernel(wrapper_code: str) -> dict[str, object]:
    kinds = set(re.findall(r"def triton_(poi|red|per)_fused_", wrapper_code))
    uses_evict_last = "evict_last" in wrapper_code
    uses_online_welford_or_reduce = (
        "welford" in wrapper_code
        or "tl.sum" in wrapper_code
        or "triton_helpers.max2" in wrapper_code
    )
    return {
        "kinds": kinds,
        "uses_evict_last": uses_evict_last,
        "uses_online_welford_or_reduce": uses_online_welford_or_reduce,
    }


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    classify = (
        solution_classify_generated_kernel if use_solution else starter_classify_generated_kernel
    )

    x = torch.randn(512, 256, device="cuda")
    b = torch.randn(256, device="cuda")

    _, poi_codes = run_and_get_code(torch.compile(lambda u, v: torch.sin(u + v)), x, b)
    poi_info = classify(poi_codes[0])
    assert "poi" in poi_info["kinds"], f"Expected 'poi' kernel, got {poi_info}"
    assert poi_info["uses_evict_last"] is True, "Broadcast bias read should emit evict_last"

    _, ln_codes = run_and_get_code(
        torch.compile(lambda u: torch.nn.functional.layer_norm(u, (256,))), x
    )
    ln_info = classify(ln_codes[0])
    assert ln_info["kinds"] & {
        "per",
        "red",
    }, f"Expected reduction kernel for LayerNorm, got {ln_info}"
    assert ln_info["uses_online_welford_or_reduce"] is True

    tag = "SOLUTION" if use_solution else "STARTER"
    print(f"[{tag}] Task 04 verified: poi={poi_info}, layernorm={ln_info}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 04 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
