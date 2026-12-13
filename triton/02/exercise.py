"""Task 02 Exercise: Fused Log-Softmax + Cross-Entropy Forward Loss Kernel.

Goal:
  In LLM training, materializing a `[batch * seq, vocab]` fp32 probability tensor for vocabulary
  sizes like 32k–128k wastes gigabytes of HBM. Instead, compute per-row cross-entropy loss
  directly from `logits` `(M, V)` and integer `targets` `(M,)` using **Online LogSumExp**:

      loss[row] = log( sum_j exp(logits[row, j] - m) ) + m - logits[row, target[row]]

  If `target[row] == ignore_index`, output `loss[row] = 0.0`.
  Must support arbitrary `V` (larger than `BLOCK_V`) via a single online streaming loop!

Run:
  make run SCRIPT=triton/02/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def fused_cross_entropy_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    stride_lm,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    # TODO(Task 02):
    # 1. Read `target = tl.load(targets_ptr + row)`. If `target == ignore_index`, store 0.0 and return.
    # 2. Stream across `[0, V)` in chunks of `BLOCK_V`, maintaining online `(m_i, l_i)`:
    #       m_new = tl.maximum(m_i, tl.max(x, axis=0))
    #       l_i   = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
    #       m_i   = m_new
    # 3. Load scalar `target_logit = tl.load(logits_ptr + row * stride_lm + target).to(tl.float32)`.
    # 4. Store `tl.log(l_i) + m_i - target_logit` to `loss_ptr + row`.
    row = tl.program_id(0)
    tl.store(loss_ptr + row, 0.0)


@triton.jit
def solution_fused_cross_entropy_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    stride_lm,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(targets_ptr + row)
    if target == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        return

    row_ptr = logits_ptr + row * stride_lm
    m_i = -float("inf")
    l_i = 0.0
    for start_v in range(0, V, BLOCK_V):
        cols = start_v + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tile_max = tl.max(x, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m_i = m_new

    target_logit = tl.load(row_ptr + target).to(tl.float32)
    loss = tl.log(l_i) + m_i - target_logit
    tl.store(loss_ptr + row, loss)


def run_ce(
    kernel, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    M, V = logits.shape
    losses = torch.empty(M, device=logits.device, dtype=torch.float32)
    kernel[(M,)](
        logits,
        targets,
        losses,
        logits.stride(0),
        V,
        ignore_index,
        BLOCK_V=1024,
        num_warps=4,
    )
    return losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = (
        solution_fused_cross_entropy_kernel if args.check_solution else fused_cross_entropy_kernel
    )
    torch.manual_seed(0)

    M, V = 128, 32_003  # realistic unaligned vocabulary size > BLOCK_V
    logits = torch.randn(M, V, device="cuda", dtype=torch.float16) * 4.0 - 10.0
    targets = torch.randint(0, V, (M,), device="cuda", dtype=torch.int64)
    targets[::11] = -100  # test ignore_index handling

    got = run_ce(kernel, logits, targets, ignore_index=-100)
    ref = torch.nn.functional.cross_entropy(
        logits.float(), targets, reduction="none", ignore_index=-100
    )
    torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3)
    print("[Task 02 Exercise] All checks passed!")


if __name__ == "__main__":
    main()
