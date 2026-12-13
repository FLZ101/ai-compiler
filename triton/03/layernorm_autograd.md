# Task 03: LayerNorm Forward & Backward, Atomics & Seeded Philox PRNG

## 1. LayerNorm Forward: Saving Statistics for Backward

For row $x \in \mathbb{R}^N$, weight $w \in \mathbb{R}^N$, bias $b \in \mathbb{R}^N$:

$$\mu = \frac{1}{N}\sum_{j=0}^{N-1} x_j, \qquad \sigma^2 = \frac{1}{N}\sum_{j=0}^{N-1} (x_j - \mu)^2, \qquad r = \frac{1}{\sqrt{\sigma^2 + \epsilon}}$$
$$\hat{x}_j = (x_j - \mu) r, \qquad y_j = \hat{x}_j w_j + b_j$$

**Key design rule for training kernels**: Save `mean` ($\mu \in \mathbb{R}^M$) and `rstd` ($r \in \mathbb{R}^M$) in `ctx.save_for_backward`. Recomputing $\hat{x} = (x - \mu)r$ in the backward pass takes 2 scalar loads per row ($8$ bytes total!) instead of saving a full $M \times N$ tensor $\hat{x}$ in HBM.

## 2. LayerNorm Backward: Parallelizing Conflicting Reduction Axes

Given upstream gradient $dy \in \mathbb{R}^{M \times N}$:
1. **Input gradient $dx \in \mathbb{R}^{M \times N}$** reduces **across columns** (within each row $i$, independent across rows):
   $$\widehat{dx}_j = dy_j w_j, \qquad c_1 = \frac{1}{N}\sum_k \widehat{dx}_k \hat{x}_k, \qquad c_2 = \frac{1}{N}\sum_k \widehat{dx}_k$$
   $$dx_j = r \cdot \left(\widehat{dx}_j - (\hat{x}_j c_1 + c_2)\right)$$
2. **Parameter gradients $dw, db \in \mathbb{R}^N$** reduce **across all $M$ rows**:
   $$dw_j = \sum_{i=0}^{M-1} dy_{i,j} \hat{x}_{i,j}, \qquad db_j = \sum_{i=0}^{M-1} dy_{i,j}$$

### Why naive `tl.atomic_add(dw_ptr + cols, ...)` across $M$ rows hurts
If $M = 16384$ CTAs all call `tl.atomic_add` directly onto the same $N = 1024$ global `dw` addresses simultaneously, L2 atomic serialization stalls every SM!

### Production Solution: Split-Group Partial Buffers (or `GROUP_M` Buckets)
Partition the $M$ rows into `GROUP_M` (e.g., 32 or 64) row-groups:
- Row `i` accumulates into slot `group_id = i % GROUP_M` (either via a persistent per-group loop or `tl.atomic_cas` lock / `tl.atomic_add` onto `dw_partial[group_id, :]` in FP32, reducing contention by $64\times$).
- A tiny second reduction (`dw = dw_partial.sum(dim=0)`) finishes in microseconds.
- We demonstrate **both** `tl.atomic_add` on `GROUP_M` fp32 buckets and `torch.autograd.Function` verification via `torch.autograd.gradcheck` / eager reference.

## 3. Stateless Seeded Dropout with Philox (`tl.rand`)

PyTorch's eager `F.dropout(x, p)` writes an $M \times N$ boolean mask to HBM during forward so backward can apply the exact same mask.

Triton's `tl.rand(seed, offsets)` uses a **stateless counter-based Philox-4x32-10 PRNG**:
- Given a single `int64` scalar `seed` and element linear `offsets`, `tl.rand(seed, offsets)` deterministically computes uniform $[0, 1)$ floats in registers!
- Forward and backward pass the **same scalar `seed`**, regenerating the exact dropout mask on the fly in registers with **zero mask memory traffic and zero HBM storage**.

## 4. Run & Exercise

```bash
make run SCRIPT=triton/03/layernorm_autograd.py
make run SCRIPT=triton/03/exercise.py -- --check-solution
```
