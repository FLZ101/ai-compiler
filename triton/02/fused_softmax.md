# Task 02: Operator Fusion, Reductions & Associative Scans (Fused Softmax)

## 1. Why Operator Fusion Matters: Counting HBM Round-Trips

Consider row-wise safe softmax over $X \in \mathbb{R}^{M \times N}$:

$$m_i = \max_j X_{i,j}, \qquad z_{i,j} = \exp(X_{i,j} - m_i), \qquad \ell_i = \sum_j z_{i,j}, \qquad Y_{i,j} = \frac{z_{i,j}}{\ell_i}$$

In **naive eager PyTorch** (`x_max = x.max(1, keepdim=True).values; z = (x - x_max).exp(); out = z / z.sum(1, keepdim=True)`):

| Step | Kernel | Global Memory Reads | Global Memory Writes |
| --- | --- | --- | --- |
| 1 | `max` | $MN$ | $M$ |
| 2 | `sub` + `exp` (if unfused: 2 kernels) | $2MN + 2M$ | $2MN$ |
| 3 | `sum` | $MN$ | $M$ |
| 4 | `div` | $MN + M$ | $MN$ |
| **Total** | **4–5 launches** | **$\approx 5MN$** | **$\approx 3MN$** |

In a **single-CTA fused Triton softmax** (when `BLOCK_N = next_power_of_2(N)` fits in registers/SRAM):
- **Reads**: $1 \times MN$ (`tl.load` once into registers!)
- **Writes**: $1 \times MN$ (`tl.store` once at the end!)
- **Traffic reduction**: $8MN \to 2MN$ ($4\times$ fewer HBM bytes, zero intermediate allocations, 1 kernel launch).

## 2. What If $N$ Is Larger Than One Tile? Online Softmax!

When $N = 65536$, holding an entire row in registers overflows the SM register file (spilling to slow local memory). The **3-pass tiled** approach re-reads $X$ from DRAM twice (pass 1: max, pass 2: sum of exp, pass 3: normalize).

**Online Softmax** (Milakov & Gimelshein 2018 — the exact foundation of **FlashAttention** in Task 05) computes exact `(m, l)` in **one streaming pass** over tiles $X^{(b)}$:

$$m_{\text{new}} = \max\left(m_{\text{old}}, \max(X^{(b)})\right)$$
$$\ell_{\text{new}} = \ell_{\text{old}} \cdot \exp(m_{\text{old}} - m_{\text{new}}) + \sum \exp\left(X^{(b)} - m_{\text{new}}\right)$$

That cuts global reads from $3MN$ (naive 3-pass) to $2MN$ (1 pass for $(m, \ell)$ + 1 pass to normalize; and in FlashAttention, even the second pass disappears by rescaling the output accumulator directly!).

## 3. How Triton Lowers `tl.reduce` / `tl.sum` / `tl.max` / `tl.associative_scan`

Inside a Triton CTA (`num_warps` warps $\times$ 32 threads):
1. **Thread-local reduction**: Each thread reduces its own `sizePerThread` register elements first (zero communication).
2. **Intra-warp butterfly shuffle**: Across the 32 lanes of each warp, LLVM/PTX emits `shfl.sync.bfly.b32` (`SHFL.BFLY` in SASS) in $\log_2(32) = 5$ steps (or `redux.sync` for integer reductions on SM80+).
3. **Inter-warp shared-memory reduction**: Only when reducing across multiple warps (`warpsPerCTA > 1` along the reduced axis) does Triton allocate `num_warps * sizeof(T)` bytes of shared memory, issue `bar.sync`, and perform a final warp shuffle.
4. **Custom combiners**: `tl.reduce(inputs, axis, combine_fn)` and `tl.associative_scan(inputs, axis, combine_fn)` accept any `@triton.jit` associative function—even over **tuples of tensors** (for example, joint `(value, index)` argmax or Welford `(count, mean, m2)` variance, or online `(max, sum_exp)`!).

### Critical Masking Pitfall in Reductions
Always choose `other` as the **identity element** of the reduction monoid:
- `tl.sum`: `other=0.0`
- `tl.max`: `other=-float("inf")` (if you leave `other=0.0` and all valid row entries are negative, e.g. `-3.0`, `tl.max` returns `0.0`—wrong!)
- `tl.min`: `other=+float("inf")`

## 4. Run & Exercise

```bash
make run SCRIPT=triton/02/fused_softmax.py
make run SCRIPT=triton/02/exercise.py -- --check-solution
```
