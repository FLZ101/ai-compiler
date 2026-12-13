# Task 05: Fused FlashAttention Forward (SRAM Tiling & Online Softmax)

## 1. Why Standard Attention Hits the HBM Wall

For $Q, K, V \in \mathbb{R}^{B \times H \times N \times D}$ with scale $s = 1 / \sqrt{D}$:

$$S = s \cdot Q K^T \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times D}$$

Materializing $S$ and $P$ in global memory costs **$O(B H N^2)$ bytes of HBM** and **4+ HBM round-trips** over an $N \times N$ matrix. At $N = 16384$, a single FP16 attention matrix per head is $512\text{ MB}$!

## 2. The FlashAttention-2 Algorithm in One Loop

FlashAttention combines **Task 02 (Online Softmax)** + **Task 04 (Tiled `tl.dot`)**:
- Each CTA owns one query block $Q_i$ of shape `[BLOCK_M, HEAD_DIM]` (`pid_m = tl.program_id(0)`), and one `(batch, head)` pair (`pid_bh = tl.program_id(1)`).
- $Q_i$ is loaded **once** from HBM and stays in registers/SMEM for the entire loop!
- Maintain three per-query-row states in registers:
  - `m_i`: running row maximum (`[BLOCK_M]`, initialized to `-inf`)
  - `l_i`: running row sum of exponentials (`[BLOCK_M]`, initialized to `0.0`)
  - `acc`: unnormalized output accumulator (`[BLOCK_M, HEAD_DIM]`, initialized to `0.0` in `fp32`)

For each key/value tile $K_j, V_j$ of length `BLOCK_N`:

$$S_{ij} = \text{dot}(Q_i, K_j^T) \cdot s$$
$$m_{i}^{\text{new}} = \max\left(m_i, \text{rowmax}(S_{ij})\right), \qquad \alpha = \exp2\left((m_i - m_i^{\text{new}}) \log_2 e\right)$$
$$P_{ij} = \exp2\left((S_{ij} - m_i^{\text{new}}) \log_2 e\right)$$
$$\ell_i \leftarrow \ell_i \cdot \alpha + \text{rowsum}(P_{ij}), \qquad \text{acc} \leftarrow \text{acc} \cdot \alpha[:, \text{None}] + \text{dot}(P_{ij}^{\text{fp16}}, V_j)$$
$$m_i \leftarrow m_i^{\text{new}}$$

After the K/V loop finishes, divide **once**:

$$O_i = \frac{\text{acc}}{\ell_i[:, \text{None}]}$$

### Two Performance Tricks Used in Production FlashAttention-2
1. **Base-2 Exponential (`tl.math.exp2` + `qk_scale * 1.44269504`)**: NVIDIA GPUs have a native Special Function Unit instruction `MUFU.EX2` ($2^x$), whereas natural $\exp(x)$ requires multiplying $x \cdot \log_2(e)$ on EVERY element. Folding $\log_2(e) = 1.4426950408889634$ into `sm_scale` once saves `BLOCK_M * BLOCK_N` FMA instructions per tile!
2. **Two-Phase Causal Loop**: For causal attention (`q_idx >= k_idx`):
   - **Phase 1 (strictly below diagonal, `start_n + BLOCK_N <= pid_m * BLOCK_M`)**: Every entry in the tile is valid—run the fast loop with **zero causal mask overhead**!
   - **Phase 2 (diagonal tiles, `start_n < (pid_m + 1) * BLOCK_M`)**: Apply `offs_m[:, None] >= offs_n[None, :]` mask (`-inf` above diagonal).
   - **Tiles strictly above diagonal (`start_n >= (pid_m + 1) * BLOCK_M`)**: **Skipped completely**, cutting FLOPs in half ($2\times$ speedup)!

## 3. Run & Exercise

```bash
make run SCRIPT=triton/05/flash_attention.py
make run SCRIPT=triton/05/exercise.py -- --check-solution
```
