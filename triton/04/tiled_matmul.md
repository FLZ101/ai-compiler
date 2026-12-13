# Task 04: Tiled GEMM, L2 Cache Swizzling, Software Pipelining & Autotuning

## 1. Anatomy of a High-Performance Triton Matmul ($C = A B$, $A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}$)

Each CTA computes one `[BLOCK_M, BLOCK_N]` tile of $C$ by iterating over $K$ in steps of `BLOCK_K`:

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)  # ALWAYS accumulate in fp32!
for k in range(0, tl.cdiv(K, BLOCK_K)):
    a = tl.load(a_ptrs, mask=..., other=0.0)          # [BLOCK_M, BLOCK_K] in SRAM/regs
    b = tl.load(b_ptrs, mask=..., other=0.0)          # [BLOCK_K, BLOCK_N] in SRAM/regs
    acc = tl.dot(a, b, acc)                           # Tensor Core MMA!
    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
```

### Why `tl.dot` hits Tensor Cores
- Minimum tile dimensions: `BLOCK_M >= 16`, `BLOCK_N >= 16`, `BLOCK_K >= 16` (or `>= 32` for FP8).
- For `fp16` / `bf16` inputs, `tl.dot(a, b, acc)` lowers through `#ttg.nvidia_mma` to PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`HMMA.16816.F32` on Ampere/Ada, `wgmma.mma_async` on Hopper).
- **Critical `fp32` precision subtlety**: When `a, b` are `fp32` on Ampere+ (`SM80+`), `tl.dot(a, b)` defaults to `input_precision="tf32"` (10-bit mantissa Tensor Core math, ~4x faster than SIMT FFMA, ~`1e-3` error). Pass `input_precision="ieee"` when exact IEEE-754 `fp32` FMA is required, or `input_precision="tf32x3"` for 3-pass emulated FP32 accuracy on Tensor Cores.

## 2. L2 Cache Reuse via Grouped / Swizzled Program Ordering (`GROUP_SIZE_M`)

Suppose `grid = (pid_m * pid_n,)` is launched in plain row-major CTA order (`pid_m = pid // grid_n`, `pid_n = pid % grid_n`):
- To compute 8 consecutive CTAs along row `pid_m = 0`, SMs load **1 row-panel of $A$** + **8 column-panels of $B$** = **9 panels** from DRAM into L2.

Now group CTAs into super-rows of height `GROUP_SIZE_M = 8` (column-major within each 8-row band, or use `tl.swizzle2d`):
- 8 CTAs in a $4 \times 2$ tile reuse **4 row-panels of $A$** + **2 column-panels of $B$** = **6 panels** instead of 9 ($1.5\times$ higher L2 hit rate—and up to $2.5\times$ for larger groups!).

```text
Row-major PID order (poor L2 reuse):     Grouped PID order (GROUP_SIZE_M=2, high L2 reuse):
  [0,  1,  2,  3]                          [0,  2,  4,  6]
  [4,  5,  6,  7]                          [1,  3,  5,  7]
```

## 3. `num_warps`, `num_stages` & `@triton.autotune` Internals

| Knob | Hardware Mapping | Trade-off |
| --- | --- | --- |
| `BLOCK_M, BLOCK_N, BLOCK_K` | Tile shape per CTA | Larger tiles increase arithmetic intensity ($2 B_M B_N / (B_M + B_N)$) but consume more registers & SMEM |
| `num_warps` | Threads per CTA (`32 * num_warps`) | Too few warps -> high registers/thread & stalls; too many -> smaller per-warp MMA sub-tiles |
| `num_stages` | Software-pipelined circular SMEM buffer depth | `passes.ttgpuir.add_pipeline` emits Ampere+ `cp.async.cg.shared.global` (`LDGSTS`) to overlap tile `k + num_stages - 1` DRAM fetch with tile `k` `HMMA` compute. Uses `num_stages * (B_M*B_K + B_K*B_N) * sizeof(T)` bytes of shared memory; exceeding SM shared memory raises `OutOfResources` (automatically skipped by `@triton.autotune`!). |

### `@triton.autotune` + `@triton.heuristics` Rules
- `key=["M", "N", "K"]`: Re-benchmarks whenever any `key` argument value changes; caches winning `triton.Config` in memory (and on disk when `TRITON_CACHE_AUTOTUNING=1`).
- `reset_to_zero=["out_ptr"]`: **Mandatory** whenever a kernel uses `tl.atomic_add` into an output buffer (e.g., Split-K GEMM or backward `dW`), otherwise autotuning benchmark iterations accumulate garbage into your real output tensor!
- `prune_configs_by`: Prune invalid or suboptimal tile configs before compiling dozens of variants.

## 4. Run & Exercise

```bash
make run SCRIPT=triton/04/tiled_matmul.py
make run SCRIPT=triton/04/exercise.py -- --check-solution
```
