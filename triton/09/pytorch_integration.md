# Task 09: PyTorch `torch.compile` Integration (`@triton_op`) & SM-Persistent Kernels

## 1. Integrating Triton Kernels cleanly with `torch.compile(fullgraph=True)`

There are three ways to expose a Triton kernel to PyTorch—and choosing the wrong one causes **Dynamo graph breaks** or blocks **TorchInductor** optimizations:

| Wrapper Pattern | `torch.compile(fullgraph=True)` | `torch.export` / `FakeTensor` | Inductor visibility |
| --- | --- | --- | --- |
| Bare `kernel[grid](...)` inside `torch.autograd.Function` | Often works, or breaks on custom Python metadata | Needs manual `FakeTensor` handling | Semi-opaque |
| `@torch.library.custom_op` + `register_fake` | Zero graph breaks | Full `FakeTensor` & `export` support | **Opaque black box** (Inductor cannot inspect the Triton kernel!) |
| **`@torch.library.triton_op` + `wrap_triton` + `register_autograd`** | **Zero graph breaks** | **Auto-generates `FakeTensor` abstract impl!** | **Transparent**: Inductor traces into `triton_op`, fuses prologue/epilogue pointwise ops around it, and captures CUDA graphs! |

### Canonical `@triton_op` Pattern (PyTorch 2.4+)
```python
from torch.library import triton_op, wrap_triton

@triton_op("ai_compiler::rmsnorm_fwd", mutates_args=())
def rmsnorm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.empty_like(x)
    rstd = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
    wrap_triton(_rmsnorm_fwd_kernel)[(x.shape[0],)](x, weight, y, rstd, ...)
    return y, rstd

rmsnorm_fwd.register_autograd(_backward, setup_context=_setup_context)
```
Notice two huge ergonomic & compiler wins:
1. You do **not** even need to write `register_fake`—`triton_op` traces the `torch.empty*` allocations automatically while skipping `wrap_triton(...)` on `FakeTensor`s!
2. Surrounding pointwise PyTorch ops (like `x = x + residual` before the op and `y = y * gate` after the op) are compiled by **TorchInductor** into fused Triton kernels in the same `fullgraph=True` compiled graph!

## 2. SM-Persistent Kernels (`grid = (NUM_SMS,)`)

Standard data-parallel launches (`grid = (M,)` or `(cdiv(M, BM) * cdiv(N, BN),)`) suffer from three hardware bottlenecks at scale:
1. **Wave Quantization**: If your GPU has $S = 80$ SMs and your GEMM launches $81$ CTAs, the first 80 CTAs finish in Wave 1, and **1 CTA runs alone in Wave 2 while 79 SMs sit idle** (cutting throughput nearly in half!).
2. **Repeated Parameter Reloads**: In LayerNorm/RMSNorm (`M = 16384, N = 2048`), launching `16384` separate 1-row CTAs forces SMs to reload the shared `weight[N]` vector thousands of times if L2 evicts it, and incurs CTA scheduling overhead for 16,384 blocks.
3. **Hopper/Blackwell Warp-Specialized Producer/Consumer (`TMA` + `wgmma`)**: Requires persistent CTAs equal to `NUM_SMS` that step through a tile worklist!

### Persistent RMSNorm Idiom: Load `weight` ONCE per SM, Loop Over Rows!
```python
# Launch AT MOST `num_sms` CTAs!
num_programs = min(M, NUM_SMS)
grid = (num_programs,)

# Inside `@triton.jit`:
start_row = tl.program_id(0)
num_progs = tl.num_programs(0)

# Load shared parameter vector `w` [BLOCK_N] ONCE into registers before the row loop!
w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)

for row in range(start_row, M, num_progs):
    x = tl.load(x_ptr + row * stride_xm + cols, mask=cols < N, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(y_ptr + row * stride_ym + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=cols < N)
```
`w` stays pinned in registers across dozens/hundreds of rows per SM—eliminating redundant global/L2 reads AND eliminating CTA launch/teardown wave overhead!

## 3. Run & Exercise

```bash
make run SCRIPT=triton/09/pytorch_integration.py
make run SCRIPT=triton/09/exercise.py -- --check-solution
```
