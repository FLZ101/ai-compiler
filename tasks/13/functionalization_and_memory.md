# Task 13: Functionalization, Reinplacing, Buffer Reuse & Memory Planning

Compilers love **pure functional SSA IR** (no aliasing, no hidden side effects) because dead-code elimination, common-subexpression elimination, and loop fusion require clean dataflow edges. Hardware, however, loves **in-place mutation and buffer reuse** so HBM bandwidth and VRAM aren't wasted allocating fresh tensors at every op!

PyTorch 2 resolves this tension with a round-trip transformation: **Functionalization** $\to$ **Fusion** $\to$ **Reinplacing & Buffer Reuse**.

```mermaid
flowchart LR
  Mut["User Python: x.add_(1); y = x.relu_()"] --> Func["Functionalization (AOTAutograd): pure aten.add + aten.relu"]
  Func --> Fuse["Inductor Scheduler: fuses add + relu into 1 Triton kernel"]
  Fuse --> Reinplace["Reinplacing & Memory Planner: mutates dead/input buffer in-place & reuses dead buf0 -> buf2"]
```

## 1. Functionalization (`FunctionalTensorMode`)

Inside AOTAutograd:
- In-place ops (`aten.add_.Tensor`, `aten.relu_.default`, slice writes `x[:, :4] = v`) and aliasing views are rewritten into pure functional ATen ops (`aten.add.Tensor`, `aten.relu.default`, `aten.slice_scatter.default`).
- If a user mutates a **graph input** (`arg0.add_(1)`), AOTAutograd preserves eager observable semantics by keeping the interior graph purely functional and emitting an `aten.copy_.default(arg0, updated_val)` epilogue (which Inductor's reinplacer then folds directly into the Triton kernel writing `arg0_1` in place!).

## 2. Inductor Buffer Elimination & Liveness-Based Reuse

For a pure multi-step chain `b0 = sin(x) -> b1 = cos(b0) -> b2 = tanh(b1)`:
1. **Vertical Fusion** eliminates intermediate HBM buffers completely—`b0` and `b1` stay in streaming multiprocessor registers (`tl.float32` SSA values).
2. When kernels **cannot** fuse (e.g., separated by `extern_kernels.mm` GEMM barriers):
   - Inductor computes **liveness intervals** `[first_use, last_use]` for every `ComputedBuffer`.
   - Once `buf0`'s last consumer finishes, its CUDA pointer is immediately recycled for a later same-size buffer (`buf2 = buf0; del buf0`) in the generated wrapper—achieving $O(1)$ scratchpad memory without calling the allocator!

## Run

```bash
make run SCRIPT=tasks/13/functionalization_and_memory.py
make run SCRIPT=tasks/13/exercise.py
make run SCRIPT=tasks/13/exercise.py -- --check-solution
```
