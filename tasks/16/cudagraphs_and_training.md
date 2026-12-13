# Task 16: Manual `torch.cuda.CUDAGraph`, Compiled Training + `AdamW` & Benchmarking

When GPU kernels are small (LLM single-token decode, RL actors, small-batch robotics), each kernel takes $2\text{–}5\,\mu\text{s}$ on the GPU while Python + the CUDA driver spend $5\text{–}15\,\mu\text{s}$ per launch on the CPU. **CUDA Graphs** record an entire sequence of GPU launches on a private memory pool once and replay the whole DAG in a **single** driver call (`cudaGraphLaunch`).

```mermaid
flowchart LR
  Warmup["1. Side-Stream Warmup (populates allocator pool & cuBLAS workspaces)"] --> Cap["2. with torch.cuda.graph(g): static_out = step(static_in)"]
  Cap --> Copy["3. static_in.copy_(new_batch)  (fixed GPU virtual addresses!)"]
  Copy --> Replay["4. g.replay() -> launches entire DAG in ~2 us CPU overhead"]
```

## 1. Manual `torch.cuda.CUDAGraph` Invariants

A captured CUDA graph hardcodes **exact GPU virtual memory addresses** into kernel launch descriptors:
1. **Static input/output buffers**: You never pass new tensor pointers to `g.replay()`; instead, copy fresh data into `static_x.copy_(batch_x)` before replaying and read results from `static_out`.
2. **No CPU-GPU synchronization or dynamic branching**: `.item()`, `print(tensor)`, `cudaMalloc`, or changing shapes inside `with torch.cuda.graph(g):` fails immediately.
3. **`torch.compile(mode="reduce-overhead")`**: Automates CUDA Graph trees (`CUDAGraphTreeManager`), managing static input copies, private memory pools, and multi-shape graph branching automatically.

## 2. Compiling Full Training Steps (`forward` + `backward` + `AdamW`)

Compiling only `model(x)` leaves dozens of small elementwise optimizer kernels (`mul_`, `add_`, `addcdiv_`, `lerp_` per parameter tensor) running eagerly!
- Wrapping the **entire step**—`loss = model(x, y); loss.backward(); opt.step(); opt.zero_grad(set_to_none=False)`—or using `AdamW(..., fused=True)` / `capturable=True` collapses parameter updates and enables horizontal multi-tensor fusion.
- Note: Pass `capturable=True` to `AdamW` when capturing inside a CUDA Graph so step counters live on CUDA tensors (`state['step']` on GPU) rather than Python CPU ints!

## 3. Rigorous Microbenchmarking (`torch.utils.benchmark.Timer`)

 complements raw CUDA-event timing (`tasks/00`) with automatic warmup, adaptive sample sizing, median/IQR outlier resistance, and CPU+GPU wall-clock visibility (critical for CUDA Graphs, whose main win is **CPU launch latency**!).

## Run

```bash
make run SCRIPT=tasks/16/cudagraphs_and_training.py
make run SCRIPT=tasks/16/exercise.py
make run SCRIPT=tasks/16/exercise.py -- --check-solution
```
