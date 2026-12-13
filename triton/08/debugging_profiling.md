# Task 08: Debugging, Sanitizers, Benchmarking & Hardware Roofline Analysis

## 1. The 4-Layer Triton Debugging Stack

GPU kernels fail silently or asynchronously (e.g., an out-of-bounds store corrupts another tensor and crashes 10 ops later). Use these tools in order of speed:

### Layer 1: Compile-Time Assertions & Type Inspection (`tl.static_print`, `tl.static_assert`)
Executed during `ast_to_ttir` **before any GPU code runs**:
```python
tl.static_assert(BLOCK_N % 16 == 0, "BLOCK_N must be a multiple of 16 for MMA")
tl.static_print("Inferred acc type:", acc)  # prints `triton.language.fp32` shapes/dtypes at compile time!
```

### Layer 2: CPU Interpreter Mode (`TRITON_INTERPRET=1`)
```bash
TRITON_INTERPRET=1 .venv/bin/python my_kernel.py
```
Runs every program instance sequentially on the **CPU** using NumPy arrays instead of compiling to PTX:
- Standard Python `print()`, `breakpoint()` / `pdb`, and NumPy slicing work **inside** `@triton.jit`!
- Catches shape mismatches, bad pointer arithmetic, NaN propagation, and off-by-one masks immediately.
- Note: Set `TRITON_INTERPRET=1` in the environment **before** Python imports/decorates `@triton.jit` functions.

### Layer 3: On-Device Runtime Print & Assert (`tl.device_print`, `tl.device_assert`)
When a bug only reproduces at full GPU scale or due to race conditions:
- `tl.device_print("row max:", row_max)`: Emits CUDA `vprintf` directly from GPU threads. Always guard with `if tl.program_id(0) == 0:` so thousands of CTAs don't flood the device printf FIFO buffer!
- `tl.device_assert(idx >= 0 and idx < N, "Index OOB")`: Compiled into PTX `trap;` assertions when `@triton.jit(debug=True)` or `TRITON_DEBUG=1` is active (zero overhead in release mode when `TRITON_DEBUG=0`).

### Layer 4: NVIDIA Compute Sanitizer (Out-of-Bounds, Race, Uninitialized SMEM)
```bash
compute-sanitizer --tool memcheck .venv/bin/python my_kernel.py   # illegal/unaligned global/shared accesses
compute-sanitizer --tool racecheck .venv/bin/python my_kernel.py  # shared-memory WAW/RAW/WAR hazards
compute-sanitizer --tool synccheck .venv/bin/python my_kernel.py  # divergent barrier deadlocks
```
Combine with `TRITON_DISABLE_LINE_INFO=0` (enabled by default) so `compute-sanitizer` and Nsight Compute (`ncu`) point to the exact **Python file and line number** inside your `@triton.jit` function!

## 2. Accurate Microbenchmarking (`do_bench` vs `do_bench_cudagraph`)

Never time GPU kernels with `time.perf_counter()` without synchronization, and beware of **L2 cache warm-start distortion**:
1. **`triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])`**:
   - Automatically allocates and zeros a **256 MB scratch buffer** between timed iterations so cold-L2 DRAM bandwidth is measured honestly, and brackets the batch with `torch.cuda.Event(enable_timing=True)`.
2. **`triton.testing.do_bench_cudagraph(fn)`**:
   - Captures `fn` inside a `torch.cuda.CUDAGraph` and replays it back-to-back, removing the ~3–8 $\mu$s Python + CUDA Driver launch overhead when benchmarking tiny kernels!

## 3. Roofline Model: Are You Memory-Bound or Compute-Bound?

Every kernel sits on the hardware Roofline defined by Peak Bandwidth $B_{\text{peak}}$ ($\text{GB/s}$) and Peak Throughput $F_{\text{peak}}$ ($\text{GFLOP/s}$):

$$\text{Arithmetic Intensity (AI)} = \frac{\text{FLOPs}}{\text{HBM Bytes Transferred}} \quad [\text{FLOP/Byte}]$$

$$\text{Ridge Point} = \frac{F_{\text{peak}}}{B_{\text{peak}}}$$

- **$\text{AI} < \text{Ridge Point}$ (Memory-Bound)**: Vector ops, norms, softmax, small-batch quantized decode. Optimize by **fusing ops**, reducing dtype width (`fp16`/`int4`), coalescing loads, and avoiding extra HBM passes. `num_stages` / `tl.dot` tuning won't beat the DRAM ceiling!
- **$\text{AI} > \text{Ridge Point}$ (Compute-Bound)**: Large GEMM, prefill FlashAttention. Optimize **tile sizes** (`BLOCK_M/N`), Tensor Core `tl.dot`, L2 swizzling, and `num_stages` `cp.async` pipelining.

## 4. Run & Exercise

```bash
make run SCRIPT=triton/08/debugging_profiling.py
make run SCRIPT=triton/08/exercise.py -- --check-solution
```
