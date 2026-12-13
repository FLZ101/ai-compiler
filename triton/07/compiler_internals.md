# Task 07: Triton Compiler Internals — Specialization, Cache, MLIR Layouts & PTX/SASS

## 1. End-to-End Lowering Pipeline (`triton.compiler` + `CUDABackend`)

When `kernel[grid](*args, **kwargs)` executes on a cache miss, Triton runs five sequential stages:

```text
Python @triton.jit function
  │  1. Binder & Specialization (`triton/runtime/jit.py:create_function_from_signature`)
  │     - Extracts argument types (`*fp16`, `i32`), constexpr values, & alignment attributes (`D` -> 16-byte)
  │     - Checks in-memory `device_caches[device]` -> on-disk `~/.triton/cache/<sha256>/`
  ▼
ASTSource.make_ir -> ast_to_ttir (`triton/compiler/code_generator.py`)
  │  2. TTIR (`make_ttir` — Target-Independent Tile MLIR)
  │     - Ops: `tt.get_program_id`, `tt.make_range`, `tt.splat`, `tt.addptr`, `tt.load`, `tt.dot`, `tt.reduce`
  │     - Passes: `Inliner`, `RewriteTensorPointer`, `Combine`, `ReorderBroadcast`, `CSE`, `LoopUnroll`
  ▼
CUDABackend.make_ttgir (`triton/backends/nvidia/compiler.py`)
  │  3. TTGIR (TritonGPU MLIR — Explicit Thread/Warp/SMEM/MMA Layout Encodings!)
  │     - Attaches layout attributes to EVERY tensor type: `#ttg.blocked`, `#ttg.nvidia_mma`, `#ttg.swizzled_shared`
  │     - Passes: `Coalesce` -> `AccelerateMatmul` -> `OptimizeDotOperands` -> `RemoveLayoutConversions`
  │               -> `TritonLICM` -> `Pipeline` (software pipelining `num_stages` with `cp.async`!)
  │               -> `Prefetch` -> `CoalesceAsyncCopy` -> `FenceInsertion` -> `LowerMMA`
  ▼
CUDABackend.make_llir
  │  4. LLIR (LLVM IR + NVVM Intrinsics)
  │     - `AllocateSharedMemoryNV` computes static byte offsets into `extern __shared__` (`metadata.shared`)
  │     - Links NVIDIA `libdevice.10.bc` (transcendentals like `tanh`, `erf`), runs `LLVM -O3`
  ▼
CUDABackend.make_ptx -> CUDABackend.make_cubin (`ptxas -v --gpu-name=sm_XX`)
  │  5. PTX & CUBIN (SASS Machine Code)
  │     - Allocates physical 32-bit registers (`compiled.n_regs`) and reports spills (`compiled.n_spills`)
  │     - Loaded lazily into CUDA Driver API (`cuModuleLoadData` / `cuLaunchKernel`)
```

## 2. Runtime Argument Specialization: Hidden Recompilations!

Even **without** changing any `tl.constexpr`, Triton specializes integer and pointer arguments by default (`native_specialize_impl` + `CUDABackend.get_int_specialization`):

| Runtime condition on argument `x` | Specialization tag | Effect in MLIR (`TTIR`) |
| --- | --- | --- |
| `tensor.data_ptr() % 16 == 0` | `'D'` | Adds `{tt.divisibility = 16 : i32}` -> enables 128-bit `LDG.E.128` |
| `int_arg % 16 == 0` (and `!= 1`) | `'D'` | Adds `{tt.divisibility = 16 : i32}` -> proves row strides stay 16B aligned |
| `int_arg == 1` | `'constexpr', 1` | **Drops the parameter from `tt.func`** and folds `* 1` stride multiplies to no-ops! |
| Otherwise (e.g. `n = 255`) | `''` | Generic `i32` parameter (may emit narrower `LDG.E` scalar loads) |

**Trap in dynamic-shape serving**: If an integer argument `seq_len` varies across requests (`1`, `16`, `17`), Triton compiles **up to 3 separate kernels**! To prevent recompilation on scalars that don't affect vector alignment (like `step_idx` or `seed`), declare:
```python
@triton.jit(do_not_specialize=["step_idx", "seed"])
```

## 3. How to Read TTGIR Layout Encodings

1. **`#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>`**:
   - Tile elements per CTA = `(1*8*4) x (4*4*1) = 32 x 16`.
   - `order = [1, 0]` means dim 1 is fastest: each thread holds 4 contiguous columns (`sizePerThread[1] = 4`), and 4 adjacent threads in a warp span `4 * 4 = 16` contiguous columns -> **coalesced 128-bit global load**!
2. **`#ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [2, 2], instrShape = [16, 8]}>`**:
   - Ampere/Ada (`versionMajor = 2`) Tensor Core register fragment layout for `mma.sync.aligned.m16n8k16`.
   - On Hopper (`SM90`), `versionMajor = 3` represents warp-group `wgmma` fragments!
3. **`#ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>`**:
   - XOR-swizzled shared memory layout (`bank' = bank ^ (row // perPhase % maxPhase)`), allowing both global->SMEM `cp.async` writes AND SMEM->register `ldmatrix` (`LDSM`) reads to execute with **zero 32-bank conflicts**!

## 4. Direct Ahead-of-Time / IR-Level Compilation (`triton.compile`, `ASTSource`, `IRSource`)

You can invoke the Triton compiler **without launching a kernel**, or dump TTIR/TTGIR to a `.ttir` file, edit the MLIR by hand, and compile it back to a runnable GPU kernel via `IRSource` (or override live kernels with `TRITON_KERNEL_OVERRIDE=1`)!

## 5. Run & Exercise

```bash
make run SCRIPT=triton/07/compiler_internals.py
make run SCRIPT=triton/07/exercise.py -- --check-solution
```
