# Triton Step-by-Step Tutorial Workbook

Hands-on, task-by-task workbook for **OpenAI Triton** (`triton 3.6`, `PyTorch 2.10`), covering the
programming model, core kernel idioms, hardware-conscious optimization, PyTorch/`torch.compile`
integration, and Triton's MLIR/LLVM compiler internals.

## Mental Model in One Picture

```text
CUDA C++ (SIMT)  : 1 kernel instance = 1 scalar thread  (threadIdx.x, manual __shared__, __syncthreads)
Triton   (SPMD)  : 1 kernel instance = 1 tile program   (tl.program_id, tensor tiles, compiler-managed SMEM/MMA)
```

```text
@triton.jit Python AST
  -> ASTSource / ast_to_ttir
  -> TTIR   (target-independent tile MLIR: tt.make_range, tt.splat, tt.addptr, tt.load, tt.reduce, tt.dot)
  -> TTGIR  (GPU layout MLIR: #ttg.blocked, #ttg.nvidia_mma, #ttg.swizzled_shared, async cp, software pipeline)
  -> LLIR   (LLVM IR + NVVM intrinsics + libdevice.10.bc)
  -> PTX    (virtual ISA: ld.global.v4, cp.async, mma.sync.aligned.m16n8k16, redux/shfl)
  -> CUBIN  (ptxas -> SASS machine code: LDG.E.128, LDSM, HMMA.16816, SHFL.BFLY, STG.E.128)
```

## Quickstart

From the repository root:

```bash
make check
make run SCRIPT=triton/run_all.py
```

Run a single task or its exercise:

```bash
make run SCRIPT=triton/00/vector_add.py
make run SCRIPT=triton/00/exercise.py
make run SCRIPT=triton/00/exercise.py -- --check-solution
```

Or directly with `.venv`:

```bash
.venv/bin/python triton/00/vector_add.py
.venv/bin/python triton/00/exercise.py --check-solution
```

## Curriculum Map

For a cross-task reference, see [Triton launch configurations](../tasks/06/launch_configurations.md).

| Task | Topic | Essentials & Concepts | Internals & Hardware |
| --- | --- | --- | --- |
| [`00`](00/vector_add.md) | **SPMD Model & 1D Vector Add** | `@triton.jit`, `tl.program_id`, `tl.num_programs`, `tl.arange`, `tl.constexpr`, pointer arithmetic, boundary `mask`, `other`, grid lambdas | CUDA thread vs Triton program; power-of-2 block invariant; `LDG.E.128` vectorization |
| [`01`](01/memory_2d.md) | **2D Pointers, Block Pointers & Descriptors** | Broadcasted 2D indexing (`[:, None]` / `[None, :]`), runtime strides, `tl.make_block_ptr` + `tl.advance`, `tl.make_tensor_descriptor`, coalescing | DRAM sector coalescing; SMEM swizzling vs naive row/col loads; TMA descriptor lowering on SM80/SM86 vs SM90+ |
| [`02`](02/fused_softmax.md) | **Operator Fusion & Reductions** | `tl.sum`, `tl.max`, `tl.reduce`, `tl.associative_scan` (`cumsum`), safe & online softmax, register residency vs DRAM traffic | Warp butterfly `SHFL.BFLY` + shared-memory cross-warp reduction; arithmetic intensity & roofline |
| [`03`](03/layernorm_autograd.md) | **LayerNorm Forward/Backward, Atomics & PRNG** | Mean/rstd normalization, two-stage backward (`dX` fused, `dW`/`dB` partial + `tl.atomic_add` / spinlocks), `torch.autograd.Function`, seeded Philox dropout (`tl.rand`) | Atomic contention vs split-reduction; stateless counter-based Philox RNG (zero RNG state tensor memory) |
| [`04`](04/tiled_matmul.md) | **Tiled GEMM, L2 Swizzling & Autotuning** | K-loop accumulation in FP32, `tl.dot` (`tf32` vs `ieee`, FP16/BF16), PID grouping for L2 cache reuse, `@triton.autotune`, `@triton.heuristics`, fused epilogue, split-K | `num_warps`, `num_stages` (`cp.async` software pipelining), Tensor Core `mma.sync` (`HMMA.16816`) |
| [`05`](05/flash_attention.md) | **FlashAttention Forward (Causal Online Softmax)** | $O(N)$ memory attention, tiled $Q \times K^T$, running $(m_i, \ell_i, O_i)$ rescaling in SRAM, causal diagonal skip & intra-tile mask | Never materializing the $N \times N$ score matrix in HBM; keeping $Q, K, V, O$ tiles in registers/SMEM |
| [`06`](06/quantized_gemm.md) | **Low-Bit Quantization: W4A16 Dequant-GEMM** | Bitwise `>>` and `&` unpacking of `int32` -> 8x `uint4`, groupwise scales/zeros, in-register dequantization fused into `tl.dot`, `tl.max_contiguous` / `tl.multiple_of` | Memory-bound batch=1 LLM decoding vs compute-bound prefill; alignment hints -> `tt.divisibility = 16` |
| [`07`](07/compiler_internals.md) | **JIT Specialization, Cache & IR Pipeline** | Runtime specialization (`% 16 == 0`, `== 1`, `do_not_specialize`), cache keys (`~/.triton/cache`), `CompiledKernel.asm` (`ttir`, `ttgir`, `llir`, `ptx`, `sass`), `IRSource` compilation | Reading `#ttg.blocked`, `#ttg.nvidia_mma`, `#ttg.swizzled_shared`; register count & spill diagnosis (`n_regs`, `n_spills`) |
| [`08`](08/debugging_profiling.md) | **Debugging, Correctness & Roofline Profiling** | `TRITON_INTERPRET=1` CPU simulator, `tl.static_print` / `tl.static_assert`, `tl.device_print` / `tl.device_assert`, `do_bench` / `do_bench_cudagraph`, GB/s & TFLOP/s roofline | Compile-time vs GPU-execution-time diagnostics; L2 cache clearing in microbenchmarks; `ncu` / `proton` workflow |
| [`09`](09/pytorch_integration.md) | **`torch.compile` Custom Ops & Persistent Kernels** | `@torch.library.triton_op` + `wrap_triton`, `register_autograd`, zero graph breaks under `fullgraph=True`, persistent RMSNorm kernel (`NUM_SMS` grid) | Dynamo/AOTAutograd/Inductor visibility into Triton ops; persistent CTA wave scheduling & weight residency |

## Task Structure

Every task directory `triton/XX/` contains three files:

1. `<topic>.md` — Deep-dive concept and internals notes with concrete IR/hardware mappings.
2. `<topic>.py` — Self-contained runnable script demonstrating, verifying, and benchmarking the concepts.
3. `exercise.py` — Hands-on coding task with a starter skeleton (`TODO`), `solution_*` reference, and automated numerical test suite (`--check-solution` runs the reference solution).

## Handy Environment Variables (`triton.knobs`)

| Variable | Effect |
| --- | --- |
| `TRITON_INTERPRET=1` | Execute Triton kernels on CPU via NumPy interpreter (supports Python `pdb`/`print`) |
| `TRITON_DEBUG=1` | Enable `tl.device_assert` checks inside compiled GPU kernels |
| `TRITON_PRINT_AUTOTUNING=1` | Print winning `@triton.autotune` config and per-config timings |
| `TRITON_CACHE_DIR=/path` | Override compiled artifact cache directory (default `~/.triton/cache`) |
| `TRITON_ALWAYS_COMPILE=1` | Bypass disk cache and force full compilation pipeline |
| `TRITON_KERNEL_DUMP=1` | Dump every IR stage (`ttir`, `ttgir`, `llir`, `ptx`, `cubin`, `sass`) to `TRITON_DUMP_DIR` |
| `MLIR_ENABLE_DUMP=1` | Dump MLIR before/after every compiler pass in `make_ttir` / `make_ttgir` / `make_llir` |
| `TRITON_DUMP_PTXAS_LOG=1` | Print `ptxas -v` register, shared memory, and spill report |
