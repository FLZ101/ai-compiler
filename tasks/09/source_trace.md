# Task 09: Trace the Compiler Implementation in Source Code

Tasks 01–08 examine each `torch.compile` stage from the outside—through FX graphs, Inductor IR dumps, generated Triton code, and GPU profiles. Task 09 maps those artifacts directly onto the Python implementation files inside `.venv/lib/python*/site-packages/torch` and `site-packages/triton` so you can set breakpoints, inspect heuristics, or trace how any PyTorch operator lowers to GPU instructions.

Companion guides in this directory:
- [source_code_analysis_guide.md](source_code_analysis_guide.md) — a visual, self-contained walkthrough with source excerpts for each compile stage.
- [execution_trace.md](execution_trace.md) — concrete artifact-by-artifact trace of `torch.relu(x @ w + b)` (`tasks/09/trace_example.py`) across all representations.
- [tracing_examples.md](tracing_examples.md) — isolated bytecode-to-FX studies (`tasks/09/tracing_examples.py`) showing how Dynamo's symbolic stack machine handles Python control flow, containers, and graph breaks.

## Run

```bash
make run SCRIPT=tasks/09/source_trace.py
make run SCRIPT=tasks/09/exercise.py -- --check-solution
```

`source_trace.py` uses `inspect.getsourcefile` and `inspect.getsourcelines` to verify every compiler module on disk and print the exact `file:line` definition of all 18 entry classes and functions in your active `.venv` (no compilation required). Line numbers below reflect `torch 2.14.1+cu130` and `triton 3.8.0`; class and method names remain stable across PyTorch 2.x releases.

## End-to-End Compiler Source Route

![PyTorch 2 and Triton Compiler Source-Code Route](compiler_source_route.svg)

Read the source files in execution order from top-left to bottom-right:

| Stage | File (under `site-packages/`) | Primary Symbols (`file:line` in `torch 2.14.1` / `triton 3.8.0`) | Input → Output Representation |
| --- | --- | --- | --- |
| **1. TorchDynamo** | `torch/_dynamo/eval_frame.py`<br>`torch/_dynamo/symbolic_convert.py`<br>`torch/_dynamo/variables/base.py`<br>`torch/_dynamo/output_graph.py`<br>`torch/_dynamo/guards.py` | `_optimize_catch_errors` (`:1582`)<br>`InstructionTranslator` (`:5547`)<br>`VariableTracker` (`:1582`)<br>`OutputGraph` (`:672`)<br>`GuardBuilder` (`:1301`) | CPython frame bytecode → FX `GraphModule` + C++ `RootGuardManager` guards |
| **2. AOTAutograd** | `torch/_functorch/aot_autograd.py`<br>`torch/_functorch/partitioners.py` | `aot_function` (`:712`), `aot_module_simplified` (`:1142`)<br>`min_cut_rematerialization_partition` (`:4109`) | Dynamo FX graph → Functionalized Core ATen forward (and backward) FX graphs |
| **3. Inductor Lowering** | `torch/_inductor/compile_fx.py`<br>`torch/_inductor/graph.py` | `compile_fx` (`:2901`), `compile_fx_inner` (`:857`)<br>`GraphLowering` (`:386`), `GraphLowering.run_node` (`:1928`) | Core ATen FX nodes → Loop-level Inductor IR (`Pointwise`, `Reduction`, `ComputedBuffer`, `ExternKernel`) |
| **4. Scheduler & Fusion** | `torch/_inductor/scheduler.py` | `Scheduler` (`:4242`), `Scheduler.fuse_nodes` (`:5353`)<br>`SchedulerNode` (`:2257`), `FusedSchedulerNode` (`:2725`) | `V.graph.buffers` → Dependency-ordered `SchedulerNode` / `FusedSchedulerNode` list |
| **5. Triton & Wrapper Codegen** | `torch/_inductor/codegen/triton.py`<br>`torch/_inductor/codegen/wrapper.py` | `TritonScheduling` (`:8072`), `TritonKernel` (`:3274`)<br>`TritonOverrides.dot` (`:1614`), `TritonKernel.codegen_kernel` (`:7167`)<br>`PythonWrapperCodegen` (`:1448`), `.generate` (`:2496`) | Scheduled nodes → `output_code.py` (`@triton.jit` kernels + `Runner.call` host wrapper) |
| **6. Triton JIT & Launch** | `triton/runtime/jit.py`<br>`triton/compiler/compiler.py` | `JITFunction` (`:628`)<br>`compile` (`:226`) | `@triton.jit` AST → `TTIR → TTGIR → LLIR → PTX → cubin` → `cuLaunchKernel` |

---

## Stage-by-Stage Source Architecture

### 1. TorchDynamo: Frame Hook, Symbolic VM, and Guards

- **Frame Interception (`torch/_dynamo/eval_frame.py`)**: `@torch.compile` wraps a callable so CPython invokes PEP 523's frame-evaluation hook (`_PyInterpreterFrame` callback) before executing bytecode. `_optimize_catch_errors` checks whether a compiled entry already matches the current frame's C++ guards; on a guard miss (or first call), it enters Dynamo tracing.
- **Symbolic Bytecode VM (`torch/_dynamo/symbolic_convert.py` + `variables/`)**: `InstructionTranslator` (subclassing `InstructionTranslatorBase`) steps instruction-by-instruction through `frame.f_code`. Local variables and stack slots hold `VariableTracker` instances (`TensorVariable`, `ConstantVariable`, `TupleVariable`, `SymNodeVariable`) instead of concrete GPU tensors, backed by zero-storage `FakeTensor`s for shape/stride/dtype propagation.
- **Graph & Guard Emission (`torch/_dynamo/output_graph.py` + `guards.py`)**: Whenever an opcode or call operates on a `TensorVariable`, `OutputGraph.create_proxy` appends a node to an FX graph. Meanwhile, `GuardBuilder` accumulates exact runtime invariants (`TENSOR_MATCH`, `NO_TENSOR_ALIASING`, `ID_MATCH`, `GLOBAL_STATE`) compiled into C++ `RootGuardManager` checks so subsequent calls bypass Python compilation in microseconds.

### 2. AOTAutograd: Functionalization, Decomposition, and Joint Graph Partitioning

- **Ahead-of-Time Export (`torch/_functorch/aot_autograd.py`)**: Dynamo hands its captured FX subgraph to the backend compiler (`compile_fx`), which invokes AOTAutograd (`aot_module_simplified` / `aot_function`). Under `FakeTensorMode` and `FunctionalTensorMode`, AOTAutograd converts in-place mutations (`add_`, `relu_`) into pure out-of-place ops and decomposes composite PyTorch operators into ~250 Core ATen primitives.
- **Inference vs Training Split (`torch/_functorch/partitioners.py`)**: When no input requires gradients (inference), AOTAutograd skips autograd tracing and forwards the pure ATen forward graph directly to Inductor. When any input has `requires_grad=True`, AOTAutograd traces `loss.backward()` ahead of time into a **joint forward+backward FX graph** and runs `min_cut_rematerialization_partition` (max-flow/min-cut) to decide whether intermediate activations should be saved in VRAM or recomputed in backward.

### 3. TorchInductor Front End & Operator Lowering

- **Entry & Graph Passes (`torch/_inductor/compile_fx.py`)**: `compile_fx` configures compilation options and dispatches forward/backward graphs to `compile_fx_inner`, which runs post-grad FX graph passes (pattern-matcher fusions, common subexpression elimination, dead-code elimination, reinplacing) before creating `GraphLowering`.
- **ATen-to-Loop IR (`torch/_inductor/graph.py`)**: `GraphLowering` (an `fx.Interpreter` subclass) executes `run_node` on each ATen node and looks up its handler in `torch._inductor.lowering.lowerings`. Instead of eager tensors, handlers return `TensorBox` / `StorageBox` views backed by loop-level IR (`ir.Pointwise`, `ir.Reduction`, `ir.ComputedBuffer`, or `ir.ExternKernelOut` for cuBLAS/cuDNN). Each `ComputedBuffer` represents an inner-loop indexing expression (`inner_fn(index)` or `inner_fn(index, rindex)`) rather than a materialized GPU launch.

### 4. Scheduler & Fusion Analysis

- **Dependency Graph (`torch/_inductor/scheduler.py`)**: `Scheduler.__init__` wraps every lowered buffer in a `SchedulerNode` (or `ExternKernelSchedulerNode`), analyzes symbolic `MemoryDep` / `StarDep` read-write indexing formulas, and topologically orders nodes while eliminating dead buffers.
- **Kernel Fusion (`Scheduler.fuse_nodes`)**: `fuse_nodes` iteratively merges compatible producer-consumer pairs (vertical fusion, e.g., GEMM reduction → bias add + ReLU epilogue) and sibling nodes sharing inputs (horizontal fusion) into a `FusedSchedulerNode`. Every `SchedulerNode` or `FusedSchedulerNode` remaining in `ir_post_fusion.txt` maps **1-to-1** to a generated kernel in Stage 5, and buffers consumed solely inside the same `FusedSchedulerNode` stay in GPU registers instead of round-tripping through HBM.

### 5. Triton Kernel & Host Wrapper Code Generation

- **Kernel Codegen (`torch/_inductor/codegen/triton.py`)**: `TritonScheduling` (subclassing `SIMDScheduling` in `codegen/simd.py`) assigns `XBLOCK`, `YBLOCK`, and `R0_BLOCK` tiling dimensions to a node schedule and drives a `TritonKernel` instance:
  - `TritonOverrides` translates abstract `ops.*` calls into Triton expressions—for instance, `TritonOverrides.dot` emits `tl.dot(a, b, input_precision=...)`, `TritonOverrides.relu` / `maximum` emits `tl.maximum(..., tl.PropagateNan.ALL)`, and reductions emit `tl.range(0, r0_numel, R0_BLOCK)` accumulation loops.
  - `TritonKernel.codegen_kernel` assembles the `@triton_heuristics.*` decorator metadata, `@triton.jit def triton_...` signature, pointer arithmetic, masks, cache eviction hints (`evict_last` / `evict_first`), and `tl.load` / `tl.store` statements.
- **Host Wrapper (`torch/_inductor/codegen/wrapper.py`)**: `PythonWrapperCodegen.generate` (or `CppWrapperCpu` / `CppWrapperGpu` when `cpp_wrapper=True` / AOTInductor is enabled) stitches all generated kernels into `output_code.py`. Its `Runner.call(args)` method asserts input shapes/strides, allocates output buffers via `empty_strided_cuda`, reuses dead intermediate buffers (`buf1 = buf0; del buf0`), and launches each kernel on the active CUDA stream.

### 6. Triton Compiler & GPU Dispatch

- **Specialization & Autotuning (`triton/runtime/jit.py` + `torch/_inductor/runtime/triton_heuristics.py`)**: Inductor's `CachingAutotuner` wraps `JITFunction`, benchmarking candidate block-tile configurations (`XBLOCK`, `YBLOCK`, `R0_BLOCK`, `num_warps`, `num_stages`) on first launch and caching the fastest kernel binary on disk.
- **MLIR & PTX Pipeline (`triton/compiler/compiler.py`)**: `triton.compiler.compile()` parses the `@triton.jit` Python AST into **TTIR** (Triton IR), lowers tile layouts and Tensor Core MMA instructions in **TTGIR** (Triton GPU IR), emits **LLIR** (LLVM NVVM IR), compiles to **PTX**, and invokes `ptxas` to assemble the final **cubin** loaded via `cuModuleLoadData` / `cuLaunchKernel`.

---

## Targeted Navigation Commands

Use `rg` directly against `.venv` when hunting for a specific lowering rule or codegen method:

```bash
# Find where aten.mm is registered in Inductor's lowering table
rg -n "register_lowering\(aten\.mm" .venv/lib/python*/site-packages/torch/_inductor/

# Inspect fusion legality checks in Scheduler
rg -n "def can_fuse|def fuse_nodes" .venv/lib/python*/site-packages/torch/_inductor/scheduler.py

# Inspect TritonKernel.codegen_kernel and TritonOverrides.dot
rg -n "def codegen_kernel|def dot\(" .venv/lib/python*/site-packages/torch/_inductor/codegen/triton.py
```

## Verification Checklist

- [ ] Can run `make run SCRIPT=tasks/09/source_trace.py` and map each stage from `_optimize_catch_errors` down to `triton.compiler.compile`.
- [ ] Can trace an `aten.mm` node from `fx_graph_readable.py` through `GraphLowering.run_node` into `SchedulerNode(ComputedBuffer)`.
- [ ] Can explain why `FusedSchedulerNode` in `scheduler.py` eliminates intermediate HBM reads/writes before `TritonKernel` runs.
- [ ] Can distinguish `TritonKernel.codegen_kernel` (device `@triton.jit` code) from `PythonWrapperCodegen.generate` (host memory planning and `.run(...)` launch).
