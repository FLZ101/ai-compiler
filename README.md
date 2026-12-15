# PyTorch Runtime & `torch.compile` Internals Workbook

Hands-on, step-by-step engineering curriculum for PyTorch's GPU runtime, eager execution internals, and the complete PyTorch 2 (`torch.compile` / `torch.export` / `TorchInductor` / `Triton` / `CUDA`) compiler stack.

```mermaid
flowchart LR
  Py["Python / nn.Module"] --> Disp["C10 Dispatcher & Autograd Engine (Tasks 00, 10, 11)"]
  Py --> Dyn["TorchDynamo Bytecode -> FX + ShapeEnv Guards (Tasks 01, 12, 14)"]
  Dyn --> AOT["AOTAutograd: FakeTensor + Functionalize + Joint FW/BW (Tasks 02, 13)"]
  AOT --> Pass["FX Passes & Inductor Lowering / Scheduler Fusion (Tasks 03, 05, 15)"]
  Pass --> Codegen["Triton / cuBLAS / SDPA / FlexAttention / INT8 (Tasks 04, 08, 17, 18)"]
  Codegen --> Exec["CUDA Graphs, AOTInductor (.pt2) & PTX/SASS (Tasks 06, 07, 09, 16, 19)"]
```

Companion study plans and sibling tracks in this repository:
- [torch_compile_study_plan.md](torch_compile_study_plan.md) — granular checklist of compiler & runtime investigations.
- [graph_optimization_plan.md](graph_optimization_plan.md) — graph-level IR rewrites, CSE/DCE, fusion, memory planning, and dynamic-shape guards.
- [triton/README.md](triton/README.md) — dedicated 10-task OpenAI Triton GPU kernel programming track (`triton/00`–`triton/09`).
- [cuda_operator_optimization_plan.md](cuda_operator_optimization_plan.md) & [custom_accelerator_backend_plan.md](custom_accelerator_backend_plan.md) — CUDA C++ operator optimization and custom accelerator backend integration.

## Requirements & Setup

- Python 3.10+
- NVIDIA GPU + CUDA toolkit
- PyTorch 2.x with CUDA + Triton

```bash
make venv
make check
```

`make venv` creates `.venv` and installs matching PyTorch CUDA wheels, Triton, Black, pre-commit, and NumPy. `make check` verifies GPU visibility, PyTorch CUDA, and Triton.

## Common Commands

```bash
# Run any individual task demo or exercise
make run SCRIPT=tasks/00/baseline.py
make run SCRIPT=tasks/00/tensor_storage_streams.py
make run SCRIPT=tasks/10/tensor_dispatcher_internals.py

# Run a starter exercise (fails until TODOs are completed) or verify reference solution
make run SCRIPT=tasks/10/exercise.py
make run SCRIPT=tasks/10/exercise.py -- --check-solution

# Run the entire 20-task PyTorch & torch.compile suite
make run SCRIPT=tasks/run_all.py

# Capture Dynamo / AOTAutograd / Inductor logs to tasks/<XX>/debug/<script>.log
TORCH_LOGS="guards,graph_breaks" make run SCRIPT=tasks/01/dynamo_fx.py
make run-log SCRIPT=tasks/06/compile_modes.py TORCH_LOGS=+inductor

# Format and lint
make format-python
make precommit
```

## Task Layout

Every module under `tasks/00/` through `tasks/19/` pairs concise conceptual Markdown guides (`*.md`), runnable GPU demonstrations (`*.py`), and a self-checking `exercise.py` (`TODO` starter fails assertions by default; `--check-solution` runs and verifies the reference implementation):

```text
tasks/
  00/ .. 19/
    <topic>.md       # Architecture notes, invariants, and observed IR/codegen
    <topic>.py       # Self-contained runnable GPU demonstration
    exercise.py      # Hands-on coding exercise + automated `--check-solution` verifier
  run_all.py         # End-to-end test runner for all 20 demos and exercises
```

## Complete 20-Task Curriculum (`tasks/00` – `tasks/19`)

| Task | Directory | Core Concepts & PyTorch Internals Covered |
| --- | --- | --- |
| **00** | `tasks/00/` | **Foundations**: Eager vs `torch.compile` baseline, CUDA Event timing, `TensorImpl` vs `UntypedStorage`, strides/views, `channels_last`, `CUDACachingAllocator`, CUDA Streams & `record_stream` |
| **01** | `tasks/01/` | **TorchDynamo**: Python frame evaluation (`eval_frame`), FX graph capture, guard generation (`TENSOR_MATCH`), graph breaks, and zero-break rewrites |
| **02** | `tasks/02/` | **AOTAutograd**: Joint forward/backward tracing, Core ATen decompositions (`linear`), min-cut saved-tensor partitioning |
| **03** | `tasks/03/` | **TorchInductor IR**: Pre-fusion loop-level IR (`Pointwise`, `Reduction`, `ComputedBuffer`), `SchedulerNode` -> `FusedSchedulerNode`, `run_and_get_code` |
| **04** | `tasks/04/` | **Generated Triton Codegen**: Reading `triton_poi_*` / `triton_red_*` / `triton_per_*` kernels, `evict_last` cache hints, Welford online reductions, native Triton `tl.dot` |
| **05** | `tasks/05/` | **Fusion & Scheduling**: Vertical producer-consumer fusion, horizontal packed QKV fusion, GEMM epilogue fusion boundaries |
| **06** | `tasks/06/` | **Compile Modes & Autotuning**: `default`, `reduce-overhead` (`cudagraph_mark_step_begin`), `max-autotune`, launch-bound small-GEMM workloads |
| **07** | `tasks/07/` | **Profiling**: Transformer block instrumentation with `torch.profiler`, Nsight Systems (`nsys`), and Nsight Compute (`ncu`) |
| **08** | `tasks/08/` | **Hand-Written Triton vs Inductor**: 2D block-tiled FP16 GEMM + fused bias/ReLU epilogue vs Inductor codegen |
| **09** | `tasks/09/` | **Compiler Source Trace**: Navigating `OutputGraph`, `aot_function`, `FusedSchedulerNode`, `TritonKernel.codegen_kernel`, and wrapper emission in installed `torch` & `triton` source |
| **10** | `tasks/10/` | **C10 Dispatcher & Subclasses**: `DispatchKeySet`, `TorchDispatchMode` FLOP counter, zero-memory `FakeTensorMode`, and traceable INT8 `Tensor._make_wrapper_subclass` (`__tensor_flatten__`) |
| **11** | `tasks/11/` | **Autograd Engine**: Dynamic `grad_fn` tape, `_version` mutation safety, `saved_tensors_hooks` INT8 activation compression, `autograd.Function` + `gradcheck`, `checkpoint`, `compiled_autograd` |
| **12** | `tasks/12/` | **Dynamic Shapes & `SymInt`**: `ShapeEnv`, `0/1` specialization rule, `mark_dynamic` vs `dynamic=True`, Python scalar recompile traps, frame counters |
| **13** | `tasks/13/` | **Functionalization & Memory Planning**: `FunctionalTensorMode` (`add_` -> pure ATen -> Inductor reinplacing), liveness-based buffer reuse (`buf2 = buf0`), peak VRAM reduction |
| **14** | `tasks/14/` | **Custom Ops & Higher-Order Ops**: `torch.library.custom_op`, `register_fake`, `register_autograd`, `opcheck`, and data-dependent branching via `torch.cond` |
| **15** | `tasks/15/` | **FX Graph Passes**: Manual CSE & DCE, declarative `subgraph_rewriter`, and plugging `CustomGraphPass` into `inductor_config.post_grad_custom_post_pass` |
| **16** | `tasks/16/` | **CUDA Graphs & Compiled Training**: Manual `torch.cuda.CUDAGraph` capture/replay with static buffers, end-to-end compiled `forward + backward + capturable AdamW`, `benchmark.Timer` |
| **17** | `tasks/17/` | **Precision & Quantization**: `TF32` vs `FP32` matmul precision, compiled `AMP` (`autocast` + `GradScaler`), `FP8` hardware checks, and compiled W8A8 `torch._int_mm` |
| **18** | `tasks/18/` | **Fused Attention**: `F.scaled_dot_product_attention` (`sdpa_kernel`: Flash, Efficient, Math) and compiled `FlexAttention` (`score_mod` softcap/ALiBi + sparse `BlockMask`) |
| **19** | `tasks/19/` | **Export, AOTInductor & PTX/SASS**: `torch.export.export` with `Dim` constraints, weight `freezing`, `aoti_compile_and_package` (`.pt2` C++ runner), and Triton PTX/cubin inspection |
