# Task 09 Execution Trace: `torch.relu(x @ w + b)`

This note traces `tasks/09/trace_example.py` end-to-end and pairs every runtime compiler artifact on disk with the exact PyTorch/Triton source method that produced it.

## Reproduce the Debug Artifacts

```bash
find tasks/09/debug -mindepth 1 -delete 2>/dev/null || true
TORCH_COMPILE_DEBUG=1 TORCH_LOGS="guards,aot_graphs,+inductor,output_code" \
  make run-log SCRIPT=tasks/09/trace_example.py
```

`make run-log` writes two outputs under `tasks/09/debug/`:
- `tasks/09/debug/trace_example.log` — combined `TORCH_LOGS` stream (Dynamo guards, AOTAutograd exported graph, Inductor launch heuristics, and final code).
- `tasks/09/debug/torchinductor/model__0_inference_0.0/` — Inductor's full `TORCH_COMPILE_DEBUG=1` artifact directory (`fx_graph_readable.py`, `ir_pre_fusion.txt`, `ir_post_fusion.txt`, and `output_code.py`).

## Workload Under Trace

```python
inductor_config.triton.native_matmul = True


@torch.compile
def matmul_bias_relu(x, w, b):
    return torch.relu(x @ w + b)  # x, w: f32[256, 256], b: f32[256] on CUDA
```

Setting `inductor_config.triton.native_matmul = True` directs Inductor to lower `aten.mm` into a native Triton `tl.dot` reduction loop rather than dispatching to an opaque `extern_kernels.mm` (cuBLAS) call, keeping the entire GEMM + epilogue path visible in Inductor IR and Triton codegen.

## End-to-End IR Transformation

![End-to-End IR Transformation of torch.relu(x @ w + b)](ir_lowering_trace.svg)

| Step | Transformation | Source Location (`site-packages/`) | Observed Runtime Evidence (`tasks/09/debug/`) |
| --- | --- | --- | --- |
| **1** | First call enters CPython frame hook | `torch/_dynamo/eval_frame.py:_optimize_catch_errors` | `matmul_bias_relu(x, w, b)` triggers tracing on iteration 0 |
| **2** | Bytecode stepped symbolically into FX | `torch/_dynamo/symbolic_convert.py:InstructionTranslator`<br>`torch/_dynamo/output_graph.py:OutputGraph` | Captures `x @ w`, `+ b`, `torch.relu(...)` as 3 proxy ops |
| **3** | Input & global-state guards installed | `torch/_dynamo/guards.py:GuardBuilder` | `trace_example.log` (`[__guards]`): `TENSOR_MATCH`, `NO_TENSOR_ALIASING`, `GLOBAL_STATE` |
| **4** | Functional Core ATen forward export | `torch/_functorch/aot_autograd.py:aot_module_simplified` | `fx_graph_readable.py`: `aten.mm.default`, `aten.add.Tensor`, `aten.relu.default` |
| **5** | ATen ops lowered to loop-level IR | `torch/_inductor/compile_fx.py:compile_fx`<br>`torch/_inductor/graph.py:GraphLowering.run_node` | `ir_pre_fusion.txt`: `op0` (`buf0` GEMM reduction) and `op1` (`buf1` bias + ReLU) |
| **6** | Producer-consumer vertical fusion | `torch/_inductor/scheduler.py:Scheduler.fuse_nodes`<br>`torch/_inductor/scheduler.py:FusedSchedulerNode` | `ir_post_fusion.txt`: `op0_op1: FusedSchedulerNode(SchedulerNode,SchedulerNode)` |
| **7** | Triton GEMM + epilogue codegen | `torch/_inductor/codegen/triton.py:TritonOverrides.dot`<br>`torch/_inductor/codegen/triton.py:TritonKernel.codegen_kernel` | `output_code.py`: `@triton.jit def triton_red_fused_add_mm_relu_0` |
| **8** | Host buffer reuse & stream launch | `torch/_inductor/codegen/wrapper.py:PythonWrapperCodegen.generate` | `output_code.py`: `buf1 = buf0; del buf0` + `triton_red_fused_add_mm_relu_0.run(...)` |
| **9** | Triton AST → PTX/cubin & cache hit | `triton/runtime/jit.py:JITFunction`<br>`triton/compiler/compiler.py:compile` | Iterations 1–2 pass C++ guards and invoke compiled `Runner.call` directly |

---

## Artifact-by-Artifact Walkthrough

### 1. Guards (`trace_example.log`)

`GuardBuilder` (`torch/_dynamo/guards.py`) emits C++ `RootGuardManager` predicates verifying that future calls match the exact tensor metadata seen during tracing:

```text
+- RootGuardManager
| +- DEFAULT_DEVICE: utils_device.CURRENT_DEVICE == None
| +- GLOBAL_STATE: ___check_global_state()
| +- TENSOR_MATCH: check_tensor(L['x'], Tensor, DispatchKeySet(CUDA, ...), torch.float32, device=0, requires_grad=False, size=[256, 256], stride=[256, 1])
| +- TENSOR_MATCH: check_tensor(L['w'], Tensor, DispatchKeySet(CUDA, ...), torch.float32, device=0, requires_grad=False, size=[256, 256], stride=[256, 1])
| +- TENSOR_MATCH: check_tensor(L['b'], Tensor, DispatchKeySet(CUDA, ...), torch.float32, device=0, requires_grad=False, size=[256], stride=[1])
| +- NO_TENSOR_ALIASING: check_no_aliasing(L['b'], L['w'], L['x'])
```

Why each guard matters:
- **`size` and `stride`**: Inductor hardcodes `[256, 256]` strides (`256*y0`, `256*r0_0 + x1`) into pointer arithmetic when `dynamic=False`.
- **`requires_grad=False` and `GLOBAL_STATE`**: If a caller later enables gradients on `w` or toggles `torch.backends.cuda.matmul.allow_tf32`, the guard fails cleanly and triggers a recompile with AOTAutograd's joint graph or updated precision (`input_precision="tf32"` vs `"ieee"`).
- **`NO_TENSOR_ALIASING`**: Guarantees `x`, `w`, and `b` do not overlap in GPU memory, making buffer reuse and fused epilogue stores sound.

### 2. Exported ATen FX Graph (`fx_graph_readable.py`)

Because `x`, `w`, and `b` have `requires_grad=False`, AOTAutograd takes its inference fast-path and hands Inductor a pure functional Core ATen forward graph annotated with `FakeTensor` shapes:

```python
class <lambda>(torch.nn.Module):
    def forward(
        self,
        arg0_1: "f32[256, 256]",
        arg1_1: "f32[256, 256]",
        arg2_1: "f32[256]",
    ):
        mm: "f32[256, 256]" = torch.ops.aten.mm.default(arg0_1, arg1_1)
        add: "f32[256, 256]" = torch.ops.aten.add.Tensor(mm, arg2_1)
        relu: "f32[256, 256]" = torch.ops.aten.relu.default(add)
        return (relu,)
```

### 3. Pre-Fusion Inductor IR (`ir_pre_fusion.txt`)

`GraphLowering.run_node` (`torch/_inductor/graph.py`) lowers the three ATen ops into **two** `ComputedBuffer` scheduler nodes (Inductor eagerly folds pointwise `add` + `relu` during lowering because `Pointwise` views compose lazily before buffer materialization):

```python
# op0: 2D output tile (p0=256, p1=256) + K reduction loop (p2=256) -> writes buf0
op0: SchedulerNode(ComputedBuffer)
op0.writes = [MemoryDep('buf0', c0, {c0: 65536})]
op0.unmet_dependencies = []
op0.met_dependencies = [MemoryDep('arg0_1', ...), MemoryDep('arg1_1', ...)]
op0.group.vars = (256, 256), (256,)
# Body: ops.load('arg0_1'), ops.load('arg1_1') -> ops.dot -> ops.reduction -> ops.store_reduction('buf0')

# op1: 2D pointwise loop (p0=256, p1=256) -> reads buf0 & bias arg2_1, writes buf1
op1: SchedulerNode(ComputedBuffer)
op1.writes = [MemoryDep('buf1', c0, {c0: 65536})]
op1.unmet_dependencies = [MemoryDep('buf0', c0, {c0: 65536})]
op1.met_dependencies = [MemoryDep('arg2_1', c1, {c0: 256, c1: 256})]
op1.group.vars = (65536,), ()
# Body: ops.load('buf0') + ops.load('arg2_1') -> ops.relu -> ops.store('buf1')
```

Notice `op1.unmet_dependencies = [MemoryDep('buf0', ...)]`: without scheduler fusion, `op0` would write 256 KB (`256 * 256 * 4 B`) to `buf0` in GPU HBM and `op1` would launch a second kernel to read those same 256 KB back.

### 4. Post-Fusion Inductor IR (`ir_post_fusion.txt`)

`Scheduler.fuse_nodes` (`torch/_inductor/scheduler.py`) sees that `op0`'s non-reduction iteration domain `(256, 256)` matches `op1`'s `65536` element domain with identical memory layout and that `buf0` has no external users. It merges them into a single `FusedSchedulerNode`:

```text
op0_op1: FusedSchedulerNode(SchedulerNode,SchedulerNode)
op0_op1.writes = [MemoryDep('buf0', c0, {c0: 65536}), MemoryDep('buf1', c0, {c0: 65536})]
op0_op1.unmet_dependencies = []
op0_op1.met_dependencies = [
    MemoryDep('arg0_1', 256*c0 + c2, {c0: 256, c1: 256, c2: 256}),
    MemoryDep('arg1_1', c1 + 256*c2, {c0: 256, c1: 256, c2: 256}),
    MemoryDep('arg2_1', c1, {c0: 256, c1: 256}),
]
op0_op1.snodes[0] = op0
op0_op1.snodes[1] = op1
```

### 5. Generated Triton Kernel & Host Wrapper (`output_code.py`)

`TritonKernel.codegen_kernel` (`torch/_inductor/codegen/triton.py`) emits `triton_red_fused_add_mm_relu_0` for `op0_op1`:

```python
@triton.jit
def triton_red_fused_add_mm_relu_0(
    in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, ynumel, xnumel, r0_numel,
    YBLOCK: tl.constexpr, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr,
):
    ...
    _tmp6 = tl.full([YBLOCK, XBLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        ...
        tmp0 = tl.load(in_ptr0 + (r0_0 + 256 * y0), r0_mask & ymask, ...)
        tmp1 = tl.load(in_ptr1 + (x1 + 256 * r0_0), r0_mask & xmask, ...)
        tmp2 = tl.reshape(tmp0, [YBLOCK, R0_BLOCK])
        tmp3 = tl.reshape(tmp1, [R0_BLOCK, XBLOCK])
        tmp4 = tl.dot(tmp2, tmp3, input_precision="ieee")
        _tmp6 = _tmp6 + tmp4
    tmp6 = _tmp6[:, :, None]
    # Fused op1 epilogue in registers — buf0 is never written to or read from HBM:
    tmp8 = tl.load(in_ptr2 + (x1), xmask, eviction_policy="evict_last")
    tmp9 = tmp6 + tmp8
    tmp10 = tl.full([1, 1, 1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x1 + 256 * y0), tmp11, xmask & ymask)
```

Finally, `PythonWrapperCodegen.generate` (`torch/_inductor/codegen/wrapper.py`) emits `Runner.call(args)` to alias `buf1 = buf0` and launch the single fused kernel on the current CUDA stream:

```python
def call(self, args):
    arg0_1, arg1_1, arg2_1 = args
    args.clear()
    assert_size_stride_grouped(args_flat, ...)
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf0 = empty_strided_cuda((256, 256), (256, 1), torch.float32)
        buf1 = buf0
        del buf0  # reuse
        raw_stream0 = get_raw_stream(0)
        triton_red_fused_add_mm_relu_0.run(
            buf1, arg0_1, arg1_1, arg2_1, 256, 256, 256, stream=raw_stream0
        )
    return (buf1,)
```

---

## Production Compiler Subsystems Covered Elsewhere in This Curriculum

`trace_example.py` intentionally isolates the static-shape inference happy path. When tracing production models, cross-reference the remaining tasks for subsystems skipped here:

| Compiler Path Not Triggered Here | Why `trace_example.py` Skips It | Task & Inspection Flag |
| --- | --- | --- |
| **Joint FW+BW graph & min-cut partitioning** | Inputs have `requires_grad=False` | **Task 02 / 11 / 16** — `TORCH_LOGS="aot_joint_graph"` |
| **Core ATen decomposition** | `mm`, `add`, `relu` are already primitive ATen ops | **Task 02** — trace `F.gelu` or `nn.Linear` |
| **Functionalization & reinplacing** | No in-place ops (`add_`, `relu_`) in `matmul_bias_relu` | **Task 13** — `TORCH_LOGS="post_grad_graphs"` |
| **Dynamic shapes (`SymInt` / `ShapeEnv`)** | Static `256 x 256` shapes; `dynamic=False` | **Task 12** — `TORCH_LOGS="dynamic,recompiles"` |
| **Data-dependent control flow (`torch.cond`)** | Straight-line tensor expression | **Task 09 (`tracing_examples.md`) / Task 14** |
| **Custom FX passes (`CustomGraphPass`)** | Uses default Inductor post-grad passes only | **Task 15** — `inductor_config.post_grad_custom_post_pass` |
| **CUDA Graph capture (`reduce-overhead`)** | Uses default compile mode | **Task 06 / 16** — `torch.compile(mode="reduce-overhead")` |
| **External cuBLAS / FlashAttention kernels** | Forced `triton.native_matmul = True` | **Task 04 / 18** — `extern_kernels.mm`, SDPA / FlexAttention |
| **CppWrapper, AOTInductor (`.pt2`), PTX/SASS** | Uses Python `Runner.call` wrapper | **Task 19** — `aoti_compile_and_package`, `TRITON_KERNEL_DUMP=1` |
