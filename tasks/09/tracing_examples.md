# Task 09 Bytecode-Tracing Examples (`InstructionTranslator` in Action)

Whereas [execution_trace.md](execution_trace.md) follows a single expression all the way to a fused Triton kernel, `tasks/09/tracing_examples.py` isolates **Stage 1 (TorchDynamo)** using `torch._dynamo.explain(fn)(*args)`. Each small function probes how `InstructionTranslator` (`torch/_dynamo/symbolic_convert.py`) interprets CPython bytecode on a symbolic stack of `VariableTracker`s (`torch/_dynamo/variables/`).

## Run

```bash
make run SCRIPT=tasks/09/tracing_examples.py
```

For raw bytecode-stepping and guard logs on any example, prepend `TORCH_LOGS`:

```bash
TORCH_LOGS="bytecode,trace_bytecode,guards,graph_breaks" \
  make run SCRIPT=tasks/09/tracing_examples.py
```

## How Dynamo's Symbolic Bytecode VM Works

![TorchDynamo Symbolic Bytecode VM and Dispatch Outcomes](dynamo_bytecode_vm.svg)

When CPython enters a `@torch.compile` frame, `InstructionTranslator` maintains `symbolic_locals` and an operand `stack` populated with `VariableTracker` subclasses rather than concrete values. Every bytecode instruction falls into one of three outcomes:

1. **Compile-time Python evaluation + guards (Outcome A)**: Operations on `ConstantVariable`, `TupleVariable`, `ListVariable`, `RangeIteratorVariable`, or `UserFunctionVariable` execute directly inside Dynamo's symbolic VM at trace time. No FX node is emitted; if control flow depends on an input constant (`flag`), `GuardBuilder` installs an equality guard so a changed value triggers recompilation.
2. **FX proxy recording (Outcome B)**: Operations involving a `TensorVariable` call `OutputGraph.create_proxy(...)`, recording an FX node (`call_function` / `call_method`) and propagating output metadata via zero-storage `FakeTensor`s without launching GPU kernels.
3. **Partial-graph compilation & resumption (Outcome C)**: Branching on a GPU tensor's runtime value (`POP_JUMP_IF_FALSE` / `generic_jump` on a `TensorVariable`) cannot be resolved at compile time. Dynamo compiles the prefix FX graph (`graph 0`), returns to CPython to evaluate the boolean condition eagerly, and synthesizes a continuation frame (`torch_dynamo_resume_in_<fn>_at_<offset>`) to compile the taken branch (`graph 1`).

---

## Summary of the 8 Examples in `tracing_examples.py`

| Example | Symbolic VM Mechanism (`torch/_dynamo/`) | `explain()` Counts | Captured FX Graph Ops |
| --- | --- | --- | --- |
| `arithmetic(x, y)` | `TensorVariable` + `ConstantVariable(2)` binary ops | `graphs=1 breaks=0 ops=2` | `add = x + y`, `mul = add * 2` |
| `matmul_bias_relu(x, w, b)` | `@`, `+`, and `torch.relu` mapped to FX proxies | `graphs=1 breaks=0 ops=3` | `matmul = x @ w`, `add = matmul + b`, `relu = torch.relu(add)` |
| `static_control(x, True)` | `generic_jump` folds `ConstantVariable(True)` + guards `flag == True` | `graphs=1 breaks=0 ops=1` | `add = x + 1` (dead `x - 1` branch never traced) |
| `static_control(x, False)` | Guard miss on `flag` traces new specialized graph for `flag == False` | `graphs=1 breaks=0 ops=1` | `sub = x - 1` (no `if` node in FX) |
| `range_loop(x)` | `RangeIteratorVariable` unrolls `for i in range(3)` at trace time | `graphs=1 breaks=0 ops=3` | `x + 0`, `+ 1`, `+ 2` unrolled sequentially |
| `tuple_unpack(x)` | `x.split(1)` returns `TupleVariable` of 2 `TensorVariable` views; Python unpack stays on stack | `graphs=1 breaks=0 ops=3` | `split = x.split(1)`, `a = split[0]`, `b = split[1]`, `a + b` |
| `nested_call(x)` | `InliningInstructionTranslator` inlines `helper(y)` frame into caller's `OutputGraph` | `graphs=1 breaks=0 ops=1` | `mul = x * 2` (no call boundary in FX) |
| `non_tensor_return(x)` | `x.shape[0]` (`int`) and `x.dtype` (`torch.dtype`) reconstruct as Python constants; `x + 1` is FX output | `graphs=1 breaks=0 ops=1` | `add = x + 1` (tuple `(2, torch.float32, add)` rebuilt in bytecode epilogue) |
| `data_dependent_control(x)` | `generic_jump` hits `TensorVariable` (`x.sum() > 0`) → `jump_graph_break` + resume function | `graphs=2 breaks=1 ops=2` | **Graph 0**: `sum_1 = x.sum()`, `gt = sum_1 > 0`<br>**Graph 1**: `add = x + 1` (or `sub = x - 1`) |

---

## Reading Bytecode Beside the FX Graph

### 1. Stack Machine → FX Nodes (`arithmetic`)

`dis.dis(arithmetic)` prints the CPython 3.13 bytecode stepped by `InstructionTranslator`:

```text
 21           RESUME                   0
 23           LOAD_FAST_LOAD_FAST      1 (x, y)
              BINARY_OP                0 (+)
              LOAD_CONST               1 (2)
              BINARY_OP                5 (*)
              RETURN_VALUE
```

Trace of `self.stack` inside `symbolic_convert.py`:
1. `LOAD_FAST_LOAD_FAST (x, y)` pushes `[TensorVariable(L_x_), TensorVariable(L_y_)]`.
2. `BINARY_OP (+)` pops both trackers, emits FX node `add = L_x_ + L_y_`, and pushes `TensorVariable(add)`.
3. `LOAD_CONST (2)` pushes `ConstantVariable(2)`.
4. `BINARY_OP (*)` pops `TensorVariable(add)` and `ConstantVariable(2)`, emits FX node `mul = add * 2`, and pushes `TensorVariable(mul)`.
5. `RETURN_VALUE` pops `TensorVariable(mul)`, emits FX `output((mul,))`, and rewrites the Python frame's bytecode to call the compiled artifact and return its result.

### 2. Anatomy of a Graph Break (`data_dependent_control`)

```python
def data_dependent_control(x):
    if x.sum() > 0:
        return x + 1
    return x - 1
```

`torch._dynamo.explain(data_dependent_control)(x)` reports:

```text
graphs=2 breaks=1 ops=2
break reasons: [
  GraphCompileReason(
    reason='generic_jump TensorVariable()',
    user_stack=[<FrameSummary file .../tasks/09/tracing_examples.py, line 66 in data_dependent_control>]
  )
]
```

What happens in `symbolic_convert.py:generic_jump`:
1. `x.sum() > 0` records `sum_1 = L_x_.sum()` and `gt = sum_1 > 0` into `OutputGraph`, leaving a boolean `TensorVariable(gt)` on top of the symbolic stack.
2. At `POP_JUMP_IF_FALSE`, `generic_jump` checks `value.is_python_constant()` (`False`) and `value.is_tensor()` (`True`), invoking `jump_graph_break`.
3. `OutputGraph.compile_subgraph` compiles **Graph 0** (`return (gt,)`), materializing the scalar boolean tensor and synchronizing the GPU with the CPU so CPython can evaluate `bool(gt)`.
4. Dynamo generates a synthetic resume function (`torch_dynamo_resume_in_data_dependent_control_at_66`) starting right after the branch target and compiles **Graph 1** (`x + 1` or `x - 1`).

To keep both branches inside a single fused graph without CPU-GPU synchronization, replace Python `if tensor_cond:` with `torch.where(x.sum() > 0, x + 1, x - 1)` or `torch.cond` (covered in **Task 01** and **Task 14**).
