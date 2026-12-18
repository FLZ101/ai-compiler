# 1. TorchDynamo: Python to FX


**Running example context.** Each stage follows
`matmul_bias_relu(x, w, b) = torch.relu(x @ w + b)`, with CUDA float32
inputs `x` and `w` shaped 256 × 256 and a length-256 bias `b`.


<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 190" role="img" aria-label="TorchDynamo: frame hook to bytecode translator to FX graph and guards" font-family="Inter,Segoe UI,sans-serif">
  <rect width="1120" height="190" rx="16" fill="#eff6ff"/>
  <text x="28" y="30" font-size="18" font-weight="700" fill="#0f172a">1 · TorchDynamo — capture Python and guard reuse</text>
  <g font-size="13" text-anchor="middle">
    <rect x="24" y="58" width="240" height="78" rx="10" fill="white" stroke="#60a5fa"/><text x="144" y="83" font-weight="700" fill="#1d4ed8">D1 · Wrap function</text><text x="144" y="108" fill="#334155">compile_wrapper</text>
    <rect x="304" y="58" width="240" height="78" rx="10" fill="white" stroke="#60a5fa"/><text x="424" y="83" font-weight="700" fill="#1d4ed8">D2 · Bytecode VM</text><text x="424" y="108" fill="#334155">InstructionTranslator</text>
    <rect x="584" y="58" width="240" height="78" rx="10" fill="white" stroke="#60a5fa"/><text x="704" y="83" font-weight="700" fill="#1d4ed8">D3 · FX graph</text><text x="704" y="108" fill="#334155">OutputGraph / tracer</text>
    <rect x="864" y="58" width="232" height="78" rx="10" fill="white" stroke="#60a5fa"/><text x="980" y="83" font-weight="700" fill="#1d4ed8">D4 · Guards</text><text x="980" y="108" fill="#334155">GuardBuilder</text>
  </g>
  <g stroke="#64748b" stroke-width="2"><path d="M266 97h30m-7-6 7 6-7 6M546 97h30m-7-6 7 6-7 6M826 97h30m-7-6 7 6-7 6"/></g>
  <text x="28" y="166" font-size="12" fill="#334155">Input: Python function call</text><text x="1092" y="166" text-anchor="end" font-size="12" fill="#334155">Output: FX GraphModule and assumptions for reuse</text>
</svg>

**Static or dynamic tracing?** `torch.compile` uses **guarded symbolic
tracing at runtime**. It is dynamic in *when* capture happens: wrapping the
function does not trace its body. The wrapper installs Dynamo's frame callback
when you call the function (D1). It is symbolic in *how* capture happens:
Dynamo interprets Python bytecode and records tensor operations as FX nodes
instead of recording an ordinary eager run (D2). Later calls can reuse the
compiled result if its guards pass, or trigger a new trace if no cached
result matches (D4).

`dynamic=False` controls **shape specialization**, not when tracing happens.
It asks `torch.compile` to specialize on concrete sizes; capture still happens
at runtime.

**D1 — Wrap the original function.** Applying `@torch.compile` passes
`matmul_bias_relu` to Dynamo's optimizer. This creates a wrapper; it does not
run the function body yet.

Source: `torch/__init__.py`, `compile`.
Context: `torch.compile` selects the backend, then applies Dynamo's optimizer
to the original function.

```python
def compile(
    model=None,
    *,
    fullgraph=False,
    dynamic=None,
    backend="inductor",
    mode=None,
    options=None,
    disable=False,
):
    ...
    return torch._dynamo.optimize(
        backend=backend,
        nopython=fullgraph,
        dynamic=dynamic,
        disable=disable,
        guard_filter_fn=guard_filter_fn,
    )(model)
```

```python
import sys

def twice(value):
    return value * 2

def trace(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "twice":
        print("enter twice with", frame.f_locals["value"])
        return trace
    return None

sys.settrace(trace)
try:
    twice(4)  # prints: enter twice with 4
finally:
    sys.settrace(None)
```

PEP 523 provides the corresponding lower-level hook for a C extension: replace
the interpreter's frame evaluator. This Python 3.12-style sketch shows the
shape of that API; `should_handle` and `handle_frame` stand for the extension's
own decision and work:

The callback is the C function `my_eval_frame`. The registration statement
belongs in the extension's install function; restoration belongs in its
cleanup function. They are shown after the callback as abbreviated excerpts:

```c
static _PyFrameEvalFunction previous;

static PyObject *my_eval_frame(
    PyThreadState *tstate,
    struct _PyInterpreterFrame *frame,
    int throwflag
) {
    if (should_handle(frame)) {
        return handle_frame(tstate, frame, throwflag);
    }
    return _PyEval_EvalFrameDefault(tstate, frame, throwflag);
}

static void install_frame_evaluator(PyInterpreterState *interp) {
    previous = _PyInterpreterState_GetEvalFrameFunc(interp);
    _PyInterpreterState_SetEvalFrameFunc(interp, my_eval_frame);
}

static void restore_frame_evaluator(PyInterpreterState *interp) {
    _PyInterpreterState_SetEvalFrameFunc(interp, previous);
}
```

**How PyTorch uses it.** PyTorch's C extension supplies the frame evaluator
through PEP 523. `set_eval_frame(callback)` sets the Dynamo callback that this
evaluator consults. When the `torch.compile` wrapper calls
`matmul_bias_relu`, it saves the previous callback and registers Dynamo's. The
evaluator passes frames to Dynamo, which reuses a cached compiled version when
its guards match or translates and compiles the frame otherwise. The wrapper
then restores the previous callback, even if the call raises. PyTorch does not
use `sys.settrace`; that example illustrates the callback idea at Python level.
Source: `torch/_dynamo/eval_frame.py`, `set_eval_frame`,
`_TorchDynamoContext.__call__`, and `_create_wrapped_callback`; the installed
CPython 3.12 declarations in `cpython/pystate.h` and `cpython/ceval.h`.

**If `f` calls `g`.** Wrapping only `f` is enough for Dynamo to trace into an
eligible Python helper:

```python
import torch

def g(x):
    return x * 2

def f(x):
    return g(x) + 1

compiled_f = torch.compile(f)
```

The frame hook first hands `f`'s frame to Dynamo. As Dynamo translates `f` and
reaches `g(x)`, it handles that call itself: `inline_user_function_return`
starts an `InliningInstructionTranslator` for `g`, which reads `g`'s bytecode
and adds its operations to `f`'s graph. In this path `g` is not executed as a
separate Python call, so the frame hook is not invoked a second time for `g`.
The graph contains both `x * 2` and `+ 1`; `g` needs no separate
`torch.compile` wrapper. If Dynamo cannot trace through `g`, it makes a graph
break: by default `g` runs as ordinary Python between compiled portions; with
`fullgraph=True`, the graph break raises an error. Source:
`torch/_dynamo/symbolic_convert.py`, `inline_user_function_return` and
`InliningInstructionTranslator.inline_call`.

**D2 — Step through bytecode.** `InstructionTranslatorBase.run` reads the
function's bytecode instruction by instruction. Dynamo keeps symbolic
`VariableTracker` values on its stack instead of the actual input tensors.
Tensor operands on this stack are represented by `TensorVariable`s, and each
`TensorVariable` holds an FX `Proxy` that points to an FX graph node. Operations
add graph nodes rather than calculating the real CUDA tensor results. Dynamo
can still use example or fake-tensor metadata, such as shape and dtype, to
reason about those values. On Python 3.12.3, the body of this example
disassembles as
follows; byte offsets and opcode names can differ across Python versions.

Source: `torch/_dynamo/symbolic_convert.py`, `InstructionTranslatorBase.run`,
`InstructionTranslatorBase.step`, and its `BINARY_OP` handler.
Context: `InstructionTranslatorBase` reads the function's bytecode one
instruction at a time and keeps symbolic values for `x`, `w`, `b`, and
intermediate results on its stack. For example, `LOAD_FAST x` puts the
`TensorVariable` for `x` on the stack. When `BINARY_OP @` is read, `inst.arg`
selects the matmul handler; that handler records a matmul node and puts a
`TensorVariable` for its result on the stack. The `+` and `torch.relu` steps do
the same for their operations.
`run` repeats this process until the frame is translated; `-> None` indicates
that the `BINARY_OP` handler updates the translator's stack rather than
returning a tensor result.

```python
class InstructionTranslatorBase:
    def run(self):
        ...
        while self.step():
            pass
```

```python
class InstructionTranslatorBase:
    def BINARY_OP(self, inst: Instruction) -> None:
        assert inst.arg is not None
        return _binary_op_lookup[inst.arg](self, inst)
```

Disassembly of the example function `matmul_bias_relu`, as reported by
Python 3.12.3's `dis.dis`. This is interpreter output, not a PyTorch source
excerpt. `dis.dis` hides inline cache instructions by default, which is why
offsets are not consecutive.

```text
 0 RESUME                   0
 2 LOAD_GLOBAL              1 (NULL + torch)
12 LOAD_ATTR                2 (relu)
32 LOAD_FAST                0 (x)
34 LOAD_FAST                1 (w)
36 BINARY_OP                4 (@)
40 LOAD_FAST                2 (b)
42 BINARY_OP                0 (+)
46 CALL                     1
54 RETURN_VALUE
```

Example: Dynamo starts with symbols for `x`, `w`, and `b`.
`LOAD_GLOBAL` and `LOAD_ATTR` find the `torch.relu` callable; the `LOAD_FAST`
instructions fetch symbolic arguments. Those loads do not themselves become
operator nodes. At offset 36, `BINARY_OP @` dispatches the symbolic matmul
handler with `x` and `w`; at offset 42, `BINARY_OP +` dispatches addition
with the matmul result and `b`. `CALL 1` applies `torch.relu` to that sum.
At `RETURN_VALUE`, Python returns the top value on its evaluation stack. During
Dynamo tracing, that value is the proxy for `%relu`; Dynamo records it as the
FX graph's output, shown below as `return (%relu,)`. This records which value
the compiled graph should return; it does not compute the tensor during tracing.

These are two different layers. `TensorVariable` is Dynamo's representation
of a tensor while it interprets Python bytecode. Its `proxy` is an FX reference
to a value in the graph. The proxy identifies the graph value; `TensorVariable`
also carries tensor facts Dynamo needs, such as dtype, device, shape, and
stride, to interpret tensor operations and build guards without computing the
real tensor values.

Source: `torch/_dynamo/variables/tensor.py`, `TensorVariable`.
For example, Dynamo represents input `x` with a `TensorVariable` whose proxy
refers to placeholder `%l_x_`. After `x @ w`, the result is another
`TensorVariable`; its proxy refers to the `%matmul` node.

![TensorVariables and their corresponding FX proxies](tensorvariable_proxy_graph.svg)

```python
class TensorVariable(VariableTracker):
    """A torch.Tensor input or an intermediate value in the FX graph"""

    def __init__(self, proxy: torch.fx.Proxy, **kwargs):
        ...
        self.proxy = proxy
```

An FX `Proxy` points to a graph `Node` and its `Tracer`. The node records the
operation kind (`op`), target (`target`), inputs (`args` and `kwargs`), and
optional metadata (`meta`). For `%matmul`, it records `call_function`,
`operator.matmul`, and inputs `%l_x_` and `%l_w_`. The proxy is not the computed
matrix; the tracer uses it to record later operations and their dependencies
without doing the tensor math during tracing.

Source: `torch/fx/proxy.py`, `Proxy`; `torch/fx/node.py`, `Node`.
Context: `Proxy` keeps references to the FX node and tracer it uses to extend
the graph. The node stores the operation and its inputs.

```python
class Proxy:
    def __init__(self, node: Node, tracer=None):
        ...
        self.tracer = tracer
        self.node = node
```

**D3 — Record operations as FX nodes.** `OutputGraph.create_proxy` delegates
to the active tracer, which appends operations to the graph.

Source: `torch/_dynamo/output_graph.py`, `OutputGraph.create_proxy`.
Context: `OutputGraph` owns the graph being assembled for the current traced
frame. `create_proxy` is called when a symbolic tensor operation needs a graph
representation; it forwards the request to the active FX tracer.

```python
class OutputGraph:
    def create_proxy(self, *args, **kwargs):
        return self.current_tracer.create_proxy(*args, **kwargs)
```

For `x @ w`, Dynamo dispatches `operator.matmul` with the two `TensorVariable`
operands from its stack. Each holds a proxy to its input placeholder: `x` holds
`%l_x_`, and `w` holds `%l_w_`. The request to the tracer is:

```text
kind:   "call_function"
target: operator.matmul
args:   (%l_x_, %l_w_)
kwargs: {}
```

The active tracer is Dynamo's `SubgraphTracer`, a subclass of `torch.fx.Tracer`.
It delegates to FX's `TracerBase.create_proxy`, which unwraps the input proxies
into their FX nodes and calls `self.create_node(...)`. Because `self` is still
the `SubgraphTracer`, its override runs first. It calls `TracerBase.create_node`,
which inserts `%matmul` into the graph via `self.graph.create_node(...)`.

FX returns a `Proxy` for `%matmul`, not a computed matrix. Dynamo wraps that
proxy in a `TensorVariable` so the next `+` instruction can use it as an operand.
Fake-tensor propagation determines the result metadata, including its
`[256, 256]` shape, without running a real matrix multiplication.

Source: `torch/_dynamo/utils.py`, `proxy_args_kwargs`;
`torch/_dynamo/variables/tensor.py`, `TensorVariable.as_proxy`;
`torch/_dynamo/output_graph.py`, `SubgraphTracer.create_proxy` and
`SubgraphTracer.create_node`; `torch/fx/proxy.py`, `TracerBase.create_proxy`
and `TracerBase.create_node`; `torch/fx/graph.py`, `Graph.create_node`.
Context: The following excerpts are from the named functions and methods, in
call order. `self` in the FX base methods is the active `SubgraphTracer`.

```python
class TensorVariable:
    def as_proxy(self):
        return self.proxy
```

```python
def proxy_args_kwargs(args, kwargs):
    ...
    proxy_args = tuple(arg.as_proxy() for arg in args)
    proxy_kwargs = {key: arg.as_proxy() for key, arg in kwargs.items()}
    return proxy_args, proxy_kwargs
```

```python
class TracerBase:
    def create_proxy(self, kind, target, args, kwargs, name=None, type_expr=None):
        args_ = self.create_arg(args)
        kwargs_ = self.create_arg(kwargs)
        node = self.create_node(kind, target, args_, kwargs_, name, type_expr)
        proxy = self.proxy(node)
        return proxy
```

```python
class SubgraphTracer(fx.Tracer):
    def create_node(self, op, target, args=None, kwargs=None, name=None, type_expr=None):
        node = super().create_node(op, target, args, kwargs, name, type_expr)
```

```python
class TracerBase:
    def create_node(self, kind, target, args, kwargs, name=None, type_expr=None):
        node = self.graph.create_node(kind, target, args, kwargs, name, type_expr)
```

The tensor-operation dispatch in `BuiltinVariable.call_function` initiates
this request:

Source: `torch/_dynamo/variables/builtin.py`, `BuiltinVariable.call_function`.
Context: `BuiltinVariable.call_function` handles a callable represented by
Dynamo as a built-in or operator. When its arguments include symbolic tensors,
it asks the output graph to record the operation and returns a proxy for the
new result, which it wraps as a Dynamo variable.

```python
class BuiltinVariable:
    def call_function(self, tx, args, kwargs):
        proxy = tx.output.create_proxy(
            "call_function", fn, *proxy_args_kwargs(args, kwargs)
        )
```

**How shapes are propagated.** Dynamo gives each input a FakeTensor: it carries
the input's shape, dtype, device, and stride, but no real tensor data. When an
FX operation is added during bytecode translation, `get_fake_value` looks up
the node's inputs as FakeTensors, then calls `run_node` inside the active fake
mode—before Dynamo handles the next Python instruction. For a `call_function`
node, `run_node` calls its target with those inputs. FakeTensor dispatch then
uses the operator's fake or Meta implementation to calculate output metadata,
not the real CUDA tensor values. This is per-node work, not a later whole-graph
pass. For this example, `x @ w` has shape
`[256, 256]`; adding `b` of shape `[256]` broadcasts it across the rows, so
the sum and ReLU also have shape `[256, 256]`.

Source: `torch/_dynamo/output_graph.py`, `OutputGraph.__init__`;
`torch/_dynamo/variables/builder.py`, `VariableBuilder.wrap_tensor`;
`torch/_dynamo/utils.py`, `get_fake_value` and `run_node`;
`torch/_subclasses/fake_tensor.py`, `FakeTensorMode.__torch_dispatch__` and
`FakeTensorMode._dispatch_impl`.

```python
class OutputGraph:
    def __init__(self, ...):
        shape_env = ShapeEnv(tracked_fakes=self.tracked_fakes, ...)
        fake_mode = FakeTensorMode(shape_env=shape_env)
        self.tracing_context = TracingContext(fake_mode)
```

```python
class VariableBuilder:
    def wrap_tensor(self, value):
        example_value = wrap_to_fake_tensor_and_record(
            value, tx=self.tx, is_tensor=True, source=source
        )
        tensor_proxy = self.tx.output.root_tracer.create_graph_input(
            ..., example_value, source=source
        )
```

```python
def get_fake_value(node, tx, ...):
    args, kwargs = get_fake_values_from_nodes(
        tx, (node.args, node.kwargs), ...
    )
    fake_mode = tx.fake_mode
    with fake_mode, enable_python_dispatcher():
        ret_val = wrap_fake_exception(
            lambda: run_node(tx.output, node, args, kwargs, nnmodule)
        )
    ...
    return ret_val
```

```python
def run_node(tracer, node, args, kwargs, nnmodule):
    if node.op == "call_function":
        return node.target(*args, **kwargs)
    elif node.op == "call_method":
        return getattr(args[0], node.target)(*args[1:], **kwargs)
```

```python
class FakeTensorMode:
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return self.dispatch(func, types, args, kwargs)

    def _dispatch_impl(self, func, types, args, kwargs):
        if not has_meta(func):
            ...
        with in_kernel_invocation_manager(self):
            result = func(*args, **kwargs)
        return self.wrap_meta_outputs_with_default_device_logic(result, func, ...)
```

Both inputs are 2-D, so PyTorch's `matmul` implementation calls `torch.mm`:

Source: `torch/_decomp/decompositions.py`, function `matmul`.

```python
@aten.matmul.default.py_impl(DispatchKey.CompositeImplicitAutograd)
def matmul(tensor1, tensor2, *, is_out=False):
    dim_tensor1 = tensor1.dim()
    dim_tensor2 = tensor2.dim()
    ...
    elif dim_tensor1 == 2 and dim_tensor2 == 2:
        return torch.mm(tensor1, tensor2)
```

Because the operands are FakeTensors, `torch.mm` uses `meta_mm` to determine the
result's metadata instead of multiplying tensor values. `meta_mm` checks that
the inner dimensions match and creates a metadata-only tensor with shape
`(N, P)`, which is `[256, 256]` here. FakeTensorMode wraps it as a FakeTensor
for Dynamo to continue tracing; no CUDA matrix multiplication runs.

Source: `torch/_meta_registrations.py`, function `meta_mm`.

```python
@register_meta(aten.mm)
@out_wrapper(exact_dtype=True)
def meta_mm(a, b, out_dtype: torch.dtype | None = None):
    torch._check(a.dim() == 2, lambda: "a must be 2D")
    torch._check(b.dim() == 2, lambda: "b must be 2D")
    N, M1 = a.shape
    M2, P = b.shape
    torch._check(
        M1 == M2,
        lambda: f"a and b must have same reduction dim, but got [{N}, {M1}] X [{M2}, {P}].",
    )
    if out_dtype is not None:
        torch._check(
            out_dtype == a.dtype
            or (
                out_dtype == torch.float32
                and a.dtype in (torch.float16, torch.bfloat16)
            ),
            lambda: "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs",
        )
    result_dtype = a.dtype if out_dtype is None else out_dtype
    return a.new_empty((N, P), dtype=result_dtype)
```

![Dynamo FX graph showing tensor placeholders, operations, shapes, and data flow](dynamo_fx_graph.svg)

```text
graph():
    %l_x_ : torch.Tensor [num_users=1] = placeholder[target=L_x_]
    %l_w_ : torch.Tensor [num_users=1] = placeholder[target=L_w_]
    %l_b_ : torch.Tensor [num_users=1] = placeholder[target=L_b_]
    %matmul : [num_users=1] = call_function[target=operator.matmul](args = (%l_x_, %l_w_), kwargs = {})
    %add : [num_users=1] = call_function[target=operator.add](args = (%matmul, %l_b_), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.relu](args = (%add,), kwargs = {})
    return (%relu,)
```

This makes the bytecode-to-graph mapping explicit: `BINARY_OP @` creates the
`operator.matmul` node, `BINARY_OP +` creates `operator.add`, and the `CALL`
of `torch.relu` creates the ReLU node. The argument loads supply the
placeholders and node inputs; they do not create extra math nodes. Dynamo
preserves this dependency chain so the backend can compile it later.

For the running inputs, shape propagation gives `%l_x_` and `%l_w_` shape
`[256, 256]`, and `%l_b_` shape `[256]`. The matmul and ReLU results have
shape `[256, 256]`; `operator.add` broadcasts the bias along the 256 rows.
Each node has one user because this example is a straight chain, and the
returned `%relu` is the graph output.

**D4 — How guards work.** A guard is a check that tells Dynamo whether a
cached compiled version is valid for the current call. Collecting guard
assumptions, building the checks, and running them happen at different points:

1. **During tracing:** Dynamo builds the FX graph and collects the assumptions
   it makes along the way. For example, `VariableBuilder.wrap_tensor` records
   a `TENSOR_MATCH` guard for relevant input metadata, and `ShapeEnv` records
   symbolic-shape constraints.
2. **After tracing:** `CheckFunctionManager` turns the collected assumptions
   into executable checks. Dynamo caches the guard manager alongside the
   compiled code. It can also sanity-check the guards against the inputs it
   just traced.
3. **On a later call:** Dynamo checks the guards for cached versions before
   running their compiled code. On a hit, it runs the matching version without
   building another FX graph. If no version matches, it can trace again and
   build a new cache entry.

Typical guards include:

- `TENSOR_MATCH`: tensor metadata such as dtype, device, shape, stride, and
  `requires_grad`.
- `TYPE_MATCH` and `ID_MATCH`: an object's Python type or exact identity.
- `CONSTANT_MATCH` and `EQUALS_MATCH`: a value must stay constant or equal to
  the value seen during tracing.
- `SEQUENCE_LENGTH`: a list or tuple must keep the same length.
- `ShapeEnv` guards: symbolic dimensions must continue to satisfy required
  relationships.
- `GRAD_MODE` and `GLOBAL_STATE`: relevant execution settings must remain
  unchanged.

Source: `torch/_dynamo/variables/builder.py`, `VariableBuilder.wrap_tensor`;
`torch/_dynamo/guards.py`, `GuardBuilder.TENSOR_MATCH` and
`CheckFunctionManager.build_guards`; `torch/fx/experimental/symbolic_shapes.py`,
`ShapeEnv.produce_guards_verbose`.

```python
class VariableBuilder:
    def wrap_tensor(self, value):
        ...
        self.install_guards(
            functools.partial(GuardBuilder.TENSOR_MATCH, value=TensorWeakRef(value))
        )
```

```python
class GuardBuilder:
    def TENSOR_MATCH(self, guard, value=None):
        metadata = output_graph.input_source_to_sizes_strides[guard.originating_source]
        size = convert_to_concrete_values(metadata["size"])
        stride = convert_to_concrete_values(metadata["stride"])
        ...
        guard_manager.add_tensor_match_guard(
            value, size, stride, tensor_name, ...
        )
```

```python
class CheckFunctionManager:
    def build_guards(self, sorted_guards, ...):
        guard_manager = GuardManagerWrapper()
        builder = GuardBuilder(..., guard_manager, ...)
        for guard in sorted_guards:
            guard.create(builder)
        return builder, guard_manager
```

Example: a guard can require `x` to remain a CUDA `float32` tensor of shape
`[256, 256]` and stride `[256, 1]`, with `requires_grad=False`. A later call
that changes one of those properties cannot use that cached version. With
dynamic shapes, `ShapeEnv` can guard on relationships between dimensions
instead of requiring the original concrete sizes.

## Python control flow: `if` and `while`

Dynamo interprets Python jumps as part of D2. If it can resolve a condition
during tracing, it follows that path and records only the operations it visits.
On reuse, D4 checks the inputs that determined the branch or loop count; it
does not rerun the original Python control flow.

The first examples use CPU tensors and a backend that prints the FX graph
Dynamo captured, then runs it without further compiler lowering. The
stage-by-stage trace uses the default Inductor backend. Run the blocks in order.

**Python values: select a branch or unroll a loop.**

```python
import torch

def show_fx(gm, example_inputs):
    print(gm.graph)
    return gm.forward

def choose(x, add):
    if add:
        return x + 1
    return x - 1

def repeat(x, n):
    i = 0
    while i < n:
        x = x + 1
        i += 1
    return x

x = torch.tensor([0])
compiled_choose = torch.compile(choose, backend=show_fx, fullgraph=True)
compiled_choose(x, True)   # One add node.
compiled_choose(x, False)  # A separate graph with one sub node.

compiled_repeat = torch.compile(repeat, backend=show_fx,
                                fullgraph=True, dynamic=False)
compiled_repeat(x, 3)  # Three add nodes, no loop node.
compiled_repeat(x, 2)  # A separate graph with two add nodes.
```

At a conditional jump, Dynamo's `generic_jump` checks the symbolic stack
value. For a known Python value, it can decide whether to jump. The same
mechanism lets Dynamo revisit the `while` body for each iteration; the
example specializes on `n`, so the recorded graph has a fixed number of adds.

**Tensor shapes: guard on the outcome.** A shape test can be resolved using
the example shape even when the size is symbolic. For this example, the first
graph can be reused as long as its shape guards, including `x.shape[0] > 4`,
hold. The comparison itself does not become an FX branch.

```python
def choose_by_shape(x):
    if x.shape[0] > 4:
        return x + 1
    return x - 1

compiled_shape = torch.compile(choose_by_shape, backend=show_fx,
                               fullgraph=True, dynamic=True)
compiled_shape(torch.zeros(6))  # Captures the add branch.
compiled_shape(torch.zeros(8))  # Reuses the add graph; no new FX printout.
compiled_shape(torch.zeros(3))  # Captures the sub branch.
```

**How guards check `if` and `while`.** Run the examples with
`TORCH_LOGS=guards` to see the checks. In the log, `L[...]` refers to a local
variable in the Python frame, such as a function argument.

| Trace | Guard on the cached version | What the graph contains |
| --- | --- | --- |
| `if add:` with `add=True` | `TRUE_MATCH: L['add'] == True` | Only `x + 1` |
| `while i < n:` with `n=3` and `dynamic=False` | `EQUALS_MATCH: L['n'] == 3` | Three adds, no loop |
| `if x.shape[0] > 4:` with size `6` and `dynamic=True` | `LAMBDA_GUARD: 5 <= L['x'].size()[0]` | Only `x + 1` |

For `while`, Dynamo evaluates `i < n` as it traces each iteration. On reuse,
it checks `n == 3` once, not `i < n` three times. For the shape `if`, size
`8` satisfies the same inequality as size `6`, so both can use the add graph.
Passing the control-flow guard is not enough on its own: the other guards
for that cached version, such as dtype and device checks, must also pass.

**Tensor contents: a graph break unless you use structured control flow.**

```python
def choose_by_data(x):
    if x.sum() > 0:
        return x + 1
    return x - 1

def repeat_by_data(x):
    while x.sum() < 3:
        x = x + 1
    return x

for fn in (choose_by_data, repeat_by_data):
    # Try fullgraph first so the default run cannot populate the code cache.
    try:
        torch.compile(fn, backend=show_fx, fullgraph=True)(x)
    except torch._dynamo.exc.Unsupported as exc:
        print(str(exc).splitlines()[0])  # Data-dependent branching.
    torch.compile(fn, backend=show_fx)(x)  # Python handles the jump.
```

Dynamo does not turn a tensor-data predicate such as `x.sum() > 0` into a
cache guard for a plain Python jump. With the default `fullgraph=False`, it
can capture the computation that produces the predicate, but Python decides
where to jump. With `fullgraph=True`, the graph break is an error. To keep
the control flow in the graph, pass the branches or loop functions explicitly:

```python
def choose_in_graph(x):
    return torch.cond(x.sum() > 0, lambda t: t + 1, lambda t: t - 1, (x,))

def repeat_in_graph(x):
    (result,) = torch.while_loop(
        lambda t: t.sum() < 3,
        lambda t: (t + 1,),
        (x,),
    )
    return result

torch.compile(choose_in_graph, backend=show_fx, fullgraph=True)(x)
torch.compile(repeat_in_graph, backend=show_fx, fullgraph=True)(x)
```

The first FX graph has a `torch.ops.higher_order.cond` node with two branch
subgraphs. The second has a `torch.ops.higher_order.while_loop` node with a
condition subgraph and a body subgraph. Dynamo captures both subgraphs without
unrolling the loop or choosing the iteration count.

Relevant symbols: `generic_jump`, `InstructionTranslatorBase.jump`,
`torch.cond`, and `torch.while_loop`.

### `torch.while_loop` at each stage

**Use `torch.while_loop` when the graph needs to own a data-dependent loop.**
If your program runs in Python and you only want to optimize each iteration,
keep the native `while` and compile its body (and optionally its condition)
separately. Use `torch.while_loop` when you need `torch.compile(fullgraph=True)`
or `torch.export` to capture the stopping rule and update together without
knowing the trip count. A deployment backend that supports the loop can then
run it without the original Python function.

This CUDA example carries a 1,024-element tensor. The condition tests its sum;
the body adds `1` to every element and returns the next state.

```python
import torch


def gpu_loop(x):
    return torch.while_loop(lambda t: t.sum() < 3072, lambda t: (t + 1,), (x,))[0]


compiled_loop = torch.compile(gpu_loop, fullgraph=True, dynamic=False)
for value in (0.0, 2.0, 4.0):
    x = torch.full((1024,), value, dtype=torch.float32, device="cuda")
    print(f"{value:g} -> {compiled_loop(x)[0].item():g}")
```

These excerpts are from one run on an RTX 3060 Laptop GPU with PyTorch
`2.14.1+cu130` and Triton `3.8.0`. Stage 3 links to the original intermediate
files. The printed excerpts omit log prefixes, cleanup assignments, and
unrelated lines; the explanatory comments are added here.
To reproduce the excerpts, set `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1` and
`TORCH_LOGS=graph_code,aot_graphs,ir_pre_fusion,ir_post_fusion,output_code`
before running the example.

**1. Dynamo FX (`graph_code`): one loop node with two subgraphs.**

```text
cond_fn_0 = self.cond_fn_0
body_fn_0 = self.body_fn_0
# (l_x_,) is the initial state; () means there are no extra inputs.
while_loop = torch.ops.higher_order.while_loop(cond_fn_0, body_fn_0, (l_x_,), ())
getitem: "f32[1024][1]cuda:0" = while_loop[0]
return (getitem,)

class cond_fn_0(torch.nn.Module):
    def forward(self, child: "f32[1024][1]cuda:0"):
        sum_1: "f32[][]cuda:0" = child.sum()
        lt: "b8[][]cuda:0" = sum_1 < 3072
        return lt  # A scalar Boolean, evaluated at runtime.

class body_fn_0(torch.nn.Module):
    def forward(self, child_1: "f32[1024][1]cuda:0"):
        child: "f32[1024][1]cuda:0" = child_1 + 1
        return (child,)  # The next state tuple.
```

Dynamo traces each subgraph without unrolling the loop. `while_loop[0]`
selects the first tensor in the **final state tuple**, not the result of the
first iteration.

**2. AOTAutograd (`aot_graphs`): same loop, ATen ops inside.**

```text
while_loop = torch.ops.higher_order.while_loop(while_loop_cond_graph_0, while_loop_body_graph_0, (arg0_1,), ())
...
class while_loop_cond_graph_0(torch.nn.Module):
    def forward(self, arg0_1: "f32[1024][1]cuda:0"):
        # The condition is now expressed as ATen operations.
        sum_1: "f32[][]cuda:0" = torch.ops.aten.sum.default(arg0_1)
        lt: "b8[][]cuda:0" = torch.ops.aten.lt.Scalar(sum_1, 3072)
        return lt

class while_loop_body_graph_0(torch.nn.Module):
    def forward(self, arg0_1: "f32[1024][1]cuda:0"):
        add: "f32[1024][1]cuda:0" = torch.ops.aten.add.Tensor(arg0_1, 1)
        return (add,)
```

**3. Inductor lowering (`ir_pre_fusion.txt`): loop and output selection.**

Read the outer graph first. It describes the entire loop; the condition and
body files describe what happens during one check or update.

1. **[Outer graph](while_loop_trace/outer/ir_pre_fusion.txt): run the loop, then return its result.**
   `op0` (`WhileLoop`) starts with the input tensor and produces the final
   state tuple, `buf0`. `op1` (`MultiOutput`) selects element `0` from that
   tuple, just like `while_loop[0]` in FX. That tensor is `buf1`, the returned
   1,024-element `float32` CUDA tensor. `StarDep(name='buf0', ...)` just means
   the selection depends on the loop finishing; it is not an error.
2. **[Condition subgraph](while_loop_trace/condition/ir_pre_fusion.txt): decide whether to run the body.**
   `while_loop_cond_graph_0_op0` sums the current tensor. The next node,
   `while_loop_cond_graph_0_op1`, compares that sum with `3072` and returns
   a scalar Boolean. These are separate nodes before fusion.
3. **[Body subgraph](while_loop_trace/body/ir_pre_fusion.txt): update the state.**
   `while_loop_body_graph_0_op0` adds `1` to each element. The result becomes
   the input to the next condition check.

The `op0` and `op1` suffixes are local to each graph: the condition's `op0`
computes a sum, while the outer graph's `op0` represents the whole loop.

With `TORCH_COMPILE_DEBUG=1`, this PyTorch build writes all three dumps to the
same `ir_pre_fusion.txt` path, leaving only the body at the end of the run.
Each linked file is an unmodified copy saved immediately after Inductor wrote it.

**4. Scheduling (`ir_post_fusion`): fuse within the condition, not across the loop.**

```text
# The outer loop and output selection are still separate nodes.
op0: ExternKernelSchedulerNode(WhileLoop)
op1: ExternKernelSchedulerNode(MultiOutput)

# The sum and comparison fuse into one condition node.
while_loop_cond_graph_0_op0_while_loop_cond_graph_0_op1: FusedSchedulerNode(SchedulerNode,SchedulerNode)
# The body is still a separate node.
while_loop_body_graph_0_op0: SchedulerNode(ComputedBuffer)
```

**5. Code generation (`output_code`): two Triton kernels, one host loop.**

```python
def while_loop_cond_graph_0(args):
    ...
    with torch.cuda._DeviceGuard(0):
        ...
        # The fused reduction and comparison write a scalar CUDA Boolean.
        while_loop_cond_graph_0_buf1 = empty_strided_cuda((), (), torch.bool)
        ...
        triton_per_fused_lt_sum_0.run(while_loop_cond_graph_0_arg0_1, while_loop_cond_graph_0_buf1, 1, 1024, stream=raw_stream0)
    return (while_loop_cond_graph_0_buf1, )


def while_loop_body_graph_0(args):
    ...
    with torch.cuda._DeviceGuard(0):
        ...
        # The pointwise kernel writes the next carried tensor.
        triton_poi_fused_add_1.run(while_loop_body_graph_0_arg0_1, while_loop_body_graph_0_buf0, 1024, stream=raw_stream0)
    return (while_loop_body_graph_0_buf0, )


# Inside the generated Runner class:
def call(self, args):
    ...
    with torch.cuda._DeviceGuard(0):
        ...
        buf0[0] = arg0_1
        while_loop_cond_graph_0_args = [buf0[0],]
        (buf0_cond_result,) = while_loop_cond_graph_0(while_loop_cond_graph_0_args)
        should_loop = buf0_cond_result  # Still a CUDA tensor; no readback here.
        if not should_loop:
            buf0[0] = arg0_1.clone()  # If the first test is false, skip the body.
        while should_loop:
            # Replace the state with the body output, then launch the condition again.
            while_loop_body_graph_0_args = [buf0[0],]
            (buf0[0],) = while_loop_body_graph_0(while_loop_body_graph_0_args)
            while_loop_cond_graph_0_args = [buf0[0],]
            (buf0_cond_result,) = while_loop_cond_graph_0(while_loop_cond_graph_0_args)
            should_loop = buf0_cond_result
        ...
        buf1 = buf0[0]
        ...
    return (buf1, )
```

**6. Runtime: same compiled loop, different trip counts.**

```text
0 -> 3  # Three body launches.
2 -> 3  # One body launch.
4 -> 4  # The first condition is false; no body launch.
```

**One graph is not one GPU kernel.** Python's `if not should_loop` and
`while should_loop` in the generated wrapper read the CUDA Boolean on the
host. The `sum` and comparison fuse, but that does not remove the wait for
the predicate or move the outer loop onto the GPU.
