# 2. AOTAutograd: Capture an ATen Graph


**Running example context.** Each stage follows
`matmul_bias_relu(x, w, b) = torch.relu(x @ w + b)`, with CUDA float32
inputs `x` and `w` shaped 256 × 256 and a length-256 bias `b`.


<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 190" role="img" aria-label="AOTAutograd: prepare inputs, capture graph, choose inference or training, compile" font-family="Inter,Segoe UI,sans-serif">
  <rect width="1120" height="190" rx="16" fill="#ecfdf5"/>
  <text x="28" y="30" font-size="18" font-weight="700" fill="#0f172a">2 · AOTAutograd — normalize and capture the graph</text>
  <g font-size="13" text-anchor="middle">
    <rect x="24" y="58" width="240" height="78" rx="10" fill="white" stroke="#34d399"/><text x="144" y="83" font-weight="700" fill="#047857">A1 · Prepare inputs</text><text x="144" y="108" fill="#334155">Explicit, flattened values</text>
    <rect x="304" y="58" width="240" height="78" rx="10" fill="white" stroke="#34d399"/><text x="424" y="83" font-weight="700" fill="#047857">A2 · Capture</text><text x="424" y="108" fill="#334155">ATen FX graph</text>
    <rect x="584" y="58" width="240" height="78" rx="10" fill="white" stroke="#34d399"/><text x="704" y="83" font-weight="700" fill="#047857">A3 · Select path</text><text x="704" y="108" fill="#334155">Inference or autograd</text>
    <rect x="864" y="58" width="232" height="78" rx="10" fill="white" stroke="#34d399"/><text x="980" y="83" font-weight="700" fill="#047857">A4 · Compile</text><text x="980" y="108" fill="#334155">Send graph to backend</text>
  </g>
  <g stroke="#64748b" stroke-width="2"><path d="M266 97h30m-7-6 7 6-7 6M546 97h30m-7-6 7 6-7 6M826 97h30m-7-6 7 6-7 6"/></g>
  <text x="28" y="166" font-size="12" fill="#334155">Input: Dynamo graph and sample metadata</text><text x="1092" y="166" text-anchor="end" font-size="12" fill="#334155">Output: functional ATen graph for Inductor</text>
</svg>

**A1 — Prepare explicit inputs.** Module parameters and buffers can be
flattened into graph inputs, and functionalization helps represent mutations
in a compiler-friendly way.

Source: `torch/_functorch/aot_autograd.py`,
`prepare_aot_module_simplified`; functionalization is handled by
`torch/_functorch/_aot_autograd/graph_capture_wrappers.py`.
Context: `prepare_aot_module_simplified` prepares module state and call
arguments before AOT graph capture. This assignment assembles the flat input
list: parameters and buffers first, followed by the user's arguments.

```python
full_args = [*params_flat, *buffers_flat, *args]
```

Example: this running function has no module parameters or buffers, so its
explicit values are just `(x, w, b)`. There is no in-place update to preserve;
the visible operation sequence stays matmul, add, and ReLU.

**A2 — Capture the graph.** `aot_module_simplified` coordinates graph capture
and then passes the captured result to the next AOT stage.

Source: `torch/_functorch/aot_autograd.py`, `aot_module_simplified`.
Context: `aot_module_simplified` is the AOT entry point for this compiled
module call. It coordinates capture and compilation; the excerpt shows the
handoff from the captured graph to the next stage.

```python
aot_graph_capture = aot_stage1_graph_capture(aot_state, functional_call)
compiled_fn, _ = aot_stage2_compile(
    aot_state, aot_graph_capture, partition_fn,
    fw_compiler, bw_compiler, inference_compiler
)
```

Captured AOT forward graph — AOTAutograd turns the Dynamo-level Python
operators into explicit ATen operators. For this function, the graph is:

```text
graph():
    %arg0_1 : [num_users=1] = placeholder[target=arg0_1]
    %arg1_1 : [num_users=1] = placeholder[target=arg1_1]
    %arg2_1 : [num_users=1] = placeholder[target=arg2_1]
    %mm : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%arg0_1, %arg1_1), kwargs = {})
    %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mm, %arg2_1), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add,), kwargs = {})
    return (%relu,)
```

The mapping is `operator.matmul` → `aten.mm`, `operator.add` →
`aten.add.Tensor`, and `torch.relu` → `aten.relu.default`. The sample shapes
tell capture that `mm` returns `256 × 256` and that the length-256 bias
broadcasts over rows; capture does not need to calculate the output values.

**A3 — Choose inference or training.** AOTAutograd checks whether backward
computation is needed and selects the corresponding graph path.

Source: `torch/_functorch/_aot_autograd/graph_compile.py`,
`aot_stage2_compile`.
Context: `aot_stage2_compile` runs after graph capture. It checks whether the
call needs autograd and routes the captured graph to either the training path
or the forward-only inference path.

```python
if aot_state.needs_autograd and not aot_state.aot_config.pre_dispatch:
    return aot_stage2_autograd(aot_state, aot_graph_capture)
else:
    return aot_stage2_inference(aot_state, aot_graph_capture)
```

Example: `x`, `w`, and `b` were created without `requires_grad=True`, so this
call needs only a forward graph. If gradients were requested, AOTAutograd
could capture and partition forward and backward work instead.

**A4 — Send the selected graph to the compiler.** The inference path hands
its forward graph and example inputs to the configured compiler, Inductor.

Source: `torch/_functorch/_aot_autograd/graph_compile.py`,
`aot_stage2_inference`.
Context: `aot_stage2_inference` handles the forward-only branch selected above.
It packages the forward graph and its example inputs for the configured
compiler, which is Inductor in this running example.

```python
compiled_fw = _aot_stage2b_inference_compile(
    fw_module, updated_flat_args, maybe_subclass_meta,
    fw_metadata, aot_config
)
```

Example: the forward graph with `aten.mm`, `aten.add`, and `aten.relu` becomes
Inductor's input. These ATen operations are more explicit and standardized
than the original Python expression.
