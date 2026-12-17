# 3. Inductor: ATen Operations to Loop-Level IR


**Running example context.** Each stage follows
`matmul_bias_relu(x, w, b) = torch.relu(x @ w + b)`, with CUDA float32
inputs `x` and `w` shaped 256 × 256 and a length-256 bias `b`.


<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 190" role="img" aria-label="Inductor lowering: ATen graph, node dispatch, loop-level IR, scheduler" font-family="Inter,Segoe UI,sans-serif">
  <rect width="1120" height="190" rx="16" fill="#fff7ed"/>
  <text x="28" y="30" font-size="18" font-weight="700" fill="#0f172a">3 · Inductor — lower operators into loop and buffer IR</text>
  <g font-size="13" text-anchor="middle">
    <rect x="24" y="58" width="240" height="78" rx="10" fill="white" stroke="#fb923c"/><text x="144" y="83" font-weight="700" fill="#c2410c">I1 · Compile entry</text><text x="144" y="108" fill="#334155">compile_fx</text>
    <rect x="304" y="58" width="240" height="78" rx="10" fill="white" stroke="#fb923c"/><text x="424" y="83" font-weight="700" fill="#c2410c">I2 · Visit node</text><text x="424" y="108" fill="#334155">GraphLowering.run_node</text>
    <rect x="584" y="58" width="240" height="78" rx="10" fill="white" stroke="#fb923c"/><text x="704" y="83" font-weight="700" fill="#c2410c">I3 · Apply lowering</text><text x="704" y="108" fill="#334155">operator → loop IR</text>
    <rect x="864" y="58" width="232" height="78" rx="10" fill="white" stroke="#fb923c"/><text x="980" y="83" font-weight="700" fill="#c2410c">Next</text><text x="980" y="108" fill="#334155">buffers and dependencies</text>
  </g>
  <g stroke="#64748b" stroke-width="2"><path d="M266 97h30m-7-6 7 6-7 6M546 97h30m-7-6 7 6-7 6M826 97h30m-7-6 7 6-7 6"/></g>
  <text x="28" y="166" font-size="12" fill="#334155">Input: ATen FX nodes</text><text x="1092" y="166" text-anchor="end" font-size="12" fill="#334155">Output: Inductor IR, not yet GPU launches</text>
</svg>

**I1 — Start compilation.** `compile_fx` is the backend entry that connects
the AOT graph to Inductor's graph compilation.

Source: `torch/_inductor/compile_fx.py`, `compile_fx`.
Context: AOTAutograd calls `compile_fx` as the configured Inductor compiler
for a captured FX graph. This entry point sets up Inductor's forward, backward,
and inference compiler callbacks before returning the compiled callable.

```python
return aot_autograd(
    fw_compiler=fw_compiler,
    bw_compiler=bw_compiler,
    inference_compiler=inference_compiler,
    ...
)(model_, example_inputs_)
```
Example: Inductor receives the ATen graph and sample inputs whose matrix
shapes are `256 × 256`; these let it infer output shapes and choose layouts.

**I2 — Visit each graph node.** `GraphLowering.run_node` looks up the lowering
for the node's target, with a fallback route for unsupported or specially
handled operations.

Source: `torch/_inductor/graph.py`, `GraphLowering.run_node`.
Context: `GraphLowering.run_node` is invoked as Inductor walks nodes in the
ATen FX graph. For each node it resolves the target's lowering rule, or uses
the fallback branch when the node metadata requires that route.

```python
if "should_fallback" in n.meta:
    out = fallback_handler(target, add_to_fallback_set=False)(*args, **kwargs)
else:
    out = lowerings[target](*args, **kwargs)
```

Example: as it visits the graph, Inductor sees one node for `aten.mm`, one for
`aten.add`, and one for `aten.relu`. Each target is looked up separately.

**I3 — Replace operators with loop-level IR.** For matrix multiplication,
the registered `tuned_mm` lowering can build a dot reduction when native
matmul is enabled.

Source: `torch/_inductor/kernel/mm.py`, `tuned_mm`.
Context: `tuned_mm` is the lowering registered for matrix multiplication.
Inductor calls it when visiting `aten.mm`; it selects an implementation based
on configuration and input properties. This excerpt is the native-dot route.

```python
if use_native_matmul(mat1, mat2):
    mat1 = lowerings[aten.unsqueeze](mat1, -1)
    mat2 = lowerings[aten.unsqueeze](mat2, 0)
    ...
    mul_pointwise = make_pointwise(ops.dot)(*args)
    dot_reduction = make_reduction("dot")(mul_pointwise, 1)
    return dot_reduction
```

Example: `aten.mm(x, w)` produces a reduction over 256 values of `k` for each
output coordinate `(i, j)`. The following add broadcasts `b[j]`; ReLU applies
`max(value, 0)`. Inductor represents these as buffers and pointwise/reduction
operations rather than immediately launching three kernels.

The transformation can be read one output element at a time:

```text
aten.mm:       acc[i, j] = sum(k=0..255, x[i, k] * w[k, j])
aten.add:      biased[i, j] = acc[i, j] + b[j]
aten.relu:     out[i, j] = max(biased[i, j], 0)
```
