# 5. Code Generation: Triton Kernel and Host Wrapper


**Running example context.** Each stage follows
`matmul_bias_relu(x, w, b) = torch.relu(x @ w + b)`, with CUDA float32
inputs `x` and `w` shaped 256 × 256 and a length-256 bias `b`.


<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 190" role="img" aria-label="Code generation: scheduled group, Triton kernel, wrapper, launch call" font-family="Inter,Segoe UI,sans-serif">
  <rect width="1120" height="190" rx="16" fill="#fdf2f8"/>
  <text x="28" y="30" font-size="18" font-weight="700" fill="#0f172a">5 · Code generation — emit GPU work and its host call</text>
  <g font-size="13" text-anchor="middle">
    <rect x="24" y="58" width="240" height="78" rx="10" fill="white" stroke="#f472b6"/><text x="144" y="83" font-weight="700" fill="#be185d">C1 · Scheduled group</text><text x="144" y="108" fill="#334155">SIMDScheduling</text>
    <rect x="304" y="58" width="240" height="78" rx="10" fill="white" stroke="#f472b6"/><text x="424" y="83" font-weight="700" fill="#be185d">C2 · Device kernel</text><text x="424" y="108" fill="#334155">TritonKernel / tl.dot</text>
    <rect x="584" y="58" width="240" height="78" rx="10" fill="white" stroke="#f472b6"/><text x="704" y="83" font-weight="700" fill="#be185d">C3 · Host wrapper</text><text x="704" y="108" fill="#334155">buffers and arguments</text>
    <rect x="864" y="58" width="232" height="78" rx="10" fill="white" stroke="#f472b6"/><text x="980" y="83" font-weight="700" fill="#be185d">C4 · Kernel call</text><text x="980" y="108" fill="#334155">current CUDA stream</text>
  </g>
  <g stroke="#64748b" stroke-width="2"><path d="M266 97h30m-7-6 7 6-7 6M546 97h30m-7-6 7 6-7 6M826 97h30m-7-6 7 6-7 6"/></g>
  <text x="28" y="166" font-size="12" fill="#334155">Input: scheduled operations</text><text x="1092" y="166" text-anchor="end" font-size="12" fill="#334155">Output: callable kernel plus launch setup</text>
</svg>

**C1 — Hand scheduled work to code generation.** The SIMD scheduler filters
removed operations and passes the remaining group to the backend's code
generator.

Source: `torch/_inductor/codegen/simd.py`, `SIMDScheduling.codegen_node`.
Context: `SIMDScheduling.codegen_node` is called for scheduled work during
kernel generation. It removes operations already handled elsewhere, then
passes the remaining nodes to the selected backend's code generator.

```python
nodes = [
    node for node in node.get_nodes()
    if node.get_name() not in self.scheduler.removed_ops
]
...
return self._codegen_nodes(nodes, coalesce_analysis)
```

Example: the fused matmul-and-epilogue group is presented as one unit, rather
than asking code generation to create a separate launch for every original
operator.

**C2 — Emit the device kernel.** `TritonKernel.codegen_kernel` writes a JIT
function around the generated kernel body. Inductor's Triton override turns
its dot operation into Triton's `tl.dot`.

Source: `torch/_inductor/codegen/triton.py`, `TritonKernel.codegen_kernel`
and `TritonOverrides.dot`.
Context: `TritonKernel.codegen_kernel` emits the Triton function for a
scheduled kernel. When that generated body contains Inductor's dot operation,
`TritonOverrides.dot` renders it as Triton's `tl.dot` call shown here.

```python
return f'tl.dot({a}, {b}, input_precision="{input_precision}")'
```

Example — schematic kernel logic for one tile of the output:

```text
accumulator = 0
for each tile along k:
    accumulator = tl.dot(x_tile, w_tile, accumulator)
value = tl.maximum(accumulator + bias_tile, 0)
store value to the valid output positions
```

The real generated kernel also computes tile indices and masks so edge tiles
do not read or write outside the `256 × 256` tensors. The formula for one
output element is `out[i, j] = max(sum_k(x[i, k] * w[k, j]) + b[j], 0)`.

**C3 — Prepare the host-side call.** `PythonWrapperCodegen` arranges the
kernel arguments and obtains the active CUDA stream.

Source: `torch/_inductor/codegen/wrapper.py`,
`PythonWrapperCodegen._generate_kernel_call_helper`.
Context: `PythonWrapperCodegen._generate_kernel_call_helper` runs while
Inductor writes the Python host wrapper. It converts logical arguments into
the call format and records which CUDA stream the generated kernel should use.

```python
call_args_str = self.prepare_triton_kernel_call(call_args)
call_args_str = ", ".join(call_args_str)
stream_name = PythonWrapperCodegen.write_get_raw_stream(
    self, device.index, graph_name
)
```

Example: the wrapper supplies pointers to `x`, `w`, `b`, and the output
buffer, together with compile-time tile parameters and the selected stream.

**C4 — Launch the generated function.** The wrapper writes a `.run(...)` call
that passes the prepared arguments and stream to Triton's runtime.

Source: `torch/_inductor/codegen/wrapper.py`,
`PythonWrapperCodegen._generate_kernel_call_helper`.
Context: In the same wrapper-generation helper, this line writes the actual
launch statement into the generated Python code. It is not executed during
code generation; the resulting wrapper executes it when the compiled function
is later called.

```python
self.writeline(f"{kernel_name}.run({call_args_str}, stream={stream_name})")
```

Example: the launch grid covers all output tiles in the `256 × 256` result.
The wrapper returns the output tensor while CUDA work is queued on the
current stream.
