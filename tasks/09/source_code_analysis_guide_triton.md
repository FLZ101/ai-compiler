# 6. Triton: Specialize, Compile, and Launch


**Running example context.** Each stage follows
`matmul_bias_relu(x, w, b) = torch.relu(x @ w + b)`, with CUDA float32
inputs `x` and `w` shaped 256 × 256 and a length-256 bias `b`.


<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 190" role="img" aria-label="Triton: bind arguments, check cache, compile target code, launch kernel" font-family="Inter,Segoe UI,sans-serif">
  <rect width="1120" height="190" rx="16" fill="#ecfeff"/>
  <text x="28" y="30" font-size="18" font-weight="700" fill="#0f172a">6 · Triton — specialize, compile, cache, and launch</text>
  <g font-size="13" text-anchor="middle">
    <rect x="24" y="58" width="240" height="78" rx="10" fill="white" stroke="#22d3ee"/><text x="144" y="83" font-weight="700" fill="#0e7490">T1 · Bind inputs</text><text x="144" y="108" fill="#334155">types and constants</text>
    <rect x="304" y="58" width="240" height="78" rx="10" fill="white" stroke="#22d3ee"/><text x="424" y="83" font-weight="700" fill="#0e7490">T2 · Check cache</text><text x="424" y="108" fill="#334155">specialization key</text>
    <rect x="584" y="58" width="240" height="78" rx="10" fill="white" stroke="#22d3ee"/><text x="704" y="83" font-weight="700" fill="#0e7490">T3 · Compile if needed</text><text x="704" y="108" fill="#334155">backend target stages</text>
    <rect x="864" y="58" width="232" height="78" rx="10" fill="white" stroke="#22d3ee"/><text x="980" y="83" font-weight="700" fill="#0e7490">T4 · Launch</text><text x="980" y="108" fill="#334155">grid and stream</text>
  </g>
  <g stroke="#64748b" stroke-width="2"><path d="M266 97h30m-7-6 7 6-7 6M546 97h30m-7-6 7 6-7 6M826 97h30m-7-6 7 6-7 6"/></g>
  <text x="28" y="166" font-size="12" fill="#334155">Input: generated Triton JIT function and arguments</text><text x="1092" y="166" text-anchor="end" font-size="12" fill="#334155">Output: GPU work enqueued on the stream</text>
</svg>

**T1 — Bind arguments and specialization details.** `JITFunction.run`
selects the device and stream and binds runtime values, compile-time
constants, and options.

Source: `triton/runtime/jit.py`, `JITFunction.run`.
Context: Inductor's generated wrapper calls the Triton JIT function, entering
`JITFunction.run`. This part binds the supplied runtime arguments and compile-
time options, then forms a key identifying the requested specialization.

```python
bound_args, specialization, options = binder(*args, **kwargs)
key = compute_cache_key(kernel_key_cache, specialization, options)
```

Example: the generated function receives CUDA pointers for the input and
output tensors plus tile sizes. Their types, the target GPU, and compile-time
tile values contribute to the specialization.

**T2 — Reuse or compile.** Triton looks up the key in its kernel cache and
compiles only if there is no matching entry.

Source: `triton/runtime/jit.py`, `JITFunction.run`.
Context: Still inside `JITFunction.run`, Triton checks its cache after the key
has been formed. A hit reuses the compiled kernel; a miss enters the compile
path shown in the conditional.

```python
kernel = kernel_cache.get(key, None)
if kernel is None:
    kernel = self._do_compile(
        key, signature, device, constexprs, options, attrs, warmup
    )
```

Example: the first time this JIT function is called for a particular target
and specialization, it needs a compiled kernel. A later call that reaches the
same JIT function with the same specialization can reuse that kernel; changed
types or compile-time options may require another one.

**T3 — Compile through the target backend.** `triton.compiler.compile` asks
the active backend to register its stages and applies them in order.

Source: `triton/compiler/compiler.py`, `compile`.
Context: `compile` is reached from Triton's JIT runtime on a cache miss. It
asks the active device backend to define the compiler pipeline, then runs its
registered stages in order on the Triton function.

```python
backend.add_stages(stages, options, src.language)
...
for ext, compile_ir in list(stages.items())[first_stage:]:
    next_module = compile_ir(module, metadata)
```

Example: for an NVIDIA GPU, the pipeline lowers the Triton function through
Triton IR and GPU-specific representations, then LLVM/NVPTX and PTX, before
producing a device binary. The exact stages depend on the target and Triton
version.

**T4 — Launch the compiled kernel.** `JITFunction.run` passes the compiled
function, grid, stream, and bound arguments to the runtime launch path.

Source: `triton/runtime/jit.py`, `JITFunction.run`.
Context: After compilation or cache lookup, `JITFunction.run` reaches the
launch call. It passes the selected grid, CUDA stream, compiled function,
metadata, and bound tensor arguments to Triton's runtime launcher.

```python
kernel.run(
    grid_0, grid_1, grid_2, stream, kernel.function,
    kernel.packed_metadata, launch_metadata, ..., *bound_args.values()
)
```

Example: Triton launches enough program instances to cover every output tile.
The GPU computes `out`; the launch is asynchronous, so the explicit
`torch.cuda.synchronize()` in the running example waits for it to finish.
