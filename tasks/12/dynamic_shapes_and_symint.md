# Task 12: Dynamic Shapes, `ShapeEnv`, `SymInt`, Recompilation Limits & Guard Diagnostics

Variable sequence lengths in LLM prefill/decode, ragged batches, and variable image resolutions quickly expose naive static compilation: if every batch length triggers a multi-second Triton/Inductor compile, `torch.compile` becomes **slower** than eager mode and eventually hits `torch._dynamo.config.recompile_limit`.

```mermaid
flowchart LR
  Input["Input x: shape=(B, S, D)"] --> Mark["mark_dynamic(x, 1) / dynamic=True"]
  Mark --> Sym["ShapeEnv allocates SymInt s0 (2 <= s0 <= inf)"]
  Sym --> FX["FX Graph carries SymInt nodes (sym_size.int)"]
  FX --> Codegen["Parametric Triton Kernel (xnumel = B * s0)"]
  Sym --> Guards["C++ Guard Manager checks 0/1 specialization & stride rules"]
```

## 1. Static Specialization vs `ShapeEnv` & `SymInt`

- **Default (`dynamic=None`)**: Call 1 specializes on concrete dimensions (e.g., `S = 128`). If Call 2 arrives with `S = 192`, Dynamo detects the shape change, **automatically promotes** that dimension to a symbolic integer (`SymInt` backed by `sympy.Symbol("s0")` inside `ShapeEnv`), and recompiles once.
- **`dynamic=True`**: Symbolizes all dimensions immediately on Call 1—useful for testing, though over-symbolizing fixed hidden dimensions (`D = 4096`) disables alignment/vectorization assumptions (`D % 16 == 0`) and forces cuBLAS/Triton into generic fallback paths!
- **`torch._dynamo.mark_dynamic(tensor, dim, min=..., max=...)`**: Production best practice. Keeps `D` static (preserving `tl.multiple_of` 128-bit vectorized loads and Tensor Core tiles) while making batch `B` or sequence length `S` symbolic.

## 2. The `0/1` Specialization Rule

Why does `ShapeEnv` guard `s0 >= 2` by default?
- Dimensions of size `1` trigger **broadcasting** (`stride == 0` semantics), and size `0` produces **empty tensors** that skip kernel launches.
- Therefore, an unguarded `SymInt` represents integers in $[2, \infty)$. Passing `S = 1` (single-token decode) vs `S > 1` (prefill) legitimately compiles two distinct kernels unless configured otherwise.

## 3. Guard Failure & Recompilation Diagnostics

- **Python scalar / config thrashing**: Passing changing Python floats/ints (`scale=0.1`, `scale=0.2`) or changing flags specializes constants into the graph unless wrapped as 0-D tensors or marked dynamic.
- **`recompile_limit` (`cache_size_limit`)**: Defaults to 8 specializations per frame; exceeding it falls back to eager (or raises `FailOnRecompileLimitHit` when `error_on_recompile=True`).
- **Diagnostic tools**:
  - `torch._dynamo.utils.counters["frames"]` and `TORCH_LOGS="recompiles,dynamic,guards"` pinpoint the exact guard expression failing at runtime.

## Run

```bash
make run SCRIPT=tasks/12/dynamic_shapes_and_symint.py
make run SCRIPT=tasks/12/exercise.py
make run SCRIPT=tasks/12/exercise.py -- --check-solution
```
