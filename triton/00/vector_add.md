# Task 00: SPMD Execution Model & 1D Vector Add

## 1. CUDA SIMT vs Triton SPMD

In CUDA C++, you write a **scalar thread** body (`SIMT`) and explicitly map `blockIdx.x * blockDim.x + threadIdx.x` to one element (or a loop of elements):

```cuda
__global__ void vec_add(const float* x, const float* y, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = x[idx] + y[idx];
}
```

In Triton, you write a **tile program** (`SPMD` — Single Program, Multiple Data) where each program instance operates on **blocked tensors (tiles)** rather than scalars:

```python
@triton.jit
def vec_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                        # scalar int32: CTA index along grid dim 0
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) # 1D tile: int32[BLOCK_SIZE]
    mask = offs < n_elements                           # 1D tile: int1[BLOCK_SIZE]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)    # 1D tile: fp32[BLOCK_SIZE]
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)    # 1D tile: fp32[BLOCK_SIZE]
    tl.store(out_ptr + offs, x + y, mask=mask)
```

### What you specify vs what the Triton compiler decides

| Concern | Author specifies in Triton | Compiler lowers automatically |
| --- | --- | --- |
| Inter-CTA partitioning | Launch grid `(num_programs_x, ...)` + `tl.program_id(axis)` | Maps 1 program instance -> 1 CUDA CTA (thread block; or CTA cluster on SM90+) |
| Intra-CTA thread mapping | Tile shape `BLOCK_SIZE` (power of 2) | Distributes `BLOCK_SIZE` across `num_warps * 32` threads (`#ttg.blocked`) |
| Memory vectorization | Contiguous pointer vector `x_ptr + offs` | Emits 128-bit `ld.global.v4.b32` (`LDG.E.128`) when aligned & contiguous |
| Tail predication | `mask = offs < n_elements` | Emits per-lane PTX predicate registers `@%p0 ld.global...` |

## 2. Essential Primitives in Task 00

1. **`@triton.jit`**: Parses the Python AST of the function (the function must live in a `.py` file so `inspect.getsourcelines` succeeds). Python code inside `@triton.jit` is **not** executed by CPython at launch time; it is traced into Triton IR (`TTIR`).
2. **`tl.program_id(axis)` & `tl.num_programs(axis)`**: Equivalent to CUDA's `blockIdx.{x,y,z}` and `gridDim.{x,y,z}` (`axis` in `{0, 1, 2}`). There is **no** `threadIdx` in Triton.
3. **`tl.constexpr`**: Marks a parameter as a **compile-time constant**. Every tile shape (`tl.arange(0, BLOCK_SIZE)`, `tl.zeros((BLOCK_M, BLOCK_N), ...)`) must depend only on `tl.constexpr` values, and all tile dimensions must be powers of two. Changing a `tl.constexpr` value compiles a distinct specialized GPU binary.
4. **Pointer Arithmetic**: Passing a `torch.Tensor` to a Triton kernel automatically extracts its base device pointer (`tensor.data_ptr()`) with element type matching `tensor.dtype`. Adding an integer tensor `offs` to scalar pointer `x_ptr` broadcasts `x_ptr` and produces a **tensor of pointers** (`tensor<BLOCK_SIZE x !tt.ptr<f32>>`), scaled by `sizeof(dtype)` just like C pointer arithmetic.
5. **Boundary Masking (`mask` & `other`)**: When `n_elements` is not a multiple of `BLOCK_SIZE`, the final program's `offs` exceed `n_elements - 1`. Without `mask=offs < n_elements`, those lanes read/write out-of-bounds GPU memory (illegal memory access or silent corruption). On `tl.load`, masked-off lanes receive `other` (default `0`, or `-float("inf")` for max-reductions) in registers without touching DRAM.
6. **Grid Functions (`grid = lambda META: ...`)**: Launching `kernel[grid](...)` accepts either a tuple `(cdiv(n, 256),)` or a callable `lambda META: (triton.cdiv(n, META["BLOCK_SIZE"]),)`. Using `META` decouples host launch logic from `BLOCK_SIZE`—essential once `@triton.autotune` varies `BLOCK_SIZE` across configs.

## 3. Under the Hood: What `BLOCK_SIZE=1024, num_warps=4` Actually Runs

With `num_warps=4` (128 threads per CTA) and `BLOCK_SIZE=1024` (`fp32`):
- Each CTA processes 1024 floats = 4096 bytes.
- $1024 / 128 = 8$ elements per thread (`sizePerThread = [4]` across two vectorized `LDG.E.128` 16-byte loads when pointers and `n_elements` are 16-byte divisible).
- Vector addition does 2 reads + 1 write = 12 bytes/element and 1 FLOP/element (arithmetic intensity $1/12 \approx 0.083$ FLOP/byte), making it strictly **DRAM bandwidth-bound**.

## 4. Run & Exercise

```bash
make run SCRIPT=triton/00/vector_add.py
make run SCRIPT=triton/00/exercise.py
make run SCRIPT=triton/00/exercise.py -- --check-solution
```
