# Task 01: 2D Memory Addressing, Block Pointers, Descriptors & Coalescing

## 1. Three Ways to Address Multi-Dimensional Memory in Triton

Triton offers three levels of pointer abstraction. Understanding all three is essential because each appears in production kernels and Inductor output:

### Style A: Raw Broadcasted Pointer Tensors (`ptr + row[:, None]*s0 + col[None, :]*s1`)
```python
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)          # [BLOCK_M]
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)          # [BLOCK_N]
ptrs   = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
mask   = (offs_m[:, None] < M) & (offs_n[None, :] < N)
tile   = tl.load(ptrs, mask=mask, other=0.0)              # [BLOCK_M, BLOCK_N]
```
- **When to use**: Arbitrary gather/scatter, irregular masks (e.g., causal attention triangles, jagged sequence lengths), non-affine indexing.
- **Always pass runtime `tensor.stride(dim)`**: Never hardcode `N` as row stride if callers might pass sliced views or transposed tensors (`x.T`).

### Style B: Structured Block Pointers (`tl.make_block_ptr` + `tl.advance`)
```python
blk_ptr = tl.make_block_ptr(
    base=x_ptr,
    shape=(M, N),
    strides=(stride_xm, stride_xn),
    offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
    block_shape=(BLOCK_M, BLOCK_N),
    order=(1, 0),  # fastest-changing (contiguous) dimension first!
)
tile = tl.load(blk_ptr, boundary_check=(0, 1), padding_option="zero")
blk_ptr = tl.advance(blk_ptr, (0, BLOCK_N))  # clean loop stepping
```
- **Critical detail (`order`)**: `order` lists dimensions from **smallest stride (innermost/contiguous) to largest stride**. For standard row-major `(M, N)` where `stride_n == 1`, `order=(1, 0)`; for column-major where `stride_m == 1`, `order=(0, 1)`.
- **Compiler pass**: `passes.ttir.add_rewrite_tensor_pointer` lowers `make_block_ptr` into structured stride/alignment metadata that helps Triton vectorize loads and reason about contiguity.

### Style C: Tensor Descriptors (`tl.make_tensor_descriptor`)
```python
desc = tl.make_tensor_descriptor(
    base=x_ptr,
    shape=[M, N],
    strides=[stride_xm, 1],
    block_shape=[BLOCK_M, BLOCK_N],
)
tile = desc.load([pid_m * BLOCK_M, pid_n * BLOCK_N])
```
- **Internals**:
  - On **Hopper / Blackwell (`SM90+`)**, `nvidia.passes.ttnvgpuir.add_tma_lowering` lowers tensor descriptors directly to hardware **TMA (Tensor Memory Accelerator)** async bulk copies (`cp.async.bulk.tensor`), offloading multidimensional address arithmetic and OOB zero-fill from SM registers to the TMA unit.
  - On **Ampere / Ada (`< SM90`, e.g., `SM80`/`SM86`)**, `passes.ttir.add_rewrite_tensor_descriptor_to_pointer` gracefully lowers the exact same kernel code to pointer loads/stores (requiring a small global scratch buffer via `triton.set_allocator`).

## 2. Coalescing & Shared-Memory Tiled Transpose

GPU global memory is serviced in **32-byte DRAM sectors** (and 128-byte L1 cache lines):
- **Coalesced access**: Adjacent threads in a warp read/write adjacent addresses (`stride == 1`). 32 `fp32` values = 128 bytes = 4 sectors (100% sector efficiency).
- **Uncoalesced strided access**: In a naive matrix transpose `Y[n, m] = X[m, n]`, reading row-major `X` is coalesced, if threads map along `n`, **or** writing `Y` is coalesced if threads map along `m`—unless you stage a **2D tile**!

In Triton, loading a 2D `[BLOCK_M, BLOCK_N]` tile (`tile = tl.load(...)`), transposing it in registers/shared memory (`tl.trans(tile)` -> `[BLOCK_N, BLOCK_M]`), and storing `tl.trans(tile)` to `Y`:
1. Reads `X[m, n]` **coalesced** along `n` (`order=(1, 0)`).
2. Remaps layout inside the CTA via **swizzled shared memory** (`#ttg.swizzled_shared` inserted by `RemoveLayoutConversions` / `ConvertLayoutOp`) with **zero shared-memory bank conflicts**.
3. Writes `Y[n, m]` **coalesced** along `m`!

Compare that with a naive 1D elementwise transpose where adjacent lanes read `X` coalesced and scatter `Y` with stride `M`: the 2D tiled transpose is dramatically faster on large matrices.

## 3. Run & Exercise

```bash
make run SCRIPT=triton/01/memory_2d.py
make run SCRIPT=triton/01/exercise.py -- --check-solution
```
