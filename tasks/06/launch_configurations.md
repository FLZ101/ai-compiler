# Triton launch configurations

When reading a launch configuration, separate the **grid** (the shape of the
program index space), **tile sizes** (what each program works on), and
**compiler options** (how that work is mapped to the GPU). A Triton program is
not a single CUDA thread. In a typical NVIDIA launch, it maps to one CUDA
thread block (CTA).

## What the knobs control

`XBLOCK`, `YBLOCK`, and `R0_BLOCK` are names used by Inductor, not reserved
Triton parameters. In a handwritten matmul you might call the same dimensions
`BLOCK_N`, `BLOCK_M`, and `BLOCK_K`. Read the kernel's indexing to see what each
axis means. The last two settings are Triton compiler options, not tile sizes.

| Setting | What it controls | Trade-off |
| --- | --- | --- |
| `XBLOCK` | Elements per program along the output `X` axis, often columns. | A wider tile may improve reuse, but increases the work per program and may leave fewer programs to schedule. |
| `YBLOCK` | Elements per program along a second output axis, often rows. | A taller tile has a similar trade-off. A 1D kernel may not have `YBLOCK` at all. |
| `R0_BLOCK` | Chunk size along the first reduction axis, such as `K` in matmul. | Larger chunks mean fewer loop iterations, but larger operand tiles. This does not by itself distribute the reduction across programs. |
| `num_warps` | Warps per program in a typical launch. On NVIDIA, `4` warps are `128` threads. | More threads can share the work, but can also reduce the number of blocks that fit on an SM. |
| `num_stages` | Requested depth for software pipelining of eligible loops. | Prefetching later iterations can hide memory latency, but buffering may use more shared memory. The actual pipeline depends on the kernel and GPU. |

## Example 1: a 1D elementwise kernel

This runnable example uses `XBLOCK` as a compile-time kernel argument and
passes `num_warps` as a launch option. Save it as a Python file and run it with
PyTorch and Triton on a CUDA machine.

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_one(x, out, n, XBLOCK: tl.constexpr):
    i = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
    valid = i < n
    value = tl.load(x + i, mask=valid, other=0.0)
    tl.store(out + i, value + 1.0, mask=valid)


n = 1000
x = torch.arange(n, device="cuda", dtype=torch.float32)
out = torch.empty_like(x)


def grid(meta):
    return (triton.cdiv(n, meta["XBLOCK"]),)


add_one[grid](x, out, n, XBLOCK=256, num_warps=4)
torch.testing.assert_close(out, x + 1)
```

The grid has four programs. Program 3 starts at index `768` and processes
`232` valid elements; its other `24` positions are masked. Each program covers
`256` logical positions with `128` threads. There is no reduction axis or loop
to pipeline, so this example doesn't need `R0_BLOCK` or `num_stages`.

## Example 2: a tiled matrix multiply

For `C[M, N] = A[M, K] @ B[K, N]`, consider the
[logged Inductor config](native_matmul_autotune.md#profiling-why-the-autotune-difference-is-noise)
with `XBLOCK=64`, `YBLOCK=128`, `R0_BLOCK=32`, `num_warps=8`, and `num_stages=4`.
The kernel assigns one program to each output tile and does not split `K`
across programs.

- **Grid:** With `M=3072` and `N=2048`, there are `24 × 32 = 768` programs.
  Each program produces a `128 × 64` output tile.
- **Reduction loop:** For `K=3072`, each program takes `96` steps. Each step
  multiplies a `128 × 32` slice of `A` by a `32 × 64` slice of `B` and adds the
  result to the same accumulator tile.
- **Execution:** `8` warps give `256` threads working on that tile.

If only `R0_BLOCK` shrinks to `16`, the same `768` programs each take `192`
steps with smaller input slices. That illustrates why to benchmark rather than
guess: smaller tiles may reduce resource pressure, but the loop runs more times.

## Software pipelining

Software pipelining is a compiler scheduling technique: it overlaps
independent operations from **different iterations of the same loop** without
changing the result. In an unpipelined matmul loop, a program loads the operands
for one K chunk, waits for them, updates the accumulator with `tl.dot`, and
then starts loading the next chunk. The next accumulator update depends on
that result, but the next operand load does not. The compiler can move the
load earlier and overlap it with the current dot product.

A two-slot example shows how double buffering makes that overlap possible:

<img src="software_pipelining.svg" alt="Two-slot software pipeline: the load of each later chunk overlaps compute on the previous chunk, alternating slots." />

Compute must wait until its slot is ready, and a load must not overwrite a
slot that compute is still reading. Once the pipeline is full, ideal time per
chunk is closer to the slower of loading and computing than to their sum.
This improves **throughput**; it does not make the first load faster. Short
loops have fewer iterations over which to amortize filling and draining.

## `num_stages`: overlapping loads and compute

`num_stages=4` requests a deeper software pipeline; it does **not** make a
program compute four chunks at once. The matmul above still accumulates all
96 chunks into the same output tile. The compiler and hardware determine the
actual load schedule and buffering.

For this tile shape, if the inputs are FP16, one copy of both operand slices
holds `(128 × 32 + 32 × 64) × 2` bytes, or **12 KiB**. Each additional full
shared-memory buffer for those operands would add another 12 KiB. That is a
payload estimate, not the compiled kernel's shared-memory allocation. More
buffering can hide load latency, but it can also leave room for fewer resident
blocks per SM. To tune it, hold the tile sizes and `num_warps` fixed and
benchmark supported stage counts after warm-up.

The kernel-wide `num_stages` option targets loads feeding dot operations.
[`tl.range(..., num_stages=...)`](https://triton-lang.org/main/python-api/generated/triton.language.range.html)
sets the depth for a specific loop and can pipeline other eligible loads in
that loop as well.
