# Task 04: `tl.load` summary

`tl.load` is a block-level load: it reads many values in parallel from a tensor
of pointers and returns a value tensor with the same shape.

```python
tl.load(pointer, mask=None, other=None, eviction_policy=None)
```

In the generated matmul kernel, the A tile is loaded like this:

```python
a_tile = tl.load(
    in_ptr0 + (r0_2 + 2048 * y0),
    r0_mask,
    eviction_policy="evict_last",
    other=0.0,
)
```

(Inductor also emits a `tl.make_block_ptr` variant for TMA, but the kernels in
this task use the pointer-arithmetic form above.)

## The `pointer` argument is an address grid, not a scalar

`pointer` is a tensor of addresses. `tl.load` evaluates one address per lane and
reads all of them in one instruction. Its shape is what makes the load
"block-level": a `[YBLOCK, 1, R0_BLOCK]` pointer tensor reads
`YBLOCK * R0_BLOCK` values at once and returns a value tensor of that same
shape.

## Broadcasting builds the address grid

The address expression is:

```python
in_ptr0 + (r0_2 + 2048 * y0)
```

The two index tensors have different shapes:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `y0` | `[YBLOCK, 1, 1]` | one value per output row |
| `r0_2` | `[1, 1, R0_BLOCK]` | one value per K-step |

Broadcasting aligns shapes from the **last** dimension backward and expands any
size-1 dimension to match. Here `YBLOCK` matches nothing so it stays, the
middle `1` matches `1`, and `R0_BLOCK` matches `R0_BLOCK`:

```text
y0    [YBLOCK, 1, 1]       r0_2  [1, 1, R0_BLOCK]
            ↓↓  broadcast  ↓↓
       [YBLOCK, 1, R0_BLOCK]
```

The scalar values before the addition are:

```text
y0[y, 0, 0]   = yoffset + y      # yoffset = program_id(1) * YBLOCK
r0_2[0, 0, k] = r0_offset + k    # r0_offset = current K-loop step
```

After broadcasting, every `(y, k)` lane sees both values:

```text
pointer[y, 0, k] = base + (r0_offset + k) + 2048 * (yoffset + y)
```

`2048` is the row stride because `A` is a `2048 x 2048` row-major matrix.
Using absolute row/column indices `row = yoffset + y`, `col = r0_offset + k`,
each lane's address is exactly:

```text
pointer[row, col] = base + row * 2048 + col
```

so the pointer tensor is the address grid for one tile:

```text
A[yoffset : yoffset + YBLOCK, r0_offset : r0_offset + R0_BLOCK]
```

### A concrete example

With `YBLOCK=2`, `R0_BLOCK=3`, `yoffset=0`, `r0_offset=0`, and the matrix
starting at address 0, the address grid is:

```text
        k=0    k=1    k=2
y=0   [   0,     1,     2]      ← row 0, columns 0..2
y=1   [2048,  2049,  2050]      ← row 1, columns 0..2
```

`tl.load` reads all six addresses in parallel. Note the value `2048` under
`y=1, k=0` is an *address* (base of row 1), not a matrix element.

The middle singleton is the output-column axis `X`. The A operand does not
depend on the output column, so that axis stays size 1. Inductor drops it after
the load:

```python
a_tile = tl.reshape(a_tile, [YBLOCK, R0_BLOCK])
```

## `mask` also broadcasts

`mask` is a boolean tensor with the same broadcasting rule as `pointer`. A lane
whose mask is false does not read real memory; it gets the `other` value
instead (next section).

In the A load the mask is only `r0_mask`, which has shape `[1, 1, R0_BLOCK]`
and broadcasts to `[YBLOCK, 1, R0_BLOCK]`:

```text
r0_mask[0, 0, k] = (r0_offset + k) < r0_numel
```

There is no row mask because `2048` is divisible by `YBLOCK`, so every row of
every program is in bounds; Inductor emits `ymask = tl.full([YBLOCK], True)`
and optimizes it away.

The B load is different — it *does* depend on the output column:

```python
b_tile = tl.load(
    in_ptr1 + (x1 + 2048 * r0_2),
    r0_mask & xmask,          # two masks, broadcast together
    eviction_policy="evict_last",
    other=0.0,
)
```

Here `xmask` has shape `[1, XBLOCK, 1]` and `r0_mask` has shape
`[1, 1, R0_BLOCK]`, so `r0_mask & xmask` broadcasts to `[1, XBLOCK, R0_BLOCK]`.
The `xmask` term guards the last output-column tile, where `x1` can run past
`xnumel`.

## `other`: what masked-out lanes read

`other` is the fill value for lanes where `mask` is false. These kernels use
`0.0`, so a boundary lane contributes zero to the dot product or reduction
instead of garbage (or NaN, which would poison `tl.dot` and `tl.sum`).

The key point: `other` fills values, it does not change the address or skip the
lane's role in the result shape. `tl.load(ptr, mask, other=0.0)` always
returns a full `[YBLOCK, 1, R0_BLOCK]`-shaped tensor.

## `eviction_policy`: a cache hint, not a correctness setting

It only affects performance. Both values are supported as `"evict_last"` and
`"evict_first"` strings:

| Policy | Meaning | Typical use |
| --- | --- | --- |
| `"evict_last"` | Keep the data in cache; it will be reused | GEMM A/B tiles, pass-1 loads that are re-read |
| `"evict_first"` | Evict early; the data is streaming/use-once | pass-2 loads, plain one-pass reductions |

In the matmul kernel both A and B tiles use `"evict_last"`. The reason is
cross-program reuse, not reuse within one program: a `[YBLOCK, R0_BLOCK]` slice
of A is reused by every output-column tile of the same row-block (16 programs),
and a `[R0_BLOCK, XBLOCK]` slice of B is reused by every output-row tile (32
programs). A plain reduction that reads each value exactly once can use
`"evict_first"` — for example the second pass of the LayerNorm kernel, which
reloads the tile only to normalize and store it.
