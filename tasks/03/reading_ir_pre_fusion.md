# How to read `ir_pre_fusion.txt`

`ir_pre_fusion.txt` is a scheduler-level IR dump written by
`torch._inductor`. It describes the buffers, kernel nodes, and loop bodies
after lowering but **before** final indexing, fusion, and memory-planning
decisions are applied. The matching post-fusion state is in
`ir_post_fusion.txt`; the final generated runner is `output_code.py`.

In this task it comes from two scripts:

| Script | Model | Debug dir | Node kinds |
| --- | --- | --- | --- |
| `inductor_artifacts.py` | `torch.relu(x @ w + b)` | `debug/` | extern matmul + pointwise add/relu |
| `fusion_example.py` | `(x + 1).sum(dim=1) * 2` | `fusion_debug/` | reduction sum + pointwise mul |

Both write their artifacts under
`tasks/03/<dir>/torchinductor/model__0_inference_0.0/`.

## Start with the nodes

A node is a `SchedulerNode` (or a subtype) that will become one kernel. The
matmul example has two:

```text
op0: ExternKernelSchedulerNode(ExternKernelOut)   # x @ w  -> cuBLAS mm
op1: SchedulerNode(ComputedBuffer)                # mm + b -> relu
```

`op0` is an external kernel rather than Inductor-generated code:

```text
op0.node.kernel = extern_kernels.mm
```

`op1` is a computed pointwise buffer: it reads the matmul result and the bias,
then produces the final output.

The fusion example also has two nodes, both computed:

```text
op0: SchedulerNode(ComputedBuffer)   # (x + 1).sum(dim=1)  -> buf0
op1: SchedulerNode(ComputedBuffer)   # buf0 * 2             -> buf1
```

## Anatomy of a node

Using the matmul example's `op1` (a `ComputedBuffer`):

```text
op1: SchedulerNode(ComputedBuffer)
op1.writes = [MemoryDep('buf1', c0, {c0: 4194304}, None)]
op1.unmet_dependencies = [MemoryDep('buf0', c0, {c0: 4194304}, None)]
op1.met_dependencies = [MemoryDep('arg2_1', c1, {c0: 2048, c1: 2048}, None)]
op1.outputs = [
    buf1: ComputedBuffer
    buf1.layout = FixedLayout('cuda', torch.float32, size=[2048, 2048], stride=[2048, 1])
    buf1.users = [NodeUser(node=OUTPUT, can_inplace=False, is_weak=False)]
]
op1.group.device = cuda:0
op1.group.iteration = (4194304, 1)
op1.sizes = ([2048, 2048], [])
buf0_layout = FixedLayout('cuda', torch.float32, size=[2048, 2048], stride=[2048, 1])
arg2_1_layout = FixedLayout('cuda', torch.float32, size=[2048], stride=[1])
buf1_layout = FixedLayout('cuda', torch.float32, size=[2048, 2048], stride=[2048, 1])
```

Field by field:

| Field | Meaning |
| --- | --- |
| `op1: SchedulerNode(ComputedBuffer)` | Node name + kind; the payload in parens is the output buffer's type. |
| `op1.writes` | Buffers this node writes, with exact `MemoryDep`s. |
| `op1.unmet_dependencies` | Reads that wait on another unscheduled node (scheduler DAG edges). |
| `op1.met_dependencies` | Reads already available: graph inputs (`arg*`) or buffers from already-scheduled nodes. |
| `op1.outputs` | The output buffers: their type, `layout`, and `users`. |
| `buf1.users` | Who consumes `buf1`. `NodeUser(node=OUTPUT, ...)` means it is the graph result returned to the caller. |
| `NodeUser(can_inplace=..., is_weak=...)` | `can_inplace=True` → the consumer may reuse the producer's memory; `is_weak` marks a `WeakDep` (ordering only) vs a real data dependency. |
| `op1.group.device` | Target device. |
| `op1.group.iteration` | Total element counts: `(pointwise count, reduction count)`. |
| `op1.sizes` | The loop domains: `(pointwise_ranges, reduction_ranges)`. |
| `op0.node.kernel` | (Extern only) the library call, e.g. `extern_kernels.mm`. |
| `*_layout` | Layout of each input/intermediate buffer (see below). |

## `sizes` and `group.iteration`

`group.iteration` is the node's **loop-domain cardinality**, written as one
pair:

```text
group.iteration = (numel, rnumel)
```

- `numel`  = number of **pointwise (free) iterations** — the output elements being produced.
- `rnumel` = number of **reduction iterations** per output element.

Both come from `sizes`, which keeps the same two-way split, one product per
group:

```text
sizes     = ( [free ranges...], [reduction ranges...] )
iteration = ( prod(sizes[0]),  prod(sizes[1]) )
```

An empty second group means "no reduction"; its product is the multiplicative
identity, so it prints as `1`.

### How the two groups are derived

Inductor takes the loop body's `var_ranges` and partitions each loop variable
by its role:

- **Appears in a store's index** → **pointwise/free** dimension (`sizes[0]`).
- **Consumed only by `ops.reduction`** → **reduction** dimension (`sizes[1]`).

The two groups partition the loop nest: a variable is on one side or the
other. A pure pointwise node has everything on the free side and an empty
reduction side.

### Worked examples

| Reduction pattern | `sizes` | `iteration` |
| --- | --- | --- |
| `[A, B] → [A]`, reduce dim 1 | `([A], [B])` | `(A, B)` |
| `[A, B, C] → [A, B]`, reduce dim 2 | `([A, B], [C])` | `(A·B, C)` |
| `[A, B, C] → [A, C]`, reduce dim 1 | `([A, C], [B])` | `(A·C, B)` |
| `[A, B, C] → [B]`, reduce dims 0 & 2 | `([B], [A, C])` | `(B, A·C)` |
| elementwise over `[A, B]` | `([A, B], [])` | `(A·B, 1)` |

For `[A, B, C] → [A, B]` (`sum(dim=2)`):

```python
var_ranges = {z0: A, z1: B, z2: C}
index_load  = (B*C)*z0 + C*z1 + z2   # load  [A, B, C]
index_store = B*z0 + z1              # store [A, B]
```

`z0`, `z1` appear in the store → free → `sizes[0] = [A, B]`; `z2` is consumed
only by the reduction → `sizes[1] = [C]`. Hence `iteration = (A*B, C)`: "A·B
outputs, each summing C elements."

### Where `iteration` flows downstream

1. **`size_hints`** in the Triton decorator: `size_hints=[numel, rnumel]` for
   reductions, `size_hints=[numel]` for pointwise (the `1` is dropped).
2. **Kernel runtime args**: the launch passes `xnumel = numel` and
   `rnumel = rnumel`, received as scalar kernel arguments.
3. **Reduction classification**: `rnumel` and the stride of the reduction dim
   drive `ReductionHint.INNER` vs `OUTER` (register-contiguous cheap reduction
   vs cross-thread/shared-memory reduction).
4. **Tiling**: `numel`/`rnumel` decide `XBLOCK`/`RBLOCK` and whether the kernel
   loops over `roffset` (large `rnumel`) or fully unrolls in registers (small
   `rnumel`).

### `sizes` vs `MemoryDep`

`sizes` keeps the **structured** loop domain, but the store's `MemoryDep`
**coalesces** contiguous free dims. For `[A, B]` output, `B*z0 + z1` over
`{z0: A, z1: B}` sweeps `0..A·B-1` with unit stride, so it flattens to one
canonical variable:

```text
op.writes = [MemoryDep('buf', c0, {c0: A*B}, None)]
```

The `[A, B]` structure survives only in `sizes`/`var_ranges`; the dependency
graph sees the flattened `A·B`.

Reading rule:

```text
iteration = (numel, rnumel)
          = (how many outputs are produced, how many elements each output reduces over)
```

## `met_dependencies` vs `unmet_dependencies`

- **`met`**: the producer already ran, or the buffer is a graph input, so the
  dependency is satisfied before scheduling begins.
- **`unmet`**: the producer is another `SchedulerNode` that has not been
  scheduled yet; these edges order the nodes.

In the matmul example `op1.unmet_dependencies` is `buf0` (from `op0`), while
`arg2_1` is a graph input, so it is `met`.

## Layouts: `FixedLayout`

```text
buf0.layout = FixedLayout('cuda', torch.float32, size=[2048, 2048], stride=[2048, 1])
```

Fields: device (`'cuda'`), dtype (`torch.float32`), `size` (logical shape), and
`stride` (row-major here: stride 2048 for dim 0, 1 for dim 1). Strides that do
not match the row-major layout (e.g. a transposed view) appear as different
`stride` numbers and change the `MemoryDep` index expression.

## The loop body

```python
class op1_loop_body:
    var_ranges = {z0: 2048, z1: 2048}
    index0 = 2048*z0 + z1
    index1 = z1

    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('buf0', get_index)
        get_index_1 = self.get_index('index1')
        load_1 = ops.load('arg2_1', get_index_1)
        add = ops.add(load, load_1)
        relu = ops.relu(add)
        get_index_2 = self.get_index('index0')
        store = ops.store('buf1', get_index_2, relu, None)
        return store
```

- `var_ranges`: the symbolic loop dimensions.
- `indexN`: SymPy expressions mapping loop variables to a flattened buffer
  offset.
- `get_index('indexN')`: materializes that expression into an index object for
  an `ops.load`/`ops.store`. The local names `get_index`, `get_index_1`, … are
  arbitrary; the `'index0'`/`'index1'` strings point at the `indexN`
  attributes.
- `ops.load(name, index)` / `ops.store(name, index, value, mask)` /
  `ops.add` / `ops.relu`: the actual computation.

For `[2048, 2048]` output, `index0 = 2048*z0 + z1` flattens row-major;
`index1 = z1` reads the same bias column for every row (a broadcast).

## Reduction nodes

The fusion example's `op0` is a reduction node. Its loop body ends differently:

```python
reduction = ops.reduction(torch.float32, torch.float32, 'sum', add)
store_reduction = ops.store_reduction('buf0', get_index_1, reduction)
```

and its group has both a pointwise and a reduction domain:

```text
op0.group.iteration = (64, 32)
op0.sizes = ([64], [32])
```

`[64]` is the output (pointwise) domain, `[32]` the reduction domain. See
`reduction.md` for `ops.reduction`/`ops.store_reduction` semantics.

## Scheduler dependency types: `MemoryDep` vs `StarDep` vs `WeakDep`

All three describe a scheduler node's relationship to a buffer, but at different
precision.

### `MemoryDep`

`MemoryDep` is an exact memory dependency. It records not just *which* buffer a
`SchedulerNode` reads or writes, but the exact SymPy index formula and the
iteration domain used to touch its elements:

```text
MemoryDep('buf0', c0, {c0: 64}, None)
#          ^^^^   ^^  ^^^^^^^^  ^^^^
#          name  index ranges   mode
```

| Field | Meaning |
| --- | --- |
| `name` | Target buffer (`arg*` graph input or `buf*` allocated buffer). |
| `index` | SymPy flat offset expression (in elements) from the buffer base. |
| `ranges` | Iteration bounds for each canonical loop variable, e.g. `c0` in `[0, 64)`. |
| `mode` | Store/mutation kind: `None` for a plain load/store, `'atomic_add'` for scatter/atomic ops. |

#### Canonicalization

The symbols in a `MemoryDep` are not the raw loop variables. Inductor
normalizes the loop body indexing when it builds the dependency:

1. **Drops unused loop variables.** In the `fusion_debug` artifact, the store
   index `index1 = z0` does not mention `z1`, so the write dependency omits
   `z1`: `MemoryDep('buf0', c0, {c0: 64}, None)`.
2. **Coalesces contiguous dimensions.** The load index `32*z0 + z1` over
   `{z0: 64, z1: 32}` sweeps `0..2047` with unit stride and no gaps, so
   `(z0, z1)` flattens into one variable:
   `MemoryDep('arg0_1', c0, {c0: 2048}, None)`.
3. **Renames loop symbols to `c0, c1, ...`.** Two nodes using different local
   names (`z0`, `p0`, `d0`) normalize to the same `MemoryDep` object when their
   memory traversal matches.

Non-contiguous patterns do **not** collapse:

- Transposed read: `MemoryDep('arg0_1', c0 + 64*c1, {c0: 64, c1: 32}, None)`
- Broadcast read (`inductor_artifacts.py` bias, one value per column reused
  across every row): `MemoryDep('arg2_1', c1, {c0: 2048, c1: 2048}, None)`

#### What the scheduler uses it for

1. **Fusion.** In `fusion_debug`, `op0.writes` and `op1.unmet_dependencies`
   both contain `MemoryDep('buf0', c0, {c0: 64}, None)`. Matching symbolic
   deps mean the thread computing `buf0[c0]` is the same thread that consumes
   it, so `op1` fuses into `op0` in registers without a global-memory
   round-trip.
2. **Race-free in-place reuse.** `op1` reads `buf0[c0]` and writes `buf1[c0]`
   with the same `index = c0`, proving each thread reads before overwriting the
   same slot. A mismatch (e.g. `63 - c0`) would create a read-after-write race
   and forbid aliasing `buf1` onto `buf0`.
3. **Tiling / coalescing.** Whether a variable has stride 1 in `index` decides
   coalescing and `ReductionHint.INNER` vs `OUTER`.

### `StarDep`

`StarDep` is a wildcard dependency:

```text
StarDep(name='buf0', mode=None)
```

It means the node accesses the entire buffer, without Inductor knowing exactly
which elements or what indexing pattern is used.

It appears for opaque or external kernels, such as the matmul:

```text
op0.node.kernel = extern_kernels.mm
op0.writes = [StarDep(name='buf0', mode=None)]
```

Because `extern_kernels.mm` is treated as a black-box external kernel, Inductor
conservatively says this node writes all of `buf0`.

### `WeakDep`

`WeakDep` is an ordering-only constraint, not a data transfer. Its definition in
`torch/_inductor/dependencies.py` is:

```python
class WeakDep(Dep):
    # Fake dependency on unused buffer
    name: str           # buffer being read / protected
    mutating_buf: str   # buffer that is doing the mutation
    is_fake: bool = False
```

```text
WeakDep(name='buf0', mutating_buf='buf1')
```

| Field | Meaning |
| --- | --- |
| `name` | The buffer whose content is protected — the one this node reads. |
| `mutating_buf` | The buffer doing the mutation — the one that will overwrite/reuse `name`'s storage. |
| `is_fake` | `False` (default) = real alias-mutation dep that extends `name`'s lifetime; `True` = pure-ordering control dep that must not extend lifetime. |

Read it as:

> This node must be ordered **after** `buf0` is finished being read, because
> `buf1` is going to mutate (reuse/overwrite) `buf0`'s underlying memory.

The edge is launch-ordering only: no data transfer, no index expression. In the
source `numel_hint`/`numbytes_hint` are hardcoded to `1`, and `WeakDep.index`
raises `NotImplementedError`, because it is not an elementwise access.

Reading recipe:

```text
WeakDep(name=X, mutating_buf=Y)
  = "order this node after X is ready, before Y mutates X's memory"
  - X = what is read (whose lifetime is protected)
  - Y = who mutates/reuses X
  - no data moves, no index, numel_hint = 1
```

#### Where `WeakDep` appears

**1. In-place mutation (`name == mutating_buf`).** An in-place op both reads
and writes the same buffer, so its read is recorded as a weak dependency — the
consumer may run on the same storage:

```python
@torch.compile
def fn(x):
    x.add_(1)          # aten.add_.Tensor
    return x
```

The lowering is a mutation node that reads and writes `arg0_1`. The read shows
up as a weak dep, not a strong one (format follows the same
`name: NodeKind(BufferKind)` convention as the rest of the dump):

```text
op0.writes = [MemoryDep('arg0_1', c0, {c0: 64}, None)]
op0.unmet_dependencies = [WeakDep(name='arg0_1', mutating_buf='arg0_1')]
```

Read as: "run after `arg0_1` holds its current content, but the read and the
write target the same memory — no defensive copy." The same pattern covers
`relu_`, `scatter_`, `index_put_`, and other in-place ops. For overlapping
scatter the write may carry `mode='atomic_add'` while the self-read stays a
`WeakDep`.

**2. Buffer reuse (`name != mutating_buf`).** When memory planning repurposes
`buf0`'s storage for `buf1`, the scheduler inserts an ordering-only edge so
`buf0`'s last reader still runs before the storage is overwritten:

```text
WeakDep(name='buf0', mutating_buf='buf1')
```

This is the `NodeUser(is_weak=True)` edge from the anatomy table: it constrains
launch order without transferring data.

**3. Fake ordering (`is_fake=True`).** Used only to block a specific reorder —
e.g. collectives' global ordering — and deliberately excluded from
buffer-lifetime accounting. These are added with `node.add_fake_dep(...)` in
`scheduler.py`.

**Why weak vs strong:**

- Strong `MemoryDep` edge: materialize `buf0` in its own buffer; the next node
  reads it as a separate input.
- `WeakDep` edge: order after `buf0`'s producer, but the two may share storage.

The "weakness" is what lets the compiler keep mutations in place instead of
inserting a copy; it only guarantees read-before-overwrite ordering.

### Summary

| | `MemoryDep` | `StarDep` | `WeakDep` |
| --- | --- | --- | --- |
| Precision | Exact element index | Whole buffer | Ordering only |
| Index expression | Yes | No | No |
| Used for analysis | Yes | Limited | Ordering |
| Typical source | Generated pointwise/reduction buffers | External/opaque kernels | Mutation / buffer reuse |

## `ExternKernelOut` vs `ComputedBuffer`

These describe two kinds of output buffers in Inductor's scheduler IR.

### `ExternKernelOut`

- Output of an external/opaque kernel.
- Inductor does not generate the loop body itself.
- Uses a `StarDep` because exact indexing is unknown.
- Typical examples: cuBLAS matmul, cuDNN convolution, vendor library calls.
- In the matmul example:

```text
op0: ExternKernelSchedulerNode(ExternKernelOut)
op0.node.kernel = extern_kernels.mm
op0.writes = [StarDep(name='buf0', mode=None)]
```

Inductor knows the buffer exists and is produced by the external kernel, but it
treats the access as a whole-buffer dependency.

### `ComputedBuffer`

- Output of an Inductor-generated loop.
- Inductor creates and schedules the loop body itself.
- Uses `MemoryDep` with exact index expressions.
- Can be fused, reordered, and optimized by Inductor.
- In the matmul example, the bias-add + ReLU pointwise operation is a
  `ComputedBuffer`:

```text
op1: SchedulerNode(ComputedBuffer)
op1.writes = [MemoryDep('buf1', c0, {c0: 4194304}, None)]
```

### Comparison

| | `ExternKernelOut` | `ComputedBuffer` |
| --- | --- | --- |
| Kernel source | External library | Inductor-generated |
| Loop body | Hidden/opaque | Visible `loop_body` |
| Dependency type | `StarDep` | `MemoryDep` |
| Fusion control | Limited | Fully schedulable |
| Example | cuBLAS matmul | add + ReLU pointwise |

`ExternKernelOut` means Inductor calls an outside kernel and receives this
buffer. `ComputedBuffer` means Inductor will generate code to compute the buffer
itself.

## The Triton code preview

Each node includes the standalone Triton kernel it *would* generate if emitted
alone. Two details matter while reading:

- `kernel_name: 'Placeholder.DESCRIPTIVE_NAME'` — a placeholder; the real name
  is assigned at codegen time (e.g. `triton_per_fused_add_mul_sum_0` in
  `output_code.py`).
- `mutated_arg_names: ['in_out_ptr0']` — in-place buffer reuse already
  reflected. In the matmul example, `op1` reads and writes one pointer
  (`in_out_ptr0`) because `buf1` reuses `buf0`'s memory via
  `can_inplace=True`; `inductor_meta` also reports `num_load: 2` (mm result +
  bias) and `num_reduction: 0`.

## Reading workflow

1. **Identify node kinds and dataflow** from `writes` / `met_dependencies` /
   `unmet_dependencies` (extern vs computed).
2. **Read the loop body** of each `ComputedBuffer` node.
3. **Check fusion** by diffing against `ir_post_fusion.txt`: fused nodes are
   wrapped in `FusedSchedulerNode(SchedulerNode, SchedulerNode)`.
4. **Confirm the result** in `output_code.py`: one fused kernel with a real
   name and the dependent pointwise op as its epilogue.

## Key things to look for

- `ExternKernel*`: operations left to libraries such as cuBLAS/cuDNN.
- `ComputedBuffer`: operations Inductor plans to generate itself.
- `SchedulerNode` vs `FusedSchedulerNode`: single node vs fused group.
- `unmet_dependencies`: inputs a node still needs; `met_dependencies`: already
  resolved.
- `MemoryDep` index expressions: flattened indexing into buffers; `StarDep`:
  whole-buffer wildcard.
- `sizes` / `group.iteration`: pointwise domain vs reduction domain.
- `var_ranges` and `indexN`: loop dimensions and flattened offsets.
- Multiple `ops.load/add/relu/reduction` inside one body: potential fusion.

The file answers: what buffers exist, which kernels produce them, and what each
generated loop will do before final fusion/index lowering.
