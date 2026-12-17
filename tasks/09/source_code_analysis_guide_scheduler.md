# 4. Scheduler: Order and Fuse Work


**Running example context.** Each stage follows
`matmul_bias_relu(x, w, b) = torch.relu(x @ w + b)`, with CUDA float32
inputs `x` and `w` shaped 256 × 256 and a length-256 bias `b`.


<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 190" role="img" aria-label="Scheduler: create nodes, find dependencies, check fusion, build fused node" font-family="Inter,Segoe UI,sans-serif">
  <rect width="1120" height="190" rx="16" fill="#f5f3ff"/>
  <text x="28" y="30" font-size="18" font-weight="700" fill="#0f172a">4 · Scheduler — order dependencies and fuse compatible work</text>
  <g font-size="13" text-anchor="middle">
    <rect x="24" y="58" width="240" height="78" rx="10" fill="white" stroke="#a78bfa"/><text x="144" y="83" font-weight="700" fill="#6d28d9">S1 · Create nodes</text><text x="144" y="108" fill="#334155">SchedulerNode</text>
    <rect x="304" y="58" width="240" height="78" rx="10" fill="white" stroke="#a78bfa"/><text x="424" y="83" font-weight="700" fill="#6d28d9">S2 · Find dependencies</text><text x="424" y="108" fill="#334155">Read/write ordering</text>
    <rect x="584" y="58" width="240" height="78" rx="10" fill="white" stroke="#a78bfa"/><text x="704" y="83" font-weight="700" fill="#6d28d9">S3 · Check fusion</text><text x="704" y="108" fill="#334155">Legality and benefit</text>
    <rect x="864" y="58" width="232" height="78" rx="10" fill="white" stroke="#a78bfa"/><text x="980" y="83" font-weight="700" fill="#6d28d9">S4 · Fuse</text><text x="980" y="108" fill="#334155">FusedSchedulerNode</text>
  </g>
  <g stroke="#64748b" stroke-width="2"><path d="M266 97h30m-7-6 7 6-7 6M546 97h30m-7-6 7 6-7 6M826 97h30m-7-6 7 6-7 6"/></g>
  <text x="28" y="166" font-size="12" fill="#334155">Input: operations and buffer access</text><text x="1092" y="166" text-anchor="end" font-size="12" fill="#334155">Output: ordered nodes or fused groups</text>
</svg>

**S1 — Create scheduler nodes.** `Scheduler._init` wraps lowered buffers as
nodes the scheduler can reason about.

Source: `torch/_inductor/scheduler.py`, `Scheduler._init`.
Context: `Scheduler._init` runs when Inductor creates a scheduler for the
lowered graph. It converts the lowered operations into scheduler nodes that
can expose their reads, writes, and possible fusion relationships.

```python
self.nodes = [self.create_scheduler_node(n) for n in nodes]
```

Example: the lowered matmul becomes a producer node; the bias-plus-ReLU work
becomes a consumer node. Each node describes the buffer it produces.

**S2 — Build dependencies and order.** The scheduler analyzes memory
dependencies and topologically sorts the nodes.

Source: `torch/_inductor/scheduler.py`, `Scheduler.compute_dependencies` and
`Scheduler._init`.
Context: During scheduler initialization, `compute_dependencies` connects
nodes that share data, and `_init` then orders them topologically. The excerpt
shows those two actions in their execution order.

```python
self.compute_dependencies()
self.nodes = self.topological_sort_schedule(self.nodes)
```

Example: if the matmul writes intermediate `tmp` and the epilogue reads
`tmp`, the scheduler adds an edge `matmul → epilogue`. It cannot schedule the
consumer before its producer.

**S3 — Check whether adjacent work can fuse.** `fuse_nodes` repeatedly asks
the scheduler to find eligible pairs; it stops when another pass makes no
change.

Source: `torch/_inductor/scheduler.py`, `Scheduler.fuse_nodes` and
`Scheduler.fuse_nodes_once`.
Context: After dependencies are known, `fuse_nodes` runs repeated fusion
passes. Each pass asks `fuse_nodes_once` to find legal neighboring nodes; the
loop ends when a pass can no longer combine work.

```python
nodes = self.fuse_nodes_once(nodes, is_reorder_round=False)
```

Example: the scheduler checks whether the matmul result can feed the
bias/ReLU epilogue inside one Triton kernel. Fusion is not automatic for every
graph; it must pass the backend's legality and profitability checks.

**S4 — Build a fused node.** The backend combines an eligible producer and
consumer into a `FusedSchedulerNode`.

Source: `torch/_inductor/scheduler.py`, `Scheduler.fuse_nodes_once`.
Context: Inside one fusion pass, `fuse_nodes_once` asks the device backend to
combine a candidate producer and consumer. This call occurs only after the
scheduler has judged the pair eligible for fusion.

```python
node3 = self.get_backend(device).fuse(node1, node2)
```

Example: for this configuration, the fused node covers matrix multiplication,
bias addition, and ReLU. The intermediate matrix values can stay within the
kernel instead of being stored and then loaded by a second kernel.
