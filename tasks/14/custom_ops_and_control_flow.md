# Task 14: Custom Operators (`torch.library`) & Higher-Order Control Flow (`torch.cond`)

Two situations historically forced painful graph breaks in `torch.compile`:
1. **Opaque external kernels** (custom CUDA C++/CUTLASS extensions, Triton kernels, NCCL/CPU callbacks) that TorchDynamo cannot bytecode-trace.
2. **Data-dependent branching** (`if router_score > 0:` where only the selected expert or early-exit branch should execute on the GPU, unlike `torch.where` which computes *both* branches!).

PyTorch 2 solves both cleanly without breaking `fullgraph=True`.

```mermaid
flowchart LR
  subgraph CustomOp ["torch.library.custom_op"]
    Impl["@custom_op('ns::op', mutates_args=())"] --> Fake["@op.register_fake (Meta shape/dtype/stride)"]
    Fake --> Auto["@op.register_autograd (backward + setup_context)"]
    Auto --> Check["torch.library.opcheck (schema, fake, autograd, AOT)"]
  end
  subgraph HOP ["Higher-Order Operator: torch.cond"]
    Pred["0-D Bool Tensor Predicate"] --> Cond["torch.cond(pred, true_fn, false_fn, operands)"]
    Cond --> SubG["Single FX Graph with true_graph_0 & false_graph_0"]
  end
```

## 1. The `torch.library.custom_op` Contract

Registering a function under `torch.ops.<namespace>.<name>` teaches every PT2 subsystem how to handle it as a first-class primitive node:
- **Schema & `mutates_args`**: Inferred from type annotations (`x: torch.Tensor, eps: float -> torch.Tensor`). Functionalization trusts `mutates_args` completely—omitting a mutated tensor causes silent miscompilations, which `torch.library.opcheck` catches automatically!
- **`@op.register_fake`**: Runs under `FakeTensorMode` / `Meta` dispatch; must allocate an empty tensor (`torch.empty_like(x)` or `x.new_empty(...)`) with the exact output shape, dtype, and device without touching data pointers.
- **`@op.register_autograd(backward, setup_context=...)`**: Connects AOTAutograd so joint-graph partitioning traces backward ops seamlessly.

## 2. `torch.cond` vs `torch.where`

| Mechanism | Executes both branches? | Graph breaks? | Constraint |
| --- | --- | --- | --- |
| `if pred.item():` | No | **Yes** (CPU sync + break) | Eager-only fallback |
| `torch.where(pred, a, b)` | **Yes** (wastes FLOPs on heavy ops) | No | Elementwise select |
| `torch.cond(pred, true_fn, false_fn, operands)` | **No** (true GPU runtime branch) | **No** (`cond` HOP node) | Both branches must return identical metadata (shape, dtype, stride, device) and be pure |

## Run

```bash
make run SCRIPT=tasks/14/custom_ops_and_control_flow.py
make run SCRIPT=tasks/14/exercise.py
make run SCRIPT=tasks/14/exercise.py -- --check-solution
```
