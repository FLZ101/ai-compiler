# Task 15: `torch.fx` Graph Transformations, Subgraph Rewriting & Custom Inductor Passes

Every PyTorch 2 compiler stage exchanges **`torch.fx.GraphModule`** IR—a doubly linked list of SSA `Node`s (`placeholder`, `get_attr`, `call_function`, `call_method`, `call_module`, `output`). Knowing how to inspect, rewrite, and inject passes into Inductor unlocks domain-specific algebraic simplifications, custom operator fusion, and hardware lowering.

```mermaid
flowchart LR
  GM["FX GraphModule (gm.graph.nodes)"] --> Rewrite["subgraph_rewriter.replace_pattern / Manual Node Pass"]
  Rewrite --> Elim["gm.graph.eliminate_dead_code() + gm.recompile()"]
  Elim --> PostGrad["inductor_config.post_grad_custom_post_pass (CustomGraphPass)"]
  PostGrad --> Lower["TorchInductor IR Lowering & Triton Codegen"]
```

## 1. Manual FX Graph Optimization Primitives

1. **Algebraic Identity & Strength Reduction**: Replacing `x + 0 -> x`, `x * 1 -> x`, or slow transcendental sequences (`x * torch.sigmoid(x) -> F.silu(x)`).
2. **Common Subexpression Elimination (CSE)**: Hashing `(node.op, node.target, node.args, sorted_kwargs)` for pure ops so duplicate computations reuse the first SSA `Node` via `dup.replace_all_uses_with(canonical)`.
3. **Dead Code Elimination (DCE)**: `graph.eliminate_dead_code()` removes side-effect-free nodes with `len(node.users) == 0` in reverse topological order. Always call `gm.recompile()` + `gm.graph.lint()` after mutating an FX graph!

## 2. Declarative Pattern Matching (`subgraph_rewriter`)

`torch.fx.subgraph_rewriter.replace_pattern(gm, pattern_fn, replacement_fn)` traces `pattern_fn` and `replacement_fn` into FX graphs, finds all isomorphic subgraphs inside `gm`, and splices in `replacement_fn` automatically.

## 3. Injecting a `CustomGraphPass` into TorchInductor

Inductor exposes `inductor_config.post_grad_custom_pre_pass` and `post_grad_custom_post_pass`:
- Receive the **post-AOTAutograd ATen FX `Graph`** (`aten.mm.default`, `aten.mul.Tensor`, `aten.sigmoid.default`, etc.) right before Inductor lowers ATen nodes to loop-level IR.
- Subclass `torch._inductor.custom_graph_pass.CustomGraphPass` with `__call__(self, graph)` and `uuid(self)` (for Inductor's `fx_graph_cache` key).

## Run

```bash
make run SCRIPT=tasks/15/fx_passes_and_graph_opt.py
make run SCRIPT=tasks/15/exercise.py
make run SCRIPT=tasks/15/exercise.py -- --check-solution
```
