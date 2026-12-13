# Task 11: Autograd Engine Internals, Saved-Tensor Hooks, Checkpointing & Compiled Autograd

PyTorch offers **two** complementary automatic-differentiation execution models:
1. **Eager C++ Autograd Engine** (`torch::autograd::Engine`): records a dynamic tape (`Node` / `grad_fn` DAG) during the forward pass and evaluates vector-Jacobian products (VJPs) concurrently on backward queues.
2. **AOTAutograd + Compiled Autograd** (`torch._functorch.aot_autograd` & `torch._dynamo.compiled_autograd`): traces backward execution into static FX graphs that TorchInductor fuses and compiles.

```mermaid
flowchart TB
  subgraph Eager_Tape ["Eager Dynamic Autograd Tape"]
    X["Leaf x (requires_grad=True)"] --> Acc["AccumulateGrad (.grad)"]
    Mul["MulBackward0 (saved: x, y)"] -->|next_functions| Acc
    Sum["SumBackward0"] -->|next_functions| Mul
  end
  subgraph Compiled_AD ["Compiled Autograd / AOTAutograd"]
    Tape["C++ Autograd Graph"] -->|compiled_autograd._enable| FX["Whole-Backward FX Graph"]
    FX --> Ind["TorchInductor Fused Backward Kernels"]
  end
```

## 1. `grad_fn`, `next_functions`, and the `_version` Counter

- Every non-leaf tensor resulting from a differentiable op holds a `grad_fn` (`torch.autograd.graph.Node`) whose `.next_functions` point toward upstream `Node`s and leaf `AccumulateGrad` sinks.
- Every tensor storage tracks an integer `._version` incremented on **every** in-place mutation (`add_`, slice assignment). When an op saves a tensor for backward, C++ `SavedVariable` snapshots its `_version`; if mutated before `.backward()`, the engine raises an immediate `RuntimeError` rather than computing silent garbage gradients.

## 2. `saved_tensors_hooks` (Activation Compression / Offloading)

 Activation memory—not model weights—dominates training VRAM at long sequence lengths. `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)` intercepts every tensor saved onto the autograd tape, allowing transparent:
- **CPU pinned-memory offloading** (`tensor.to("cpu", non_blocking=True)`), or
- **Low-bit quantization** (packing `FP16`/`FP32` activations to `FP8`/`INT8` during forward and dequantizing on the fly during backward).

## 3. Custom `torch.autograd.Function` & `gradcheck`

When writing custom fused kernels or numerically stabilized math, subclass `torch.autograd.Function`:
- `forward(ctx, ...)` saves minimal state via `ctx.save_for_backward(...)`.
- `backward(ctx, grad_out)` returns one gradient per `forward` input (`None` for non-tensor args).
- Always validate analytical derivatives against FP64 central finite differences ($\frac{f(x+\epsilon) - f(x-\epsilon)}{2\epsilon}$) using `torch.autograd.gradcheck`.

## 4. Activation Checkpointing & Compiled Autograd

- `torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)` discards intermediate activations inside `block` during forward and re-runs `block` during backward, trading $\sim 33\%$ extra compute for dramatic $O(\sqrt{L})$ or $O(1)$ per-layer activation memory. Under `torch.compile`, AOTAutograd respects checkpoint tags or runs a **min-cut max-flow partitioner** (`min_cut_rematerialization_partition`) to automatically recompute cheap pointwise ops instead of saving them to HBM!
- `torch._dynamo.compiled_autograd._enable(torch.compile)` hooks the C++ autograd engine at `loss.backward()` time, tracing the entire backward graph across graph breaks and `AccumulateGrad` parameter accumulations into Inductor.

## Run

```bash
make run SCRIPT=tasks/11/autograd_engine_internals.py
make run SCRIPT=tasks/11/exercise.py
make run SCRIPT=tasks/11/exercise.py -- --check-solution
```
