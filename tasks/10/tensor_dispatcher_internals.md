# Task 10: PyTorch Core Runtime — TensorImpl, Dispatcher, FakeTensor & Custom Subclasses

Before TorchDynamo or TorchInductor ever sees an operator, PyTorch's C++ runtime resolves **memory layout** and **operator dispatch**. Understanding these four primitives makes every downstream PT2 mechanism (`FakeTensorMode`, functionalization, TorchAO quantized weights, custom ops) transparent.

```mermaid
flowchart LR
  Call["torch.add(x, y)"] --> Schema["ATen Operator Schema (aten::add.Tensor)"]
  Schema --> TLS["DispatchKeySet = TLS Include ∪ x.key_set ∪ y.key_set - TLS Exclude"]
  TLS --> PyDisp["Python / TorchDispatchMode (__torch_dispatch__)"]
  PyDisp --> Auto["AutogradCUDA (VariableType tape / saved_tensors)"]
  Auto --> Backend["CUDA / CompositeImplicitAutograd (ATen / cuBLAS kernel)"]
```

## 1. `TensorImpl` vs `UntypedStorage`

Every `torch.Tensor` is a lightweight metadata header (`c10::TensorImpl`) pointing to a reference-counted byte buffer (`c10::StorageImpl` / `untyped_storage()`):

$$\text{byte\_address}(i_0, \dots, i_{d-1}) = \text{data\_ptr} + \text{itemsize} \cdot \left(\text{storage\_offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}[k]\right)$$

- **Zero-copy views** (`transpose`, `view`, `expand`, `as_strided`, slicing) allocate a new `TensorImpl` sharing the **same** `UntypedStorage`.
- **Broadcasting** sets $\text{stride}[k] = 0$ along expanded dimensions so multiple logical coordinates read the same physical memory address.
- **CUDA Caching Allocator** (`c10::cuda::CUDACachingAllocator`) sub-allocates blocks from `cudaMallocAsync`/driver pools: `del tensor` returns blocks to PyTorch's stream-ordered pool (`memory_reserved()`) rather than calling `cudaFree()`.

## 2. The C10 Dispatcher & `DispatchKeySet`

Every ATen operator (`torch.ops.aten.mm.default`) owns a dispatch table indexed by priority-ordered `DispatchKey` bits (`Functionalize` $\to$ `PythonDispatcher` / `Python` $\to$ `AutogradCUDA` $\to$ `AutocastCUDA` $\to$ `CUDA`).
- `torch._C._dispatch_keys(tensor)` inspects the exact `DispatchKeySet` bitmask carried on a tensor.
- `TorchDispatchMode` pushes a Python handler onto thread-local dispatch state, intercepting **every** ATen call (including factory ops like `torch.empty`) without modifying model code—this is how flop counters, op loggers, and `ProxyTorchDispatchMode` (`make_fx`) work.

## 3. `FakeTensorMode` & Meta Tracing

How does `torch.compile` trace a 70B-parameter model on a single GPU without allocating weights or activations?
- `FakeTensor` is a `Tensor` subclass dispatched on `DispatchKey.Meta` + Python dispatch that carries real `shape`, `stride`, `dtype`, and `device="cuda:0"`, while allocating **0 bytes** of GPU memory.
- Meta implementations compute output shapes, strides, and aliasing rules symbolically (`SymInt`).

## 4. Traceable Wrapper Tensor Subclasses (`__tensor_flatten__`)

Libraries like **TorchAO** and **DTensor** represent quantized or sharded weights as `torch.Tensor` subclasses (`torch.Tensor._make_wrapper_subclass`) that override `__torch_dispatch__`.
To compile cleanly through `torch.compile(..., fullgraph=True)` without graph breaks, a wrapper subclass implements:
1. `__tensor_flatten__(self) -> (inner_tensor_attr_names, metadata_ctx)`
2. `__tensor_unflatten__(cls, inner_tensors_dict, metadata_ctx, outer_size, outer_stride)`
3. `return_and_correct_aliasing(func, args, kwargs, out)` inside `__torch_dispatch__`.

AOTAutograd unwraps the inner tensors at graph boundaries, lets Inductor fuse the dequantization math directly into consumer Triton kernels, and re-wraps outputs if needed!

## Run

```bash
make run SCRIPT=tasks/10/tensor_dispatcher_internals.py
make run SCRIPT=tasks/10/exercise.py
make run SCRIPT=tasks/10/exercise.py -- --check-solution
```
