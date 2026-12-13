# Tensor Storage, Strides, Views, CUDA Allocator & Streams

Before studying TorchDynamo or TorchInductor, every GPU systems engineer needs a crystal-clear model of how PyTorch represents tensors in memory and dispatches asynchronous work onto CUDA streams.

```mermaid
flowchart LR
  subgraph Host_Metadata ["CPU Metadata (c10::TensorImpl)"]
    X["x: shape=(4, 8), stride=(8, 1), offset=0"]
    VT["x.t(): shape=(8, 4), stride=(1, 8), offset=0"]
    SL["x[1:, ::2]: shape=(3, 4), stride=(8, 2), offset=8"]
  end
  subgraph Device_Pool ["CUDA Caching Allocator Block"]
    Store["UntypedStorage (data_ptr = 0x7f..., 128 bytes)"]
  end
  X --> Store
  VT --> Store
  SL --> Store
```

## 1. Logical Coordinates $\to$ Physical Byte Offset

A `torch.Tensor` separates **logical view metadata** (`TensorImpl`) from the **raw memory buffer** (`UntypedStorage`):

$$\text{offset}(i_0, \dots, i_{k-1}) = \text{storage\_offset} + \sum_{d=0}^{k-1} i_d \cdot \text{stride}[d]$$

- **Zero-copy views** (`t()`, `transpose()`, `permute()`, `view()`, `expand()`, `as_strided()`, basic slices) allocate a ~100-byte CPU `TensorImpl` pointing to the **exact same** `untyped_storage().data_ptr()`.
- **Contiguity**: `is_contiguous()` holds when strides match dense row-major packing ($\text{stride}[d] = \prod_{j > d} \text{shape}[j]$). Calling `.contiguous()` on a non-contiguous view allocates new storage and launches a copy kernel.
- **Channels-last (`torch.channels_last`)**: For 4D `(N, C, H, W)` tensors, channels-last keeps logical shape `(N, C, H, W)` while changing strides to `(H*W*C, 1, W*C, C)` so Tensor Core conv/norm kernels access `C` contiguously.

## 2. CUDA Caching Allocator (`CUDACachingAllocator`)

Calling hardware `cudaMalloc` / `cudaFree` synchronizes the GPU driver and stalls kernel launches. PyTorch avoids this with a stream-ordered block pool:
- `torch.cuda.memory_allocated()`: bytes currently occupied by live `UntypedStorage` buffers.
- `torch.cuda.memory_reserved()`: total bytes held by PyTorch's caching pool from the CUDA driver.
- Deleting a tensor (`del x`) returns its block to the pool immediately (`memory_allocated()` drops to 0) without calling `cudaFree` (`memory_reserved()` stays constant for instant reuse).

## 3. Asynchronous CUDA Streams & `record_stream` Lifetime Safety

All CUDA kernel launches are **asynchronous** with respect to Python:
- Work submitted to the **default stream** (`stream 0`) is serialized in submission order.
- A secondary `s = torch.cuda.Stream()` runs concurrently if independent, but requires explicit **GPU-side event dependencies** (`s.wait_stream(default_stream)`), **not** host-blocking `torch.cuda.synchronize()`.
- **Cross-stream lifetime hazard**: If tensor `t` is allocated on stream $A$, consumed asynchronously on stream $B$, and `del t` runs on CPU before stream $B$ finishes, the caching allocator may hand `t`'s memory block to a new tensor on stream $A$ while stream $B$ is still reading it! Calling `t.record_stream(B)` instructs the allocator not to recycle `t`'s block until stream $B$ passes an internal CUDA event.

## Run

```bash
make run SCRIPT=tasks/00/tensor_storage_streams.py
make run SCRIPT=tasks/00/exercise.py
make run SCRIPT=tasks/00/exercise.py -- --check-solution
```
