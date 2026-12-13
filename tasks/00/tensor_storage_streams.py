"""Task 00 Supplement: Tensor Storage, Strides/Views, CUDA Caching Allocator & Streams."""

from __future__ import annotations

import torch


def demo_views_strides_and_memory_format() -> None:
    print("=== 1. TensorImpl Metadata, Zero-Copy Views & Channels-Last Strides ===")
    x = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6)
    x_t = x.t()
    x_sub = x[1:4, ::2]
    x_bcast = x[:, :1].expand(4, 8)

    base_ptr = x.untyped_storage().data_ptr()
    for label, tensor in [
        ("x (contiguous)", x),
        ("x.t()", x_t),
        ("x[1:4, ::2]", x_sub),
        ("expand(4, 8)", x_bcast),
    ]:
        same_storage = tensor.untyped_storage().data_ptr() == base_ptr
        print(
            f"  {label:16s} shape={str(tuple(tensor.shape)):8s} "
            f"stride={str(tensor.stride()):10s} offset={tensor.storage_offset():2d} "
            f"contig={str(tensor.is_contiguous()):5s} shared={same_storage}"
        )

    nhwc = torch.randn(2, 16, 8, 8, device="cuda").to(memory_format=torch.channels_last)
    print(
        f"  4D channels_last shape={tuple(nhwc.shape)} stride={nhwc.stride()} "
        f"is_channels_last={nhwc.is_contiguous(memory_format=torch.channels_last)}"
    )


def demo_caching_allocator() -> None:
    print("\n=== 2. CUDA Caching Allocator: Allocated vs Reserved Pool ===")
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated()
    buf = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)  # 4 MiB
    alloc_live = torch.cuda.memory_allocated() - base_alloc
    reserved_live = torch.cuda.memory_reserved()
    first_ptr = buf.data_ptr()

    del buf
    alloc_after_del = torch.cuda.memory_allocated() - base_alloc
    reserved_after_del = torch.cuda.memory_reserved()

    # Reallocate identical size: hits cached block in O(1) at the exact same address!
    buf2 = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)
    reused_same_ptr = buf2.data_ptr() == first_ptr
    del buf2

    print(
        f"  Live 4 MiB tensor : allocated_delta={alloc_live / (1024**2):.2f} MiB, "
        f"reserved_pool={reserved_live / (1024**2):.2f} MiB"
    )
    print(
        f"  After `del buf`   : allocated_delta={alloc_after_del / (1024**2):.2f} MiB, "
        f"reserved_pool={reserved_after_del / (1024**2):.2f} MiB (block kept in pool)"
    )
    print(f"  Next 4 MiB alloc reused exact same GPU pointer: {reused_same_ptr}")


def demo_streams_and_record_stream() -> None:
    print("\n=== 3. Non-Default CUDA Streams, `wait_stream` & `record_stream` ===")
    default_stream = torch.cuda.current_stream()
    worker_stream = torch.cuda.Stream()

    x = torch.randn(512, 512, device="cuda")
    w = torch.randn(512, 512, device="cuda")
    prod = x @ w  # Produced on default_stream

    # Make worker_stream wait on the GPU (no CPU stall!) until `prod` is ready
    worker_stream.wait_stream(default_stream)
    with torch.cuda.stream(worker_stream):
        # Protect `prod` from premature reuse if `del prod` runs on CPU before worker_stream finishes
        prod.record_stream(worker_stream)
        out = torch.relu(prod + 1.0)

    del prod
    # Make default_stream wait for worker_stream before reading `out` on default_stream
    default_stream.wait_stream(worker_stream)
    checksum = float(out.mean().item())
    print(f"  Cross-stream handoff + `record_stream` completed cleanly (mean={checksum:.4f})")


def main() -> None:
    demo_views_strides_and_memory_format()
    demo_caching_allocator()
    demo_streams_and_record_stream()


if __name__ == "__main__":
    main()
