"""Task 10: TensorImpl Storage/Strides, C10 Dispatcher, FakeTensorMode & Traceable Subclasses."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode, return_and_correct_aliasing
from torch._inductor.utils import run_and_get_code

aten = torch.ops.aten


def demo_storage_views_and_allocator() -> None:
    print("=== 1. TensorImpl Metadata vs UntypedStorage & CUDA Caching Allocator ===")
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated()

    x = torch.randn(256, 512, device="cuda", dtype=torch.float32)
    after_x = torch.cuda.memory_allocated()
    view_t = x.t()
    view_bcast = x[:, :1].expand(256, 1024)

    print(
        f"  x shape={tuple(x.shape)} stride={x.stride()} ptr=0x{x.untyped_storage().data_ptr():x}"
    )
    print(
        f"  x.t() shape={tuple(view_t.shape)} stride={view_t.stride()} "
        f"shares_storage={view_t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()}"
    )
    print(
        f"  expand stride={view_bcast.stride()} (stride=0 broadcasts without copying) "
        f"extra_bytes={torch.cuda.memory_allocated() - after_x}"
    )

    del x, view_t, view_bcast
    print(
        f"  After del: allocated_delta={torch.cuda.memory_allocated() - base_alloc} B, "
        f"cached_pool_reserved={torch.cuda.memory_reserved() / 1024:.1f} KiB"
    )


class OpCounterDispatchMode(TorchDispatchMode):
    """Intercepts every ATen operator entering the C++ dispatcher."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        name = str(func)
        self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **kwargs)


def demo_dispatcher_and_fake_tensors() -> None:
    print("\n=== 2. DispatchKeySet, TorchDispatchMode & Zero-Memory FakeTensorMode ===")
    t = torch.randn(4, 4, device="cuda", requires_grad=True)
    key_set = torch._C._dispatch_keys(t)
    print(f"  CUDA leaf tensor DispatchKeySet: {key_set}")

    a = torch.randn(64, 64, device="cuda")
    b = torch.randn(64, 64, device="cuda")
    with OpCounterDispatchMode() as mode:
        _ = torch.nn.functional.gelu(a @ b + 1.0)
    print(f"  Dispatched ATen ops for `gelu(a @ b + 1)`: {mode.counts}")

    alloc_before = torch.cuda.memory_allocated()
    with FakeTensorMode() as fake_mode:
        # Simulate a 32 GiB activation @ weight matmul on a 4 GB GPU in 0 bytes!
        fake_x = torch.empty((4096, 16384), device="cuda", dtype=torch.float16)
        fake_w = torch.empty((16384, 16384), device="cuda", dtype=torch.float16)
        fake_out = fake_x @ fake_w
    alloc_after = torch.cuda.memory_allocated()
    assert alloc_after == alloc_before
    print(
        f"  FakeTensor 32K GEMM traced in 0 GPU bytes ({type(fake_mode).__name__}): "
        f"out={fake_out.shape} dtype={fake_out.dtype} device={fake_out.device}"
    )


class SymmetricInt8Tensor(torch.Tensor):
    """Minimal TorchAO-style per-row INT8 quantized tensor subclass traceable by `torch.compile`."""

    @staticmethod
    def __new__(cls, qdata: torch.Tensor, scale: torch.Tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            qdata.shape,
            strides=qdata.stride(),
            storage_offset=qdata.storage_offset(),
            dtype=scale.dtype,
            device=qdata.device,
            requires_grad=False,
        )

    def __init__(self, qdata: torch.Tensor, scale: torch.Tensor) -> None:
        self.qdata = qdata
        self.scale = scale

    @classmethod
    def from_float(cls, w: torch.Tensor) -> "SymmetricInt8Tensor":
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        qdata = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        return cls(qdata, scale)

    def __repr__(self) -> str:
        return f"SymmetricInt8Tensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"

    def dequantize(self) -> torch.Tensor:
        return self.qdata.to(self.scale.dtype) * self.scale

    def __tensor_flatten__(self):
        return ["qdata", "scale"], None

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, meta, outer_size, outer_stride):
        del meta, outer_size, outer_stride
        return cls(inner_tensors["qdata"], inner_tensors["scale"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        if func in (aten.mm.default, aten.linear.default):
            unwrapped_args = [
                a.dequantize() if isinstance(a, SymmetricInt8Tensor) else a for a in args
            ]
            return func(*unwrapped_args, **kwargs)
        if func in (aten.t.default, aten.permute.default, aten.transpose.int):
            q_view = func(args[0].qdata, *args[1:], **kwargs)
            s_view = func(args[0].scale, *args[1:], **kwargs)
            out = SymmetricInt8Tensor(q_view, s_view)
            return return_and_correct_aliasing(func, args, kwargs, out)
        if func in (aten.detach.default, aten.clone.default):
            out = SymmetricInt8Tensor(func(args[0].qdata, **kwargs), func(args[0].scale, **kwargs))
            return return_and_correct_aliasing(func, args, kwargs, out)
        unwrapped_args = [a.dequantize() if isinstance(a, SymmetricInt8Tensor) else a for a in args]
        return func(*unwrapped_args, **kwargs)


def demo_traceable_tensor_subclass() -> None:
    print("\n=== 3. Traceable Quantized Wrapper Subclass under `torch.compile(fullgraph=True)` ===")
    torch.manual_seed(0)
    x = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    w_fp16 = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 0.1
    w_int8 = SymmetricInt8Tensor.from_float(w_fp16)

    def linear_gelu(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(torch.nn.functional.linear(inp, weight))

    eager_out = linear_gelu(x, w_int8)
    compiled = torch.compile(linear_gelu, fullgraph=True)
    comp_out, codes = run_and_get_code(compiled, x, w_int8)

    torch.testing.assert_close(comp_out, eager_out, rtol=1e-3, atol=1e-3)
    fp16_bytes = w_fp16.numel() * w_fp16.element_size()
    int8_bytes = (
        w_int8.qdata.numel() * w_int8.qdata.element_size()
        + w_int8.scale.numel() * w_int8.scale.element_size()
    )
    has_int8_dequant_kernel = "*i8" in codes[0] and "*fp16" in codes[0]
    assert has_int8_dequant_kernel, "Expected Inductor codegen to fuse INT8 -> FP16 dequantization"
    print(
        f"  Weight memory: FP16={fp16_bytes / 1024:.1f} KiB -> Subclass={int8_bytes / 1024:.1f} KiB | "
        f"Inductor compiled INT8 dequantization cleanly: {has_int8_dequant_kernel}"
    )


def main() -> None:
    demo_storage_views_and_allocator()
    demo_dispatcher_and_fake_tensors()
    demo_traceable_tensor_subclass()


if __name__ == "__main__":
    main()
