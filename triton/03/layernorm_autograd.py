"""Task 03: LayerNorm Forward & Backward (`torch.autograd.Function`), Atomics & Philox Dropout.

Demonstrates:
  1. Forward LayerNorm saving `(mean, rstd)` per row (`tl.rsqrt`)
  2. Backward LayerNorm computing `dX` in registers + accumulating `dW, dB` into `GROUP_M`
     FP32 partial buffers via `tl.atomic_add` (avoiding single-address L2 contention)
  3. Full `torch.autograd.Function` wrapper verified against PyTorch autograd
  4. Zero-mask-memory Seeded Dropout forward + backward using counter-based Philox `tl.rand`
"""

import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    stride_xm,
    stride_ym,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)

    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_centered * rstd * w + b
    tl.store(y_ptr + row * stride_ym + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def layernorm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    mean_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    stride_dym,
    stride_xm,
    stride_dxm,
    stride_pm,
    N,
    GROUP_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)

    x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
    wdy = tl.where(mask, w * dy, 0.0)

    c1 = tl.sum(x_hat * wdy, axis=0) / N
    c2 = tl.sum(wdy, axis=0) / N
    dx = (wdy - (x_hat * c1 + c2)) * rstd
    tl.store(dx_ptr + row * stride_dxm + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    # Shard atomic updates across GROUP_M rows to avoid L2 serialization when M is large.
    group_id = row % GROUP_M
    dw_contrib = dy * x_hat
    db_contrib = dy
    tl.atomic_add(dw_partial_ptr + group_id * stride_pm + cols, dw_contrib, mask=mask)
    tl.atomic_add(db_partial_ptr + group_id * stride_pm + cols, db_contrib, mask=mask)


class TritonLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5
    ) -> torch.Tensor:
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.reshape(-1, N)
        M = x_2d.shape[0]
        assert N <= 8192, "Single-tile LayerNorm demo expects N <= 8192"

        y_2d = torch.empty_like(x_2d)
        mean = torch.empty(M, device=x.device, dtype=torch.float32)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)

        block_n = triton.next_power_of_2(N)
        num_warps = 4 if block_n <= 1024 else (8 if block_n <= 2048 else 16)

        layernorm_fwd_kernel[(M,)](
            x_2d,
            weight,
            bias,
            y_2d,
            mean,
            rstd,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, mean, rstd)
        ctx.block_n = block_n
        ctx.num_warps = num_warps
        ctx.orig_shape = orig_shape
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, mean, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        dy_2d = dy.reshape(M, N)
        dx_2d = torch.empty_like(x_2d)

        group_m = min(64, M)
        dw_partial = torch.zeros((group_m, N), device=x_2d.device, dtype=torch.float32)
        db_partial = torch.zeros((group_m, N), device=x_2d.device, dtype=torch.float32)

        layernorm_bwd_kernel[(M,)](
            dy_2d,
            x_2d,
            weight,
            mean,
            rstd,
            dx_2d,
            dw_partial,
            db_partial,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_2d.stride(0),
            dw_partial.stride(0),
            N,
            GROUP_M=group_m,
            BLOCK_N=ctx.block_n,
            num_warps=ctx.num_warps,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        db = db_partial.sum(dim=0).to(weight.dtype)
        return dx_2d.reshape(ctx.orig_shape), dw, db, None


# ---------------------------------------------------------------------------
# Stateless Seeded Dropout with Philox PRNG (`tl.rand`)
# ---------------------------------------------------------------------------
@triton.jit
def seeded_dropout_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(in_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # Deterministic Philox uniform [0, 1) from (seed, offsets) — zero mask storage!
    random_u = tl.rand(seed, offsets)
    keep = random_u > p
    out = tl.where(keep, x / (1.0 - p), 0.0)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


class TritonSeededDropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
        assert x.is_contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        seeded_dropout_kernel[(triton.cdiv(n, 1024),)](x, out, n, p, seed, BLOCK_SIZE=1024)
        ctx.p = p
        ctx.seed = seed
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        dy_c = dy.contiguous()
        dx = torch.empty_like(dy_c)
        n = dy_c.numel()
        # Re-running with the SAME seed applies the exact same mask & 1/(1-p) scaling to dy!
        seeded_dropout_kernel[(triton.cdiv(n, 1024),)](
            dy_c, dx, n, ctx.p, ctx.seed, BLOCK_SIZE=1024
        )
        return dx, None, None


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify LayerNorm forward + backward gradients in fp32 and fp16.
    for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 2e-2)]:
        M, N = 257, 768
        x_ref = (torch.randn(M, N, device="cuda", dtype=dtype) * 0.5 + 0.2).requires_grad_(True)
        w_ref = torch.randn(N, device="cuda", dtype=dtype, requires_grad=True)
        b_ref = torch.randn(N, device="cuda", dtype=dtype, requires_grad=True)
        dy = torch.randn(M, N, device="cuda", dtype=dtype) * 0.1

        x_tri = x_ref.detach().clone().requires_grad_(True)
        w_tri = w_ref.detach().clone().requires_grad_(True)
        b_tri = b_ref.detach().clone().requires_grad_(True)

        y_ref = torch.nn.functional.layer_norm(x_ref, (N,), w_ref, b_ref, eps=1e-5)
        y_ref.backward(dy)

        y_tri = TritonLayerNorm.apply(x_tri, w_tri, b_tri, 1e-5)
        y_tri.backward(dy)

        torch.testing.assert_close(y_tri, y_ref, atol=tol, rtol=tol)
        torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(b_tri.grad, b_ref.grad, atol=tol, rtol=tol)

    # 2. Verify Seeded Philox Dropout forward/backward determinism and zero-mask reproducibility.
    x_drop = torch.ones(16_384, device="cuda", dtype=torch.float32, requires_grad=True)
    y_drop1 = TritonSeededDropout.apply(x_drop, 0.25, 42)
    y_drop2 = TritonSeededDropout.apply(x_drop.detach(), 0.25, 42)
    torch.testing.assert_close(y_drop1, y_drop2)
    grad_out = torch.randn_like(y_drop1)
    y_drop1.backward(grad_out)
    expected_dx = torch.where(y_drop1.detach() > 0, grad_out / 0.75, torch.zeros_like(grad_out))
    torch.testing.assert_close(x_drop.grad, expected_dx)
    assert 0.95 < y_drop1.mean().item() < 1.05, "Unbiased expectation check failed"

    print("[Task 03] LayerNorm fwd/bwd autograd + Seeded Philox Dropout verified!")

    # 3. Benchmark LayerNorm forward+backward vs PyTorch.
    M, N = 4096, 1024
    x = torch.randn(M, N, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.ones(N, device="cuda", dtype=torch.float16, requires_grad=True)
    b = torch.zeros(N, device="cuda", dtype=torch.float16, requires_grad=True)
    dy = torch.randn_like(x)

    def run_triton_fwd_bwd():
        x.grad = w.grad = b.grad = None
        y = TritonLayerNorm.apply(x, w, b, 1e-5)
        y.backward(dy)

    def run_torch_fwd_bwd():
        x.grad = w.grad = b.grad = None
        y = torch.nn.functional.layer_norm(x, (N,), w, b, eps=1e-5)
        y.backward(dy)

    tri_ms = triton.testing.do_bench(run_triton_fwd_bwd, warmup=25, rep=100)
    tor_ms = triton.testing.do_bench(run_torch_fwd_bwd, warmup=25, rep=100)
    print(f"  LayerNorm fwd+bwd ({M}x{N} fp16): Triton={tri_ms:.4f} ms | PyTorch={tor_ms:.4f} ms")


if __name__ == "__main__":
    main()
