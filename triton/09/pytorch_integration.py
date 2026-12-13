"""Task 09: PyTorch `torch.compile(fullgraph=True)` Integration (`@triton_op`) & Persistent Kernels.

Demonstrates:
  1. SM-Persistent RMSNorm (`grid = (min(M, NUM_SMS),)`) keeping `weight` in registers across rows
  2. Wrapping forward & backward Triton kernels with `@torch.library.triton_op` + `wrap_triton`
  3. Zero-graph-break `torch.compile(..., fullgraph=True)` training step (fwd + bwd) with surrounding
     Inductor-fused ops
  4. Latency comparison: 1-CTA-per-row RMSNorm vs SM-Persistent RMSNorm vs Eager PyTorch
"""

import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl


@triton.jit
def non_persistent_rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, stride_xm, stride_ym, N, eps, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_ym + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def persistent_rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_xm,
    stride_ym,
    M,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    start_row = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Key Persistent Kernel win: `w` is loaded ONCE per SM and stays in registers for ALL rows!
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    for row in range(start_row, M, num_progs):
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        tl.store(rstd_ptr + row, rstd)
        y = (x * rstd * w).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + row * stride_ym + cols, y, mask=mask)


@triton.jit
def persistent_rmsnorm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    stride_dym,
    stride_xm,
    stride_dxm,
    stride_dwm,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Persistent backward bonus: each SM accumulates its own private `dw_acc` in registers across ALL
    # its assigned rows and writes ONCE to `dw_partial[pid, :]` — NO `tl.atomic_add` contention at all!
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for row in range(pid, M, num_progs):
        dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        x_hat = x * rstd
        wdy = w * dy
        c1 = tl.sum(x_hat * wdy, axis=0) / N
        dx = (wdy - x_hat * c1) * rstd
        tl.store(dx_ptr + row * stride_dxm + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        dw_acc += dy * x_hat

    tl.store(dw_partial_ptr + pid * stride_dwm + cols, dw_acc, mask=mask)


NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count


@triton_op("ai_compiler_tutorial::persistent_rmsnorm_fwd", mutates_args=())
def persistent_rmsnorm_fwd(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    y = torch.empty_like(x)
    rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
    BLOCK_N = triton.next_power_of_2(N)
    # 2 CTAs per SM gives great latency hiding while keeping `dw_partial` tiny!
    num_ctas = min(M, NUM_SMS * 2)
    wrap_triton(persistent_rmsnorm_fwd_kernel)[(num_ctas,)](
        x,
        weight,
        y,
        rstd,
        x.stride(0),
        y.stride(0),
        M,
        N,
        eps,
        BLOCK_N=BLOCK_N,
        num_warps=4 if BLOCK_N <= 1024 else 8,
    )
    return y, rstd


@triton_op("ai_compiler_tutorial::persistent_rmsnorm_bwd", mutates_args=())
def persistent_rmsnorm_bwd(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    dy_c = dy.contiguous()
    dx = torch.empty_like(x)
    BLOCK_N = triton.next_power_of_2(N)
    num_ctas = min(M, NUM_SMS * 2)
    # Lock-free private per-CTA accumulator buffer `[num_ctas, N]`, reduced at the end!
    dw_partial = torch.empty((num_ctas, N), device=x.device, dtype=torch.float32)

    wrap_triton(persistent_rmsnorm_bwd_kernel)[(num_ctas,)](
        dy_c,
        x,
        weight,
        rstd,
        dx,
        dw_partial,
        dy_c.stride(0),
        x.stride(0),
        dx.stride(0),
        dw_partial.stride(0),
        M,
        N,
        BLOCK_N=BLOCK_N,
        num_warps=4 if BLOCK_N <= 1024 else 8,
    )
    dw = dw_partial.sum(dim=0).to(weight.dtype)
    return dx, dw


def _setup_context(ctx, inputs, output):
    x, weight, _eps = inputs
    _y, rstd = output
    ctx.save_for_backward(x, weight, rstd)


def _backward(ctx, dy, _drstd):
    x, weight, rstd = ctx.saved_tensors
    dx, dw = persistent_rmsnorm_bwd(dy, x, weight, rstd)
    return dx, dw, None


persistent_rmsnorm_fwd.register_autograd(_backward, setup_context=_setup_context)


def persistent_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    y, _ = persistent_rmsnorm_fwd(x, weight, eps)
    return y


def reference_block(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    h = x + residual
    hf = h.float()
    normed = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float()).to(x.dtype)
    return torch.nn.functional.silu(normed)


def triton_block(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # Surrounding `+` and `silu` will be fused by TorchInductor while `persistent_rmsnorm` runs cleanly
    # inside the same `fullgraph=True` compiled graph!
    h = x + residual
    normed = persistent_rmsnorm(h, w, 1e-5)
    return torch.nn.functional.silu(normed)


def main() -> None:
    torch.manual_seed(0)
    M, N = 2048, 1024

    # 1. Verify eager AND `torch.compile(fullgraph=True)` forward + backward accuracy!
    x_ref = torch.randn((M, N), device="cuda", dtype=torch.float16, requires_grad=True)
    r_ref = torch.randn((M, N), device="cuda", dtype=torch.float16, requires_grad=True)
    w_ref = torch.randn((N,), device="cuda", dtype=torch.float16, requires_grad=True)
    dy = torch.randn((M, N), device="cuda", dtype=torch.float16)

    out_ref = reference_block(x_ref, r_ref, w_ref)
    out_ref.backward(dy)

    compiled_block = torch.compile(triton_block, fullgraph=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    r_tri = r_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)

    out_tri = compiled_block(x_tri, r_tri, w_tri)
    out_tri.backward(dy)

    torch.testing.assert_close(out_tri, out_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=2e-2, rtol=2e-2)
    print(
        f"[Task 09] `@triton_op` + `torch.compile(fullgraph=True)` forward & backward verified "
        f"(NUM_SMS={NUM_SMS}, lock-free persistent dW reduction)!"
    )

    # 2. Benchmark Non-Persistent (1 CTA/row) vs SM-Persistent RMSNorm vs Eager PyTorch.
    M_bench, N_bench = 16384, 1024
    xb = torch.randn((M_bench, N_bench), device="cuda", dtype=torch.float16)
    wb = torch.randn((N_bench,), device="cuda", dtype=torch.float16)
    yb = torch.empty_like(xb)
    rstd_b = torch.empty((M_bench,), device="cuda", dtype=torch.float32)

    non_pers_ms = triton.testing.do_bench(
        lambda: non_persistent_rmsnorm_fwd_kernel[(M_bench,)](
            xb, wb, yb, rstd_b, xb.stride(0), yb.stride(0), N_bench, 1e-5, BLOCK_N=1024, num_warps=4
        ),
        warmup=25,
        rep=100,
    )
    pers_ms = triton.testing.do_bench(
        lambda: persistent_rmsnorm_fwd_kernel[(NUM_SMS * 2,)](
            xb,
            wb,
            yb,
            rstd_b,
            xb.stride(0),
            yb.stride(0),
            M_bench,
            N_bench,
            1e-5,
            BLOCK_N=1024,
            num_warps=4,
        ),
        warmup=25,
        rep=100,
    )
    eager_ms = triton.testing.do_bench(
        lambda: torch.nn.functional.rms_norm(xb, (N_bench,), wb, 1e-5), warmup=25, rep=100
    )

    total_bytes = (2 * M_bench * N_bench + N_bench) * 2
    print(f"\nRMSNorm Forward ({M_bench} x {N_bench}, fp16):")
    print(
        f"  PyTorch F.rms_norm          : {eager_ms:.4f} ms ({total_bytes / (eager_ms * 1e-3) / 1e9:.1f} GB/s)"
    )
    print(
        f"  Triton 1-CTA/row (16K CTAs) : {non_pers_ms:.4f} ms ({total_bytes / (non_pers_ms * 1e-3) / 1e9:.1f} GB/s)"
    )
    print(
        f"  Triton SM-Persistent ({NUM_SMS * 2:2d} CTAs): {pers_ms:.4f} ms "
        f"({total_bytes / (pers_ms * 1e-3) / 1e9:.1f} GB/s)"
    )


if __name__ == "__main__":
    main()
