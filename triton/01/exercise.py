"""Task 01 Exercise: Strided 2D Affine Sub-Matrix Fused Scale + Bias + GELU via `make_block_ptr`.

Goal:
  Given a potentially non-contiguous 2D matrix `X` of shape `(M, N)`, row vector `row_scale` `(M,)`,
  and column vector `col_bias` `(N,)`, compute in a single 2D tiled kernel:
      Y[m, n] = gelu_tanh(X[m, n] * row_scale[m] + col_bias[n])
  using `tl.make_block_ptr(..., boundary_check=(0, 1), padding_option="zero")` for `X` and `Y`.

  Tanh-approx GELU formula:
      0.5 * z * (1.0 + tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)))
  Hint: `tl.extra.cuda.libdevice.tanh(val)` computes fastfp32 device `tanh`.

Run:
  make run SCRIPT=triton/01/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def fused_2d_affine_gelu_kernel(
    x_ptr,
    row_scale_ptr,
    col_bias_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # TODO(Task 01):
    # 1. Construct 2D block pointers for `X` and `Y` at `(pid_m * BLOCK_M, pid_n * BLOCK_N)`
    #    with `order=(1, 0)` and load `x` with `boundary_check=(0, 1), padding_option="zero"`.
    # 2. Load 1D `row_scale` `[BLOCK_M]` and `col_bias` `[BLOCK_N]` with 1D masks (`< M`, `< N`).
    # 3. Broadcast `z = x * row_scale[:, None] + col_bias[None, :]` in `tl.float32`.
    # 4. Apply tanh-GELU via `tl.extra.cuda.libdevice.tanh(...)` and store to `Y`'s block pointer.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    y_blk = tl.make_block_ptr(
        base=y_ptr,
        shape=(M, N),
        strides=(stride_ym, stride_yn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    tl.store(
        y_blk,
        tl.zeros((BLOCK_M, BLOCK_N), dtype=y_ptr.dtype.element_ty),
        boundary_check=(0, 1),
    )


@triton.jit
def solution_fused_2d_affine_gelu_kernel(
    x_ptr,
    row_scale_ptr,
    col_bias_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    x_blk = tl.make_block_ptr(
        base=x_ptr,
        shape=(M, N),
        strides=(stride_xm, stride_xn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    y_blk = tl.make_block_ptr(
        base=y_ptr,
        shape=(M, N),
        strides=(stride_ym, stride_yn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x = tl.load(x_blk, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
    rs = tl.load(row_scale_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    cb = tl.load(col_bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)

    z = x * rs[:, None] + cb[None, :]
    inner = 0.7978845608028654 * (z + 0.044715 * z * z * z)
    out = 0.5 * z * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    tl.store(y_blk, out.to(y_ptr.dtype.element_ty), boundary_check=(0, 1))


def launch(
    kernel, x: torch.Tensor, row_scale: torch.Tensor, col_bias: torch.Tensor
) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    kernel[grid](
        x,
        row_scale,
        col_bias,
        y,
        M,
        N,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return y


def reference(x: torch.Tensor, row_scale: torch.Tensor, col_bias: torch.Tensor) -> torch.Tensor:
    z = x.float() * row_scale.float()[:, None] + col_bias.float()[None, :]
    return torch.nn.functional.gelu(z, approximate="tanh").to(x.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = (
        solution_fused_2d_affine_gelu_kernel if args.check_solution else fused_2d_affine_gelu_kernel
    )
    torch.manual_seed(0)

    # Test non-multiple dimensions AND sliced strided view.
    backing = torch.randn(310, 520, device="cuda", dtype=torch.float16)
    x_view = backing[5:268, 11:490]  # shape (263, 479), stride (520, 1)
    row_scale = torch.randn(x_view.shape[0], device="cuda", dtype=torch.float16)
    col_bias = torch.randn(x_view.shape[1], device="cuda", dtype=torch.float16)

    got = launch(kernel, x_view, row_scale, col_bias)
    exp = reference(x_view, row_scale, col_bias)
    torch.testing.assert_close(got, exp, atol=1e-3, rtol=1e-3)
    print("[Task 01 Exercise] All checks passed!")


if __name__ == "__main__":
    main()
