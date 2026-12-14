"""Exercise 08: Hand-Written Triton Fused GEMM + Bias + ReLU vs TorchInductor.

Run:
  make run SCRIPT=tasks/08/exercise.py
  .venv/bin/python tasks/08/exercise.py --check-solution
"""

from __future__ import annotations

import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def starter_gemm_bias_relu_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # TODO: Compute 2D tile `(offs_m, offs_n)`, accumulate `tl.dot(a, b)` in fp32 across `K`,
    # add 1D `bias[offs_n]` in registers, apply ReLU (`tl.maximum(acc, 0.0)`), and store to `c_ptr`.
    # Each coordinate of the 2D launch grid selects one output tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    valid_m = offs_m < M
    valid_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        # Zero-fill out-of-bounds lanes so partial tiles do not affect the dot product.
        valid_k = k0 + offs_k < K
        a = tl.load(a_ptrs, mask=valid_m[:, None] & valid_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=valid_k[:, None] & valid_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Broadcast the per-column bias across tile rows and apply ReLU before storing.
    bias = tl.load(bias_ptr + offs_n, mask=valid_n, other=0.0).to(tl.float32)
    out = tl.maximum(acc + bias[None, :], 0.0).to(tl.float16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, out, mask=valid_m[:, None] & valid_n[None, :])


@triton.jit
def solution_gemm_bias_relu_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_rem = K - k0
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    out = tl.maximum(acc + bias[None, :], 0.0).to(tl.float16)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, out, mask=c_mask)


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    M, N, K = 300, 260, 192  # Non-multiples of 64 test edge masking!
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    bias = torch.randn(N, device="cuda", dtype=torch.float16)
    c = torch.empty((M, N), device="cuda", dtype=torch.float16)

    kernel = solution_gemm_bias_relu_kernel if use_solution else starter_gemm_bias_relu_kernel
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    kernel[grid](
        a,
        b,
        bias,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=32,
    )

    inductor_ref = torch.compile(lambda x, w, bi: torch.relu(x @ w + bi))(a, b, bias)
    torch.testing.assert_close(c, inductor_ref, rtol=1e-2, atol=1e-2)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 08 verified: hand-written Triton GEMM+bias+ReLU matches Inductor on ({M}, {N}, {K})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 08 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
