"""Task 04 Exercise: Split-K GEMM with `@triton.autotune(reset_to_zero=...)` and `tl.atomic_add`.

Goal:
  Standard data-parallel GEMM launches `cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N)` CTAs.
  When `M` and `N` are small (e.g., `M=64, N=64`) and `K` is huge (`K=8192`), standard GEMM
  launches only 1–4 CTAs, leaving 90% of the GPU's SMs completely idle!

  **Split-K GEMM** adds a second grid axis `split_k_id = tl.program_id(1)` in `[0, SPLIT_K)`:
    1. Partition `K` into `SPLIT_K` slices of size `k_per_split = tl.cdiv(K, SPLIT_K)`.
    2. CTA `(pid_mn, split_k_id)` loops over `k` from `split_k_id * k_per_split` up to
       `min(K, (split_k_id + 1) * k_per_split)` in steps of `BLOCK_K`.
    3. Accumulate into FP32 `acc`, then atomically add `acc` into an FP32 output buffer `C`
       using `tl.atomic_add(c_ptrs, acc, mask=c_mask)`.

  Notice how `@triton.autotune` uses `reset_to_zero=["c_ptr"]` so autotuning trials don't
  corrupt `C` across repeated benchmark runs!

Run:
  make run SCRIPT=triton/04/exercise.py -- --check-solution
"""

import argparse
import torch
import triton
import triton.language as tl

SPLITK_CONFIGS = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "SPLIT_K": 4}, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 8}, num_warps=4),
]


@triton.autotune(
    configs=SPLITK_CONFIGS,
    key=["M", "N", "K"],
    reset_to_zero=["c_ptr"],
)
@triton.jit
def splitk_matmul_kernel(
    a_ptr,
    b_ptr,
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
    SPLIT_K: tl.constexpr,
):
    # TODO(Task 04):
    # 1. Decode `pid_mn = tl.program_id(0)` into `(pid_m, pid_n)` and `pid_k = tl.program_id(1)`.
    # 2. Compute slice bounds `[k_start, k_end)` for this `pid_k` using `k_span = tl.cdiv(K, SPLIT_K)`
    #    (align `k_span = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K` so `k_start` is BLOCK_K-aligned!).
    # 3. Accumulate `tl.dot(a, b, acc)` over `[k_start, min(K, k_start + k_span))`.
    # 4. `tl.atomic_add(c_ptrs, acc, mask=c_mask)` into FP32 `c_ptr`.
    pass


@triton.autotune(
    configs=SPLITK_CONFIGS,
    key=["M", "N", "K"],
    reset_to_zero=["c_ptr"],
)
@triton.jit
def solution_splitk_matmul_kernel(
    a_ptr,
    b_ptr,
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
    SPLIT_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    k_span = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_k * k_span
    k_end = tl.minimum(K, k_start + k_span)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_end)
        b_mask = (offs_k[:, None] < k_end) & (offs_n[None, :] < N)
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=a_mask,
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=b_mask,
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.atomic_add(c_ptrs, acc, mask=c_mask)


def run_splitk(kernel, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    _, N = b.shape
    c_fp32 = torch.zeros((M, N), device=a.device, dtype=torch.float32)
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
        meta["SPLIT_K"],
    )
    kernel[grid](
        a,
        b,
        c_fp32,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c_fp32.stride(0),
        c_fp32.stride(1),
    )
    return c_fp32.to(a.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()

    kernel = solution_splitk_matmul_kernel if args.check_solution else splitk_matmul_kernel
    torch.manual_seed(0)

    M, N, K = 53, 61, 4115  # skinny M, N with large odd K!
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    got = run_splitk(kernel, a, b)
    ref = a @ b
    torch.testing.assert_close(got, ref, atol=5e-2, rtol=2e-2)
    print("[Task 04 Exercise] Split-K GEMM passed!")


if __name__ == "__main__":
    main()
