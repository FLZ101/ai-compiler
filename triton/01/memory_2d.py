"""Task 01: 2D Memory Addressing, Block Pointers, Descriptors & Coalescing.

Demonstrates and benchmarks:
  1. Uncoalesced 1D transpose vs Coalesced 2D tiled transpose (`tl.trans`)
  2. Structured 2D addressing with `tl.make_block_ptr` (`boundary_check`, `order`)
  3. TMA-ready addressing with `tl.make_tensor_descriptor` (portable to SM80/SM86 + SM90+)
  4. Handling non-contiguous views via runtime tensor strides
"""

import torch
import triton
import triton.language as tl


# Scratch allocator used when TMA descriptors lower on pre-SM90 GPUs (or on-device TMA creation).
def _triton_alloc(size: int, alignment: int, stream):
    del alignment, stream
    return torch.empty(size, device="cuda", dtype=torch.int8)


triton.set_allocator(_triton_alloc)


@triton.jit
def transpose_naive_1d_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_yn,
    stride_ym,
    BLOCK: tl.constexpr,
):
    """Anti-pattern: 1D tile reads X coalesced along N, but scatters Y with stride M!"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (M * N)
    m = offs // N
    n = offs % N
    val = tl.load(x_ptr + m * stride_xm + n * stride_xn, mask=mask, other=0.0)
    tl.store(y_ptr + n * stride_yn + m * stride_ym, val, mask=mask)


@triton.jit
def transpose_tiled_raw_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_yn,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Style A: Raw 2D broadcasted pointers + register/SMEM `tl.trans(tile)`."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Read [BLOCK_M, BLOCK_N] coalesced along N (offs_n is axis 1).
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Transpose in CTA (Triton lowers layout conversion via bank-conflict-free swizzled SMEM).
    tile_t = tl.trans(tile)  # shape: [BLOCK_N, BLOCK_M]

    # Write [BLOCK_N, BLOCK_M] coalesced along M (offs_m is now axis 1!).
    y_ptrs = y_ptr + offs_n[:, None] * stride_yn + offs_m[None, :] * stride_ym
    y_mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tl.store(y_ptrs, tile_t, mask=y_mask)


@triton.jit
def transpose_block_ptr_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_yn,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Style B: `tl.make_block_ptr` with automatic OOB boundary checking."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    x_blk = tl.make_block_ptr(
        base=x_ptr,
        shape=(M, N),
        strides=(stride_xm, stride_xn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),  # dim 1 (N) is contiguous
    )
    y_blk = tl.make_block_ptr(
        base=y_ptr,
        shape=(N, M),
        strides=(stride_yn, stride_ym),
        offsets=(pid_n * BLOCK_N, pid_m * BLOCK_M),
        block_shape=(BLOCK_N, BLOCK_M),
        order=(1, 0),  # dim 1 (M) is contiguous in Y
    )

    tile = tl.load(x_blk, boundary_check=(0, 1), padding_option="zero")
    tl.store(y_blk, tl.trans(tile), boundary_check=(0, 1))


@triton.jit
def transpose_tensor_desc_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Style C: `tl.make_tensor_descriptor` (lowers to TMA on SM90+, pointers on SM80/SM86)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    x_desc = tl.make_tensor_descriptor(
        base=x_ptr,
        shape=[M, N],
        strides=[stride_xm, 1],
        block_shape=[BLOCK_M, BLOCK_N],
    )
    y_desc = tl.make_tensor_descriptor(
        base=y_ptr,
        shape=[N, M],
        strides=[stride_yn, 1],
        block_shape=[BLOCK_N, BLOCK_M],
    )

    tile = x_desc.load([pid_m * BLOCK_M, pid_n * BLOCK_N])
    y_desc.store([pid_n * BLOCK_N, pid_m * BLOCK_M], tl.trans(tile))


def run_transpose(x: torch.Tensor, mode: str, block_m: int = 64, block_n: int = 64) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty((N, M), device=x.device, dtype=x.dtype)
    if mode == "naive_1d":
        grid = (triton.cdiv(M * N, 1024),)
        transpose_naive_1d_kernel[grid](
            x, y, M, N, x.stride(0), x.stride(1), y.stride(0), y.stride(1), BLOCK=1024
        )
    elif mode == "tiled_raw":
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        transpose_tiled_raw_kernel[grid](
            x,
            y,
            M,
            N,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
    elif mode == "block_ptr":
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        transpose_block_ptr_kernel[grid](
            x,
            y,
            M,
            N,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
    elif mode == "tensor_desc":
        assert x.stride(1) == 1 and (x.stride(0) * x.element_size()) % 16 == 0
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        transpose_tensor_desc_kernel[grid](
            x, y, M, N, x.stride(0), y.stride(0), BLOCK_M=block_m, BLOCK_N=block_n, num_warps=4
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return y


def main() -> None:
    torch.manual_seed(0)

    # 1. Correctness on non-multiple shapes + non-contiguous sliced views.
    full = torch.randn(300, 500, device="cuda", dtype=torch.float32)
    sliced = full[13:270, 7:419]  # non-trivial stride(0) == 500 while N == 412!
    ref_slice = sliced.t().contiguous()
    for mode in ("naive_1d", "tiled_raw", "block_ptr"):
        out = run_transpose(sliced, mode)
        torch.testing.assert_close(out, ref_slice)

    # Tensor descriptor requires 16-byte aligned leading dimension strides.
    aligned = torch.randn(257, 512, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(run_transpose(aligned, "tensor_desc"), aligned.t().contiguous())
    print(
        "[Task 01] Correctness verified across raw 2D pointers, block_ptr, and tensor_descriptor."
    )

    # 2. Benchmark DRAM throughput: uncoalesced 1D scatter vs coalesced 2D tiles.
    M, N = 4096, 4096
    x = torch.randn(M, N, device="cuda", dtype=torch.float32)
    bytes_moved = 2 * M * N * x.element_size()  # 1 read + 1 write

    print(f"\nTranspose benchmark ({M}x{N} fp32, {bytes_moved / 1e6:.1f} MB moved):")
    for label, fn in [
        ("naive_1d (uncoalesced store)", lambda: run_transpose(x, "naive_1d")),
        ("tiled_raw (2D coalesced)    ", lambda: run_transpose(x, "tiled_raw")),
        ("block_ptr (2D coalesced)    ", lambda: run_transpose(x, "block_ptr")),
        ("tensor_desc (TMA/lowered)   ", lambda: run_transpose(x, "tensor_desc")),
        ("torch x.t().contiguous()    ", lambda: x.t().contiguous()),
    ]:
        ms = triton.testing.do_bench(fn, warmup=25, rep=100)
        gbps = bytes_moved / (ms * 1e-3) / 1e9
        print(f"  {label}: {ms:.4f} ms | {gbps:6.1f} GB/s")


if __name__ == "__main__":
    main()
