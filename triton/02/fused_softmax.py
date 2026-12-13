"""Task 02: Operator Fusion, Reductions & Associative Scans (Fused & Online Softmax).

Demonstrates:
  1. Single-tile register-resident fused softmax (`N <= 8192`)
  2. Multi-tile Online Softmax for wide rows (`N` arbitrary) without register spilling
  3. Tuple `tl.reduce` custom combiner (simultaneous `(max_val, argmax_idx)`)
  4. `tl.cumsum` / `tl.associative_scan` (fused row-wise softmax CDF for top-p sampling)
  5. DRAM bandwidth comparison: Naive eager vs `torch.softmax` vs Triton Fused Softmax
"""

import torch
import triton
import triton.language as tl


@triton.jit
def fused_softmax_single_tile_kernel(
    x_ptr,
    y_ptr,
    stride_xm,
    stride_ym,
    n_cols,
    BLOCK_N: tl.constexpr,
):
    """One program handles one row (or loops over rows) keeping the entire row in registers."""
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    row_x_ptr = x_ptr + row_idx * stride_xm + cols
    # Identity for max is -inf! Using other=0.0 breaks rows with all-negative logits.
    x = tl.load(row_x_ptr, mask=mask, other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=0)
    # Use base-2 exp2(x * log2(e)) which maps directly to hardware MUFU.EX2.
    z = tl.exp(x - row_max)
    # Masked lanes loaded -inf, so exp(-inf - row_max) == 0.0 -> safe for sum!
    denom = tl.sum(z, axis=0)
    y = z / denom

    row_y_ptr = y_ptr + row_idx * stride_ym + cols
    tl.store(row_y_ptr, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def online_softmax_tiled_kernel(
    x_ptr,
    y_ptr,
    stride_xm,
    stride_ym,
    n_cols,
    BLOCK_N: tl.constexpr,
):
    """Streaming Online Softmax: constant register footprint regardless of `n_cols`."""
    row_idx = tl.program_id(0)
    row_x_base = x_ptr + row_idx * stride_xm
    row_y_base = y_ptr + row_idx * stride_ym

    # Pass 1: single streaming scan computes exact global (m_i, l_i).
    m_i = -float("inf")
    l_i = 0.0
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(row_x_base + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tile_max = tl.max(x, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m_i = m_new

    # Pass 2: normalize and store tiles.
    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(row_x_base + cols, mask=mask, other=-float("inf")).to(tl.float32)
        y = tl.exp(x - m_i) / l_i
        tl.store(row_y_base + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _argmax_combine(val_a, idx_a, val_b, idx_b):
    """Associative tuple combiner: break ties toward the smaller column index."""
    take_a = (val_a > val_b) | ((val_a == val_b) & (idx_a < idx_b))
    out_val = tl.where(take_a, val_a, val_b)
    out_idx = tl.where(take_a, idx_a, idx_b)
    return out_val, out_idx


@triton.jit
def fused_softmax_cdf_and_argmax_kernel(
    x_ptr,
    cdf_ptr,
    max_val_ptr,
    max_idx_ptr,
    stride_xm,
    stride_cm,
    n_cols,
    BLOCK_N: tl.constexpr,
):
    """Demonstrates tuple `tl.reduce` + `tl.cumsum` (`associative_scan`) in one kernel."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=-float("inf")).to(tl.float32)

    # Custom tuple reduction: returns both max logit and argmax index.
    row_max, row_argmax = tl.reduce((x, cols), axis=0, combine_fn=_argmax_combine)
    tl.store(max_val_ptr + row, row_max)
    tl.store(max_idx_ptr + row, row_argmax)

    probs = tl.exp(x - row_max)
    probs = probs / tl.sum(probs, axis=0)
    # Prefix sum (parallel scan across threads/warps) produces cumulative distribution!
    cdf = tl.cumsum(probs, axis=0)
    tl.store(cdf_ptr + row * stride_cm + cols, cdf.to(cdf_ptr.dtype.element_ty), mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    M, N = x.shape
    y = torch.empty_like(x)
    if N <= 4096:
        block_n = triton.next_power_of_2(N)
        num_warps = 4 if block_n <= 1024 else (8 if block_n <= 2048 else 16)
        fused_softmax_single_tile_kernel[(M,)](
            x, y, x.stride(0), y.stride(0), N, BLOCK_N=block_n, num_warps=num_warps
        )
    else:
        online_softmax_tiled_kernel[(M,)](
            x, y, x.stride(0), y.stride(0), N, BLOCK_N=2048, num_warps=8
        )
    return y


def naive_eager_softmax(x: torch.Tensor) -> torch.Tensor:
    x_max = x.max(dim=-1, keepdim=True).values
    z = torch.exp(x - x_max)
    return z / z.sum(dim=-1, keepdim=True)


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify all-negative logits (catches `other=0.0` bug) and both single-tile & online paths.
    for M, N in [(37, 129), (128, 2048), (32, 12_345)]:
        x = torch.randn(M, N, device="cuda", dtype=torch.float16) - 5.0  # strictly negative shift!
        got = triton_softmax(x)
        ref = torch.softmax(x.float(), dim=-1).to(x.dtype)
        torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3)

    # 2. Verify custom tuple reduction + associative scan CDF.
    x_small = torch.randn(64, 500, device="cuda", dtype=torch.float32)
    cdf = torch.empty_like(x_small)
    max_val = torch.empty(64, device="cuda", dtype=torch.float32)
    max_idx = torch.empty(64, device="cuda", dtype=torch.int32)
    fused_softmax_cdf_and_argmax_kernel[(64,)](
        x_small,
        cdf,
        max_val,
        max_idx,
        x_small.stride(0),
        cdf.stride(0),
        500,
        BLOCK_N=512,
    )
    ref_max_val, ref_max_idx = x_small.max(dim=-1)
    ref_cdf = torch.softmax(x_small, dim=-1).cumsum(dim=-1)
    torch.testing.assert_close(max_val, ref_max_val)
    torch.testing.assert_close(max_idx.long(), ref_max_idx)
    torch.testing.assert_close(cdf, ref_cdf, atol=1e-5, rtol=1e-5)
    print(
        "[Task 02] Correctness verified: single-tile softmax, online softmax, tuple reduce & cumsum."
    )

    # 3. Benchmark effective HBM bandwidth (ideal = 1 read + 1 write = 2 * M * N * sizeof(dtype)).
    M, N = 4096, 2048
    x_bench = torch.randn(M, N, device="cuda", dtype=torch.float16)
    ideal_bytes = 2 * M * N * x_bench.element_size()

    print(f"\nSoftmax benchmark ({M}x{N} fp16, ideal traffic = {ideal_bytes / 1e6:.1f} MB):")
    for name, fn in [
        ("Naive PyTorch (4 ops)", lambda: naive_eager_softmax(x_bench)),
        ("torch.softmax        ", lambda: torch.softmax(x_bench, dim=-1)),
        ("Triton fused softmax ", lambda: triton_softmax(x_bench)),
    ]:
        ms = triton.testing.do_bench(fn, warmup=25, rep=100)
        eff_gbps = ideal_bytes / (ms * 1e-3) / 1e9
        print(f"  {name}: {ms:.4f} ms | {eff_gbps:6.1f} effective GB/s")


if __name__ == "__main__":
    main()
