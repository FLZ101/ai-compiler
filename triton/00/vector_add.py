"""Task 00: SPMD Execution Model & 1D Vector Add.

Covers:
  - @triton.jit, tl.program_id, tl.num_programs, tl.arange, tl.constexpr
  - Tensor-of-pointers arithmetic and tail predication (mask, other)
  - Grid callables (META) and grid-stride loops for bounded grids
  - Effective DRAM bandwidth (GB/s) vs PyTorch eager
"""

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr,  # *fp32 / *fp16: base pointer to first input vector
    y_ptr,  # *fp32 / *fp16: base pointer to second input vector
    out_ptr,  # *fp32 / *fp16: base pointer to output vector
    n_elements,  # int32: runtime vector length ( need not divide BLOCK_SIZE )
    BLOCK_SIZE: tl.constexpr,  # compile-time tile width (must be a power of 2)
):
    # 1. Identify which 1D tile this program instance owns.
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE

    # 2. Build a 1D vector of element indices: [block_start, ..., block_start + BLOCK_SIZE - 1].
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 3. Guard out-of-bounds lanes on the tail tile.
    mask = offsets < n_elements

    # 4. Vectorized global loads -> in-register tile arithmetic -> vectorized global store.
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def grid_stride_scale_bias_kernel(
    x_ptr,
    out_ptr,
    scale,
    bias,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Grid-stride pattern using tl.num_programs(0): a fixed number of CTAs step across N."""
    pid = tl.program_id(axis=0)
    num_pids = tl.num_programs(axis=0)
    step = num_pids * BLOCK_SIZE

    block_start = pid * BLOCK_SIZE
    while block_start < n_elements:
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, x * scale + bias, mask=mask)
        block_start += step


def triton_vector_add(
    x: torch.Tensor, y: torch.Tensor, block_size: int = 1024, num_warps: int = 4
) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda and x.shape == y.shape
    assert x.is_contiguous() and y.is_contiguous()
    out = torch.empty_like(x)
    n_elements = out.numel()

    # META dictionary receives every kernel argument, including tl.constexpr parameters.
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    vector_add_kernel[grid](
        x,
        y,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out


def triton_grid_stride_affine(
    x: torch.Tensor, scale: float, bias: float, max_programs: int = 64, block_size: int = 1024
) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = out.numel()
    num_programs = min(max_programs, triton.cdiv(n_elements, block_size))
    grid_stride_scale_bias_kernel[(num_programs,)](
        x, out, scale, bias, n_elements, BLOCK_SIZE=block_size
    )
    return out


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify exact correctness across awkward tail shapes and dtypes.
    for n in [1, 17, 255, 1024, 100_003]:
        for dtype in (torch.float32, torch.float16):
            x = torch.randn(n, device="cuda", dtype=dtype)
            y = torch.randn(n, device="cuda", dtype=dtype)
            out = triton_vector_add(x, y)
            torch.testing.assert_close(out, x + y)

    # 2. Verify grid-stride kernel with bounded CTA count.
    x_gs = torch.randn(262_147, device="cuda", dtype=torch.float32)
    out_gs = triton_grid_stride_affine(x_gs, scale=1.75, bias=-0.5, max_programs=32)
    torch.testing.assert_close(out_gs, x_gs * 1.75 - 0.5)
    print("[Task 00] Correctness verified on awkward tail sizes and dtypes (fp32, fp16).")

    # 3. Inspect how Triton compiled the kernel on this GPU.
    n_bench = 4 * 1024 * 1024  # 4M fp32 elements = 16 MiB per vector (48 MiB total traffic)
    x = torch.randn(n_bench, device="cuda", dtype=torch.float32)
    y = torch.randn(n_bench, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    compiled = vector_add_kernel[(triton.cdiv(n_bench, 1024),)](
        x, y, out, n_bench, BLOCK_SIZE=1024, num_warps=4
    )
    torch.cuda.synchronize()

    ttgir_header = [
        line for line in compiled.asm["ttgir"].splitlines() if line.startswith("#blocked")
    ]
    ldg_lines = [line.strip() for line in compiled.asm["ptx"].splitlines() if "ld.global" in line]
    print(f"  Compiled target : {compiled.metadata.target}")
    print(
        f"  Warps / regs    : num_warps={compiled.metadata.num_warps} "
        f"(threads={compiled.metadata.num_warps * 32}), "
        f"n_regs={compiled.n_regs}, n_spills={compiled.n_spills}"
    )
    print(f"  TTGIR layout    : {ttgir_header[0] if ttgir_header else 'n/a'}")
    print(f"  Sample PTX load : {ldg_lines[0] if ldg_lines else 'n/a'}")

    # 4. Measure effective DRAM bandwidth: (2 reads + 1 write) * 4 bytes / time.
    bytes_moved = 3 * n_bench * x.element_size()
    triton_ms = triton.testing.do_bench(lambda: triton_vector_add(x, y), warmup=25, rep=100)
    torch_ms = triton.testing.do_bench(lambda: x + y, warmup=25, rep=100)
    triton_gbps = bytes_moved / (triton_ms * 1e-3) / 1e9
    torch_gbps = bytes_moved / (torch_ms * 1e-3) / 1e9

    print(f"  Triton vec_add  : {triton_ms:.4f} ms | {triton_gbps:.1f} GB/s")
    print(f"  PyTorch x + y   : {torch_ms:.4f} ms | {torch_gbps:.1f} GB/s")


if __name__ == "__main__":
    main()
