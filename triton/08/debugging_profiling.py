"""Task 08: Debugging (`TRITON_INTERPRET`, `static_assert`, `device_assert`), Benchmarking & Roofline.

Demonstrates:
  1. `TRITON_INTERPRET=1` CPU NumPy execution in a child worker process
  2. `tl.static_assert` compile-time contract enforcement & `@triton.jit(debug=True)` `tl.device_assert`
  3. `triton.testing.do_bench` (cold-L2 event timing) vs `do_bench_cudagraph` (CPU launch overhead removal)
  4. Empirical Roofline table across 3 canonical kernels: Vector Add, Online Softmax, and FP16 Tiled GEMM
"""

import argparse
import os
import subprocess
import sys
import torch
import triton
import triton.language as tl


@triton.jit(debug=True)
def checked_gather_scale_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    n_elements,
    vocab_size,
    scale,
    BLOCK: tl.constexpr,
):
    # Compile-time contract: checked before PTX generation!
    tl.static_assert(BLOCK >= 32 and (BLOCK & (BLOCK - 1)) == 0, "BLOCK must be power-of-2 >= 32")

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    # Device-side bounds check active because `@triton.jit(debug=True)`!
    tl.device_assert((idx >= 0) & (idx < vocab_size), "Gather index out of [0, vocab_size)")

    vals = tl.load(src_ptr + idx, mask=mask, other=0.0)
    tl.store(out_ptr + offs, vals * scale, mask=mask)


@triton.jit
def _roofline_vec_add(x_ptr, y_ptr, z_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(z_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


@triton.jit
def _roofline_softmax(x_ptr, y_ptr, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=m, other=-float("inf")).to(tl.float32)
    p = tl.exp(x - tl.max(x, axis=0))
    tl.store(
        y_ptr + row * stride + cols, (p / tl.sum(p, axis=0)).to(y_ptr.dtype.element_ty), mask=m
    )


@triton.jit
def _roofline_gemm(
    a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    om = (pid_m * BM + tl.arange(0, BM)) % M
    on = (pid_n * BN + tl.arange(0, BN)) % N
    ok = tl.arange(0, BK)
    a_ptrs = a_ptr + om[:, None] * K + ok[None, :]
    b_ptrs = b_ptr + ok[:, None] * N + on[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N
    tl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(tl.float16))


def run_interpret_worker() -> None:
    """Runs inside `TRITON_INTERPRET=1` subprocess — executes `@triton.jit` on CPU via NumPy!"""
    assert os.environ.get("TRITON_INTERPRET") == "1"
    table = torch.linspace(0.0, 15.0, 16, device="cuda", dtype=torch.float32)
    idx = torch.tensor([3, 7, 1, 15, 0], device="cuda", dtype=torch.int64)
    out = torch.empty_like(idx, dtype=torch.float32)
    checked_gather_scale_kernel[(1,)](table, idx, out, idx.numel(), table.numel(), 2.0, BLOCK=32)
    torch.testing.assert_close(out, table[idx] * 2.0)
    print(
        f"  [TRITON_INTERPRET=1 worker] Kernel class={type(checked_gather_scale_kernel).__name__}, "
        f"output={out.tolist()}"
    )


def demo_interpret_and_contracts() -> None:
    print("=== 1. CPU Interpreter Mode (`TRITON_INTERPRET=1`) & Static Contracts ===")
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run(
        [sys.executable, __file__, "--interpret-worker"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    print(proc.stdout.rstrip())

    # Verify GPU execution with `@triton.jit(debug=True)` (`tl.device_assert` + `tl.static_assert`).
    table = torch.randn(256, device="cuda", dtype=torch.float32)
    idx = torch.randint(0, 256, (1000,), device="cuda", dtype=torch.int64)
    out = torch.empty(1000, device="cuda", dtype=torch.float32)
    checked_gather_scale_kernel[(triton.cdiv(1000, 128),)](
        table, idx, out, 1000, 256, 3.0, BLOCK=128
    )
    torch.testing.assert_close(out, table[idx] * 3.0)

    # Demonstrate `tl.static_assert` catching an invalid constexpr BLOCK at compile time!
    try:
        checked_gather_scale_kernel[(1,)](table, idx, out, 1000, 256, 3.0, BLOCK=48)
    except triton.compiler.errors.CompilationError as exc:
        first_line = str(exc).splitlines()[0]
        print(f"  `tl.static_assert` caught invalid BLOCK=48 at compile time -> {first_line}")


def demo_bench_vs_cudagraph() -> None:
    print("\n=== 2. Microbenchmarking Tiny Kernels: `do_bench` vs `do_bench_cudagraph` ===")
    # Tiny 4096-element kernel: GPU execution takes ~1-2 us, so Python/Driver launch dominates eager!
    x = torch.randn(4096, device="cuda", dtype=torch.float16)
    y = torch.randn(4096, device="cuda", dtype=torch.float16)
    z = torch.empty_like(x)
    fn = lambda: _roofline_vec_add[(16,)](x, y, z, 4096, BLOCK=256)
    fn()

    eager_us = triton.testing.do_bench(fn, warmup=25, rep=200) * 1e3
    graph_us = triton.testing.do_bench_cudagraph(fn, rep=200) * 1e3
    print(
        f"  Tiny 4K-elem kernel -> eager `do_bench`: {eager_us:.2f} us | "
        f"`do_bench_cudagraph`: {graph_us:.2f} us (launch overhead ~{max(0.0, eager_us - graph_us):.2f} us)"
    )


def demo_roofline_analysis() -> None:
    props = torch.cuda.get_device_properties(0)
    print(
        f"\n=== 3. Empirical Roofline Analysis on {props.name} ({props.multi_processor_count} SMs) ==="
    )

    # Kernel A: FP16 Vector Add (N = 16M elements)
    N_vec = 16 * 1024 * 1024
    vx = torch.randn(N_vec, device="cuda", dtype=torch.float16)
    vy = torch.randn(N_vec, device="cuda", dtype=torch.float16)
    vz = torch.empty_like(vx)
    vec_ms = triton.testing.do_bench(
        lambda: _roofline_vec_add[(triton.cdiv(N_vec, 1024),)](vx, vy, vz, N_vec, BLOCK=1024),
        warmup=20,
        rep=80,
    )
    vec_flops = float(N_vec)
    vec_bytes = 3.0 * N_vec * 2  # 2 reads + 1 write in fp16

    # Kernel B: FP16 Fused Softmax (4096 x 2048)
    M_sm, N_sm = 4096, 2048
    sx = torch.randn((M_sm, N_sm), device="cuda", dtype=torch.float16)
    sy = torch.empty_like(sx)
    sm_ms = triton.testing.do_bench(
        lambda: _roofline_softmax[(M_sm,)](sx, sy, sx.stride(0), N_sm, BLOCK=2048, num_warps=8),
        warmup=20,
        rep=80,
    )
    sm_flops = 5.0 * M_sm * N_sm  # max, sub, exp, sum, div
    sm_bytes = 2.0 * M_sm * N_sm * 2  # 1 read + 1 write in fp16

    # Kernel C: FP16 Tiled Tensor Core GEMM (2048 x 2048 x 2048)
    M_g = N_g = K_g = 2048
    ga = torch.randn((M_g, K_g), device="cuda", dtype=torch.float16)
    gb = torch.randn((K_g, N_g), device="cuda", dtype=torch.float16)
    gc = torch.empty((M_g, N_g), device="cuda", dtype=torch.float16)
    gemm_ms = triton.testing.do_bench(
        lambda: _roofline_gemm[((M_g // 64) * (N_g // 128),)](
            ga, gb, gc, M_g, N_g, K_g, BM=64, BN=128, BK=32, num_warps=4, num_stages=4
        ),
        warmup=20,
        rep=80,
    )
    gemm_flops = 2.0 * M_g * N_g * K_g
    gemm_bytes = 2.0 * (M_g * K_g + K_g * N_g + M_g * N_g)

    rows = [
        ("FP16 Vector Add", vec_ms, vec_flops, vec_bytes, "Memory-Bound"),
        ("FP16 Fused Softmax", sm_ms, sm_flops, sm_bytes, "Memory-Bound"),
        ("FP16 TensorCore GEMM", gemm_ms, gemm_flops, gemm_bytes, "Compute-Bound"),
    ]
    print(
        f"  {'Kernel':<22} | {'Time (ms)':>9} | {'AI (FLOP/B)':>11} | {'GB/s':>8} | {'TFLOP/s':>8} | {'Regime'}"
    )
    print("  " + "-" * 82)
    for name, ms, flops, nbytes, regime in rows:
        ai = flops / nbytes
        gbps = nbytes / (ms * 1e-3) / 1e9
        tflops = flops / (ms * 1e-3) / 1e12
        print(f"  {name:<22} | {ms:9.3f} | {ai:11.2f} | {gbps:8.1f} | {tflops:8.2f} | {regime}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interpret-worker", action="store_true")
    args = parser.parse_args()

    if args.interpret_worker:
        run_interpret_worker()
        return

    demo_interpret_and_contracts()
    demo_bench_vs_cudagraph()
    demo_roofline_analysis()


if __name__ == "__main__":
    main()
