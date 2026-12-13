"""Task 17: TF32 vs FP32, Compiled AMP (`FP16`+`GradScaler` / `BF16`), FP8 Check & `torch._int_mm` W8A8."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch._inductor.utils import run_and_get_code


def time_cuda_ms(fn, warmup: int = 5, rep: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / rep


def demo_tf32_and_amp() -> None:
    print("=== 1. Matmul Precision (`highest` FP32 vs `high` TF32) & Compiled AMP + GradScaler ===")
    a = torch.randn(1536, 1536, device="cuda", dtype=torch.float32)
    b = torch.randn(1536, 1536, device="cuda", dtype=torch.float32)

    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        fp32_out = a @ b
        fp32_ms = time_cuda_ms(lambda: a @ b)

        torch.set_float32_matmul_precision("high")
        tf32_out = a @ b
        tf32_ms = time_cuda_ms(lambda: a @ b)
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    max_err = float((fp32_out - tf32_out).abs().max().item())
    print(
        f"  1536x1536 GEMM: FP32={fp32_ms:.3f} ms vs TF32={tf32_ms:.3f} ms "
        f"({fp32_ms / tf32_ms:.2f}x) | max_abs_diff={max_err:.3e}"
    )

    # Compiled AMP (FP16 + GradScaler) training step
    model = nn.Sequential(
        nn.Linear(256, 512), nn.GELU(), nn.LayerNorm(512), nn.Linear(512, 256)
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")

    @torch.compile
    def amp_fwd_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(x)
            return torch.nn.functional.mse_loss(pred, y)

    bx = torch.randn(32, 256, device="cuda")
    by = torch.randn(32, 256, device="cuda")
    opt.zero_grad()
    loss = amp_fwd_loss(bx, by)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    print(
        f"  Compiled FP16 autocast + GradScaler step succeeded (loss={loss.item():.4f}, scale={scaler.get_scale():.0f})"
    )


def demo_fp8_capability_and_w8a8_int_mm() -> None:
    print(
        "\n=== 2. FP8 Capability Check & Compiled W8A8 Dynamic Quantization (`torch._int_mm`) ==="
    )
    major, minor = torch.cuda.get_device_capability()
    x_fp8 = torch.randn(16, 32, device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    print(
        f"  GPU sm_{major}{minor}: float8_e4m3fn tensor storage={x_fp8.element_size()} B/elem, "
        f"native FP8 Tensor Core (_scaled_mm) supported={(major, minor) >= (8, 9)}"
    )

    # W8A8 Dynamic Activation + Per-Channel INT8 Weight GEMM via `torch._int_mm`
    torch.manual_seed(0)
    M, K, N = 256, 512, 256  # Multiples of 16 required by `torch._int_mm`
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.2

    # Offline quantize weight [N, K] -> w_q_t [K, N] int8 + w_scale [1, N]
    w_scale = (w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0).t()  # [1, N]
    w_q_t = torch.clamp(torch.round(w.float().t() / w_scale), -127, 127).to(torch.int8)

    def w8a8_dynamic_linear(
        act: torch.Tensor, w_int8_t: torch.Tensor, ws: torch.Tensor
    ) -> torch.Tensor:
        x_f = act.float()
        x_scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0  # [M, 1]
        x_q = torch.clamp(torch.round(x_f / x_scale), -127, 127).to(torch.int8)
        acc_i32 = torch._int_mm(x_q, w_int8_t)
        return (acc_i32.float() * (x_scale * ws)).to(act.dtype)

    compiled_w8a8 = torch.compile(w8a8_dynamic_linear, fullgraph=True)
    out_q, codes = run_and_get_code(compiled_w8a8, x, w_q_t, w_scale)
    ref = x @ w.t()

    cos = torch.nn.functional.cosine_similarity(
        out_q.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    uses_int_mm = "int_mm" in codes[0]
    print(
        f"  Compiled W8A8 `torch._int_mm` cosine_sim={cos:.6f} | Inductor lowered `int_mm`: {uses_int_mm}"
    )


def main() -> None:
    demo_tf32_and_amp()
    demo_fp8_capability_and_w8a8_int_mm()


if __name__ == "__main__":
    main()
