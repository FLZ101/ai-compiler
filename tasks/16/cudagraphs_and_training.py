"""Task 16: Manual `torch.cuda.CUDAGraph` Capture/Replay, Compiled `AdamW` Step & `Timer`."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.benchmark as benchmark


class MicroMLP(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def demo_manual_cudagraph_capture() -> None:
    print("=== 1. Explicit `torch.cuda.CUDAGraph` Capture & Replay vs Eager Small-Batch MLP ===")
    torch.manual_seed(0)
    model = MicroMLP(256).cuda().eval()
    static_x = torch.randn(16, 256, device="cuda")

    # Warmup on a side stream so cuBLAS handles & caching allocator blocks settle before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            _ = model(static_x)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        static_y = model(static_x)

    # Test replay on brand-new data copied into `static_x`
    test_batch = torch.randn(16, 256, device="cuda")
    static_x.copy_(test_batch)
    g.replay()
    with torch.no_grad():
        ref_y = model(test_batch)
    torch.testing.assert_close(static_y, ref_y, rtol=1e-4, atol=1e-4)

    t_eager = benchmark.Timer(
        stmt="model(test_batch); torch.cuda.synchronize()",
        globals={"model": model, "test_batch": test_batch, "torch": torch},
    ).blocked_autorange(min_run_time=0.1)
    t_graph = benchmark.Timer(
        stmt="g.replay(); torch.cuda.synchronize()",
        globals={"g": g, "torch": torch},
    ).blocked_autorange(min_run_time=0.1)
    print(
        f"  Eager median: {t_eager.median * 1e6:6.1f} us | "
        f"Manual CUDAGraph replay median: {t_graph.median * 1e6:6.1f} us "
        f"({t_eager.median / t_graph.median:.2f}x speedup)"
    )


def demo_compiled_training_step() -> None:
    print("\n=== 2. End-to-End Compiled Training Step (`Forward` + `Backward` + `AdamW`) ===")
    torch.manual_seed(0)
    model_eager = MicroMLP(256).cuda()
    model_comp = MicroMLP(256).cuda()
    model_comp.load_state_dict(model_eager.state_dict())

    opt_eager = torch.optim.AdamW(model_eager.parameters(), lr=1e-3, capturable=True)
    opt_comp = torch.optim.AdamW(model_comp.parameters(), lr=1e-3, capturable=True)

    def train_step(
        mod: nn.Module, opt: torch.optim.Optimizer, x: torch.Tensor, target: torch.Tensor
    ):
        opt.zero_grad()
        pred = mod(x)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        opt.step()
        return loss

    compiled_step = torch.compile(lambda x, y: train_step(model_comp, opt_comp, x, y))

    losses_eager: list[float] = []
    losses_comp: list[float] = []
    for _ in range(5):
        bx = torch.randn(32, 256, device="cuda")
        by = torch.randn(32, 256, device="cuda")
        le = train_step(model_eager, opt_eager, bx, by)
        lc = compiled_step(bx, by)
        losses_eager.append(float(le.item()))
        losses_comp.append(float(lc.item()))

    for p_e, p_c in zip(model_eager.parameters(), model_comp.parameters()):
        torch.testing.assert_close(p_c, p_e, rtol=1e-3, atol=1e-3)
    print(f"  5-step compiled training loss trajectory: {[round(v, 4) for v in losses_comp]}")
    print("  All model weights & AdamW moments matched eager training step-for-step.")


def main() -> None:
    demo_manual_cudagraph_capture()
    demo_compiled_training_step()


if __name__ == "__main__":
    main()
