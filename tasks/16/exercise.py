"""Exercise 16: Capture a Complete Training Step (`Forward + Backward + Capturable AdamW`) in a `CUDAGraph`.

Run:
  make run SCRIPT=tasks/16/exercise.py
  make run SCRIPT=tasks/16/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch
import torch.nn as nn


def make_CapturingTrainer(use_solution: bool):
    def build_and_run_graphed_trainer(
        model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]], lr: float = 1e-2
    ) -> list[float]:
        """Capture `zero_grad(set_to_none=False) + forward + mse_loss + backward + AdamW(capturable=True).step()`
        into a single `torch.cuda.CUDAGraph`, then replay across `batches` by `.copy_()`ing into static buffers!

        Important invariants:
          1. `AdamW(..., lr=lr, capturable=True)` is required so optimizer step state lives on GPU tensors.
          2. Inside a CUDA Graph, `opt.zero_grad(set_to_none=False)` MUST be used (`set_to_none=True` frees
             gradient tensors, changing pointer addresses across replays!).
          3. Warm up >= 3 steps on a side stream BEFORE `with torch.cuda.graph(g):` so optimizer state
             buffers (`exp_avg`, `exp_avg_sq`, `step`) are allocated prior to graph capture, then restore
             initial `model` weights & reset optimizer state in-place (`.zero_()`) before running `batches`!
        """
        if not use_solution:
            # TODO: Implement side-stream warmup, state reset in-place, CUDAGraph capture, and replay loop.
            return [-1.0 for _ in batches]

        init_weights = {k: v.clone() for k, v in model.state_dict().items()}
        opt = torch.optim.AdamW(model.parameters(), lr=lr, capturable=True)

        sample_x, sample_y = batches[0]
        static_x = torch.empty_like(sample_x)
        static_y = torch.empty_like(sample_y)

        # 1. Side-stream warmup allocates grad buffers and AdamW state tensors at fixed addresses
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            static_x.copy_(sample_x)
            static_y.copy_(sample_y)
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                loss = torch.nn.functional.mse_loss(model(static_x), static_y)
                loss.backward()
                opt.step()
        torch.cuda.current_stream().wait_stream(s)

        # Reset weights & AdamW buffers IN-PLACE (preserving exact GPU pointers!)
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(init_weights[name])
            for st in opt.state.values():
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        v.zero_()

        # 2. Capture full training step into CUDAGraph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            opt.zero_grad(set_to_none=False)
            static_pred = model(static_x)
            static_loss = torch.nn.functional.mse_loss(static_pred, static_y)
            static_loss.backward()
            opt.step()

        # 3. Replay across real batches
        losses: list[float] = []
        for bx, by in batches:
            static_x.copy_(bx)
            static_y.copy_(by)
            g.replay()
            losses.append(float(static_loss.item()))
        return losses

    return build_and_run_graphed_trainer


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    model_graph = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)).cuda()
    model_ref = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)).cuda()
    model_ref.load_state_dict(model_graph.state_dict())

    batches = [
        (torch.randn(16, 64, device="cuda"), torch.randn(16, 64, device="cuda")) for _ in range(6)
    ]

    opt_ref = torch.optim.AdamW(model_ref.parameters(), lr=1e-2, capturable=True)
    ref_losses: list[float] = []
    for bx, by in batches:
        opt_ref.zero_grad(set_to_none=False)
        loss = torch.nn.functional.mse_loss(model_ref(bx), by)
        loss.backward()
        opt_ref.step()
        ref_losses.append(float(loss.item()))

    runner = make_CapturingTrainer(use_solution)
    got_losses = runner(model_graph, batches, lr=1e-2)

    for step, (got, ref) in enumerate(zip(got_losses, ref_losses)):
        assert abs(got - ref) < 1e-4, f"Step {step} loss mismatch: got {got}, ref {ref}"
    for p_got, p_ref in zip(model_graph.parameters(), model_ref.parameters()):
        torch.testing.assert_close(p_got, p_ref, rtol=1e-4, atol=1e-4)

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 16 verified: CUDAGraph training losses={ [round(v, 4) for v in got_losses] }"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 16 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
