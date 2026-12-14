"""Exercise 02: AOTAutograd Joint Graph Inspection & Saved-Tensor Accounting.

Run:
  make run SCRIPT=tasks/02/exercise.py
  make run SCRIPT=tasks/02/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch
from torch._functorch.aot_autograd import aot_function
from functorch.compile import make_boxed_func


def target_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.relu(x @ w).sum()


def starter_capture_partitioned_graphs(fn, x: torch.Tensor, w: torch.Tensor) -> dict[str, object]:
    """Capture AOTAutograd's partitioned `fw_module` and `bw_module` for `fn(x, w)`.

    Return a dict with:
      - `"fw_ops"`: list of `node.target` names (e.g. `node.target.__name__`) for `call_function` nodes in fw graph
      - `"bw_ops"`: list of `node.target` names for `call_function` nodes in bw graph
      - `"num_saved_for_bw"`: number of extra outputs returned by the forward graph beyond the 1 user output
    """
    # TODO: Use `aot_function(fn, fw_compiler=..., bw_compiler=...)` with `make_boxed_func(gm.forward)`
    # and run one forward + backward pass so both compilers execute.
    # Status: Finished.
    captured: dict[str, torch.fx.GraphModule] = {}

    def capture(stage: str):
        def compiler(gm: torch.fx.GraphModule, _example_inputs):
            # Record the partition as-is; this callback doesn't optimize it.
            captured[stage] = gm

            # The wrapper takes one list and calls gm.forward(*args).
            # _boxed_call tells AOTAutograd to invoke the wrapper as f(args).
            # This neither changes the graph nor copies the tensors.
            return make_boxed_func(gm.forward)

        return compiler

    # On the first forward call, AOTAutograd traces the joint computation and
    # splits it into forward and backward FX graphs.
    compiled = aot_function(fn, fw_compiler=capture("fw"), bw_compiler=capture("bw"))

    # The forward call returns the loss. Backward compilation is lazy:
    # .backward() triggers the backward callback and accumulates leaf gradients.
    compiled(x, w).backward()

    def op_names(gm: torch.fx.GraphModule) -> list[str]:
        # List function calls, not the graph's input placeholders or output node.
        return [node.target.__name__ for node in gm.graph.nodes if node.op == "call_function"]

    fw = captured["fw"]
    # The first output is the user-visible loss; the rest are carried into
    # backward. This counts graph values, not bytes or new allocations.
    output = next(node for node in fw.graph.nodes if node.op == "output")
    return {
        "fw_ops": op_names(fw),
        "bw_ops": op_names(captured["bw"]),
        "num_saved_for_bw": len(output.args[0]) - 1,
    }


def solution_capture_partitioned_graphs(fn, x: torch.Tensor, w: torch.Tensor) -> dict[str, object]:
    captured: dict[str, torch.fx.GraphModule] = {}

    def make_compiler(stage: str):
        def compiler(gm: torch.fx.GraphModule, _example_inputs):
            captured[stage] = gm
            return make_boxed_func(gm.forward)

        return compiler

    compiled = aot_function(
        fn,
        fw_compiler=make_compiler("fw"),
        bw_compiler=make_compiler("bw"),
    )
    loss = compiled(x, w)
    loss.backward()

    fw_gm = captured["fw"]
    bw_gm = captured["bw"]
    fw_ops = [n.target.__name__ for n in fw_gm.graph.nodes if n.op == "call_function"]
    bw_ops = [n.target.__name__ for n in bw_gm.graph.nodes if n.op == "call_function"]
    out_node = next(n for n in fw_gm.graph.nodes if n.op == "output")
    fw_returns = out_node.args[0]
    return {
        "fw_ops": fw_ops,
        "bw_ops": bw_ops,
        "num_saved_for_bw": len(fw_returns) - 1,
    }


def verify(use_solution: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 32, device="cuda", requires_grad=True)
    w = torch.randn(32, 8, device="cuda", requires_grad=True)

    fn = solution_capture_partitioned_graphs if use_solution else starter_capture_partitioned_graphs
    info = fn(target_fn, x, w)

    assert any("mm" in op for op in info["fw_ops"]), f"Missing mm in fw_ops: {info['fw_ops']}"
    assert any("relu" in op for op in info["fw_ops"]), f"Missing relu in fw_ops: {info['fw_ops']}"
    assert any(
        "where" in op or "threshold_backward" in op for op in info["bw_ops"]
    ), f"Expected decomposed ReLU backward in bw_ops, got {info['bw_ops']}"
    # Forward saves x, w, and the boolean ReLU mask (or pre-activation) -> >= 2 saved values
    assert info["num_saved_for_bw"] >= 2, f"Invalid num_saved_for_bw: {info['num_saved_for_bw']}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 02 verified: fw_ops={info['fw_ops']}, "
        f"bw_ops={info['bw_ops']}, saved_for_bw={info['num_saved_for_bw']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 02 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
