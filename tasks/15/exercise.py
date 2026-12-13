"""Exercise 15: Write an Inductor `CustomGraphPass` Simplifying Redundant Transposes `t(t(x)) -> x`.

Run:
  make run SCRIPT=tasks/15/exercise.py
  make run SCRIPT=tasks/15/exercise.py -- --check-solution
"""

from __future__ import annotations

import argparse
import torch
import torch._inductor.config as inductor_config
from torch._inductor.custom_graph_pass import CustomGraphPass

aten = torch.ops.aten


class NegationCancelPass(CustomGraphPass):
    """Fold double negation `aten.neg.default(aten.neg.default(x)) -> x` in Inductor's post-grad FX graph."""

    def __init__(self, use_solution: bool) -> None:
        self.use_solution = use_solution
        self.eliminated = 0

    def __call__(self, graph: torch.fx.graph.Graph) -> None:
        if not self.use_solution:
            # TODO: Scan `graph.nodes` for `aten.neg.default` whose input `node.args[0]` is ALSO
            # a `call_function` node targeting `aten.neg.default`, replace outer uses with the
            # original un-negated tensor (`inner.args[0]`), increment `self.eliminated`, and run
            # `graph.eliminate_dead_code()` + `graph.lint()`.
            return

        for node in list(graph.nodes):
            if node.op == "call_function" and node.target is aten.neg.default:
                inner = node.args[0]
                if (
                    isinstance(inner, torch.fx.Node)
                    and inner.op == "call_function"
                    and inner.target is aten.neg.default
                ):
                    node.replace_all_uses_with(inner.args[0])
                    self.eliminated += 1
        graph.eliminate_dead_code()
        graph.lint()

    def uuid(self):
        return f"negation_cancel_pass_{self.use_solution}"


def verify(use_solution: bool) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    custom_pass = NegationCancelPass(use_solution=use_solution)
    with inductor_config.patch(
        {"post_grad_custom_post_pass": custom_pass, "fx_graph_cache": False}
    ):

        def fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = -(-torch.sin(x))
            return y @ w

        x = torch.randn(64, 96, device="cuda")
        w = torch.randn(96, 32, device="cuda")
        out = torch.compile(fn, fullgraph=True)(x, w)
        torch.testing.assert_close(out, torch.sin(x) @ w, rtol=1e-4, atol=1e-4)
        assert (
            custom_pass.eliminated >= 1
        ), f"Expected CustomGraphPass to eliminate >= 1 double negation, got {custom_pass.eliminated}"

    tag = "SOLUTION" if use_solution else "STARTER"
    print(
        f"[{tag}] Task 15 verified: eliminated {custom_pass.eliminated} redundant negation pair(s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 15 Exercise")
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    verify(use_solution=args.check_solution)


if __name__ == "__main__":
    main()
