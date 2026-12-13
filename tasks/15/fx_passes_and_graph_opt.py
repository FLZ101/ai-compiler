"""Task 15: FX CSE/DCE Passes, `subgraph_rewriter`, and Custom Inductor `post_grad` Passes."""

from __future__ import annotations

import torch
import torch._inductor.config as inductor_config
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch.fx import symbolic_trace, subgraph_rewriter


def manual_cse_and_dce(gm: torch.fx.GraphModule) -> int:
    """Eliminate duplicate pure `call_function` nodes and dead code; return removed node count."""
    before = len(gm.graph.nodes)
    seen: dict[tuple[object, ...], torch.fx.Node] = {}
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.kwargs:
            continue
        key = (node.target, node.args)
        if key in seen:
            node.replace_all_uses_with(seen[key])
            gm.graph.erase_node(node)
        else:
            seen[key] = node
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    return before - len(gm.graph.nodes)


def demo_fx_cse_dce_and_rewriter() -> None:
    print("=== 1. Manual FX CSE + DCE & Declarative `subgraph_rewriter` ===")

    def redundant_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = torch.sin(x + y)
        b = torch.sin(x + y)  # Duplicate subexpression
        dead = torch.cos(x) * 42.0  # Dead code
        del dead
        # Unfused Swish pattern: z * sigmoid(z)
        z = a + b
        return z * torch.sigmoid(z)

    gm = symbolic_trace(redundant_fn)
    removed = manual_cse_and_dce(gm)

    def swish_pattern(z):
        return z * torch.sigmoid(z)

    def swish_replacement(z):
        return torch.nn.functional.silu(z)

    matches = subgraph_rewriter.replace_pattern(gm, swish_pattern, swish_replacement)
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()

    x = torch.randn(32, 64, device="cuda")
    y = torch.randn(32, 64, device="cuda")
    torch.testing.assert_close(gm(x, y), redundant_fn(x, y))
    ops_after = [n.target.__name__ for n in gm.graph.nodes if n.op == "call_function"]
    print(
        f"  CSE+DCE removed {removed} nodes; subgraph_rewriter matched {len(matches)} Swish pattern(s)"
    )
    print(f"  Optimized FX call_function ops: {ops_after}")
    assert ops_after.count("sin") == 1 and "silu" in ops_after


class FoldCancelAddSubPass(CustomGraphPass):
    """Custom Inductor post-grad pass folding `aten.sub(aten.add(x, y), y) -> x`."""

    def __init__(self) -> None:
        self.folded_count = 0

    def __call__(self, graph: torch.fx.graph.Graph) -> None:
        aten = torch.ops.aten
        for node in list(graph.nodes):
            if node.op == "call_function" and node.target is aten.sub.Tensor:
                lhs, rhs = node.args[0], node.args[1]
                if (
                    isinstance(lhs, torch.fx.Node)
                    and lhs.op == "call_function"
                    and lhs.target is aten.add.Tensor
                    and lhs.args[1] is rhs
                ):
                    node.replace_all_uses_with(lhs.args[0])
                    self.folded_count += 1
        graph.eliminate_dead_code()
        graph.lint()

    def uuid(self):
        return "tutorial15_fold_cancel_add_sub_v1"


def demo_inductor_custom_graph_pass() -> None:
    print(
        "\n=== 2. Plugging `CustomGraphPass` into `inductor_config.post_grad_custom_post_pass` ==="
    )
    custom_pass = FoldCancelAddSubPass()
    torch._dynamo.reset()
    with inductor_config.patch(
        {"post_grad_custom_post_pass": custom_pass, "fx_graph_cache": False}
    ):

        def algebraic_workload(x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
            # `(x + noise) - noise` cancels algebraically before relu!
            return torch.relu((x + noise) - noise)

        x = torch.randn(128, 128, device="cuda")
        noise = torch.randn(128, 128, device="cuda")
        out = torch.compile(algebraic_workload, fullgraph=True)(x, noise)
        torch.testing.assert_close(out, torch.relu(x))
        assert custom_pass.folded_count >= 1
        print(
            f"  Inductor invoked `FoldCancelAddSubPass` (folded={custom_pass.folded_count}) and matched `relu(x)`!"
        )


def main() -> None:
    demo_fx_cse_dce_and_rewriter()
    demo_inductor_custom_graph_pass()


if __name__ == "__main__":
    main()
