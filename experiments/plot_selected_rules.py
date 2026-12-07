"""Draw two fixed GP rules from the completed layout-diversity study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphviz import Digraph


RULES = (
    ("A_uniform_only", 23, "Uniform-only training"),
    ("B_mixed", 14, "Uniform and clustered training"),
)


def _find_run(results_path: Path, condition: str, seed: int) -> dict:
    """Return the saved result for one condition and run seed."""
    with results_path.open() as results_file:
        for line in results_file:
            record = json.loads(line)
            if record["condition"] == condition and record["seed"] == seed:
                return record
    raise ValueError(f"no result found for {condition}, seed {seed}")


def _test_ratio(record: dict) -> float:
    """Mean GP-to-nearest-neighbour ratio over this run's test maps."""
    ratios = [item["gp_length"] / item["nn_length"] for item in record["test"]]
    return sum(ratios) / len(ratios)


def _draw_tree(record: dict, title: str, output: Path) -> Path:
    """Render a saved JSON expression tree as a Graphviz PNG."""
    graph = Digraph(format="png")
    graph.attr(
        rankdir="TB",
        nodesep="0.25",
        ranksep="0.55",
        labelloc="t",
        label=f"{title}, run {record['seed']}\n"
              f"Mean test GP/NN ratio: {_test_ratio(record):.3f}",
        fontsize="15",
        fontname="Arial",
    )
    graph.attr("node", style="rounded,filled", fontname="Arial", fontsize="10")
    graph.attr("edge", arrowsize="0.6")
    node_number = 0

    def add_node(tree) -> str:
        nonlocal node_number
        current_id = str(node_number)
        node_number += 1

        if isinstance(tree, list):
            label = str(tree[0])
            graph.node(current_id, label=label, shape="ellipse", fillcolor="#cfe8d5")
            for child in tree[1:]:
                child_id = add_node(child)
                graph.edge(current_id, child_id)
        else:
            label = str(tree)
            colour = "#d8eaff" if label in {"D_cn", "D_in", "D_c"} else "#fff0c7"
            graph.node(current_id, label=label, shape="box", fillcolor=colour)
        return current_id

    add_node(record["rule"])
    output.parent.mkdir(parents=True, exist_ok=True)
    graph.render(filename=str(output), cleanup=True, view=False)
    return output.with_suffix(".png")


def make_rule_diagrams(results_path: Path, output_dir: Path) -> list[Path]:
    """Render the best observed test run from each training condition."""
    output_paths = []
    for condition, seed, title in RULES:
        record = _find_run(results_path, condition, seed)
        output = output_dir / f"best_rule_{condition}_seed_{seed}"
        output_paths.append(_draw_tree(record, title, output))
    return output_paths


def main(argv: list[str] | None = None) -> None:
    default_dir = Path("results/layout_diversity-993d1b8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=default_dir / "runs.jsonl")
    parser.add_argument("--out-dir", type=Path, default=default_dir)
    args = parser.parse_args(argv)

    for path in make_rule_diagrams(args.results, args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
