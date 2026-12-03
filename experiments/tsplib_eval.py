"""Test an experiment's saved rules on TSPLIB instances with known optima.

    python -m experiments.tsplib_eval results/layout_diversity-993d1b8

No GP is rerun: each run's selected rule is reloaded from runs.jsonl. Each
rule builds its tour on the TSPLIB map fitted to the 0-100 square the rules
were trained in (the map's shape is unchanged). Tours are then measured on
the original coordinates with TSPLIB's rounded distances, so gaps to the
published optima are exact. Nearest neighbour and nearest insertion run on
the original coordinates.

Writes into the results directory:
  tsplib_runs.csv        every run on every instance (tour lengths)
  tsplib_summary.csv     gap to optimum per condition and instance
  tsplib_comparison.csv  conditions compared per instance (rank-sum, Holm, A12)
  tsplib_gaps.png        gap to optimum per instance, with both baselines

A gap is length / optimum - 1 (0.05 means 5% longer than optimal). "all"
averages each run's gaps over every instance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from GP.tree import from_json  # noqa: E402
from tsp.baselines import nearest_insertion_tour, nearest_neighbour_tour  # noqa: E402
from tsp.constructor import construct_tour  # noqa: E402
from tsp.primitives import FUNCTIONS, tsp_terminals  # noqa: E402
from tsp.tsplib import TSPLIBProblem, fit_to_square, load_problems, tsplib_length  # noqa: E402

from .analyse import (  # noqa: E402
    REFERENCE_GREY,
    TEXT_INK,
    a12_magnitude,
    comparison_pairs,
    condition_colours,
    condition_order,
    describe,
    holm,
    load_runs,
    read_metadata,
    style_axes,
    vargha_delaney_a12,
    write_csv,
)

ALL_INSTANCES = "all"


def evaluate_rules(records, problems: list[TSPLIBProblem]) -> list[dict]:
    """Tour lengths of every run's rule, and both baselines, on every problem."""
    terminals = tsp_terminals()
    rows = []
    for problem in problems:
        fitted = fit_to_square(problem.instance)
        nn_length = tsplib_length(problem.instance, nearest_neighbour_tour(problem.instance))
        ni_length = tsplib_length(problem.instance, nearest_insertion_tour(problem.instance))
        for record in records:
            tour = construct_tour(from_json(record["rule"]), fitted, terminals, FUNCTIONS)
            rows.append({
                "condition": record["condition"],
                "seed": record["seed"],
                "instance": problem.name,
                "n_cities": problem.instance.n_cities,
                "optimum": problem.optimum,
                "gp_length": tsplib_length(problem.instance, tour),
                "nn_length": nn_length,
                "ni_length": ni_length,
            })
    return rows


def _gap(length, optimum) -> float:
    return length / optimum - 1.0


def _instances(rows) -> list[str]:
    return list(dict.fromkeys(row["instance"] for row in rows))


def _gaps_by_instance(rows, condition) -> dict[str, list[float]]:
    """instance -> one gap per run (seed order), plus "all": each run's mean gap."""
    mine = sorted((r for r in rows if r["condition"] == condition), key=lambda r: r["seed"])
    gaps = {instance: [] for instance in _instances(rows)}
    per_seed: dict[int, list[float]] = {}
    for row in mine:
        gap = _gap(row["gp_length"], row["optimum"])
        gaps[row["instance"]].append(gap)
        per_seed.setdefault(row["seed"], []).append(gap)
    gaps[ALL_INSTANCES] = [float(np.mean(g)) for _, g in sorted(per_seed.items())]
    return gaps


def _baseline_gaps(rows, key) -> dict[str, float]:
    first = {}
    for row in rows:
        first.setdefault(row["instance"], _gap(row[key], row["optimum"]))
    return {**first, ALL_INSTANCES: float(np.mean(list(first.values())))}


def summarise_tsplib(rows, conditions) -> list[dict]:
    """Per condition and instance: baseline gaps, GP gap statistics, and how
    many runs beat each baseline."""
    sizes = {row["instance"]: (row["n_cities"], row["optimum"]) for row in rows}
    nn_gaps, ni_gaps = _baseline_gaps(rows, "nn_length"), _baseline_gaps(rows, "ni_length")
    summary = []
    for condition in conditions:
        for instance, gaps in _gaps_by_instance(rows, condition).items():
            stats = describe(gaps)
            n_cities, optimum = sizes.get(instance, ("", ""))
            summary.append({
                "condition": condition,
                "instance": instance,
                "n_cities": n_cities,
                "optimum": optimum,
                "nn_gap": nn_gaps[instance],
                "ni_gap": ni_gaps[instance],
                "n": stats["n"],
                "best_gap": stats["best"],
                "median_gap": stats["median"],
                "mean_gap": stats["mean"],
                "worst_gap": stats["worst"],
                "runs_better_than_nn": int(sum(g < nn_gaps[instance] for g in gaps)),
                "runs_better_than_ni": int(sum(g < ni_gaps[instance] for g in gaps)),
            })
    return summary


def compare_tsplib(rows, first: str, second: str) -> list[dict]:
    """Rank-sum test (Holm-corrected over instances) and A12 per instance.
    a12 above 0.5 means `second` tends to have smaller gaps."""
    gaps_first = _gaps_by_instance(rows, first)
    gaps_second = _gaps_by_instance(rows, second)
    comparison = []
    for instance in gaps_first:
        x, y = gaps_first[instance], gaps_second[instance]
        comparison.append({
            "first": first,
            "second": second,
            "instance": instance,
            "median_gap_first": float(np.median(x)),
            "median_gap_second": float(np.median(y)),
            "p": float(mannwhitneyu(x, y, alternative="two-sided").pvalue),
            "a12": vargha_delaney_a12(x, y),
        })
    for row, adjusted in zip(comparison, holm([row["p"] for row in comparison])):
        row["p_holm"] = adjusted
        row["magnitude"] = a12_magnitude(row["a12"])
    return comparison


def plot_tsplib_gaps(rows, conditions, path: Path) -> None:
    instances = _instances(rows)
    colours = condition_colours(conditions)
    nn_gaps, ni_gaps = _baseline_gaps(rows, "nn_length"), _baseline_gaps(rows, "ni_length")
    width = 0.8 / len(conditions)
    fig, ax = plt.subplots(figsize=(13, 4.8) if len(conditions) <= 2 else (18, 5.5))
    for k, condition in enumerate(conditions):
        gaps = _gaps_by_instance(rows, condition)
        positions = [i + (k - (len(conditions) - 1) / 2) * width for i in range(len(instances))]
        ax.boxplot(
            [np.array(gaps[instance]) * 100 for instance in instances],
            positions=positions, widths=width * 0.85, patch_artist=True,
            boxprops={"facecolor": colours[condition], "edgecolor": "white"},
            medianprops={"color": TEXT_INK, "linewidth": 1.5},
            whiskerprops={"color": colours[condition]},
            capprops={"color": colours[condition]},
            flierprops={"marker": "o", "markersize": 4,
                        "markerfacecolor": colours[condition], "markeredgecolor": "white"},
        )
    starts = [i - 0.45 for i in range(len(instances))]
    ends = [i + 0.45 for i in range(len(instances))]
    ax.hlines([nn_gaps[i] * 100 for i in instances], starts, ends,
              colors=REFERENCE_GREY, linestyles="--", linewidth=1.5, zorder=3)
    ax.hlines([ni_gaps[i] * 100 for i in instances], starts, ends,
              colors=TEXT_INK, linestyles=":", linewidth=1.5, zorder=3)
    style_axes(ax)
    ax.set_xticks(range(len(instances)),
                  [f"{i}\n({r['n_cities']})" for i, r in
                   ((i, next(r for r in rows if r["instance"] == i)) for i in instances)])
    ax.set_ylim(bottom=0)
    ax.set_title("TSPLIB: gap to the optimal tour per run (lower is better)",
                 color=TEXT_INK, loc="left")
    ax.set_xlabel("Instance (cities)", color=TEXT_INK)
    ax.set_ylabel("Tour length above optimal (%)", color=TEXT_INK)
    handles = [Patch(color=colours[c], label=c) for c in conditions] + [
        Line2D([], [], color=REFERENCE_GREY, linestyle="--", linewidth=1.5,
               label="nearest neighbour"),
        Line2D([], [], color=TEXT_INK, linestyle=":", linewidth=1.5,
               label="nearest insertion"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=len(handles),
              loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print_tables(summary, comparisons) -> None:
    print(f"{'condition':<22}{'instance':<10}{'n':>5}{'NN':>8}{'NI':>8}{'best':>8}"
          f"{'median':>8}{'worst':>8}  beat NN  beat NI")
    for row in summary:
        print(f"{row['condition']:<22}{row['instance']:<10}{str(row['n_cities']):>5}"
              + "".join(f"{row[k] * 100:>7.1f}%" for k in
                        ("nn_gap", "ni_gap", "best_gap", "median_gap", "worst_gap"))
              + f"  {row['runs_better_than_nn']:>3}/{row['n']:<3}"
                f"  {row['runs_better_than_ni']:>3}/{row['n']}")
    for (first, second), rows in comparisons.items():
        print(f"\n{first} vs {second}: A12 = P(a run of {second} has a smaller gap)")
        print(f"{'instance':<10}{'median 1st':>11}{'median 2nd':>11}{'p':>9}"
              f"{'p (Holm)':>10}{'A12':>7}  effect")
        for row in rows:
            print(f"{row['instance']:<10}{row['median_gap_first'] * 100:>10.1f}%"
                  f"{row['median_gap_second'] * 100:>10.1f}%{row['p']:>9.4f}"
                  f"{row['p_holm']:>10.4f}{row['a12']:>7.3f}  {row['magnitude']}")


def analyse_tsplib(results_dir: Path, problems: list[TSPLIBProblem] | None = None,
                   quiet: bool = False) -> None:
    """Evaluate every saved rule on TSPLIB and write tables and a figure."""
    results_dir = Path(results_dir)
    records = load_runs(results_dir)
    if not records:
        raise ValueError(f"no runs recorded in {results_dir / 'runs.jsonl'}")
    conditions = condition_order(results_dir, records)
    rows = evaluate_rules(records, problems if problems is not None else load_problems())

    summary = summarise_tsplib(rows, conditions)
    reference = read_metadata(results_dir).get("experiment", {}).get("reference")
    comparisons = {(a, b): compare_tsplib(rows, a, b)
                   for a, b in comparison_pairs(conditions, reference)}

    write_csv(results_dir / "tsplib_runs.csv", rows)
    write_csv(results_dir / "tsplib_summary.csv", summary)
    comparison_rows = [row for rows_ in comparisons.values() for row in rows_]
    if comparison_rows:
        write_csv(results_dir / "tsplib_comparison.csv", comparison_rows)
    plot_tsplib_gaps(rows, conditions, results_dir / "tsplib_gaps.png")

    if not quiet:
        _print_tables(summary, comparisons)
        print(f"\nTables and figure written to {results_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    analyse_tsplib(parser.parse_args(argv).results_dir)


if __name__ == "__main__":
    main()
