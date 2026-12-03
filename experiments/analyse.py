"""Analyse an experiment's results: statistics tables and figures.

    python -m experiments.analyse results/layout_diversity-993d1b8

Reads runs.jsonl (and metadata.json for the condition order) and writes, in
the same directory:
  summary.csv      best/worst/mean/median/std of each condition, per test group
  comparison.csv   each pair of conditions compared, per test group
  baselines.csv    each condition against nearest insertion, per test group
  convergence.png  best training fitness per generation
  test_ratios.png  distribution of test ratios per condition and test group

The measure is each run's mean GP/NN tour-length ratio on a group of test
maps (lower is better; below 1.0 beats nearest neighbour). "all" averages
every test map. It can be run on a partial results file while an experiment
is still running.

Statistics: Wilcoxon rank-sum test (computed as the equivalent Mann-Whitney
U test, two-sided), Holm-corrected across the test groups of one comparison,
with the Vargha-Delaney A12 effect size.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from tsp.baselines import nearest_insertion_tour, nearest_neighbour_tour  # noqa: E402

from .configs import MapSpec  # noqa: E402

ALL_MAPS = "all"

# Two conditions: the slide colours (teal, coral). More: a categorical palette
# whose order keeps neighbouring boxes and lines apart for colour-blind
# readers. Both were checked with a colour-blindness validator.
CONDITION_COLOURS = ("#2A9D8F", "#E76F51")
MANY_CONDITION_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600",
                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
REFERENCE_GREY = "#8A8A8A"
TEXT_INK = "#264653"


# --- Statistics -----------------------------------------------------------

def vargha_delaney_a12(x, y) -> float:
    """Probability that a value from x is larger than one from y (ties count half)."""
    x = np.asarray(x, dtype=float)[:, None]
    y = np.asarray(y, dtype=float)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def a12_magnitude(a12: float) -> str:
    """Vargha & Delaney's labels: distance from 0.5 of 0.06, 0.14 and 0.21."""
    distance = abs(a12 - 0.5)
    if distance < 0.06:
        return "negligible"
    if distance < 0.14:
        return "small"
    if distance < 0.21:
        return "medium"
    return "large"


def holm(p_values) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def describe(values) -> dict:
    """Best (lowest), worst, mean, median and sample standard deviation."""
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "best": float(values.min()),
        "worst": float(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=1)) if values.size > 1 else math.nan,
    }


# --- From run records to per-run measures ---------------------------------

def _group_means(results, ratio_of) -> dict[str, float]:
    """Mean of ratio_of(result) per test group ("uniform-50", ...) and over all maps."""
    groups: dict[str, list[float]] = {}
    for result in results:
        groups.setdefault(f"{result['layout']}-{result['n_cities']}", []).append(ratio_of(result))
    every_ratio = [ratio for ratios in groups.values() for ratio in ratios]
    return {ALL_MAPS: float(np.mean(every_ratio)),
            **{group: float(np.mean(ratios)) for group, ratios in groups.items()}}


def group_ratios(record: dict) -> dict[str, float]:
    """Mean GP/NN ratio per test group and over all maps, for one run."""
    return _group_means(record["test"], lambda r: r["gp_length"] / r["nn_length"])


def nearest_insertion_ratios(record: dict) -> dict[str, float]:
    """Mean nearest-insertion/NN ratio per test group, on a record's test maps.

    Every run uses the same test maps, so any one record will do. Maps are
    rebuilt from their recorded layout, size and seed. If a rebuilt map's
    nearest-neighbour length differs from the record (say, a generator
    changed after the run), this raises rather than compare different maps.
    """
    def ratio(result):
        instance = MapSpec(result["layout"], result["n_cities"], result["seed"]).build()
        nn_length = instance.tour_length(nearest_neighbour_tour(instance))
        if not math.isclose(nn_length, result["nn_length"], rel_tol=1e-9):
            raise ValueError(
                f"test map {result['layout']}-{result['n_cities']} (seed {result['seed']}) "
                "no longer matches the recorded results; was a map generator changed?"
            )
        return instance.tour_length(nearest_insertion_tour(instance)) / nn_length

    return _group_means(record["test"], ratio)


def _ratios_by_condition(records, conditions) -> dict[str, dict[str, list[float]]]:
    """condition -> group -> one ratio per run (runs in seed order)."""
    table = {condition: {} for condition in conditions}
    for record in sorted(records, key=lambda r: r["seed"]):
        if record["condition"] not in table:
            continue
        for group, ratio in group_ratios(record).items():
            table[record["condition"]].setdefault(group, []).append(ratio)
    return table


def summarise(records, conditions) -> list[dict]:
    """One row of descriptive statistics per condition and test group."""
    table = _ratios_by_condition(records, conditions)
    return [
        {"condition": condition, "group": group, **describe(ratios)}
        for condition in conditions
        for group, ratios in table[condition].items()
    ]


def compare(records, first: str, second: str) -> list[dict]:
    """Compare two conditions on every test group.

    a12 is the probability that a run of `first` has a higher (worse) ratio
    than a run of `second`: above 0.5 means `second` tends to do better.
    """
    table = _ratios_by_condition(records, [first, second])
    groups = list(table[first])
    rows = []
    for group in groups:
        x, y = table[first][group], table[second][group]
        rows.append({
            "first": first,
            "second": second,
            "group": group,
            "median_first": float(np.median(x)),
            "median_second": float(np.median(y)),
            "p": float(mannwhitneyu(x, y, alternative="two-sided").pvalue),
            "a12": vargha_delaney_a12(x, y),
        })
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row["p_holm"] = adjusted
        row["magnitude"] = a12_magnitude(row["a12"])
    return rows


def compare_with_baseline(records, conditions, baseline: dict[str, float]) -> list[dict]:
    """Per condition and group: the baseline's ratio, the median GP ratio,
    and how many runs beat the baseline (lower ratio)."""
    table = _ratios_by_condition(records, conditions)
    return [
        {
            "condition": condition,
            "group": group,
            "n": len(ratios),
            "baseline": baseline[group],
            "median_gp": float(np.median(ratios)),
            "runs_better": int(sum(ratio < baseline[group] for ratio in ratios)),
        }
        for condition in conditions
        for group, ratios in table[condition].items()
    ]


def convergence(records, conditions) -> dict[str, dict]:
    """Median and quartiles of training fitness, per condition.

    If every run recorded evaluations_history, x is the number of training
    evaluations and y the best fitness found so far, so methods and population
    sizes that use different numbers of evaluations per generation share one
    axis (a run that has finished keeps its final value). Otherwise x is the
    generation and y the best fitness in that generation.
    """
    curves = {}
    for condition in conditions:
        runs = [r for r in records if r["condition"] == condition]
        by_evaluations = all("evaluations_history" in r for r in runs)
        if by_evaluations:
            x = sorted({e for r in runs for e in r["evaluations_history"]})
            values = []
            for run in runs:
                best = np.minimum.accumulate(np.asarray(run["generation_history"], dtype=float))
                index = np.searchsorted(run["evaluations_history"], x, side="right") - 1
                values.append(np.where(index >= 0, best[np.clip(index, 0, None)], np.nan))
            q1, median, q3 = np.nanpercentile(np.array(values), [25, 50, 75], axis=0)
        else:
            values = np.array([r["generation_history"] for r in runs], dtype=float)
            x = list(range(values.shape[1]))
            q1, median, q3 = np.percentile(values, [25, 50, 75], axis=0)
        curves[condition] = {"x": list(x), "median": median.tolist(), "q1": q1.tolist(),
                             "q3": q3.tolist(), "by_evaluations": by_evaluations}
    return curves


def _training_fitness(record) -> str:
    return record.get("config", {}).get("fitness", "nn_ratio")


def convergence_conditions(records, conditions) -> list[str]:
    """Conditions trained on the NN-normalised fitness. Others (the raw-length
    ablation) are on a different scale, so they cannot share the plot."""
    return [c for c in conditions
            if all(_training_fitness(r) == "nn_ratio" for r in records if r["condition"] == c)]


def comparison_pairs(conditions, reference: str | None) -> list[tuple[str, str]]:
    """Compare every condition with the reference, or every pair if there is none."""
    if reference is not None:
        return [(reference, c) for c in conditions if c != reference]
    return list(itertools.combinations(conditions, 2))


# --- Figures ----------------------------------------------------------------

def condition_colours(conditions) -> dict[str, str]:
    """A fixed colour per condition, in the order the experiment defines them."""
    palette = CONDITION_COLOURS if len(conditions) <= 2 else MANY_CONDITION_COLOURS
    if len(conditions) > len(palette):
        raise ValueError(f"figures support at most {len(palette)} conditions")
    return dict(zip(conditions, palette))


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_INK)


def _reference_line(ax, label_side: str = "right") -> None:
    ax.axhline(1.0, color=REFERENCE_GREY, linestyle="--", linewidth=1)
    right = label_side == "right"
    ax.annotate("nearest neighbour", xy=(1.0 if right else 0.0, 1.0),
                xycoords=("axes fraction", "data"), xytext=(-4 if right else 4, 4),
                textcoords="offset points", ha=label_side,
                color=REFERENCE_GREY, fontsize=9)


def plot_convergence(records, conditions, path: Path, shared_maps: bool = False) -> None:
    """shared_maps: every condition trains on the same maps, so their training
    fitness can be compared directly."""
    colours = condition_colours(conditions)  # same colours as the other figures
    shown = convergence_conditions(records, conditions)
    curves = convergence(records, shown)
    by_evaluations = all(curves[c]["by_evaluations"] for c in shown)
    fig, ax = plt.subplots(figsize=(8, 4.5) if len(conditions) <= 2 else (10, 5.5))
    for condition in shown:
        curve = curves[condition]
        ax.fill_between(curve["x"], curve["q1"], curve["q3"],
                        color=colours[condition], alpha=0.2 if len(shown) <= 2 else 0.1,
                        linewidth=0)
        ax.plot(curve["x"], curve["median"], color=colours[condition],
                linewidth=2, label=condition)
        if len(shown) <= 2:
            ax.annotate(condition, xy=(curve["x"][-1], curve["median"][-1]),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        color=TEXT_INK, fontsize=9)
    _reference_line(ax)
    style_axes(ax)
    n_runs = len(records) // max(len(conditions), 1)
    runs = "1 run" if n_runs == 1 else f"{n_runs} runs"
    what = "found so far" if by_evaluations else "per generation"
    ax.set_title(f"Best training fitness {what} (median and IQR, {runs})",
                 color=TEXT_INK, loc="left")
    notes = [] if shared_maps else [
        "Each condition trains on different maps, so the curves show "
        "convergence, not which condition is better."]
    hidden = [c for c in conditions if c not in shown]
    if hidden:
        notes.append(f"Not shown (trained with a different fitness scale): {', '.join(hidden)}.")
    for line, note in enumerate(notes):
        fig.text(0.01, 0.01 + 0.03 * (len(notes) - 1 - line), note, fontsize=8, color=TEXT_INK)
    ax.set_xlabel("Training evaluations" if by_evaluations else "Generation", color=TEXT_INK)
    ax.set_ylabel("Mean GP / NN tour length\non training maps", color=TEXT_INK)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    fig.tight_layout(rect=(0, 0.04 * len(notes), 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test_ratios(records, conditions, path: Path, baseline=None) -> None:
    table = _ratios_by_condition(records, conditions)
    colours = condition_colours(conditions)
    groups = list(table[conditions[0]])
    width = 0.8 / len(conditions)
    fig, ax = plt.subplots(figsize=(10, 4.5) if len(conditions) <= 2 else (15, 5.5))
    for k, condition in enumerate(conditions):
        positions = [g + (k - (len(conditions) - 1) / 2) * width for g in range(len(groups))]
        ax.boxplot(
            [table[condition][group] for group in groups],
            positions=positions, widths=width * 0.85, patch_artist=True,
            boxprops={"facecolor": colours[condition], "edgecolor": "white"},
            medianprops={"color": TEXT_INK, "linewidth": 1.5},
            whiskerprops={"color": colours[condition]},
            capprops={"color": colours[condition]},
            flierprops={"marker": "o", "markersize": 4,
                        "markerfacecolor": colours[condition], "markeredgecolor": "white"},
        )
    handles = [Patch(color=colours[c], label=c) for c in conditions]
    if baseline is not None:
        ax.hlines([baseline[group] for group in groups],
                  [g - 0.45 for g in range(len(groups))],
                  [g + 0.45 for g in range(len(groups))],
                  colors=TEXT_INK, linestyles=":", linewidth=1.5, zorder=3)
        handles.append(Line2D([], [], color=TEXT_INK, linestyle=":", linewidth=1.5,
                              label="nearest insertion"))
    _reference_line(ax, label_side="left")
    style_axes(ax)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_title("Test performance per run (lower is better)", color=TEXT_INK, loc="left")
    ax.set_xlabel("Test maps (layout-size)", color=TEXT_INK)
    ax.set_ylabel("Mean GP / NN tour length", color=TEXT_INK)
    if len(conditions) <= 2:
        ax.legend(handles=handles, frameon=False)
    else:
        ax.legend(handles=handles, frameon=False, ncol=len(handles),
                  loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Files and command line -----------------------------------------------------

def load_runs(results_dir: Path) -> list[dict]:
    with open(Path(results_dir) / "runs.jsonl") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_metadata(results_dir: Path) -> dict:
    path = Path(results_dir) / "metadata.json"
    return json.loads(path.read_text()) if path.exists() else {}


def condition_order(results_dir: Path, records) -> list[str]:
    """Conditions in the order the experiment defines them, if known."""
    present = {record["condition"] for record in records}
    metadata_path = Path(results_dir) / "metadata.json"
    if metadata_path.exists():
        defined = [c["name"] for c in
                   json.loads(metadata_path.read_text())["experiment"]["conditions"]]
        return [c for c in defined if c in present]
    return sorted(present)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_tables(summary, comparisons, baseline_rows) -> None:
    print(f"{'condition':<22}{'group':<16}{'n':>4}{'best':>9}{'median':>9}"
          f"{'mean':>9}{'worst':>9}{'std':>9}")
    for row in summary:
        print(f"{row['condition']:<22}{row['group']:<16}{row['n']:>4}"
              + "".join(f"{row[k]:>9.4f}" for k in ("best", "median", "mean", "worst", "std")))
    for (first, second), rows in comparisons.items():
        print(f"\n{first} vs {second}: A12 = P(a run of {second} beats a run of {first})")
        print(f"{'group':<16}{'median 1st':>11}{'median 2nd':>11}{'p':>10}"
              f"{'p (Holm)':>10}{'A12':>7}  effect")
        for row in rows:
            print(f"{row['group']:<16}{row['median_first']:>11.4f}{row['median_second']:>11.4f}"
                  f"{row['p']:>10.4f}{row['p_holm']:>10.4f}{row['a12']:>7.3f}  {row['magnitude']}")
    print("\nAgainst nearest insertion (ratios to NN; lower is better)")
    print(f"{'condition':<22}{'group':<16}{'NI':>9}{'median GP':>11}  runs better than NI")
    for row in baseline_rows:
        print(f"{row['condition']:<22}{row['group']:<16}{row['baseline']:>9.4f}"
              f"{row['median_gp']:>11.4f}  {row['runs_better']}/{row['n']}")


def analyse(results_dir: Path, quiet: bool = False) -> None:
    """Write the tables and figures for one results directory."""
    results_dir = Path(results_dir)
    records = load_runs(results_dir)
    if not records:
        raise ValueError(f"no runs recorded in {results_dir / 'runs.jsonl'}")
    conditions = condition_order(results_dir, records)
    experiment = read_metadata(results_dir).get("experiment", {})
    reference = experiment.get("reference")
    shared_maps = len({tuple(c["training_layouts"])
                       for c in experiment.get("conditions", [])}) == 1

    summary = summarise(records, conditions)
    comparisons = {(a, b): compare(records, a, b)
                   for a, b in comparison_pairs(conditions, reference)}
    insertion = nearest_insertion_ratios(records[0])
    baseline_rows = compare_with_baseline(records, conditions, insertion)

    write_csv(results_dir / "summary.csv", summary)
    comparison_rows = [row for rows in comparisons.values() for row in rows]
    if comparison_rows:
        write_csv(results_dir / "comparison.csv", comparison_rows)
    write_csv(results_dir / "baselines.csv", baseline_rows)
    plot_convergence(records, conditions, results_dir / "convergence.png", shared_maps)
    plot_test_ratios(records, conditions, results_dir / "test_ratios.png", insertion)

    if not quiet:
        _print_tables(summary, comparisons, baseline_rows)
        print(f"\nTables and figures written to {results_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    analyse(parser.parse_args(argv).results_dir)


if __name__ == "__main__":
    main()
