from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from GP.tree import to_string
from tsp.baselines import nearest_neighbour_tour
from tsp.constructor import construct_tour
from tsp.datasets import generate_map
from tsp.gp import TSPGPConfig, run_tsp_gp
from tsp.primitives import FUNCTIONS, tsp_terminals

CONDITIONS = {
    "Uniform only": ("uniform", "uniform", "uniform", "uniform"),
    "Uniform + clustered": ("uniform", "clustered", "uniform", "clustered"),
}
TRAINING_SIZES = (20, 30, 40, 50)


def _plot_tour(ax, instance, tour: list[int], title: str, length: float) -> None:
    """Draw one closed tour with city indices."""
    coordinates = instance.coordinates
    route = coordinates[tour]
    ax.plot(route[:, 0], route[:, 1], "o-", linewidth=1.3, markersize=4)
    ax.scatter(coordinates[0, 0], coordinates[0, 1], marker="s", s=55,
               color="crimson", zorder=3, label="Start/end")
    for city, (x_coord, y_coord) in enumerate(coordinates):
        ax.annotate(str(city), (x_coord, y_coord), xytext=(3, 3),
                    textcoords="offset points", fontsize=7)
    ax.set_title(f"{title}\nLength: {length:.2f}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def _show_progress(condition: str, generation: int, total_generations: int,
                   fitness: float, evaluations: int) -> None:
    """Print the best training ratio after each population is evaluated."""
    if generation == 0:
        stage = "Initial population"
    else:
        stage = f"Generation {generation}/{total_generations}"
    print(f"{condition} | {stage}: best individual this generation "
          f"has training ratio {fitness:.3f}, "
          f"{evaluations} distinct evaluations")


def _load_full_study_results() -> dict[str, dict[str, str]] | None:
    """Read the committed 30-run study summaries, if present."""
    summary_path = Path(__file__).resolve().parents[1] / "results" / "layout_diversity-993d1b8" / "summary.csv"
    comparison_path = summary_path.with_name("comparison.csv")
    if not summary_path.exists() or not comparison_path.exists():
        return None

    with summary_path.open(newline="") as summary_file:
        summaries = list(csv.DictReader(summary_file))
    with comparison_path.open(newline="") as comparison_file:
        comparisons = list(csv.DictReader(comparison_file))
    overall = {
        row["condition"]: row
        for row in summaries
        if row["group"] == "all"
    }
    overall["comparison"] = next(
        row for row in comparisons
        if row["group"] == "all" and row["first"] == "A_uniform_only"
    )
    overall["clustered_50"] = next(
        row for row in comparisons
        if row["group"] == "clustered-50" and row["first"] == "A_uniform_only"
    )
    return overall


def _print_full_study_results() -> None:
    """Put the live example in context with the reported 30-run experiment."""
    results = _load_full_study_results()
    print("\nFull study results, 30 runs per condition")
    if results is None:
        print("Saved study summaries were not found in results/layout_diversity-993d1b8.")
        return

    uniform = results["A_uniform_only"]
    mixed = results["B_mixed"]
    comparison = results["comparison"]
    clustered_50 = results["clustered_50"]
    print(f"Uniform-only mean GP/NN ratio: {float(uniform['mean']):.3f}, "
          f"below 1 in {int(float(uniform['success_rate']) * int(uniform['n']))}/"
          f"{uniform['n']} runs")
    print(f"Uniform + clustered mean GP/NN ratio: {float(mixed['mean']):.3f}, "
          f"below 1 in {int(float(mixed['success_rate']) * int(mixed['n']))}/"
          f"{mixed['n']} runs")
    print(f"Overall A/B difference: not statistically significant "
          f"(Holm-adjusted p={float(comparison['p_holm']):.3f})")
    print(f"Clustered 50-city maps: mixed training was better "
          f"(Holm-adjusted p={float(clustered_50['p_holm']):.3f})")


def run_demo(
    seed: int = 42,
    population_size: int = 40,
    generations: int = 20,
    out_dir: Path = Path("results/demo"),
) -> Path:
    """Train both layout conditions on small data and compare shared maps."""
    if population_size < 2 or population_size % 2:
        raise ValueError("population_size must be an even number of at least 2")
    if generations < 1:
        raise ValueError("generations must be at least 1")

    training = {
        condition: [
            generate_map(layout, size, seed + 100 + index)
            for index, (layout, size) in enumerate(zip(layouts, TRAINING_SIZES))
        ]
        for condition, layouts in CONDITIONS.items()
    }
    validation = [
        generate_map(layout, size, seed + 200 + index)
        for index, (layout, size) in enumerate((
            ("uniform", 30), ("clustered", 30),
            ("uniform", 50), ("clustered", 50),
        ))
    ]
    display_map = generate_map("uniform", 50, seed + 300)
    config = TSPGPConfig(population_size=population_size, generations=generations)
    results = {}

    print("Paired live demo, not a substitute for the full experiment")
    print(f"Seed: {seed}, {population_size} individuals, {generations} generations")
    print("Both conditions use the same validation maps and GP seed.")
    for condition, instances in training.items():
        print(f"\nTraining condition: {condition}")
        results[condition] = run_tsp_gp(
            instances,
            validation,
            seed=seed,
            config=config,
            progress_callback=lambda generation, total, fitness, evaluations,
                name=condition: _show_progress(
                    name, generation, total, fitness, evaluations
                ),
        )

    terminals = tsp_terminals()
    tours = {
        condition: construct_tour(result.selected_rule, display_map,
                                  terminals, FUNCTIONS)
        for condition, result in results.items()
    }
    nn_tour = nearest_neighbour_tour(display_map)
    lengths = {
        condition: display_map.tour_length(tour)
        for condition, tour in tours.items()
    }
    nn_length = display_map.tour_length(nn_tour)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, condition in zip(axes, CONDITIONS):
        _plot_tour(ax, display_map, tours[condition], condition, lengths[condition])
    _plot_tour(axes[2], display_map, nn_tour, "Nearest neighbour", nn_length)
    figure.suptitle(f"Shared 50-city map, seed {seed + 300}")
    plot_path = out_dir / "tour_comparison.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)

    print("\nLive example on the same display map")
    print(f"Nearest-neighbour length: {nn_length:.2f}")
    for condition, result in results.items():
        ratio = lengths[condition] / nn_length
        print(f"{condition}: {to_string(result.selected_rule)}")
        print(f"  GP/NN ratio: {ratio:.3f} "
              f"({'beats' if ratio < 1 else 'does not beat'} nearest neighbour on this map)")
    _print_full_study_results()
    print(f"\nRoute comparison image: {plot_path}")
    return plot_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/demo"))
    args = parser.parse_args(argv)
    run_demo(args.seed, args.population, args.generations, args.out)


if __name__ == "__main__":
    main()
