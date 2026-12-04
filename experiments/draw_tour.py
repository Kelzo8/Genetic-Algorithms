"""Draw a run's rule as a tour on a TSPLIB instance, beside nearest neighbour and the optimal tour.

With --animate, writes a GIF of the rule and nearest neighbour building their tours.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .plots import TEXT_INK, style_axes

import matplotlib.pyplot as plt  # noqa: E402  (after plots selects the Agg backend)
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from GP.tree import from_json  # noqa: E402
from tsp.baselines import nearest_neighbour_tour  # noqa: E402
from tsp.constructor import construct_tour  # noqa: E402
from tsp.primitives import FUNCTIONS, tsp_terminals  # noqa: E402
from tsp.tsplib import (DATA_DIR, TSPLIBProblem, fit_to_square, load_problems,  # noqa: E402
                        read_tour, tsplib_length)

from .results import load_runs  # noqa: E402

RULE_COLOUR, NN_COLOUR = "#2A9D8F", "#E76F51"  # the two-condition colours
UNVISITED_GREY = "#C8C8C8"


def _closed(tour) -> list[int]:
    tour = [int(city) for city in tour]
    return tour if tour[0] == tour[-1] else tour + [tour[0]]


def tours(record: dict, problem: TSPLIBProblem) -> list[tuple[str, list[int]]]:
    """(label, closed tour) for the run's rule, nearest neighbour and the optimal tour."""
    rule = from_json(record["rule"])
    rule_tour = construct_tour(rule, fit_to_square(problem.instance), tsp_terminals(), FUNCTIONS)
    return [
        (f"GP rule ({record['condition']}, seed {record['seed']})", _closed(rule_tour)),
        ("Nearest neighbour", _closed(nearest_neighbour_tour(problem.instance))),
        ("Optimal tour", _closed(read_tour(DATA_DIR / f"{problem.name}.opt.tour"))),
    ]


def running_lengths(instance, tour) -> list[int]:
    """TSPLIB length of the tour so far after each city (0 at the start city)."""
    points = instance.coordinates[np.asarray(tour, dtype=int)]
    edges = np.floor(np.linalg.norm(np.diff(points, axis=0), axis=1) + 0.5).astype(int)
    return [0, *np.cumsum(edges).tolist()]


def _find(results_dir: Path, condition: str, seed: int, instance: str,
          problems: list[TSPLIBProblem] | None) -> tuple[dict, TSPLIBProblem]:
    record = next((r for r in load_runs(results_dir)
                   if r["condition"] == condition and r["seed"] == seed), None)
    if record is None:
        raise ValueError(f"no run of {condition} with seed {seed} in {results_dir}")
    problem = next((p for p in (problems or load_problems()) if p.name == instance), None)
    if problem is None:
        raise ValueError(f"unknown TSPLIB instance {instance!r}")
    return record, problem


def _bare_axes(ax) -> None:
    ax.set_aspect("equal")
    style_axes(ax)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["left", "bottom"]].set_visible(False)


def draw_tour(results_dir: Path, condition: str, seed: int, instance: str,
              problems: list[TSPLIBProblem] | None = None) -> Path:
    """Draw the three tours side by side; return the figure's path."""
    results_dir = Path(results_dir)
    record, problem = _find(results_dir, condition, seed, instance, problems)

    xy = problem.instance.coordinates
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colours = (RULE_COLOUR, NN_COLOUR, TEXT_INK)
    for ax, colour, (label, tour) in zip(axes, colours, tours(record, problem)):
        length = tsplib_length(problem.instance, tour)
        gap = length / problem.optimum - 1
        ax.plot(xy[tour, 0], xy[tour, 1], color=colour, linewidth=2, zorder=2)
        ax.scatter(xy[:, 0], xy[:, 1], s=16, color=TEXT_INK, edgecolor="white",
                   linewidth=0.8, zorder=3)
        ax.scatter(*xy[tour[0]], s=70, color="white", edgecolor=TEXT_INK, linewidth=2, zorder=4)
        detail = f"  ({gap:+.1%} vs optimal)" if gap > 0 else ""
        ax.set_title(f"{label}\nlength {length:,}{detail}", color=TEXT_INK, loc="left",
                     fontsize=11)
        _bare_axes(ax)
    fig.suptitle(f"TSPLIB {problem.name} ({problem.instance.n_cities} cities): tours built "
                 "city by city from the start city (ringed)",
                 color=TEXT_INK, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    path = results_dir / f"tour_{condition}_seed{seed}_{instance}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def animate_tour(results_dir: Path, condition: str, seed: int, instance: str,
                 problems: list[TSPLIBProblem] | None = None, fps: int = 8) -> Path:
    """Animate the rule and nearest neighbour building their tours, one city
    per frame; return the GIF's path."""
    results_dir = Path(results_dir)
    record, problem = _find(results_dir, condition, seed, instance, problems)
    xy = problem.instance.coordinates
    panels = tours(record, problem)[:2]  # the optimal tour is not built city by city

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=90)
    artists = []
    for ax, colour, (label, tour) in zip(axes, (RULE_COLOUR, NN_COLOUR), panels):
        ax.scatter(xy[:, 0], xy[:, 1], s=14, color=UNVISITED_GREY, zorder=1)
        line, = ax.plot([], [], color=colour, linewidth=2, zorder=2)
        visited = ax.scatter([], [], s=14, color=TEXT_INK, zorder=3)
        head = ax.scatter([], [], s=80, color=colour, edgecolor="white", linewidth=1.5, zorder=4)
        ax.scatter(*xy[tour[0]], s=70, color="none", edgecolor=TEXT_INK, linewidth=2, zorder=5)
        title = ax.set_title("", color=TEXT_INK, loc="left", fontsize=11)
        _bare_axes(ax)
        artists.append((label, tour, running_lengths(problem.instance, tour),
                        line, visited, head, title))
    fig.suptitle(f"TSPLIB {problem.name} ({problem.instance.n_cities} cities): each step moves "
                 "to the unvisited city with the highest priority",
                 color=TEXT_INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()

    def show(step):
        for label, tour, lengths, line, visited, head, title in artists:
            path = tour[:step + 1]
            line.set_data(xy[path, 0], xy[path, 1])
            visited.set_offsets(xy[path])
            head.set_offsets(xy[path[-1]])
            if step == len(tour) - 1:
                gap = lengths[-1] / problem.optimum - 1
                title.set_text(f"{label}\nlength {lengths[-1]:,}  ({gap:+.1%} vs optimal)")
            else:
                title.set_text(f"{label}\nlength so far {lengths[step]:,}")

    n_steps = len(panels[0][1])
    hold = 3 * fps  # pause on the finished tours (merged into the last frame in the GIF)
    animation = FuncAnimation(fig, show, frames=[*range(n_steps), *[n_steps - 1] * hold])
    path = results_dir / f"tour_{condition}_seed{seed}_{instance}.gif"
    animation.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("condition")
    parser.add_argument("seed", type=int)
    parser.add_argument("instance", help="TSPLIB instance name, e.g. pr76")
    parser.add_argument("--animate", action="store_true",
                        help="write a GIF of the tours being built instead")
    args = parser.parse_args(argv)
    draw = animate_tour if args.animate else draw_tour
    print(draw(args.results_dir, args.condition, args.seed, args.instance))


if __name__ == "__main__":
    main()
