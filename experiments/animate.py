"""MP4 animations of saved rules building tours on the generated test maps.

gp-vs-nn:    one rule beside nearest neighbour; unvisited cities are shaded by
             the rule's priority, so each decision is visible.
hypothesis:  nearest neighbour and the two conditions' rules on a uniform and
             a clustered map, all building at once.

Runs and maps are chosen by fixed rules, never by eye: the median run of a
condition, and the map whose result is closest to the median result.
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .plots import CONDITION_COLOURS, REFERENCE_GREY, TEXT_INK, style_axes

import matplotlib.pyplot as plt  # noqa: E402  (after plots selects the Agg backend)
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402

from GP.tree import from_json  # noqa: E402
from tsp.baselines import nearest_neighbour_tour  # noqa: E402
from tsp.constructor import Step, construction_steps  # noqa: E402
from tsp.instance import TSPInstance  # noqa: E402
from tsp.primitives import FUNCTIONS, tsp_terminals  # noqa: E402

from .configs import MapSpec  # noqa: E402
from .results import load_experiment, load_runs  # noqa: E402

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

UNVISITED_GREY = "#C8C8C8"
HOLD_SECONDS = 3  # pause on the finished tours


# --- Choosing what to show ---------------------------------------------------------

def map_ratios(record: dict, layout: str, n_cities: int) -> dict[int, float]:
    """GP/NN tour-length ratio of a run's rule on each test map of one group, by map seed."""
    return {entry["seed"]: entry["gp_length"] / entry["nn_length"]
            for entry in record["test"]
            if entry["layout"] == layout and entry["n_cities"] == n_cities}


def median_run(records: list[dict], condition: str, layout: str, n_cities: int) -> dict:
    """The condition's middle run by mean ratio on one test group (lower middle if even)."""
    runs = [r for r in records if r["condition"] == condition]
    if not runs:
        raise ValueError(f"no runs of condition {condition!r}")
    runs.sort(key=lambda r: (statistics.mean(map_ratios(r, layout, n_cities).values()),
                             r["seed"]))
    return runs[(len(runs) - 1) // 2]


def typical_map(scores: dict[int, float]) -> int:
    """The map seed whose score is closest to the median score (lowest seed on a tie)."""
    middle = statistics.median(scores.values())
    return min(scores, key=lambda seed: (abs(scores[seed] - middle), seed))


def hypothesis_rows(records: list[dict], cond_a: str, cond_b: str,
                    n_cities: int) -> list[tuple[str, dict, dict, int]]:
    """(layout, A's run, B's run, map seed) for the uniform and clustered rows.

    Each row shows each condition's median run on that row's layout, so the row
    matches the medians in the results. The map is the one where B's advantage
    over A is closest to its median advantage on that layout.
    """
    rows = []
    for layout in ("uniform", "clustered"):
        run_a = median_run(records, cond_a, layout, n_cities)
        run_b = median_run(records, cond_b, layout, n_cities)
        ratios_a = map_ratios(run_a, layout, n_cities)
        ratios_b = map_ratios(run_b, layout, n_cities)
        seed = typical_map({s: ratios_a[s] - ratios_b[s] for s in ratios_a})
        rows.append((layout, run_a, run_b, seed))
    return rows


# --- Tours ------------------------------------------------------------------------

@dataclass(frozen=True)
class Panel:
    label: str
    colour: str
    tour: list[int]  # closed: starts and ends at city 0
    running_lengths: list[float]  # tour length so far at each city of the tour
    steps: list[Step]  # the rule's decisions; empty for nearest neighbour


def build_panel(label: str, instance: TSPInstance, rule=None,
                colour: str = REFERENCE_GREY) -> Panel:
    """A rule's tour (with its decisions) or, with no rule, nearest neighbour's."""
    if rule is None:
        steps, tour = [], [int(c) for c in nearest_neighbour_tour(instance)]
        if tour[0] != tour[-1]:
            tour.append(tour[0])
    else:
        steps = list(construction_steps(rule, instance, tsp_terminals(), FUNCTIONS))
        tour = [0, *(step.selected for step in steps), 0]
    points = instance.coordinates[tour]
    edges = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return Panel(label, colour, tour, [0.0, *np.cumsum(edges).tolist()], steps)


def _rule_label(record: dict) -> str:
    return f"GP rule, {record['condition'].replace('_', ' ')} (run {record['seed']})"


def _instance(layout: str, n_cities: int, seed: int) -> TSPInstance:
    return MapSpec(layout, n_cities, seed).build()


# --- Drawing ----------------------------------------------------------------------

def _priority_colours(colour: str) -> LinearSegmentedColormap:
    """Light to dark in one hue: darker means a higher priority."""
    return LinearSegmentedColormap.from_list("priority", ["#EEF6F5", colour, TEXT_INK])


def _bare_axes(ax) -> None:
    ax.set_aspect("equal")
    style_axes(ax)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["left", "bottom"]].set_visible(False)


def _animate(fig, cells, path: Path, fps: int, shade_priorities: bool) -> Path:
    """cells: (axes, instance, panel, nn_length) per panel; one city per frame."""
    artists = []
    for ax, instance, panel, nn_length in cells:
        xy = instance.coordinates
        cities = ax.scatter(xy[:, 0], xy[:, 1], s=22, color=UNVISITED_GREY, zorder=1)
        line, = ax.plot([], [], color=panel.colour, linewidth=2.2, zorder=2)
        visited = ax.scatter([], [], s=22, color=TEXT_INK, zorder=3)
        head = ax.scatter([], [], s=90, color=panel.colour, edgecolor="white",
                          linewidth=1.5, zorder=4)
        ax.scatter(*xy[0], s=80, color="none", edgecolor=TEXT_INK, linewidth=2, zorder=5)
        title = ax.set_title("", color=TEXT_INK, loc="left", fontsize=11)
        _bare_axes(ax)
        artists.append((instance, panel, nn_length, cities, line, visited, head, title))

    def show(frame):
        for instance, panel, nn_length, cities, line, visited, head, title in artists:
            xy = instance.coordinates
            path_so_far = panel.tour[:frame + 1]
            line.set_data(xy[path_so_far, 0], xy[path_so_far, 1])
            visited.set_offsets(xy[path_so_far])
            head.set_offsets(xy[path_so_far[-1]])
            if shade_priorities and panel.steps:
                colours = np.full((instance.n_cities, 4), to_rgba(UNVISITED_GREY))
                if frame < len(panel.steps):
                    step = panel.steps[frame]
                    ranks = np.argsort(np.argsort(step.priorities))
                    shade = ranks / max(len(ranks) - 1, 1)
                    colours[step.candidates] = _priority_colours(panel.colour)(shade)
                cities.set_facecolor(colours)
            finished = frame >= len(panel.tour) - 1
            length = panel.running_lengths[min(frame, len(panel.tour) - 1)]
            if not finished:
                title.set_text(f"{panel.label}\nlength so far {length:,.0f}")
            elif panel.steps:
                title.set_text(f"{panel.label}\nlength {length:,.0f}   "
                               f"GP/NN {length / nn_length:.3f}")
            else:
                title.set_text(f"{panel.label}\nlength {length:,.0f}")

    n_frames = max(len(cell[2].tour) for cell in cells)
    frames = [*range(n_frames), *[n_frames - 1] * (HOLD_SECONDS * fps)]
    animation = FuncAnimation(fig, show, frames=frames)
    animation.save(path, writer=FFMpegWriter(fps=fps, bitrate=2400))
    plt.close(fig)
    return path


def animate_gp_vs_nn(results_dir: Path, condition: str, layout: str = "uniform",
                     n_cities: int = 50, fps: int = 4) -> Path:
    """A condition's median run beside nearest neighbour on a typical test map."""
    results_dir = Path(results_dir)
    records, conditions, _ = load_experiment(results_dir)
    run = median_run(records, condition, layout, n_cities)
    seed = typical_map(map_ratios(run, layout, n_cities))
    instance = _instance(layout, n_cities, seed)

    colour = CONDITION_COLOURS[conditions.index(condition) % len(CONDITION_COLOURS)]
    gp = build_panel(_rule_label(run), instance, from_json(run["rule"]), colour)
    nn = build_panel("Nearest neighbour: always the closest city", instance)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), dpi=100)
    fig.suptitle(f"Building a tour on a {layout} {n_cities}-city test map, one city per "
                 "step from the ringed start", color=TEXT_INK, x=0.01, ha="left",
                 fontsize=13)
    fig.text(0.01, 0.015,
             "Left: unvisited cities are shaded by the rule's priority (darker = higher); "
             "the rule moves to the darkest.\nShown: the median run of "
             f"{condition.replace('_', ' ')} on {layout} {n_cities}-city maps, on the map "
             "where its score is closest to its median.",
             color=TEXT_INK, fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    cells = [(axes[0], instance, gp, nn.running_lengths[-1]),
             (axes[1], instance, nn, nn.running_lengths[-1])]
    path = results_dir / f"gp_vs_nn_{condition}_{layout}{n_cities}.mp4"
    return _animate(fig, cells, path, fps, shade_priorities=True)


def animate_hypothesis(results_dir: Path, n_cities: int = 50, fps: int = 4) -> Path:
    """Nearest neighbour and both conditions' median rules on a uniform and a
    clustered map: does training on clustered maps change behaviour there?"""
    results_dir = Path(results_dir)
    records, conditions, _ = load_experiment(results_dir)
    if len(conditions) < 2:
        raise ValueError("the hypothesis video needs two conditions")
    cond_a, cond_b = conditions[:2]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9.6), dpi=100)
    cells = []
    for row, (layout, run_a, run_b, seed) in zip(
            axes, hypothesis_rows(records, cond_a, cond_b, n_cities)):
        instance = _instance(layout, n_cities, seed)
        nn = build_panel("Nearest neighbour", instance)
        rules = [build_panel(_rule_label(run), instance, from_json(run["rule"]), colour)
                 for run, colour in zip((run_a, run_b), CONDITION_COLOURS)]
        for ax, panel in zip(row, (nn, *rules)):
            cells.append((ax, instance, panel, nn.running_lengths[-1]))
        row[0].set_ylabel(f"{layout.capitalize()} map, {n_cities} cities",
                          color=TEXT_INK, fontsize=12)

    fig.suptitle(f"Typical rules on unseen maps: {cond_a.replace('_', ' ')} against "
                 f"{cond_b.replace('_', ' ')}", color=TEXT_INK, x=0.01, ha="left",
                 fontsize=14)
    fig.text(0.01, 0.015,
             f"Each row: the median run of each condition on that layout's {n_cities}-city "
             "test maps, on the map where the second rule's\nadvantage over the first is "
             "closest to its median. GP/NN below 1 means shorter than nearest neighbour.",
             color=TEXT_INK, fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    path = results_dir / f"hypothesis_uniform_vs_clustered{n_cities}.mp4"
    return _animate(fig, cells, path, fps, shade_priorities=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("video", choices=("gp-vs-nn", "hypothesis"))
    parser.add_argument("--condition", help="gp-vs-nn: condition to show "
                        "(default: the experiment's first)")
    parser.add_argument("--layout", default="uniform", choices=("uniform", "clustered"),
                        help="gp-vs-nn: test-map layout")
    parser.add_argument("--cities", type=int, default=50, help="test-map size")
    parser.add_argument("--fps", type=int, default=4, help="cities added per second")
    args = parser.parse_args(argv)
    if args.video == "hypothesis":
        print(animate_hypothesis(args.results_dir, args.cities, args.fps))
    else:
        condition = args.condition or load_runs(args.results_dir)[0]["condition"]
        print(animate_gp_vs_nn(args.results_dir, condition, args.layout, args.cities,
                               args.fps))


if __name__ == "__main__":
    main()
