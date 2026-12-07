"""Animating saved rules building tours, and choosing fairly which runs and maps
to show. Uses a tiny experiment's real output."""

import imageio_ffmpeg
import pytest

from experiments.animate import (animate_gp_vs_nn, animate_hypothesis, build_panel,
                                 hypothesis_rows, median_run, typical_map)
from experiments.configs import MapSpec
from experiments.results import load_runs
from experiments.run import run_experiment
from GP.tree import from_json
from helpers import TINY_EXPERIMENT

N_CITIES = TINY_EXPERIMENT.test_sizes[0]


@pytest.fixture(scope="module")
def tiny_results(tmp_path_factory):
    return run_experiment(TINY_EXPERIMENT, tmp_path_factory.mktemp("animate") / "results",
                          workers=1, quiet=True)


def entries(layout, ratios, first_seed=0):
    return [{"layout": layout, "n_cities": 50, "seed": first_seed + i, "gp_length": r,
             "nn_length": 1.0} for i, r in enumerate(ratios)]


def record(condition, seed, ratios, uniform_ratios=()):
    """A run record whose rule scored ratios[i] (GP/NN) on clustered map seed i,
    and uniform_ratios[i] on uniform map seed 100 + i."""
    return {"condition": condition, "seed": seed,
            "test": entries("clustered", ratios) + entries("uniform", uniform_ratios, 100)}


# --- Choosing what to show -----------------------------------------------------

def test_the_median_run_is_the_middle_run_by_its_score_on_the_chosen_maps():
    runs = [record("B", 0, [1.00, 1.00]), record("B", 1, [0.90, 0.92]),
            record("B", 2, [0.95, 0.95]), record("A", 3, [0.95, 0.95])]

    assert median_run(runs, "B", "clustered", 50)["seed"] == 2


def test_with_an_even_number_of_runs_the_lower_middle_run_is_chosen():
    runs = [record("B", seed, [ratio]) for seed, ratio in enumerate([0.97, 0.91, 0.99, 0.93])]

    assert median_run(runs, "B", "clustered", 50)["seed"] == 3  # scores 0.91 0.93 | 0.97 0.99


def test_the_typical_map_is_the_one_whose_score_is_closest_to_the_median():
    assert typical_map({10: 0.90, 11: 0.96, 12: 1.10}) == 11
    assert typical_map({10: 1, 11: 3, 12: 2, 13: 5}) == 11  # median 2.5: a tie, lowest seed


def test_each_hypothesis_row_shows_each_conditions_median_run_on_that_layout():
    runs = [record("A", 0, [0.95], [0.90]), record("A", 1, [0.97], [0.95]),
            record("A", 2, [0.99], [0.80]),
            record("B", 3, [0.90], [0.99]), record("B", 4, [0.94], [0.80]),
            record("B", 5, [0.96], [0.91])]

    rows = {layout: (a["seed"], b["seed"])
            for layout, a, b, _ in hypothesis_rows(runs, "A", "B", 50)}

    assert rows == {"uniform": (0, 5), "clustered": (1, 4)}


def test_a_condition_that_was_not_run_is_refused():
    with pytest.raises(ValueError, match="no runs"):
        median_run([record("A", 0, [0.9])], "B", "clustered", 50)


# --- Faithful tours --------------------------------------------------------------

def test_the_animated_tours_have_the_lengths_recorded_for_that_map(tiny_results):
    run = load_runs(tiny_results)[0]
    entry = run["test"][0]
    instance = MapSpec(entry["layout"], entry["n_cities"], entry["seed"]).build()

    gp = build_panel("GP", instance, from_json(run["rule"]))
    nn = build_panel("NN", instance)

    assert gp.running_lengths[-1] == pytest.approx(entry["gp_length"])
    assert nn.running_lengths[-1] == pytest.approx(entry["nn_length"])
    for panel in (gp, nn):
        assert panel.tour[0] == panel.tour[-1] == 0
        assert sorted(panel.tour[:-1]) == list(range(instance.n_cities))


# --- Videos ------------------------------------------------------------------------

def frames_in(path):
    return imageio_ffmpeg.count_frames_and_secs(str(path))[0]


def test_the_gp_against_nn_video_adds_one_city_per_frame_then_holds(tiny_results):
    path = animate_gp_vs_nn(tiny_results, "A_uniform_only", "uniform", N_CITIES, fps=4)

    assert path == tiny_results / f"gp_vs_nn_A_uniform_only_uniform{N_CITIES}.mp4"
    assert frames_in(path) == N_CITIES + 1 + 3 * 4  # start city, each move, 3 s hold


def test_the_hypothesis_video_is_written_into_the_results_directory(tiny_results):
    path = animate_hypothesis(tiny_results, N_CITIES, fps=4)

    assert path == tiny_results / f"hypothesis_uniform_vs_clustered{N_CITIES}.mp4"
    assert frames_in(path) == N_CITIES + 1 + 3 * 4
