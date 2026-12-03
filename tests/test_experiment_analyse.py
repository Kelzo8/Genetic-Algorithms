"""Analysis of experiment results: statistics, tables and figures.

The statistics are checked against values worked out by hand. The
end-to-end test analyses the real output of a tiny experiment, so the
contract between run.py and analyse.py is tested without hand-made files.
"""

import csv
import math

import pytest

from experiments.analyse import (
    a12_magnitude,
    analyse,
    compare,
    compare_with_baseline,
    comparison_pairs,
    condition_colours,
    convergence,
    convergence_conditions,
    describe,
    group_ratios,
    holm,
    nearest_insertion_ratios,
    summarise,
    vargha_delaney_a12,
)
from experiments.configs import MapSpec
from experiments.run import run_experiment, run_job
from helpers import TINY_EXPERIMENT, TINY_STUDY
from tsp.baselines import nearest_insertion_tour


def make_record(condition, seed, ratios, history=(1.0,)):
    """A run record in run.py's format; ratios maps (layout, size) to GP/NN ratios."""
    return {
        "condition": condition,
        "seed": seed,
        "generation_history": list(history),
        "test": [
            {"layout": layout, "n_cities": size, "seed": 0,
             "gp_length": ratio * 100.0, "nn_length": 100.0}
            for (layout, size), values in ratios.items()
            for ratio in values
        ],
    }


def runs_with_ratio(condition, ratio_of_seed, n_runs=10):
    return [
        make_record(condition, seed, {("uniform", 50): [ratio_of_seed(seed)]})
        for seed in range(n_runs)
    ]


# --- Vargha-Delaney A12 -------------------------------------------------

def test_a12_is_one_half_for_identical_samples():
    assert vargha_delaney_a12([1, 2, 3], [1, 2, 3]) == 0.5


def test_a12_is_one_when_every_first_value_is_larger():
    assert vargha_delaney_a12([5, 6], [1, 2, 3]) == 1.0


def test_a12_counts_ties_as_half():
    # 3>1, 3>2, 3=3, 4>1, 4>2, 4>3  ->  5.5 of 6 comparisons
    assert math.isclose(vargha_delaney_a12([3, 4], [1, 2, 3]), 5.5 / 6)


@pytest.mark.parametrize(
    "a12, label",
    [(0.5, "negligible"), (0.53, "negligible"), (0.6, "small"),
     (0.4, "small"), (0.62, "small"), (0.38, "small"), (0.66, "medium"),
     (0.68, "medium"), (0.75, "large"), (0.2, "large")],
)
def test_a12_magnitude_uses_vargha_delaney_thresholds(a12, label):
    assert a12_magnitude(a12) == label


# --- Holm correction ----------------------------------------------------

def test_holm_adjusts_p_values_and_keeps_their_order():
    adjusted = holm([0.01, 0.04, 0.03])

    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_never_reports_a_p_value_above_one():
    assert holm([0.5, 0.6]) == [1.0, 1.0]


# --- Descriptive statistics ---------------------------------------------

def test_describe_reports_best_worst_mean_median_and_sample_std():
    stats = describe([3.0, 1.0, 2.0])

    assert stats == {"n": 3, "best": 1.0, "worst": 3.0,
                     "mean": 2.0, "median": 2.0, "std": 1.0}


def test_describe_reports_no_spread_for_a_single_run():
    assert math.isnan(describe([2.0])["std"])


# --- From records to per-run ratios -------------------------------------

def test_group_ratios_average_each_group_and_all_maps():
    record = make_record("A", 0, {
        ("uniform", 50): [0.9, 1.1],
        ("clustered", 50): [0.7],
    })

    ratios = group_ratios(record)

    assert ratios["uniform-50"] == pytest.approx(1.0)
    assert ratios["clustered-50"] == pytest.approx(0.7)
    assert ratios["all"] == pytest.approx(0.9)  # mean over all three maps


def test_summary_has_one_row_per_condition_and_group():
    records = runs_with_ratio("A", lambda s: 1.0, 3) + runs_with_ratio("B", lambda s: 0.9, 3)

    rows = summarise(records, ["A", "B"])

    assert [(row["condition"], row["group"], row["n"]) for row in rows] == [
        ("A", "all", 3), ("A", "uniform-50", 3),
        ("B", "all", 3), ("B", "uniform-50", 3),
    ]


# --- Comparing two conditions -------------------------------------------

def test_comparison_detects_a_condition_that_is_always_better():
    records = (runs_with_ratio("A", lambda s: 1.0 + s / 100)
               + runs_with_ratio("B", lambda s: 0.8 + s / 100))

    rows = compare(records, "A", "B")

    for row in rows:
        assert row["a12"] == 1.0  # every B run beats every A run
        assert row["magnitude"] == "large"
        assert row["p_holm"] < 0.05


def test_comparison_finds_no_difference_between_identical_conditions():
    records = (runs_with_ratio("A", lambda s: 1.0 + s / 100)
               + runs_with_ratio("B", lambda s: 1.0 + s / 100))

    rows = compare(records, "A", "B")

    for row in rows:
        assert row["a12"] == 0.5
        assert row["magnitude"] == "negligible"
        assert row["p_holm"] > 0.05


# --- Convergence --------------------------------------------------------

def test_convergence_gives_median_and_quartiles_per_generation():
    records = [
        make_record("A", 0, {}, history=[1.0, 0.9]),
        make_record("A", 1, {}, history=[1.0, 0.8]),
        make_record("A", 2, {}, history=[1.0, 0.7]),
    ]

    curves = convergence(records, ["A"])["A"]

    assert curves["median"] == pytest.approx([1.0, 0.8])
    assert curves["q1"] == pytest.approx([1.0, 0.75])
    assert curves["q3"] == pytest.approx([1.0, 0.85])


# --- Nearest-insertion baseline -----------------------------------------

def test_runs_that_beat_the_baseline_are_counted_per_group():
    records = [make_record("A", seed, {("uniform", 50): [ratio]})
               for seed, ratio in enumerate([0.8, 0.9, 1.0])]
    baseline = {"all": 0.95, "uniform-50": 0.95}

    rows = compare_with_baseline(records, ["A"], baseline)

    assert [(row["condition"], row["group"], row["n"], row["runs_better"]) for row in rows] == [
        ("A", "all", 3, 2), ("A", "uniform-50", 3, 2),
    ]
    assert all(row["baseline"] == 0.95 for row in rows)
    assert all(row["median_gp"] == pytest.approx(0.9) for row in rows)


def test_a_run_that_ties_with_the_baseline_does_not_count_as_beating_it():
    records = [make_record("A", seed, {("uniform", 50): [ratio]})
               for seed, ratio in enumerate([0.8, 0.9, 1.0])]
    baseline = group_ratios(records[1])  # exactly the 0.9 run's ratios

    rows = compare_with_baseline(records, ["A"], baseline)

    assert [row["runs_better"] for row in rows] == [1, 1]


def test_nearest_insertion_is_measured_on_the_recorded_test_maps():
    record = run_job(TINY_EXPERIMENT, "A_uniform_only", seed=0)

    ratios = nearest_insertion_ratios(record)

    for result in record["test"]:
        instance = MapSpec(result["layout"], result["n_cities"], result["seed"]).build()
        expected = instance.tour_length(nearest_insertion_tour(instance)) / result["nn_length"]
        assert ratios[f"{result['layout']}-{result['n_cities']}"] == pytest.approx(expected)


def test_nearest_insertion_refuses_maps_that_no_longer_match_the_record():
    record = run_job(TINY_EXPERIMENT, "A_uniform_only", seed=0)
    record["test"][0]["nn_length"] *= 1.1  # as if the map generator had changed

    with pytest.raises(ValueError):
        nearest_insertion_ratios(record)


# --- Studies with many conditions ----------------------------------------

def test_conditions_are_compared_with_the_reference_when_one_is_set():
    assert comparison_pairs(["ref", "a", "b"], "ref") == [("ref", "a"), ("ref", "b")]


def test_every_pair_is_compared_when_there_is_no_reference():
    assert comparison_pairs(["x", "a", "b"], None) == [("x", "a"), ("x", "b"), ("a", "b")]


def test_convergence_by_evaluations_follows_the_best_fitness_found_so_far():
    first = make_record("A", 0, {}, history=[1.0, 1.1])   # worse later: best stays 1.0
    first["evaluations_history"] = [10, 20]
    second = make_record("A", 1, {}, history=[0.9, 0.7])
    second["evaluations_history"] = [10, 30]

    curves = convergence([first, second], ["A"])["A"]

    assert curves["x"] == [10, 20, 30]
    assert curves["median"] == pytest.approx([0.95, 0.95, 0.85])


def test_runs_trained_with_another_fitness_are_left_out_of_the_convergence_plot():
    default = make_record("gp", 0, {})
    default["config"] = {"fitness": "nn_ratio"}
    ablation = make_record("raw", 0, {})
    ablation["config"] = {"fitness": "mean_length"}

    assert convergence_conditions([default, ablation], ["gp", "raw"]) == ["gp"]


def test_figures_give_up_to_eight_conditions_distinct_colours():
    colours = condition_colours([f"c{i}" for i in range(8)])

    assert len(set(colours.values())) == 8
    with pytest.raises(ValueError):
        condition_colours([f"c{i}" for i in range(9)])


def test_a_study_is_compared_with_its_reference_condition(tmp_path):
    results = run_experiment(TINY_STUDY, tmp_path / "results", workers=1, quiet=True)

    analyse(results, quiet=True)

    with open(results / "comparison.csv") as file:
        pairs = {(row["first"], row["second"]) for row in csv.DictReader(file)}
    assert pairs == {("gp", "gp_population_6"), ("gp", "random_search")}


# --- End to end ---------------------------------------------------------

def test_analysing_a_real_experiment_writes_tables_and_figures(tmp_path):
    results = run_experiment(TINY_EXPERIMENT, tmp_path / "results", workers=1, quiet=True)

    analyse(results, quiet=True)

    with open(results / "summary.csv") as file:
        summary = list(csv.DictReader(file))
    with open(results / "comparison.csv") as file:
        comparison = list(csv.DictReader(file))
    with open(results / "baselines.csv") as file:
        baselines = list(csv.DictReader(file))
    groups = {"all", "uniform-15", "clustered-15"}
    assert {(row["condition"], row["group"]) for row in summary} == {
        (condition, group) for condition in ("A_uniform_only", "B_mixed") for group in groups
    }
    assert {row["group"] for row in comparison} == groups
    assert {(row["condition"], row["group"]) for row in baselines} == {
        (condition, group) for condition in ("A_uniform_only", "B_mixed") for group in groups
    }
    assert (results / "convergence.png").stat().st_size > 0
    assert (results / "test_ratios.png").stat().st_size > 0
