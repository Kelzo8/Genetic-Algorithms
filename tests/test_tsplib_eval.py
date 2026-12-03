"""Evaluating saved rules on TSPLIB instances.

The end-to-end tests use the real output of a tiny experiment and two real
TSPLIB instances, so they check the whole path from saved rule to gap.
"""

import csv
import json

import pytest

from experiments.analyse import load_runs
from experiments.run import run_experiment
from experiments.tsplib_eval import (
    analyse_tsplib,
    compare_tsplib,
    evaluate_rules,
    summarise_tsplib,
)
from helpers import TINY_EXPERIMENT, TINY_STUDY
from tsp.constructor import construct_tour
from tsp.primitives import FUNCTIONS, tsp_terminals
from tsp.tsplib import fit_to_square, load_problems, tsplib_length

SMALL_PROBLEMS = [p for p in load_problems() if p.name in ("eil51", "berlin52")]


@pytest.fixture(scope="module")
def tiny_results(tmp_path_factory):
    return run_experiment(TINY_EXPERIMENT, tmp_path_factory.mktemp("tsplib") / "results",
                          workers=1, quiet=True)


def make_row(condition, seed, gp_length, instance="inst", optimum=100,
             nn_length=120, ni_length=110):
    return {"condition": condition, "seed": seed, "instance": instance,
            "n_cities": 10, "optimum": optimum, "gp_length": gp_length,
            "nn_length": nn_length, "ni_length": ni_length}


# --- Evaluating rules -----------------------------------------------------

def test_every_run_is_evaluated_on_every_problem(tiny_results):
    rows = evaluate_rules(load_runs(tiny_results), SMALL_PROBLEMS)

    assert sorted((r["condition"], r["seed"], r["instance"]) for r in rows) == sorted(
        (condition, seed, name)
        for condition in ("A_uniform_only", "B_mixed")
        for seed in (0, 1)
        for name in ("eil51", "berlin52")
    )


def test_no_tour_is_shorter_than_the_optimal_tour(tiny_results):
    rows = evaluate_rules(load_runs(tiny_results), SMALL_PROBLEMS)

    for row in rows:
        assert row["gp_length"] >= row["optimum"]
        assert row["nn_length"] >= row["optimum"]
        assert row["ni_length"] >= row["optimum"]


def test_rules_see_the_map_fitted_to_the_training_square():
    # On berlin52's raw coordinates (0-1750) exp() saturates and every city
    # scores the same, so this rule's tour depends on which map it sees.
    rule = ("neg", ("exp", ("/", "D_cn", 10.0)))
    problem = next(p for p in SMALL_PROBLEMS if p.name == "berlin52")
    record = {"condition": "A", "seed": 0, "rule": json.loads(json.dumps(rule))}

    row = evaluate_rules([record], [problem])[0]

    fitted_tour = construct_tour(rule, fit_to_square(problem.instance),
                                 tsp_terminals(), FUNCTIONS)
    assert row["gp_length"] == tsplib_length(problem.instance, fitted_tour)


# --- Summaries and comparisons --------------------------------------------

def test_summary_reports_gaps_and_runs_that_beat_each_baseline():
    rows = [make_row("A", seed, length) for seed, length in enumerate([105, 115, 125])]

    summary = summarise_tsplib(rows, ["A"])

    instance_row = next(r for r in summary if r["instance"] == "inst")
    assert instance_row["nn_gap"] == pytest.approx(0.20)
    assert instance_row["ni_gap"] == pytest.approx(0.10)
    assert instance_row["median_gap"] == pytest.approx(0.15)
    assert instance_row["best_gap"] == pytest.approx(0.05)
    assert instance_row["runs_better_than_nn"] == 2  # 105 and 115 < 120
    assert instance_row["runs_better_than_ni"] == 1  # only 105 < 110


def test_summary_averages_each_run_over_all_problems():
    rows = [make_row("A", 0, 110, instance="x"), make_row("A", 0, 130, instance="y")]

    summary = summarise_tsplib(rows, ["A"])

    all_row = next(r for r in summary if r["instance"] == "all")
    assert all_row["median_gap"] == pytest.approx(0.20)  # mean of 10% and 30%


def test_comparison_detects_a_condition_that_is_always_better():
    rows = ([make_row("A", seed, 120 + seed) for seed in range(10)]
            + [make_row("B", seed, 100 + seed) for seed in range(10)])

    comparison = compare_tsplib(rows, "A", "B")

    for row in comparison:
        assert row["a12"] == 1.0
        assert row["p_holm"] < 0.05


# --- End to end -------------------------------------------------------------

def test_analysis_writes_tables_and_a_figure(tiny_results):
    analyse_tsplib(tiny_results, SMALL_PROBLEMS, quiet=True)

    with open(tiny_results / "tsplib_runs.csv") as file:
        assert len(list(csv.DictReader(file))) == 2 * 2 * 2
    with open(tiny_results / "tsplib_summary.csv") as file:
        instances = {row["instance"] for row in csv.DictReader(file)}
    assert instances == {"eil51", "berlin52", "all"}
    assert (tiny_results / "tsplib_comparison.csv").exists()
    assert (tiny_results / "tsplib_gaps.png").stat().st_size > 0


def test_tsplib_study_is_compared_with_its_reference_condition(tmp_path):
    results = run_experiment(TINY_STUDY, tmp_path / "results", workers=1, quiet=True)

    analyse_tsplib(results, SMALL_PROBLEMS, quiet=True)

    with open(results / "tsplib_comparison.csv") as file:
        pairs = {(row["first"], row["second"]) for row in csv.DictReader(file)}
    assert pairs == {("gp", "gp_population_6"), ("gp", "random_search")}
