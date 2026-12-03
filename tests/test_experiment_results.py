"""Reading a results directory, including one whose experiment is still running."""

import json

import pytest

from experiments.results import load_experiment


def write_results(results_dir, conditions_defined, runs):
    results_dir.mkdir()
    experiment = {"name": "study", "conditions": [{"name": c} for c in conditions_defined]}
    (results_dir / "metadata.json").write_text(json.dumps({"experiment": experiment}))
    (results_dir / "runs.jsonl").write_text(
        "".join(json.dumps({"condition": c, "seed": s}) + "\n" for c, s in runs))
    return results_dir


def test_conditions_keep_the_experiment_order_and_skip_those_with_no_runs_yet(tmp_path):
    results_dir = write_results(tmp_path / "results", ["b", "a", "not_started"],
                                [("a", 0), ("b", 0)])

    _, conditions, _ = load_experiment(results_dir)

    assert conditions == ["b", "a"]


def test_without_metadata_conditions_are_in_alphabetical_order(tmp_path):
    results_dir = write_results(tmp_path / "results", [], [("b", 0), ("a", 0)])
    (results_dir / "metadata.json").unlink()

    _, conditions, experiment = load_experiment(results_dir)

    assert conditions == ["a", "b"]
    assert experiment == {}


def test_a_directory_with_no_runs_is_refused(tmp_path):
    results_dir = write_results(tmp_path / "results", ["a"], [])

    with pytest.raises(ValueError, match="no runs"):
        load_experiment(results_dir)
