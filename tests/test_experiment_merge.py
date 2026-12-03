"""Splitting an experiment's seeds across machines and merging the halves."""

import json

import pytest

from experiments.merge import merge_results
from experiments.run import parse_seeds, run_experiment
from helpers import TINY_EXPERIMENT, TINY_STUDY


def run_half(tmp_path, name, seeds, experiment=TINY_STUDY):
    return run_experiment(experiment, tmp_path / name, workers=1, quiet=True, seeds=seeds)


def records(out_dir):
    lines = (out_dir / "runs.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def without_runtime(record):
    return {key: value for key, value in record.items() if key != "runtime_seconds"}


# --- Running part of an experiment -----------------------------------------

def test_a_part_runs_only_its_seeds_and_records_them(tmp_path):
    out_dir = run_half(tmp_path, "part", seeds=[1])

    assert {r["seed"] for r in records(out_dir)} == {1}
    assert json.loads((out_dir / "metadata.json").read_text())["seeds"] == [1]


def test_seeds_outside_the_experiment_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_half(tmp_path, "part", seeds=[TINY_STUDY.n_runs])


def test_resuming_a_part_keeps_to_its_seeds(tmp_path):
    out_dir = run_half(tmp_path, "part", seeds=[1])
    runs = out_dir / "runs.jsonl"
    runs.write_text(runs.read_text().splitlines()[0] + "\n")

    run_experiment(TINY_STUDY, out_dir, workers=1, quiet=True, resume=True)

    assert {r["seed"] for r in records(out_dir)} == {1}
    assert len(records(out_dir)) == len(TINY_STUDY.conditions)


@pytest.mark.parametrize("text, seeds", [("15-29", list(range(15, 30))),
                                         ("0,2,4", [0, 2, 4]), ("7", [7])])
def test_seed_ranges_are_read_from_the_command_line(text, seeds):
    assert parse_seeds(text) == seeds


# --- Merging the parts --------------------------------------------------------

def test_merged_halves_match_a_single_full_run(tmp_path):
    first = run_half(tmp_path, "first", seeds=[0])
    second = run_half(tmp_path, "second", seeds=[1])
    full = run_experiment(TINY_STUDY, tmp_path / "full", workers=1, quiet=True)

    merged = merge_results(tmp_path / "merged", [first, second])

    def key(r):
        return (r["condition"], r["seed"])
    assert sorted(map(without_runtime, records(merged)), key=key) == sorted(
        map(without_runtime, records(full)), key=key)


def test_merged_metadata_records_where_each_seed_ran(tmp_path):
    first = run_half(tmp_path, "first", seeds=[0])
    second = run_half(tmp_path, "second", seeds=[1])

    merged = merge_results(tmp_path / "merged", [first, second])

    metadata = json.loads((merged / "metadata.json").read_text())
    assert metadata["experiment"]["name"] == TINY_STUDY.name
    assert [part["seeds"] for part in metadata["parts"]] == [[0], [1]]


def test_merge_refuses_overlapping_seeds(tmp_path):
    first = run_half(tmp_path, "first", seeds=[0, 1])
    second = run_half(tmp_path, "second", seeds=[1])

    with pytest.raises(ValueError, match="more than once"):
        merge_results(tmp_path / "merged", [first, second])


def test_merge_refuses_missing_runs(tmp_path):
    first = run_half(tmp_path, "first", seeds=[0])

    with pytest.raises(ValueError, match="missing"):
        merge_results(tmp_path / "merged", [first])


def test_merge_refuses_different_experiments(tmp_path):
    first = run_half(tmp_path, "first", seeds=[0])
    second = run_half(tmp_path, "second", seeds=[1], experiment=TINY_EXPERIMENT)

    with pytest.raises(ValueError, match="experiment"):
        merge_results(tmp_path / "merged", [first, second])


def test_merge_refuses_parts_from_different_commits(tmp_path):
    first = run_half(tmp_path, "first", seeds=[0])
    second = run_half(tmp_path, "second", seeds=[1])
    metadata_path = second / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["git_commit"] = "0" * 40
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="commit"):
        merge_results(tmp_path / "merged", [first, second])
