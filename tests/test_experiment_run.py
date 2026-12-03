"""Running experiments: one run's record, and the files a full experiment writes.

Uses a tiny experiment so the whole pipeline (GP, test evaluation, worker
processes, files on disk) runs for real in a few seconds, with no mocks.
"""

import json
import math

import pytest

from experiments.configs import MapSpec
from experiments.run import parse_seeds, run_experiment, run_job
from GP.tree import from_json
from helpers import TINY_EXPERIMENT as TINY
from helpers import TINY_STUDY
from tsp.baselines import nearest_neighbour_tour
from tsp.constructor import construct_tour
from tsp.primitives import FUNCTIONS, tsp_terminals


def without_runtime(record):
    return {key: value for key, value in record.items() if key != "runtime_seconds"}


def test_saved_rule_rebuilds_the_recorded_test_tours():
    record = json.loads(json.dumps(run_job(TINY, "B_mixed", seed=0)))

    rule = from_json(record["rule"])
    for result in record["test"]:
        instance = MapSpec(result["layout"], result["n_cities"], result["seed"]).build()
        tour = construct_tour(rule, instance, tsp_terminals(), FUNCTIONS)
        assert math.isclose(instance.tour_length(tour), result["gp_length"])
        nn_length = instance.tour_length(nearest_neighbour_tour(instance))
        assert math.isclose(nn_length, result["nn_length"])


def test_record_covers_every_test_map_once():
    record = run_job(TINY, "A_uniform_only", seed=1)

    assert sorted((r["layout"], r["n_cities"]) for r in record["test"]) == [
        ("clustered", 15),
        ("uniform", 15),
    ]


def test_record_has_one_training_fitness_per_generation():
    record = run_job(TINY, "A_uniform_only", seed=1)

    assert len(record["generation_history"]) == TINY.gp.generations + 1
    assert record["training_fitness"] == min(record["generation_history"])


def test_a_run_is_reproducible_from_its_seed():
    first = run_job(TINY, "B_mixed", seed=1)
    second = run_job(TINY, "B_mixed", seed=1)

    assert without_runtime(first) == without_runtime(second)


def test_experiment_writes_one_record_per_condition_and_seed(tmp_path):
    out_dir = run_experiment(TINY, tmp_path / "results", workers=2, quiet=True)

    lines = (out_dir / "runs.jsonl").read_text().splitlines()
    pairs = sorted((r["condition"], r["seed"]) for r in map(json.loads, lines))
    assert pairs == [
        ("A_uniform_only", 0), ("A_uniform_only", 1),
        ("B_mixed", 0), ("B_mixed", 1),
    ]


def test_experiment_records_its_settings(tmp_path):
    out_dir = run_experiment(TINY, tmp_path / "results", workers=1, quiet=True)

    metadata = json.loads((out_dir / "metadata.json").read_text())
    assert metadata["experiment"]["name"] == "tiny"
    assert metadata["experiment"]["gp"]["population_size"] == 4


def test_experiment_refuses_to_overwrite_earlier_results(tmp_path):
    existing = tmp_path / "results"
    existing.mkdir()

    with pytest.raises(FileExistsError):
        run_experiment(TINY, existing, workers=1, quiet=True)


def test_a_condition_can_override_the_experiment_gp_settings():
    record = run_job(TINY_STUDY, "gp_population_6", seed=0)

    assert record["config"]["population_size"] == 6


def test_a_random_search_condition_runs_random_search_to_its_budget():
    record = run_job(TINY_STUDY, "random_search", seed=0)

    assert record["method"] == "random_search"
    assert record["evaluations_history"][-1] == 13  # tiny GP makes at most 8


def test_resuming_runs_only_the_jobs_that_have_not_finished(tmp_path):
    out_dir = run_experiment(TINY_STUDY, tmp_path / "results", workers=1, quiet=True)
    runs = out_dir / "runs.jsonl"
    finished = runs.read_text().splitlines()[:2]
    runs.write_text("\n".join(finished) + "\n" + '{"condition": "gp", "se')  # cut off mid-write

    run_experiment(TINY_STUDY, out_dir, workers=1, quiet=True, resume=True)

    lines = runs.read_text().splitlines()
    pairs = [(r["condition"], r["seed"]) for r in map(json.loads, lines)]
    assert sorted(pairs) == sorted(
        (c.name, seed) for c in TINY_STUDY.conditions for seed in range(TINY_STUDY.n_runs))
    assert lines[:2] == finished  # earlier runs kept as they were


def test_resuming_refuses_a_different_experiment(tmp_path):
    out_dir = run_experiment(TINY, tmp_path / "results", workers=1, quiet=True)

    with pytest.raises(ValueError):
        run_experiment(TINY_STUDY, out_dir, workers=1, quiet=True, resume=True)


def test_the_costliest_jobs_start_first(tmp_path):
    # Estimated evaluations: random_search 13, gp_population_6 12, gp 8.
    out_dir = run_experiment(TINY_STUDY, tmp_path / "results", workers=1, quiet=True)

    lines = (out_dir / "runs.jsonl").read_text().splitlines()
    assert [json.loads(line)["condition"] for line in lines] == [
        "random_search", "random_search", "gp_population_6", "gp_population_6", "gp", "gp"]


# --- Running only some seeds -------------------------------------------------

def records(out_dir):
    return [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]


def test_a_part_runs_only_its_seeds_and_records_them(tmp_path):
    out_dir = run_experiment(TINY_STUDY, tmp_path / "part", workers=1, quiet=True, seeds=[1])

    assert {r["seed"] for r in records(out_dir)} == {1}
    assert json.loads((out_dir / "metadata.json").read_text())["seeds"] == [1]


def test_seeds_outside_the_experiment_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_experiment(TINY_STUDY, tmp_path / "part", workers=1, quiet=True,
                       seeds=[TINY_STUDY.n_runs])


def test_resuming_a_part_keeps_to_its_seeds(tmp_path):
    out_dir = run_experiment(TINY_STUDY, tmp_path / "part", workers=1, quiet=True, seeds=[1])
    runs = out_dir / "runs.jsonl"
    runs.write_text(runs.read_text().splitlines()[0] + "\n")

    run_experiment(TINY_STUDY, out_dir, workers=1, quiet=True, resume=True)

    assert {r["seed"] for r in records(out_dir)} == {1}
    assert len(records(out_dir)) == len(TINY_STUDY.conditions)


@pytest.mark.parametrize("text, seeds", [("15-29", list(range(15, 30))),
                                         ("0,2,4", [0, 2, 4]), ("7", [7])])
def test_seed_ranges_are_read_from_the_command_line(text, seeds):
    assert parse_seeds(text) == seeds
