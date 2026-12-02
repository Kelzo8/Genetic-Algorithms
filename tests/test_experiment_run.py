"""Running experiments: one run's record, and the files a full experiment writes.

Uses a tiny experiment so the whole pipeline (GP, test evaluation, worker
processes, files on disk) runs for real in a few seconds, with no mocks.
"""

import json
import math
from dataclasses import replace

import pytest

from experiments.configs import SMOKE, MapSpec
from experiments.run import run_experiment, run_job
from GP.tree import from_json
from tsp.baselines import nearest_neighbour_tour
from tsp.constructor import construct_tour
from tsp.gp import TSPGPConfig
from tsp.primitives import FUNCTIONS, tsp_terminals

TINY = replace(
    SMOKE,
    name="tiny",
    n_runs=2,
    training_sizes=(8, 12),
    validation_layouts=("uniform", "clustered"),
    validation_sizes=(8, 12),
    test_sizes=(15,),
    test_maps_per_cell=1,
    gp=TSPGPConfig(population_size=4, generations=1),
)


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
