import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from tsp.gp import (
    DEFAULT_TSP_GP_CONFIG,
    TSPGPConfig,
    run_tsp_gp,
    select_survivors,
    select_validation_rule,
)
from tsp.instance import TSPInstance
from tsp.primitives import FUNCTIONS, tsp_terminals


TERMINALS = tsp_terminals()
INSTANCE = TSPInstance([[0, 0], [3, 0], [3, 4], [0, 4]])
RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("results_dir", ["layout_diversity-993d1b8", "gp_study"])
def test_default_settings_are_the_ones_that_produced_the_reported_results(results_dir):
    metadata = json.loads((RESULTS / results_dir / "metadata.json").read_text())
    recorded = metadata["experiment"]["gp"]
    defaults = asdict(DEFAULT_TSP_GP_CONFIG)

    assert {name: defaults[name] for name in recorded} == recorded


# --- Gil-Gala et al.'s survivor rule ----------------------------------------

# Lower is better: child_a is the better child, parent_b the worst tree.
SCORES = {"child_a": 1.0, "child_b": 2.0, "parent_a": 3.0, "parent_b": 4.0}


@pytest.mark.parametrize("children", [("child_a", "child_b"), ("child_b", "child_a")])
@pytest.mark.parametrize("seed", range(10))
def test_the_better_child_always_survives(children, seed):
    first, _ = select_survivors("parent_a", "parent_b", *children,
                                SCORES.__getitem__, 2, random.Random(seed))

    assert first == "child_a"


def test_a_size_two_tournament_can_keep_anything_but_the_worst_of_the_rest():
    # The second survivor comes from parent_a, parent_b and child_b. The worst
    # (parent_b) loses every pairing; the other two can each win.
    second_survivors = {
        select_survivors("parent_a", "parent_b", "child_a", "child_b",
                         SCORES.__getitem__, 2, random.Random(seed))[1]
        for seed in range(50)
    }

    assert second_survivors == {"parent_a", "child_b"}


def test_a_tournament_of_all_three_keeps_the_best_of_the_rest():
    _, second = select_survivors("parent_a", "parent_b", "child_a", "child_b",
                                 SCORES.__getitem__, 3, random.Random(0))

    assert second == "child_b"


def test_terminal_and_function_sets_include_required_symbols():
    assert TERMINALS[:3] == ["D_cn", "D_in", "D_c"]
    assert TERMINALS[3:] == [step / 10 for step in range(1, 11)]
    assert {"+", "-", "/", "max", "min"} <= FUNCTIONS.keys()
    unary = {"neg", "square", "sqrt", "exp", "log", "max0", "min0"}
    assert unary <= FUNCTIONS.keys()


def test_protected_operators_accept_zero_and_negative_inputs():
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        assert FUNCTIONS["/"][0](1.0, 0.0) == 1.0
        assert FUNCTIONS["sqrt"][0](-4.0) == 2.0
        assert math.isfinite(FUNCTIONS["log"][0](0.0))
        assert np.isfinite(FUNCTIONS["exp"][0](1e300))


def test_validation_selects_candidate_with_lowest_normalised_fitness():
    longer_rule = "D_cn"
    shorter_rule = ("neg", "D_cn")

    selected, score, evaluations = select_validation_rule(
        [longer_rule, shorter_rule], [INSTANCE], TERMINALS, FUNCTIONS
    )

    assert selected == shorter_rule
    assert math.isclose(score, 1.0)
    assert evaluations == 2


def test_same_seed_produces_same_gp_result():
    config = TSPGPConfig(
        population_size=6,
        generations=2,
        min_init_depth=1,
        max_init_depth=2,
        max_depth=3,
        mutation_subtree_depth=1,
    )
    first = run_tsp_gp([INSTANCE], [INSTANCE], seed=17, config=config)
    second = run_tsp_gp([INSTANCE], [INSTANCE], seed=17, config=config)

    assert first.selected_rule == second.selected_rule
    assert first.validation_fitness == second.validation_fitness
    assert first.best_training_fitness == second.best_training_fitness
    assert first.generation_history == second.generation_history
    assert first.evaluations == second.evaluations
    assert first.seed == second.seed == 17
    assert first.config == second.config == config
    assert len(first.generation_history) == config.generations + 1


def test_mean_length_fitness_trains_on_raw_tour_lengths():
    config = TSPGPConfig(population_size=4, generations=1, fitness="mean_length")

    result = run_tsp_gp([INSTANCE], [INSTANCE], seed=0, config=config)

    assert result.best_training_fitness >= 14.0  # the optimal tour is 14 long
    assert result.validation_fitness <= 1.5      # validation stays NN-normalised


def test_unknown_fitness_is_rejected():
    config = TSPGPConfig(population_size=4, generations=1, fitness="shortest")

    with pytest.raises(ValueError):
        run_tsp_gp([INSTANCE], [INSTANCE], seed=0, config=config)


def test_evaluation_history_counts_training_evaluations_per_generation():
    config = TSPGPConfig(population_size=6, generations=3)

    result = run_tsp_gp([INSTANCE], [INSTANCE], seed=0, config=config)

    history = result.evaluations_history
    assert len(history) == config.generations + 1
    assert history == sorted(history)
    # the total adds one validation evaluation per generation's candidate
    assert result.evaluations == history[-1] + config.generations + 1
