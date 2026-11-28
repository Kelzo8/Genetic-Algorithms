import math

import numpy as np

from tsp.gp import (
    DEFAULT_TSP_GP_CONFIG,
    TSPGPConfig,
    run_tsp_gp,
    select_validation_rule,
)
from tsp.instance import TSPInstance
from tsp.primitives import FUNCTIONS, tsp_terminals


TERMINALS = tsp_terminals()
INSTANCE = TSPInstance([[0, 0], [3, 0], [3, 4], [0, 4]])


def test_default_gp_configuration_matches_required_settings():
    config = DEFAULT_TSP_GP_CONFIG
    assert config.population_size == 200
    assert config.generations == 100
    assert config.crossover_rate == 1.0
    assert config.mutation_rate == 0.02
    assert config.max_depth == 8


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
