"""Behaviour of the random-search baseline."""

import pytest

from GP.tree import depth
from tsp.datasets import generate_map
from tsp.fitness import make_fitness_function
from tsp.gp import TSPGPConfig
from tsp.primitives import FUNCTIONS, tsp_terminals
from tsp.random_search import run_tsp_random_search

TRAINING = [generate_map("uniform", 12, seed) for seed in range(3)]
# Larger clustered validation maps, so a rule's validation score differs from
# its training score and choosing on the wrong maps would show.
VALIDATION = [generate_map("clustered", 30, seed) for seed in range(2)]
CONFIG = TSPGPConfig(population_size=10)


def search(seed=0, budget=60, config=CONFIG):
    return run_tsp_random_search(TRAINING, VALIDATION, seed=seed, budget=budget,
                                 config=config)


def test_random_search_stops_at_exactly_its_evaluation_budget():
    result = search(budget=55)

    assert result.evaluations_history[-1] == 55


def test_the_best_training_fitness_found_never_gets_worse():
    history = search().generation_history

    assert history == sorted(history, reverse=True)


def test_random_search_is_reproducible_from_its_seed():
    first, second = search(seed=4), search(seed=4)

    assert first.selected_rule == second.selected_rule
    assert first.generation_history == second.generation_history


def test_the_final_rule_is_scored_on_the_validation_maps():
    result = search(seed=1)

    validation_fitness = make_fitness_function(VALIDATION, tsp_terminals(), FUNCTIONS)
    assert result.validation_fitness == pytest.approx(validation_fitness(result.selected_rule))


def test_random_trees_stay_within_the_initial_depth_limit():
    result = search(config=TSPGPConfig(population_size=10, max_init_depth=3))

    assert depth(result.selected_rule) <= 3


def test_random_search_ends_when_no_new_trees_can_be_made():
    # Depth 0 allows only the 13 terminals, far fewer than the budget.
    config = TSPGPConfig(population_size=10, min_init_depth=0, max_init_depth=0)

    result = search(budget=100, config=config)

    assert result.evaluations_history[-1] <= len(tsp_terminals())


def test_random_search_rejects_a_budget_below_one():
    with pytest.raises(ValueError):
        search(budget=0)
