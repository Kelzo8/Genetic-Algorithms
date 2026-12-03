import math

import tsp.fitness as tsp_fitness
from tsp.baselines import nearest_neighbour_tour
from tsp.constructor import construct_tour
from tsp.fitness import CachedFitness, make_fitness_function
from tsp.instance import TSPInstance
from tsp.primitives import FUNCTIONS


TERMINALS = ["D_cn", "D_in", "D_c"]
MAPS = [
    TSPInstance([[0, 0], [3, 0], [3, 4], [0, 4]]),
    TSPInstance([[0, 0], [4, 0], [4, 1], [0, 1]]),
]


def test_fitness_is_mean_of_per_map_nn_normalised_tour_lengths():
    fitness = make_fitness_function(MAPS, TERMINALS, FUNCTIONS)
    ratios = []
    for instance in MAPS:
        tour = construct_tour("D_cn", instance, TERMINALS, FUNCTIONS)
        gp_length = instance.tour_length(tour)
        nn_length = instance.tour_length(nearest_neighbour_tour(instance))
        ratios.append(gp_length / nn_length)

    assert math.isclose(fitness("D_cn"), sum(ratios) / len(ratios))


def test_nearest_neighbour_lengths_are_cached_when_fitness_is_created(monkeypatch):
    original = tsp_fitness.nearest_neighbour_tour
    calls = []

    def counted(instance):
        calls.append(instance)
        return original(instance)

    monkeypatch.setattr(tsp_fitness, "nearest_neighbour_tour", counted)
    fitness = make_fitness_function(MAPS, TERMINALS, FUNCTIONS)
    assert len(calls) == len(MAPS)

    fitness("D_cn")
    fitness(("neg", "D_cn"))
    assert len(calls) == len(MAPS)


def test_invalid_gp_tour_returns_infinity(monkeypatch):
    monkeypatch.setattr(tsp_fitness, "construct_tour", lambda *args: [0, 1, 0])
    fitness = make_fitness_function([MAPS[0]], TERMINALS, FUNCTIONS)
    assert math.isinf(fitness("D_cn"))


def test_unnormalised_fitness_is_the_mean_raw_tour_length():
    # ("neg", "D_cn") picks the nearest city: tours of 14 and 10 on the two maps.
    fitness = make_fitness_function(MAPS, TERMINALS, FUNCTIONS, normalise=False)

    assert math.isclose(fitness(("neg", "D_cn")), 12.0)


# --- Scoring each distinct tree once -----------------------------------------

def test_each_distinct_tree_is_scored_once():
    scored = []

    def fitness(tree):
        scored.append(tree)
        return 1.0

    score = CachedFitness(fitness)
    for tree in ["D_cn", ("neg", "D_cn"), "D_cn", ("neg", "D_cn")]:
        score(tree)

    assert scored == ["D_cn", ("neg", "D_cn")]
    assert len(score) == 2
    assert "D_cn" in score and "D_in" not in score


def test_a_cached_score_matches_the_fitness_function():
    fitness = make_fitness_function(MAPS, TERMINALS, FUNCTIONS)

    assert CachedFitness(fitness)("D_in") == fitness("D_in")


def test_a_nan_score_counts_as_infinitely_bad():
    score = CachedFitness(lambda tree: math.nan)

    assert score("D_cn") == math.inf
