import itertools
import math

import numpy as np
import pytest

from tsp.baselines import nearest_insertion_tour, nearest_neighbour_tour
from tsp.datasets import generate_map
from tsp.instance import TSPInstance


def test_nearest_neighbour_always_moves_to_the_closest_unvisited_city():
    # Rectangle 0 (0,0), 1 (3,0), 2 (3,4), 3 (0,4): from 0, city 1 is 3 away
    # (2 is 5, 3 is 4); from 1, city 2 is 4 away (3 is 5); then 3.
    rectangle = TSPInstance(np.array([[0, 0], [3, 0], [3, 4], [0, 4]], dtype=float))

    assert nearest_neighbour_tour(rectangle) == [0, 1, 2, 3, 0]


def optimal_length(instance):
    """Shortest closed tour, by trying every order (small maps only)."""
    return min(
        instance.tour_length([0, *order])
        for order in itertools.permutations(range(1, instance.n_cities))
    )


@pytest.mark.parametrize("n_cities", [1, 2, 3, 50])
def test_nearest_insertion_tour_visits_every_city_once_and_returns_to_start(n_cities):
    instance = generate_map("uniform", n_cities, seed=n_cities)

    tour = nearest_insertion_tour(instance)

    assert tour[0] == tour[-1] == 0
    assert sorted(tour[:-1]) == list(range(n_cities))


def test_nearest_insertion_puts_each_city_where_it_adds_the_least_length():
    # Cities join in the order 4, 1, 2, 3 (ties go to the lower index).
    # City 2 is cheapest between 1 and 4 (adds 1.41), and city 3 between
    # 1 and 2 (adds 0.59), giving 0-1-3-2-4: 3*sqrt(2) + 3 + sqrt(13),
    # the optimal tour. Appending each city instead gives 12.02.
    instance = TSPInstance(np.array(
        [[1, 0], [4, 3], [3, 4], [4, 4], [3, 3]], dtype=float))

    tour = nearest_insertion_tour(instance)

    assert math.isclose(instance.tour_length(tour), 3 + 3 * math.sqrt(2) + math.sqrt(13))


def test_nearest_insertion_adds_the_city_closest_to_any_city_in_the_tour():
    # After 0-3 and then 2 join, city 1 (3.16 from cities 0 and 3) is closer
    # to the tour than city 4 (3.61), although 4 is closer to the last city
    # added. Taking 1 first gives 0-2-3-4-1: 2*sqrt(10) + sqrt(2) + sqrt(13)
    # + sqrt(17). Taking 4 first would give 16.05.
    instance = TSPInstance(np.array(
        [[2, 5], [5, 4], [1, 2], [2, 3], [4, 0]], dtype=float))

    tour = nearest_insertion_tour(instance)

    assert math.isclose(
        instance.tour_length(tour),
        2 * math.sqrt(10) + math.sqrt(2) + math.sqrt(13) + math.sqrt(17),
    )


@pytest.mark.parametrize("layout", ["uniform", "clustered"])
@pytest.mark.parametrize("seed", range(5))
def test_nearest_insertion_is_never_worse_than_twice_the_optimal_tour(layout, seed):
    # Rosenkrantz, Stearns & Lewis (1977): nearest insertion <= 2 * optimal.
    instance = generate_map(layout, 8, seed)

    tour = nearest_insertion_tour(instance)

    assert instance.tour_length(tour) <= 2 * optimal_length(instance) + 1e-9


def test_nearest_insertion_rejects_a_map_with_no_cities():
    with pytest.raises(ValueError):
        nearest_insertion_tour(TSPInstance(np.empty((0, 2))))
