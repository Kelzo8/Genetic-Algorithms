import numpy as np

from tsp.constructor import construct_tour
from tsp.instance import TSPInstance
from tsp.primitives import FUNCTIONS


TERMINALS = ["D_cn", "D_in", "D_c"]
INSTANCE = TSPInstance([[0, 0], [3, 0], [3, 4], [0, 4]])


def test_gp_constructor_selects_highest_priority_and_returns_closed_tour():
    tour = construct_tour("D_cn", INSTANCE, TERMINALS, FUNCTIONS)

    assert tour[1] == 2
    assert tour[0] == tour[-1] == 0
    assert sorted(tour[:-1]) == list(range(INSTANCE.n_cities))


def test_gp_constructor_supports_one_city_instances():
    one_city = TSPInstance(np.array([[2.0, 5.0]]))
    assert construct_tour(0.5, one_city, TERMINALS, FUNCTIONS) == [0, 0]
