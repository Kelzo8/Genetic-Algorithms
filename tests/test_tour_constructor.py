import math

import numpy as np

from tsp.constructor import construct_tour
from tsp.features import candidate_features
from tsp.instance import TSPInstance
from tsp.primitives import FUNCTIONS


TERMINALS = ["D_cn", "D_in", "D_c"]
INSTANCE = TSPInstance([[0, 0], [3, 0], [3, 4], [0, 4]])


def test_features_calculate_candidate_distances_and_centroid_distances():
    distances = INSTANCE.distance_matrix()
    features = candidate_features(INSTANCE, 0, 0, [1, 2, 3], distances)

    assert features[1]["D_cn"] == features[1]["D_in"] == 3.0
    assert math.isclose(features[1]["D_c"], math.sqrt(18.25))
    assert features[2]["D_cn"] == features[2]["D_in"] == 5.0
    assert features[2]["D_c"] == 2.5
    assert features[3]["D_cn"] == features[3]["D_in"] == 4.0
    assert math.isclose(features[3]["D_c"], math.sqrt(13.0))


def test_gp_constructor_selects_highest_priority_and_returns_closed_tour():
    tour = construct_tour("D_cn", INSTANCE, TERMINALS, FUNCTIONS)

    assert tour[1] == 2
    assert tour[0] == tour[-1] == 0
    assert sorted(tour[:-1]) == list(range(INSTANCE.n_cities))


def test_gp_constructor_supports_one_city_instances():
    one_city = TSPInstance(np.array([[2.0, 5.0]]))
    assert construct_tour(0.5, one_city, TERMINALS, FUNCTIONS) == [0, 0]
