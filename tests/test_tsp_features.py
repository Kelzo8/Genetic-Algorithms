import math

import numpy as np

from tsp.features import feature_arrays
from tsp.instance import TSPInstance


# Rectangle 0 (0,0), 1 (3,0), 2 (3,4), 3 (0,4).
FOUR_CITIES = TSPInstance(np.array([[0, 0], [3, 0], [3, 4], [0, 4]], dtype=float))


def features(current_city, start_city, candidates):
    return feature_arrays(FOUR_CITIES.coordinates, FOUR_CITIES.distance_matrix(),
                          current_city, start_city, np.array(candidates))


def test_d_c_is_the_distance_to_the_centroid_of_the_other_candidates():
    result = features(current_city=0, start_city=0, candidates=[1, 2, 3])

    np.testing.assert_allclose(result["D_c"], [math.sqrt(18.25), 2.5, math.sqrt(13.0)])


def test_d_cn_measures_from_the_current_city_and_d_in_from_the_start():
    # The tour is at city 1.
    result = features(current_city=1, start_city=0, candidates=[2, 3])

    np.testing.assert_allclose(result["D_cn"], [4.0, 5.0])
    np.testing.assert_allclose(result["D_in"], [5.0, 4.0])
    np.testing.assert_allclose(result["D_c"], [5.0, 4.0])  # the other candidate's city


def test_the_last_candidate_has_no_other_candidates_so_d_c_is_zero():
    assert features(current_city=2, start_city=0, candidates=[3])["D_c"].tolist() == [0.0]
