import numpy as np

from tsp.instance import TSPInstance


FOUR_CITIES = TSPInstance(np.array([[0, 0], [3, 0], [3, 4], [0, 4]], dtype=float))


def test_distance_matrix_is_symmetric_euclidean():
    distances = FOUR_CITIES.distance_matrix()

    np.testing.assert_allclose(distances, distances.T)
    np.testing.assert_allclose(np.diag(distances), 0.0)
    np.testing.assert_allclose(distances[0], [0.0, 3.0, 5.0, 4.0])


def test_tour_length_includes_return_to_start():
    assert FOUR_CITIES.tour_length([0, 1, 2, 3]) == 14.0
    assert FOUR_CITIES.tour_length([0, 1, 2, 3, 0]) == 14.0
