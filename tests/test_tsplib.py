"""Reading TSPLIB instances and measuring tours the way TSPLIB does."""

import re

import numpy as np
import pytest

from tsp.instance import TSPInstance
from tsp.tsplib import (
    DATA_DIR,
    OPTIMA,
    fit_to_square,
    load_problems,
    read_tour,
    read_tsp,
    tsplib_length,
)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_reads_the_name_and_coordinates_of_a_tsp_file(tmp_path):
    path = write(tmp_path, "tiny.tsp", (
        "NAME : tiny\n"
        "TYPE: TSP\n"
        "DIMENSION : 3\n"
        "EDGE_WEIGHT_TYPE: EUC_2D\n"
        "NODE_COORD_SECTION\n"
        "1 0 0\n"
        "2 3.5 4\n"
        "3 1.5e+01 2.0e+00\n"
        "EOF\n"
    ))

    name, instance = read_tsp(path)

    assert name == "tiny"
    np.testing.assert_array_equal(instance.coordinates, [[0, 0], [3.5, 4], [15, 2]])


def test_rejects_a_problem_that_is_not_two_dimensional_euclidean(tmp_path):
    path = write(tmp_path, "att.tsp", (
        "NAME : att\nTYPE : TSP\nDIMENSION : 2\nEDGE_WEIGHT_TYPE : ATT\n"
        "NODE_COORD_SECTION\n1 0 0\n2 1 1\nEOF\n"
    ))

    with pytest.raises(ValueError):
        read_tsp(path)


def test_rejects_a_file_whose_city_count_differs_from_its_dimension(tmp_path):
    path = write(tmp_path, "short.tsp", (
        "NAME : short\nTYPE : TSP\nDIMENSION : 3\nEDGE_WEIGHT_TYPE : EUC_2D\n"
        "NODE_COORD_SECTION\n1 0 0\n2 1 1\nEOF\n"
    ))

    with pytest.raises(ValueError):
        read_tsp(path)


def test_reads_a_tour_file_as_zero_based_cities(tmp_path):
    path = write(tmp_path, "tiny.opt.tour", (
        "NAME : tiny.opt.tour\nTYPE : TOUR\nDIMENSION : 3\n"
        "TOUR_SECTION\n1\n3\n2\n-1\n"
    ))

    assert read_tour(path) == [0, 2, 1]


def test_tsplib_length_rounds_each_edge_to_the_nearest_integer():
    # Edges 1.41 -> 1, 1.5 -> 2 and 2.69 -> 3: 6 in total (5.61 unrounded).
    instance = TSPInstance(np.array([[0, 0], [1, 1], [1, 2.5]]))

    assert tsplib_length(instance, [0, 1, 2, 0]) == 6


@pytest.mark.parametrize("name", sorted(OPTIMA))
def test_each_bundled_optimal_tour_has_the_published_optimal_length(name):
    _, instance = read_tsp(DATA_DIR / f"{name}.tsp")
    tour = read_tour(DATA_DIR / f"{name}.opt.tour")

    assert tsplib_length(instance, tour) == OPTIMA[name]


def test_every_problem_loads_with_the_city_count_in_its_name():
    problems = load_problems()

    assert {p.name for p in problems} == set(OPTIMA)
    for problem in problems:
        assert problem.instance.n_cities == int(re.search(r"\d+", problem.name).group())


def test_fit_to_square_puts_the_map_in_the_training_square():
    instance = TSPInstance(np.array([[1000, 500], [3000, 500], [2000, 1500]]))

    fitted = fit_to_square(instance, map_size=100.0)

    np.testing.assert_allclose(fitted.coordinates.min(axis=0), [0, 0])
    assert fitted.coordinates.max() == pytest.approx(100.0)


def test_fit_to_square_keeps_the_shape_of_the_map():
    _, instance = read_tsp(DATA_DIR / "berlin52.tsp")

    fitted = fit_to_square(instance)

    original = instance.distance_matrix()
    scale = fitted.distance_matrix()[0, 1] / original[0, 1]
    np.testing.assert_allclose(fitted.distance_matrix(), original * scale)
