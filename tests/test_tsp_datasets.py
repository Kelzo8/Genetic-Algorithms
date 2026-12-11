import numpy as np
import pytest

from tsp.datasets import generate_clustered_map, generate_map, generate_uniform_map


def mean_nearest_neighbour_distance(instance):
    """Average distance from each city to its closest other city."""
    distances = instance.distance_matrix()
    np.fill_diagonal(distances, np.inf)
    return float(distances.min(axis=1).mean())


def count_groups(coordinates, radius):
    """Number of groups when each city joins the first group whose first
    city is within `radius`, otherwise starting a new group."""
    representatives = []
    for point in coordinates:
        if not any(np.linalg.norm(point - r) <= radius for r in representatives):
            representatives.append(point)
    return len(representatives)


@pytest.mark.parametrize("n_cities", [0, 1, 25, 200])
def test_clustered_map_has_the_requested_number_of_cities(n_cities):
    instance = generate_clustered_map(n_cities, seed=1)

    assert instance.n_cities == n_cities


@pytest.mark.parametrize("spread", [None, 100.0])
def test_clustered_map_keeps_every_city_inside_the_map(spread):
    instance = generate_clustered_map(200, seed=3, map_size=100.0, spread=spread)

    assert np.all(instance.coordinates >= 0.0)
    assert np.all(instance.coordinates < 100.0)


def test_uniform_map_is_reproducible_from_its_seed():
    first = generate_uniform_map(12, seed=123)
    second = generate_uniform_map(12, seed=123)

    np.testing.assert_array_equal(first.coordinates, second.coordinates)


def test_clustered_map_is_reproducible_from_its_seed():
    first = generate_clustered_map(40, seed=123)
    second = generate_clustered_map(40, seed=123)

    np.testing.assert_array_equal(first.coordinates, second.coordinates)


def test_clustered_maps_differ_between_seeds():
    first = generate_clustered_map(40, seed=1)
    second = generate_clustered_map(40, seed=2)

    assert not np.array_equal(first.coordinates, second.coordinates)


@pytest.mark.parametrize("n_cities", [20, 50, 200])
def test_clustered_maps_put_cities_at_most_half_as_far_apart_as_uniform_maps(n_cities):
    seeds = range(20)

    clustered = np.mean([
        mean_nearest_neighbour_distance(generate_clustered_map(n_cities, seed))
        for seed in seeds
    ])
    uniform = np.mean([
        mean_nearest_neighbour_distance(generate_uniform_map(n_cities, seed))
        for seed in seeds
    ])

    assert clustered <= 0.5 * uniform


def test_cities_gather_around_at_most_the_requested_number_of_clusters():
    instance = generate_clustered_map(60, seed=5, n_clusters=3, spread=1e-3)

    assert count_groups(instance.coordinates, radius=1.0) <= 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_cities": -1},
        {"map_size": 0.0},
        {"n_clusters": 0},
        {"spread": 0.0},
    ],
    ids=["negative cities", "empty map", "no clusters", "zero spread"],
)
def test_clustered_map_rejects_invalid_settings(kwargs):
    arguments = {"n_cities": 20, "seed": 0, **kwargs}

    with pytest.raises(ValueError):
        generate_clustered_map(**arguments)


@pytest.mark.parametrize(
    "layout, generator",
    [("uniform", generate_uniform_map), ("clustered", generate_clustered_map)],
)
def test_generate_map_builds_the_named_layout(layout, generator):
    by_name = generate_map(layout, 30, seed=4)

    np.testing.assert_array_equal(by_name.coordinates, generator(30, 4).coordinates)


def test_generate_map_rejects_an_unknown_layout():
    with pytest.raises(ValueError):
        generate_map("spiral", 30, seed=4)
