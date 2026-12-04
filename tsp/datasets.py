import math

import numpy as np

from .instance import TSPInstance

# Spread as a fraction of map_size / sqrt(n_cities); 0.3 gives clearly visible clusters.
SPREAD_FACTOR = 0.3


def generate_uniform_map(
    n_cities: int, seed: int, map_size: float = 100.0
) -> TSPInstance:
    """Generate city coordinates uniformly in the square ``[0, map_size)``."""
    if n_cities < 0:
        raise ValueError("n_cities must be non-negative")
    if map_size < 0:
        raise ValueError("map_size must be non-negative")
    coordinates = np.random.default_rng(seed).uniform(0.0, map_size, size=(n_cities, 2))
    return TSPInstance(coordinates)


def generate_clustered_map(
    n_cities: int,
    seed: int,
    map_size: float = 100.0,
    n_clusters: int | None = None,
    spread: float | None = None,
) -> TSPInstance:
    """Cities in Gaussian clusters around uniform centres in [0, map_size); cities
    outside are redrawn. Spread scales with 1/sqrt(n_cities), so every size is
    equally clustered."""
    if n_cities < 0:
        raise ValueError("n_cities must be non-negative")
    if map_size <= 0:
        raise ValueError("map_size must be positive")
    if n_clusters is None:
        n_clusters = max(1, n_cities // 10)
    if spread is None:
        spread = SPREAD_FACTOR * map_size / math.sqrt(max(n_cities, 1))
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1")
    if spread <= 0:
        raise ValueError("spread must be positive")

    rng = np.random.default_rng(seed)
    centres = rng.uniform(0.0, map_size, size=(n_clusters, 2))
    owners = rng.integers(n_clusters, size=n_cities)

    coordinates = np.empty((n_cities, 2))
    outside = np.ones(n_cities, dtype=bool)
    while outside.any():
        offsets = rng.normal(0.0, spread, size=(int(outside.sum()), 2))
        coordinates[outside] = centres[owners[outside]] + offsets
        outside = ((coordinates < 0.0) | (coordinates >= map_size)).any(axis=1)

    return TSPInstance(coordinates)


GENERATORS = {
    "uniform": generate_uniform_map,
    "clustered": generate_clustered_map,
}


def generate_map(layout: str, n_cities: int, seed: int) -> TSPInstance:
    """Generate a map with the named layout ("uniform" or "clustered")."""
    if layout not in GENERATORS:
        raise ValueError(f"unknown layout {layout!r}; choose from {sorted(GENERATORS)}")
    return GENERATORS[layout](n_cities, seed)
