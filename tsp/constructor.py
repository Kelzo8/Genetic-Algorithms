from collections.abc import Callable, Mapping, Sequence

import numpy as np

from GP.tree import evaluate

from .features import FEATURES, feature_arrays
from .instance import TSPInstance


def construct_tour(
    tree: object,
    instance: TSPInstance,
    terminals: Sequence[object],
    functions: Mapping[str, tuple[Callable[..., object], int]],
) -> list[int]:
    """Build a closed tour, selecting the highest-scoring unvisited city.

    This is the hot loop of every fitness evaluation, so features are kept as
    arrays (one value per candidate) rather than per-city dictionaries.
    """
    if instance.n_cities == 0:
        raise ValueError("cannot construct a tour for an instance with no cities")

    start_city = current_city = 0
    unvisited = np.ones(instance.n_cities, dtype=bool)
    unvisited[start_city] = False
    distances = instance.distance_matrix()
    used = [name for name in FEATURES if name in terminals]
    tour = [start_city]

    for _ in range(instance.n_cities - 1):
        candidates = np.flatnonzero(unvisited)  # ascending city index
        features = feature_arrays(instance.coordinates, distances, current_city,
                                  start_city, candidates)
        env = {name: features[name] for name in used}
        priorities = np.asarray(evaluate(tree, env, functions), dtype=float)
        if priorities.shape != candidates.shape:
            priorities = np.broadcast_to(priorities, candidates.shape)
        if not np.isfinite(priorities).all():
            # NaN scores rank lowest; argmax then breaks ties by city index.
            priorities = np.nan_to_num(priorities, nan=-np.inf)
        selected = int(candidates[int(np.argmax(priorities))])
        tour.append(selected)
        unvisited[selected] = False
        current_city = selected

    tour.append(start_city)
    return tour
