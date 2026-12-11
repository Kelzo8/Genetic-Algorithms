from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from GP.tree import evaluate

from .features import FEATURES, feature_arrays
from .instance import TSPInstance


@dataclass(frozen=True)
class Step:
    """One decision: the rule scored each unvisited candidate and moved to the best."""

    current: int
    candidates: np.ndarray  # unvisited cities, ascending index
    priorities: np.ndarray  # the rule's score for each candidate (NaN counted as -inf)
    selected: int


# Greedy tour construction: at each step, score every unvisited city with the
# tree and move to the highest. Yields each decision so the animations can reuse it.
def construction_steps(
    tree: object,
    instance: TSPInstance,
    terminals: Sequence[object],
    functions: Mapping[str, tuple[Callable[..., object], int]],
) -> Iterator[Step]:
    """Each decision the rule makes while building a tour from city 0."""
    if instance.n_cities == 0:
        raise ValueError("cannot construct a tour for an instance with no cities")

    start_city = current_city = 0
    unvisited = np.ones(instance.n_cities, dtype=bool)
    unvisited[start_city] = False
    distances = instance.distance_matrix()
    used = [name for name in FEATURES if name in terminals]

    for _ in range(instance.n_cities - 1):
        candidates = np.flatnonzero(unvisited)  # ascending city index
        # Features change as the tour moves, so recompute them every step.
        features = feature_arrays(instance.coordinates, distances, current_city,
                                  start_city, candidates)
        env = {name: features[name] for name in used}
        # Score every candidate at once.
        priorities = np.asarray(evaluate(tree, env, functions), dtype=float)
        if priorities.shape != candidates.shape:
            # A tree with no features (e.g. just 0.7) returns one number.
            priorities = np.broadcast_to(priorities, candidates.shape)
        if not np.isfinite(priorities).all():
            # NaN scores rank lowest; argmax then breaks ties by city index.
            priorities = np.nan_to_num(priorities, nan=-np.inf)
        selected = int(candidates[int(np.argmax(priorities))])  # highest score wins
        yield Step(current_city, candidates, priorities, selected)
        unvisited[selected] = False
        current_city = selected


def construct_tour(
    tree: object,
    instance: TSPInstance,
    terminals: Sequence[object],
    functions: Mapping[str, tuple[Callable[..., object], int]],
) -> list[int]:
    """Build a closed tour, always moving to the unvisited city with the highest priority."""
    steps = construction_steps(tree, instance, terminals, functions)
    return [0, *(step.selected for step in steps), 0]
