import math
from collections.abc import Callable, Iterable, Mapping, Sequence

from .baselines import nearest_neighbour_tour
from .constructor import construct_tour
from .instance import TSPInstance


def _valid_closed_tour(tour, n_cities):
    return (
        len(tour) == n_cities + 1
        and tour[0] == 0
        and tour[-1] == 0
        and sorted(tour[:-1]) == list(range(n_cities))
    )


def make_fitness_function(
    training_instances: Iterable[TSPInstance],
    terminals: Sequence[object],
    functions: Mapping[str, tuple[Callable[..., object], int]],
    normalise: bool = True,
) -> Callable[[object], float]:
    """Mean GP/NN tour-length ratio; normalise=False gives the mean raw length
    (Gil-Gala et al.'s fitness, used in the ablation)."""
    instances = tuple(training_instances)
    if not instances:
        raise ValueError("training_instances must not be empty")
    nearest_lengths = []
    for instance in instances:
        if not normalise:
            nearest_lengths.append(1.0)
            continue
        try:
            length = instance.tour_length(nearest_neighbour_tour(instance))
        except (ArithmeticError, IndexError, TypeError, ValueError):
            length = math.nan
        nearest_lengths.append(length)
    nearest_lengths = tuple(nearest_lengths)

    # Mean GP/NN tour-length ratio over the training maps (lower is better);
    # any invalid tour or numeric error scores inf so a broken tree never wins.
    def fitness(tree) -> float:
        try:
            ratios = []
            for instance, nearest_length in zip(instances, nearest_lengths):
                if nearest_length <= 0.0 or not math.isfinite(nearest_length):
                    return math.inf
                tour = construct_tour(tree, instance, terminals, functions)
                if not _valid_closed_tour(tour, instance.n_cities):
                    return math.inf
                tour_length = instance.tour_length(tour)
                if tour_length < 0.0 or not math.isfinite(tour_length):
                    return math.inf
                ratios.append(tour_length / nearest_length)
            mean_ratio = math.fsum(ratios) / len(ratios)
            if not math.isfinite(mean_ratio):
                return math.inf
            return mean_ratio
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError):
            return math.inf

    return fitness


class CachedFitness:
    """Score each distinct tree once (NaN counts as infinity); len() is the number scored."""

    def __init__(self, fitness: Callable[[object], float]):
        self._fitness = fitness
        self._scores: dict[object, float] = {}

    def __call__(self, tree) -> float:
        if tree not in self._scores:
            value = float(self._fitness(tree))
            self._scores[tree] = math.inf if math.isnan(value) else value
        return self._scores[tree]

    def __contains__(self, tree) -> bool:
        return tree in self._scores

    def __len__(self) -> int:
        return len(self._scores)
