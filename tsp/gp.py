import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from GP.pair_breeding import PairBreedingConfig, evolve

from .fitness import CachedFitness, make_fitness_function
from .instance import TSPInstance
from .primitives import FUNCTIONS, tsp_terminals


@dataclass(frozen=True)
class TSPGPConfig(PairBreedingConfig):
    """Gil-Gala et al.'s pair-breeding settings plus the TSP training fitness."""

    fitness: str = "nn_ratio"  # training fitness: "nn_ratio" or "mean_length" (ablation)


FITNESSES = ("nn_ratio", "mean_length")
DEFAULT_TSP_GP_CONFIG = TSPGPConfig()


@dataclass
class TSPGPResult:
    selected_rule: object
    validation_fitness: float
    best_training_fitness: float
    generation_history: list[float] = field(default_factory=list)
    evaluations: int = 0
    runtime_seconds: float = 0.0
    evaluations_history: list[int] = field(default_factory=list)  # cumulative, training
    seed: int = 0
    config: TSPGPConfig = DEFAULT_TSP_GP_CONFIG


# The fitness used during evolution: NN ratio, or raw length for the ablation.
def training_fitness(training_instances, terminal_set, config):
    """The training fitness config.fitness names."""
    return make_fitness_function(
        training_instances, terminal_set, FUNCTIONS,
        normalise=config.fitness == "nn_ratio",
    )


# The same fitness, cached so each distinct tree is scored only once (random search).
def training_score(training_instances, terminal_set, config) -> CachedFitness:
    """The training fitness config.fitness names, scoring each distinct tree once."""
    return CachedFitness(training_fitness(training_instances, terminal_set, config))


# Picks the run's final rule: the candidate that scores best on the separate
# validation maps, which guards against rules that overfit the training maps.
def select_validation_rule(
    candidates: Iterable[object],
    validation_instances: Iterable[TSPInstance],
    terminal_set: Sequence[object],
    functions: Mapping[str, tuple[Callable[..., object], int]],
) -> tuple[object, float, int]:
    """Return the rule with the lowest NN-normalised validation fitness."""
    candidates = tuple(candidates)
    if not candidates:
        raise ValueError("at least one validation candidate is required")
    validation_fitness = make_fitness_function(
        validation_instances, terminal_set, functions
    )
    scores = [validation_fitness(candidate) for candidate in candidates]
    best_index = min(range(len(candidates)), key=scores.__getitem__)
    return candidates[best_index], scores[best_index], len(candidates)


# Entry point for one GP run: evolve on the training maps with the pair-breeding
# loop in GP/, then select the final rule on the validation maps.
def run_tsp_gp(
    training_instances: Iterable[TSPInstance],
    validation_instances: Iterable[TSPInstance],
    seed: int,
    config: TSPGPConfig = DEFAULT_TSP_GP_CONFIG,
    progress_callback: Callable[[int, int, float, int], None] | None = None,
) -> TSPGPResult:
    """Evolve one rule and select its final form using validation instances.

    If provided, progress_callback receives generation, total generations,
    best training fitness, and the number of distinct fitness evaluations.
    """
    training_instances = tuple(training_instances)
    validation_instances = tuple(validation_instances)
    if not training_instances:
        raise ValueError("training_instances must not be empty")
    if not validation_instances:
        raise ValueError("validation_instances must not be empty")
    if config.fitness not in FITNESSES:
        raise ValueError(f"fitness must be one of {FITNESSES}")

    start_time = time.perf_counter()
    terminal_set = tsp_terminals()
    fitness = training_fitness(training_instances, terminal_set, config)
    evolution = evolve(fitness, terminal_set, FUNCTIONS, config, seed, progress_callback)
    selected_rule, validation_score, validation_evaluations = select_validation_rule(
        evolution.candidates, validation_instances, terminal_set, FUNCTIONS
    )
    return TSPGPResult(
        selected_rule=selected_rule,
        validation_fitness=validation_score,
        best_training_fitness=evolution.best_training_fitness,
        generation_history=evolution.generation_history,
        evaluations=evolution.evaluations + validation_evaluations,
        runtime_seconds=time.perf_counter() - start_time,
        seed=seed,
        config=config,
        evaluations_history=evolution.evaluations_history,
    )
