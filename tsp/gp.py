import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from GP.initialisation import ramped_half_and_half
from GP.selection import tournament_selection
from GP.tree import depth, get_subtree, node_paths, replace_subtree
from GP.variation import subtree_mutation

from .fitness import CachedFitness, make_fitness_function
from .instance import TSPInstance
from .primitives import FUNCTIONS, tsp_terminals


@dataclass(frozen=True)
class TSPGPConfig:
    """TSP settings; unspecified initialization defaults follow the GP engine.

    A size-two tournament is used for the second-survivor choice.
    """

    population_size: int = 200
    generations: int = 100
    crossover_rate: float = 1.0
    mutation_rate: float = 0.02
    max_depth: int = 8
    min_init_depth: int = 2
    max_init_depth: int = 4
    mutation_subtree_depth: int = 2
    terminal_prob: float = 0.3
    tournament_size: int = 2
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


@dataclass
class _EvolutionResult:
    candidates: list[object]
    best_training_fitness: float
    generation_history: list[float]
    evaluations: int
    evaluations_history: list[int]


# Crossover: swap one random subtree between two parents, making two children.
# A child deeper than max_depth is replaced by its parent (bloat control).
def one_point_crossover(parent1, parent2, config, rng):
    """Swap one randomly selected subtree between the parent trees."""
    path1 = rng.choice(list(node_paths(parent1)))
    path2 = rng.choice(list(node_paths(parent2)))
    child1 = replace_subtree(parent1, path1, get_subtree(parent2, path2))
    child2 = replace_subtree(parent2, path2, get_subtree(parent1, path1))
    if depth(child1) > config.max_depth:
        child1 = parent1
    if depth(child2) > config.max_depth:
        child2 = parent2
    return child1, child2


# Gil-Gala et al.'s survivor rule: two survivors replace the two parents. The
# better child always survives, plus the winner of a small tournament among
# both parents and the other child.
def select_survivors(parent1, parent2, child1, child2, score, tournament_size, rng):
    """Return the better child and the tournament winner."""
    if score(child1) <= score(child2):
        better_child, other_child = child1, child2
    else:
        better_child, other_child = child2, child1

    pool = [parent1, parent2, other_child]
    pool_fitness = [score(tree) for tree in pool]
    second_survivor = tournament_selection(pool, pool_fitness, tournament_size, rng)
    return better_child, second_survivor


# One breeding step (Gil-Gala et al.): crossover, then maybe mutate each child,
# then the survivor rule.
def breed_pair(parent1, parent2, score, terminal_set, functions, config, rng):
    """Crossover, mutate both offspring, then apply the survivor rule."""
    if rng.random() < config.crossover_rate:
        child1, child2 = one_point_crossover(parent1, parent2, config, rng)
    else:
        child1, child2 = parent1, parent2

    if rng.random() < config.mutation_rate:
        child1 = subtree_mutation(child1, terminal_set, functions, config, rng)
    if rng.random() < config.mutation_rate:
        child2 = subtree_mutation(child2, terminal_set, functions, config, rng)

    return select_survivors(parent1, parent2, child1, child2, score,
                            config.tournament_size, rng)


# The fitness used during evolution: NN ratio (or raw length for the ablation)
# on the training maps, cached so each distinct tree is scored only once.
def training_score(training_instances, terminal_set, config) -> CachedFitness:
    """The training fitness config.fitness names, scoring each distinct tree once."""
    return CachedFitness(make_fitness_function(
        training_instances, terminal_set, FUNCTIONS,
        normalise=config.fitness == "nn_ratio",
    ))


# The evolution loop: start from ramped half-and-half, then each generation
# shuffle the population into random pairs and breed every pair. The best tree
# of each generation is kept as a candidate for validation.
def _evolve(score, terminal_set, functions, seed, config, progress_callback=None):
    rng = random.Random(seed)
    population = ramped_half_and_half(terminal_set, functions, config, rng)

    candidates = []
    history = []
    evaluations_history = []
    for generation in range(config.generations + 1):
        population_fitness = [score(tree) for tree in population]
        best_index = min(range(len(population)), key=population_fitness.__getitem__)
        candidates.append(population[best_index])
        history.append(population_fitness[best_index])
        evaluations_history.append(len(score))
        if progress_callback is not None:
            progress_callback(
                generation,
                config.generations,
                population_fitness[best_index],
                len(score),
            )
        if generation == config.generations:
            break

        paired = population.copy()
        rng.shuffle(paired)
        next_population = []
        for index in range(0, config.population_size, 2):
            next_population.extend(
                breed_pair(
                    paired[index],
                    paired[index + 1],
                    score,
                    terminal_set,
                    functions,
                    config,
                    rng,
                )
            )
        population = next_population

    return _EvolutionResult(
        candidates=candidates,
        best_training_fitness=min(history),
        generation_history=history,
        evaluations=len(score),
        evaluations_history=evaluations_history,
    )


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


# Entry point for one GP run: check the settings, evolve on the training maps,
# then select the final rule on the validation maps.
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
    if config.population_size < 2 or config.population_size % 2:
        raise ValueError("population_size must be a positive even number")
    if config.generations < 1:
        raise ValueError("generations must be positive")
    if config.crossover_rate != 1.0:
        raise ValueError("TSP GP requires crossover_rate=1.0")
    if not 0.0 <= config.mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be in [0, 1]")
    if not 1 <= config.tournament_size <= 3:
        raise ValueError("tournament_size must be between 1 and 3")
    if not 0 <= config.min_init_depth <= config.max_init_depth <= config.max_depth:
        raise ValueError("initialization depths must be within max_depth")
    if config.fitness not in FITNESSES:
        raise ValueError(f"fitness must be one of {FITNESSES}")

    start_time = time.perf_counter()
    terminal_set = tsp_terminals()
    score = training_score(training_instances, terminal_set, config)
    evolution = _evolve(
        score, terminal_set, FUNCTIONS, seed, config, progress_callback
    )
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
