"""Gil-Gala et al.'s pair-breeding GP loop, usable by any problem.

Each generation the population is shuffled into random pairs. Every pair is
crossed over, each child may then be mutated, and two survivors replace the
parents: the better child, and the winner of a small tournament among both
parents and the other child. The loop is not elitist, so it keeps the best
tree of every generation as a candidate; the caller chooses the final tree
from these (the TSP uses validation maps).

A problem supplies only terminals, functions and a fitness function (lower is
better), as it would for genetic_programming() in algorithm.py.
"""

import random
from dataclasses import dataclass

from .algorithm import FitnessEvaluator
from .initialisation import ramped_half_and_half
from .selection import tournament_selection
from .tree import depth, get_subtree, node_paths, replace_subtree
from .variation import subtree_mutation


@dataclass(frozen=True)
class PairBreedingConfig:
    """Settings for one run; the defaults are Gil-Gala et al.'s (Table 3).

    Unlike GPConfig, crossover and mutation are not alternatives: every pair
    is crossed over (crossover_rate 1.0), then each child is mutated with
    probability mutation_rate. The tournament chooses the second survivor.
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


@dataclass
class EvolutionResult:
    candidates: list[object]          # the best tree of each generation, 0 to the last
    best_training_fitness: float
    generation_history: list[float]   # each candidate's fitness
    evaluations: int                  # distinct trees scored
    evaluations_history: list[int]    # cumulative, per generation


def check_config(config: PairBreedingConfig) -> None:
    """Reject settings the loop cannot run with."""
    if config.population_size < 2 or config.population_size % 2:
        raise ValueError("population_size must be a positive even number")
    if config.generations < 1:
        raise ValueError("generations must be positive")
    if config.crossover_rate != 1.0:
        raise ValueError("pair breeding requires crossover_rate=1.0")
    if not 0.0 <= config.mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be in [0, 1]")
    if not 1 <= config.tournament_size <= 3:
        raise ValueError("tournament_size must be between 1 and 3")
    if not 0 <= config.min_init_depth <= config.max_init_depth <= config.max_depth:
        raise ValueError("initialization depths must be within max_depth")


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


# The survivor rule: two survivors replace the two parents. The better child
# always survives, plus the winner of a small tournament among both parents
# and the other child.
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


# One breeding step: crossover, then maybe mutate each child, then the
# survivor rule.
def breed_pair(parent1, parent2, score, terminals, functions, config, rng):
    """Crossover, mutate both offspring, then apply the survivor rule."""
    if rng.random() < config.crossover_rate:
        child1, child2 = one_point_crossover(parent1, parent2, config, rng)
    else:
        child1, child2 = parent1, parent2

    if rng.random() < config.mutation_rate:
        child1 = subtree_mutation(child1, terminals, functions, config, rng)
    if rng.random() < config.mutation_rate:
        child2 = subtree_mutation(child2, terminals, functions, config, rng)

    return select_survivors(parent1, parent2, child1, child2, score,
                            config.tournament_size, rng)


# The evolution loop: start from ramped half-and-half, then each generation
# shuffle the population into random pairs and breed every pair. The best tree
# of each generation is kept as a candidate.
def evolve(fitness, terminals, functions, config, seed, progress_callback=None):
    """Run the loop for config.generations generations.

    fitness(tree) -> float, lower is better; it must be deterministic, because
    each distinct tree is scored only once. If provided, progress_callback
    receives the generation, total generations, best fitness, and the number
    of distinct trees scored so far.
    """
    check_config(config)
    score = FitnessEvaluator(fitness, use_cache=True)
    rng = random.Random(seed)
    population = ramped_half_and_half(terminals, functions, config, rng)

    candidates = []
    history = []
    evaluations_history = []
    for generation in range(config.generations + 1):
        population_fitness = [score(tree) for tree in population]
        best_index = min(range(len(population)), key=population_fitness.__getitem__)
        candidates.append(population[best_index])
        history.append(population_fitness[best_index])
        evaluations_history.append(score.evaluations)
        if progress_callback is not None:
            progress_callback(
                generation,
                config.generations,
                population_fitness[best_index],
                score.evaluations,
            )
        if generation == config.generations:
            break

        paired = population.copy()
        rng.shuffle(paired)
        next_population = []
        for index in range(0, config.population_size, 2):
            next_population.extend(
                breed_pair(paired[index], paired[index + 1], score,
                           terminals, functions, config, rng)
            )
        population = next_population

    return EvolutionResult(
        candidates=candidates,
        best_training_fitness=min(history),
        generation_history=history,
        evaluations=score.evaluations,
        evaluations_history=evaluations_history,
    )
