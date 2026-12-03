"""Random search over rules: the baseline the GP is compared against.

Random search is GP with selection and variation removed. Each block of
config.population_size trees is a fresh ramped half-and-half population (the
same distribution GP starts from). The best rule found so far after each
block is a candidate, and the final rule is chosen on the validation maps,
exactly as GP chooses among its per-generation bests. Search stops once
`budget` distinct trees have been evaluated, so with the GP's mean number of
training evaluations the two methods get the same budget.
"""

from __future__ import annotations

import math
import random
import time

from GP.initialisation import ramped_half_and_half

from .fitness import make_fitness_function
from .gp import DEFAULT_TSP_GP_CONFIG, FITNESSES, TSPGPConfig, TSPGPResult, select_validation_rule
from .instance import TSPInstance
from .primitives import FUNCTIONS, tsp_terminals


def run_tsp_random_search(
    training_instances: list[TSPInstance],
    validation_instances: list[TSPInstance],
    seed: int,
    budget: int,
    config: TSPGPConfig = DEFAULT_TSP_GP_CONFIG,
) -> TSPGPResult:
    """Evaluate up to `budget` distinct random rules; return the validation-selected one.

    generation_history holds the best training fitness found so far after
    each block; it ends early if a block produces no tree not seen before.
    """
    training_instances = tuple(training_instances)
    validation_instances = tuple(validation_instances)
    if not training_instances or not validation_instances:
        raise ValueError("training and validation instances must not be empty")
    if budget < 1:
        raise ValueError("budget must be at least 1")
    if config.fitness not in FITNESSES:
        raise ValueError(f"fitness must be one of {FITNESSES}")

    start_time = time.perf_counter()
    rng = random.Random(seed)
    terminal_set = tsp_terminals()
    training_fitness = make_fitness_function(
        training_instances, terminal_set, FUNCTIONS,
        normalise=config.fitness == "nn_ratio",
    )

    scores: dict[object, float] = {}
    best_tree, best_score = None, math.inf
    candidates, history, evaluations_history = [], [], []
    while len(scores) < budget:
        seen_before = len(scores)
        for tree in ramped_half_and_half(terminal_set, FUNCTIONS, config, rng):
            if tree in scores:
                continue
            value = float(training_fitness(tree))
            scores[tree] = math.inf if math.isnan(value) else value
            if best_tree is None or scores[tree] < best_score:
                best_tree, best_score = tree, scores[tree]
            if len(scores) == budget:
                break
        if len(scores) == seen_before:
            break  # every tree this block could make has been seen
        candidates.append(best_tree)
        history.append(best_score)
        evaluations_history.append(len(scores))

    unique_candidates = list(dict.fromkeys(candidates))
    selected_rule, validation_score, validation_evaluations = select_validation_rule(
        unique_candidates, validation_instances, terminal_set, FUNCTIONS
    )
    return TSPGPResult(
        selected_rule=selected_rule,
        validation_fitness=validation_score,
        best_training_fitness=best_score,
        generation_history=history,
        evaluations=len(scores) + validation_evaluations,
        runtime_seconds=time.perf_counter() - start_time,
        seed=seed,
        config=config,
        evaluations_history=evaluations_history,
    )
