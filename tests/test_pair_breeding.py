import random

import pytest

from GP.pair_breeding import PairBreedingConfig, evolve, select_survivors
from GP.primitives import FUNCTIONS
from symreg.fitness import fitness as symreg_fitness
from symreg.problem import TERMINALS as SYMREG_TERMINALS

SMALL = PairBreedingConfig(population_size=40, generations=15)


# --- The survivor rule ---------------------------------------------------------

# Lower is better: child_a is the better child, parent_b the worst tree.
SCORES = {"child_a": 1.0, "child_b": 2.0, "parent_a": 3.0, "parent_b": 4.0}


@pytest.mark.parametrize("children", [("child_a", "child_b"), ("child_b", "child_a")])
@pytest.mark.parametrize("seed", range(10))
def test_the_better_child_always_survives(children, seed):
    first, _ = select_survivors("parent_a", "parent_b", *children,
                                SCORES.__getitem__, 2, random.Random(seed))

    assert first == "child_a"


def test_a_size_two_tournament_can_keep_anything_but_the_worst_of_the_rest():
    # The second survivor comes from parent_a, parent_b and child_b. The worst
    # (parent_b) loses every pairing; the other two can each win.
    second_survivors = {
        select_survivors("parent_a", "parent_b", "child_a", "child_b",
                         SCORES.__getitem__, 2, random.Random(seed))[1]
        for seed in range(50)
    }

    assert second_survivors == {"parent_a", "child_b"}


def test_a_tournament_of_all_three_keeps_the_best_of_the_rest():
    _, second = select_survivors("parent_a", "parent_b", "child_a", "child_b",
                                 SCORES.__getitem__, 3, random.Random(0))

    assert second == "child_b"


# --- The loop, on a problem other than the TSP ---------------------------------

def test_pair_breeding_solves_symbolic_regression():
    result = evolve(symreg_fitness, SYMREG_TERMINALS, FUNCTIONS, SMALL, seed=0)

    assert result.best_training_fitness == 0.0  # found x*x + x + 1 exactly


def test_the_loop_keeps_the_best_tree_of_every_generation():
    result = evolve(symreg_fitness, SYMREG_TERMINALS, FUNCTIONS, SMALL, seed=0)

    assert len(result.candidates) == SMALL.generations + 1
    assert [symreg_fitness(tree) for tree in result.candidates] == result.generation_history


def test_a_run_is_reproducible_from_its_seed():
    first = evolve(symreg_fitness, SYMREG_TERMINALS, FUNCTIONS, SMALL, seed=3)
    second = evolve(symreg_fitness, SYMREG_TERMINALS, FUNCTIONS, SMALL, seed=3)

    assert first == second


def test_an_odd_population_cannot_be_split_into_pairs():
    with pytest.raises(ValueError):
        evolve(symreg_fitness, SYMREG_TERMINALS, FUNCTIONS,
               PairBreedingConfig(population_size=5), seed=0)
