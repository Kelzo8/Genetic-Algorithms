"""Shared test helpers."""

from dataclasses import replace

from experiments.configs import SMOKE
from GP.primitives import FUNCTIONS
from tsp.gp import TSPGPConfig

TERMINALS = ['x', 'y', 1, 2]


def is_valid_tree(tree, terminals=TERMINALS, functions=FUNCTIONS):
    """True if every function node has a known op with the right number of
    children, and every leaf is one of the allowed terminals."""
    if isinstance(tree, tuple):
        op, *args = tree
        return (op in functions
                and len(args) == functions[op][1]
                and all(is_valid_tree(a, terminals, functions) for a in args))
    return tree in terminals


# An experiment small enough to run for real inside a test (well under a second).
TINY_EXPERIMENT = replace(
    SMOKE,
    name="tiny",
    n_runs=2,
    training_sizes=(8, 12),
    validation_layouts=("uniform", "clustered"),
    validation_sizes=(8, 12),
    test_sizes=(15,),
    test_maps_per_cell=1,
    gp=TSPGPConfig(population_size=4, generations=1),
)
