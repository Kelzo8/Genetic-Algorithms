"""What each experiment is: its conditions, maps, seeds and GP settings.

Pure data and pure functions only. run.py executes these definitions.

Seeds: every map is generated from its own seed, chosen so the training,
validation and test sets can never share a map:
  training map i of run s:  1_000_000 + 1000 * s + i
  validation map i:         2_000_000 + i
  test map i:               3_000_000 + i
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from tsp.datasets import generate_map
from tsp.gp import TSPGPConfig
from tsp.instance import TSPInstance

TRAINING_SEED_BASE = 1_000_000
VALIDATION_SEED_BASE = 2_000_000
TEST_SEED_BASE = 3_000_000
MAX_RUN_SEED = 999  # keeps training seeds below VALIDATION_SEED_BASE


@dataclass(frozen=True)
class MapSpec:
    """A recipe for one map; build() always returns the same map."""

    layout: str
    n_cities: int
    seed: int

    def build(self) -> TSPInstance:
        return generate_map(self.layout, self.n_cities, self.seed)


@dataclass(frozen=True)
class Condition:
    """One experimental condition: the layout of each training map."""

    name: str
    training_layouts: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    conditions: tuple[Condition, ...]
    n_runs: int = 30
    training_sizes: tuple[int, int] = (20, 50)  # inclusive city-count range
    validation_layouts: tuple[str, ...] = ("uniform",) * 5 + ("clustered",) * 5
    validation_sizes: tuple[int, int] = (20, 50)
    test_layouts: tuple[str, ...] = ("uniform", "clustered")
    test_sizes: tuple[int, ...] = (50, 100, 200)
    test_maps_per_cell: int = 10  # maps for each (layout, size) pair
    gp: TSPGPConfig = field(default_factory=TSPGPConfig)

    def condition(self, name: str) -> Condition:
        for condition in self.conditions:
            if condition.name == name:
                return condition
        raise ValueError(f"experiment {self.name!r} has no condition {name!r}")


def _sizes(size_range: tuple[int, int], count: int, seed: int) -> list[int]:
    low, high = size_range
    return np.random.default_rng(seed).integers(low, high + 1, size=count).tolist()


def training_maps(
    experiment: ExperimentConfig, condition: Condition, run_seed: int
) -> list[MapSpec]:
    """Training maps for one run.

    City counts come from the run seed alone, and map i always has the same
    seed, so conditions with the same number of maps are paired: they differ
    only in the layout of each map.
    """
    if not 0 <= run_seed <= MAX_RUN_SEED:
        raise ValueError(f"run_seed must be between 0 and {MAX_RUN_SEED}")
    layouts = condition.training_layouts
    sizes = _sizes(experiment.training_sizes, len(layouts), run_seed)
    return [
        MapSpec(layout, n_cities, TRAINING_SEED_BASE + 1000 * run_seed + i)
        for i, (layout, n_cities) in enumerate(zip(layouts, sizes))
    ]


def validation_maps(experiment: ExperimentConfig) -> list[MapSpec]:
    """Validation maps, shared by every run and condition."""
    layouts = experiment.validation_layouts
    sizes = _sizes(experiment.validation_sizes, len(layouts), VALIDATION_SEED_BASE)
    return [
        MapSpec(layout, n_cities, VALIDATION_SEED_BASE + i)
        for i, (layout, n_cities) in enumerate(zip(layouts, sizes))
    ]


def test_maps(experiment: ExperimentConfig) -> list[MapSpec]:
    """Unseen test maps: test_maps_per_cell maps per (layout, size) pair."""
    cells = [
        (layout, n_cities)
        for layout in experiment.test_layouts
        for n_cities in experiment.test_sizes
        for _ in range(experiment.test_maps_per_cell)
    ]
    return [
        MapSpec(layout, n_cities, TEST_SEED_BASE + i)
        for i, (layout, n_cities) in enumerate(cells)
    ]


test_maps.__test__ = False  # tell pytest this is not a test


# Journal.md, 23/11/26: condition A trains on 10 uniform maps; condition B on
# 5 uniform + 5 clustered. Everything else is shared.
LAYOUT_DIVERSITY = ExperimentConfig(
    name="layout_diversity",
    conditions=(
        Condition("A_uniform_only", ("uniform",) * 10),
        Condition("B_mixed", ("uniform",) * 5 + ("clustered",) * 5),
    ),
)

# A few seconds end to end: checks the whole pipeline before a long run.
SMOKE = replace(
    LAYOUT_DIVERSITY,
    name="smoke",
    n_runs=2,
    test_sizes=(50,),
    test_maps_per_cell=2,
    gp=TSPGPConfig(population_size=10, generations=2),
)

EXPERIMENTS = {experiment.name: experiment for experiment in (LAYOUT_DIVERSITY, SMOKE)}
