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


METHODS = ("gp", "random_search")


@dataclass(frozen=True)
class Condition:
    """One experimental condition: the layout of each training map, the search
    method, and (optionally) GP settings that override the experiment's."""

    name: str
    training_layouts: tuple[str, ...]
    method: str = "gp"
    gp: TSPGPConfig | None = None  # None: use the experiment's gp settings
    budget: int | None = None      # distinct trees evaluated, for random_search

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {self.method!r}")
        if self.method == "random_search" and (self.budget is None or self.budget < 1):
            raise ValueError("random_search needs a positive budget")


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
    reference: str | None = None  # condition the others are compared against

    def __post_init__(self):
        names = [condition.name for condition in self.conditions]
        if len(set(names)) != len(names):
            raise ValueError("condition names must be unique")
        if self.reference is not None and self.reference not in names:
            raise ValueError(f"reference {self.reference!r} is not one of {names}")

    def condition(self, name: str) -> Condition:
        for condition in self.conditions:
            if condition.name == name:
                return condition
        raise ValueError(f"experiment {self.name!r} has no condition {name!r}")


def gp_config(experiment: ExperimentConfig, condition: Condition) -> TSPGPConfig:
    """The GP settings a condition runs with."""
    return condition.gp if condition.gp is not None else experiment.gp


def estimated_evaluations(experiment: ExperimentConfig, condition: Condition) -> int:
    """Rough cost of one run, in fitness evaluations, for scheduling."""
    if condition.method == "random_search":
        return condition.budget
    config = gp_config(experiment, condition)
    return config.population_size * (config.generations + 1)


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

# Baseline, sensitivity and ablation, all on condition A's training maps. Each
# variant changes one setting from the default; gp_default reproduces
# condition A of LAYOUT_DIVERSITY exactly (same maps, settings and seeds).
UNIFORM_ONLY = ("uniform",) * 10
DEFAULT_GP = TSPGPConfig()
# Mean number of training evaluations of condition A's 30 GP runs in
# results/layout_diversity-993d1b8, so random search gets the same budget.
RANDOM_SEARCH_BUDGET = 14_480

GP_STUDY = ExperimentConfig(
    name="gp_study",
    conditions=(
        Condition("gp_default", UNIFORM_ONLY),
        Condition("random_search", UNIFORM_ONLY, method="random_search",
                  budget=RANDOM_SEARCH_BUDGET),
        Condition("population_100", UNIFORM_ONLY, gp=replace(DEFAULT_GP, population_size=100)),
        Condition("population_400", UNIFORM_ONLY, gp=replace(DEFAULT_GP, population_size=400)),
        Condition("mutation_0.1", UNIFORM_ONLY, gp=replace(DEFAULT_GP, mutation_rate=0.1)),
        Condition("max_depth_17", UNIFORM_ONLY, gp=replace(DEFAULT_GP, max_depth=17)),
        Condition("fitness_mean_length", UNIFORM_ONLY,
                  gp=replace(DEFAULT_GP, fitness="mean_length")),
    ),
    reference="gp_default",
)

# The GP study's pipeline in seconds: tiny GP and a small random-search budget.
GP_STUDY_SMOKE = replace(
    GP_STUDY,
    name="gp_study_smoke",
    n_runs=2,
    test_sizes=(50,),
    test_maps_per_cell=2,
    conditions=tuple(
        replace(c, gp=replace(c.gp or DEFAULT_GP, population_size=10, generations=2),
                budget=30 if c.budget else None)
        for c in GP_STUDY.conditions
    ),
)

EXPERIMENTS = {
    experiment.name: experiment
    for experiment in (LAYOUT_DIVERSITY, SMOKE, GP_STUDY, GP_STUDY_SMOKE)
}
