"""The experiment design: which maps each condition and run sees.

These tests state the design rules from Journal.md (23/11/26) as checks on
the maps produced, so a change to configs.py cannot silently break them.
"""

from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest

from experiments.configs import (
    GP_STUDY,
    LAYOUT_DIVERSITY,
    Condition,
    ExperimentConfig,
    estimated_evaluations,
    gp_config,
    test_maps as make_test_maps,
    training_maps,
    validation_maps,
)

UNIFORM_ONLY, MIXED = LAYOUT_DIVERSITY.conditions


def coordinates(specs):
    return [spec.build().coordinates for spec in specs]


def contains_map(maps, target):
    return any(m.shape == target.shape and np.array_equal(m, target) for m in maps)


def cities(maps):
    """Every city position in the maps, as hashable (x, y) pairs."""
    return {tuple(point) for m in maps for point in m}


def test_condition_a_trains_on_ten_uniform_maps():
    specs = training_maps(LAYOUT_DIVERSITY, UNIFORM_ONLY, run_seed=0)

    assert Counter(spec.layout for spec in specs) == {"uniform": 10}


def test_condition_b_trains_on_five_uniform_and_five_clustered_maps():
    specs = training_maps(LAYOUT_DIVERSITY, MIXED, run_seed=0)

    assert Counter(spec.layout for spec in specs) == {"uniform": 5, "clustered": 5}


def test_both_conditions_train_on_maps_of_the_same_sizes():
    sizes_a = [spec.n_cities for spec in training_maps(LAYOUT_DIVERSITY, UNIFORM_ONLY, 7)]
    sizes_b = [spec.n_cities for spec in training_maps(LAYOUT_DIVERSITY, MIXED, 7)]

    assert sorted(sizes_a) == sorted(sizes_b)


def test_every_uniform_training_map_in_condition_b_is_also_in_condition_a():
    maps_a = coordinates(training_maps(LAYOUT_DIVERSITY, UNIFORM_ONLY, 7))
    uniform_b = coordinates(
        spec for spec in training_maps(LAYOUT_DIVERSITY, MIXED, 7)
        if spec.layout == "uniform"
    )

    assert all(contains_map(maps_a, m) for m in uniform_b)


def test_training_map_sizes_lie_within_twenty_to_fifty_cities():
    sizes = [
        spec.n_cities
        for seed in range(LAYOUT_DIVERSITY.n_runs)
        for spec in training_maps(LAYOUT_DIVERSITY, MIXED, seed)
    ]

    assert min(sizes) >= 20
    assert max(sizes) <= 50


def test_training_maps_repeat_for_the_same_run_seed():
    first = coordinates(training_maps(LAYOUT_DIVERSITY, MIXED, 3))
    second = coordinates(training_maps(LAYOUT_DIVERSITY, MIXED, 3))

    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_training_maps_for_different_run_seeds_share_no_cities():
    first = cities(coordinates(training_maps(LAYOUT_DIVERSITY, MIXED, 3)))
    second = cities(coordinates(training_maps(LAYOUT_DIVERSITY, MIXED, 4)))

    assert first.isdisjoint(second)


def test_no_training_city_appears_in_validation_or_test_maps():
    held_out = cities(coordinates(validation_maps(LAYOUT_DIVERSITY)))
    held_out |= cities(coordinates(make_test_maps(LAYOUT_DIVERSITY)))
    training = cities(
        m
        for condition in LAYOUT_DIVERSITY.conditions
        for seed in range(LAYOUT_DIVERSITY.n_runs)
        for m in coordinates(training_maps(LAYOUT_DIVERSITY, condition, seed))
    )

    assert training.isdisjoint(held_out)


def test_validation_maps_are_the_same_for_every_run_and_condition():
    first = coordinates(validation_maps(LAYOUT_DIVERSITY))
    second = coordinates(validation_maps(LAYOUT_DIVERSITY))

    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_test_set_has_ten_maps_for_every_layout_and_size():
    specs = make_test_maps(LAYOUT_DIVERSITY)

    assert Counter((spec.layout, spec.n_cities) for spec in specs) == {
        (layout, size): 10
        for layout in ("uniform", "clustered")
        for size in (50, 100, 200)
    }


@pytest.mark.parametrize("run_seed", [-1, 1000])
def test_run_seeds_outside_the_supported_range_are_rejected(run_seed):
    with pytest.raises(ValueError):
        training_maps(LAYOUT_DIVERSITY, MIXED, run_seed)


# --- The GP study: baseline, sensitivity and ablation ---------------------

def test_every_gp_study_condition_trains_on_the_same_maps():
    first, *others = [
        coordinates(training_maps(GP_STUDY, condition, run_seed=5))
        for condition in GP_STUDY.conditions
    ]

    for maps in others:
        assert all(np.array_equal(a, b) for a, b in zip(first, maps, strict=True))


def test_gp_study_reference_matches_condition_a_of_the_main_experiment():
    reference = GP_STUDY.condition(GP_STUDY.reference)
    condition_a = LAYOUT_DIVERSITY.conditions[0]

    assert reference.training_layouts == condition_a.training_layouts
    assert gp_config(GP_STUDY, reference) == LAYOUT_DIVERSITY.gp


def test_each_gp_study_variant_changes_exactly_one_setting():
    default = asdict(gp_config(GP_STUDY, GP_STUDY.condition(GP_STUDY.reference)))
    variants = [c for c in GP_STUDY.conditions
                if c.method == "gp" and c.name != GP_STUDY.reference]

    for condition in variants:
        changed = {key for key, value in asdict(gp_config(GP_STUDY, condition)).items()
                   if default[key] != value}
        assert len(changed) == 1, (condition.name, changed)


def test_random_search_needs_a_budget():
    with pytest.raises(ValueError):
        Condition("rs", ("uniform",), method="random_search")


def test_unknown_methods_are_rejected():
    with pytest.raises(ValueError):
        Condition("hc", ("uniform",), method="hill_climber")


def test_the_reference_must_be_one_of_the_conditions():
    with pytest.raises(ValueError):
        ExperimentConfig(name="x", conditions=(Condition("a", ("uniform",)),),
                         reference="b")


def test_population_400_is_estimated_to_be_the_costliest_gp_study_condition():
    costs = {c.name: estimated_evaluations(GP_STUDY, c) for c in GP_STUDY.conditions}

    assert max(costs, key=costs.get) == "population_400"
    assert costs["population_100"] < costs["gp_default"] < costs["population_400"]
