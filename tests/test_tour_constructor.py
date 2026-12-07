import numpy as np

from tsp.constructor import construct_tour
from tsp.instance import TSPInstance
from tsp.primitives import FUNCTIONS


TERMINALS = ["D_cn", "D_in", "D_c"]
INSTANCE = TSPInstance([[0, 0], [3, 0], [3, 4], [0, 4]])


def test_gp_constructor_selects_highest_priority_and_returns_closed_tour():
    tour = construct_tour("D_cn", INSTANCE, TERMINALS, FUNCTIONS)

    assert tour[1] == 2
    assert tour[0] == tour[-1] == 0
    assert sorted(tour[:-1]) == list(range(INSTANCE.n_cities))


def test_gp_constructor_supports_one_city_instances():
    one_city = TSPInstance(np.array([[2.0, 5.0]]))
    assert construct_tour(0.5, one_city, TERMINALS, FUNCTIONS) == [0, 0]


# --- Step-by-step trace (used to animate a rule's decisions) -----------------

from tsp.constructor import construction_steps  # noqa: E402
from tsp.datasets import generate_map  # noqa: E402

RULE = ("-", ("square", "D_c"), "D_cn")


def test_each_step_moves_to_the_candidate_with_the_highest_priority():
    for step in construction_steps(RULE, generate_map("clustered", 20, 7), TERMINALS, FUNCTIONS):
        assert step.selected == step.candidates[np.argmax(step.priorities)]
        assert step.current not in step.candidates


def test_the_steps_trace_exactly_the_tour_the_constructor_builds():
    instance = generate_map("uniform", 25, 3)

    steps = list(construction_steps(RULE, instance, TERMINALS, FUNCTIONS))

    traced = [steps[0].current, *(step.selected for step in steps), steps[0].current]
    assert traced == construct_tour(RULE, instance, TERMINALS, FUNCTIONS)
