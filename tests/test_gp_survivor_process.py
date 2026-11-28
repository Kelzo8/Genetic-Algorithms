import random

from tsp import gp
from tsp.gp import TSPGPConfig


def test_crossover_precedes_independent_mutation_and_survivor_selection(monkeypatch):
    events = []

    def crossover(parent1, parent2, config, rng):
        events.append(("crossover", parent1, parent2))
        return "child_a", "child_b"

    def mutation(child, terminal_set, functions, config, rng):
        events.append(("mutation", child))
        return child + "_mutated"

    def tournament(population, fitnesses, tournament_size, rng):
        events.append(
            ("tournament", list(population), list(fitnesses), tournament_size)
        )
        return population[1]

    monkeypatch.setattr(gp, "one_point_crossover", crossover)
    monkeypatch.setattr(gp, "subtree_mutation", mutation)
    monkeypatch.setattr(gp, "tournament_selection", tournament)
    scores = {
        "parent_a": 5.0,
        "parent_b": 6.0,
        "child_a_mutated": 1.0,
        "child_b_mutated": 2.0,
    }
    config = TSPGPConfig(mutation_rate=1.0)

    survivors = gp.breed_pair(
        "parent_a", "parent_b", scores.__getitem__, [], {}, config, random.Random(1)
    )

    assert [event[0] for event in events] == [
        "crossover", "mutation", "mutation", "tournament"
    ]
    assert survivors[0] == "child_a_mutated"
    assert survivors[1] == "parent_b"
    assert events[-1][1] == ["parent_a", "parent_b", "child_b_mutated"]
    assert events[-1][2] == [5.0, 6.0, 2.0]
    assert events[-1][3] == 2
