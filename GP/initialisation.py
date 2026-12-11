import random

from .gp_config import DEFAULT_CONFIG, TreeSettings
from .primitives import FUNCTIONS


def random_tree(depth, method, terminals, functions=FUNCTIONS,
                terminal_prob=DEFAULT_CONFIG.terminal_prob, rng=random):
    """Generate a random expression tree using the 'full' or 'grow' method. """

    if depth == 0 or (
        method == 'grow'
        and rng.random() < terminal_prob
    ):
        return rng.choice(terminals)

    op = rng.choice(list(functions))
    arity = functions[op][1]

    return (
        op,
        *(random_tree(depth - 1, method, terminals, functions, terminal_prob, rng)
          for _ in range(arity))
    )


def ramped_half_and_half(terminals, functions=FUNCTIONS,
                         config: TreeSettings = DEFAULT_CONFIG, rng=random):
    """Generate the initial population using full and grow methods """

    depths = range(config.min_init_depth, config.max_init_depth + 1)
    combos = [(d, m) for d in depths for m in ('full', 'grow')]

    population = []
    for i in range(config.population_size):
        depth, method = combos[i % len(combos)]
        population.append(random_tree(depth, method, terminals, functions,
                                      config.terminal_prob, rng))

    return population
