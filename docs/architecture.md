# Architecture

The diagrams are in `docs/diagrams/`: a PNG of each, and its Mermaid source
(`.mmd`). To re-render one after editing its source:

```bash
npx -p @mermaid-js/mermaid-cli mmdc -i docs/diagrams/<name>.mmd -o docs/diagrams/<name>.png -b white -s 3
```

## 1. Module and component structure

The code is split into components that each do one job. The GP engine knows
nothing about the TSP, so `symreg/` reuses it as a sanity check. Arrows point
from a component to the components it uses; the main dependencies are shown.

![Module and component structure](diagrams/module_structure.png)

| Component | Files | Job |
|---|---|---|
| Experiment runner | `experiments/run.py`, `configs.py` | Defines the conditions, maps and seeds; runs every condition and seed in parallel |
| Analysis | `experiments/analyse.py`, `tsplib_eval.py`, `stats.py`, `plots.py`, `results.py` | Summary tables, statistical tests (Mann-Whitney U, Holm, A12), figures, TSPLIB evaluation |
| Search | `tsp/gp.py`, `random_search.py` | The GP loop and survivor rule, choice of the final rule on validation maps; random-search baseline |
| Rule evaluation | `tsp/fitness.py`, `constructor.py`, `features.py`, `primitives.py` | Builds a tour from a rule using D_cn, D_in, D_c; fitness = mean GP / nearest-neighbour tour length |
| Baselines | `tsp/baselines.py` | Nearest neighbour and nearest insertion |
| TSP maps | `tsp/instance.py`, `datasets.py`, `tsplib.py` | Map representation; uniform and clustered generated maps; TSPLIB reader |
| GP engine | `GP/` | Tree representation and evaluation, ramped half-and-half, subtree mutation, tournament selection |
| Sanity check | `symreg/` | Symbolic regression with the same GP engine |

## 2. Flow of the algorithm

One run of condition A or B with seed `s`, using the default settings
(population 200, 100 generations). The training fitness is the mean ratio of
the rule's tour length to nearest neighbour's on the training maps, so lower is
better. Each distinct rule is scored only once.

![Flow of one GP run](diagrams/algorithm_flow.png)

### Scoring a rule: tour construction

A rule is a priority function, not a tour. To score it, `constructor.py`
builds a tour on each map and `fitness.py` compares that tour's length with
nearest neighbour's.

![Scoring a rule: tour construction](diagrams/tour_construction.png)
