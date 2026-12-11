# Genetic-Algorithms

## Setup

Requires Python 3.13. Our results were produced with Python 3.13.3, and the exact library versions are pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Genetic programming

The GP engine lives in the `GP/` package. Each problem is a separate package
that supplies its own terminals and fitness function. See the
[architecture diagrams](docs/architecture.md) for how the components fit
together and the flow of one GP run. Run everything from the repository root:

```bash
python -m symreg.main     # symbolic regression example (seed in GP/gp_config.py)
python -m pytest          # unit tests
```

### Adding a new problem

The engine in `GP/` knows nothing about the TSP, so a new problem does not
touch `tsp/`. A problem needs only:

1. **Terminals**: the inputs and constants a tree can use, e.g. `['x', 1, 2]`.
2. **A function set**: use `GP.primitives.FUNCTIONS` (`+ - * / neg`) or define
   your own, as `tsp/primitives.py` does.
3. **A fitness function**: `fitness(tree) -> float`, lower is better. Evaluate
   the tree with `GP.tree.evaluate(tree, {"x": value}, functions)`. It must be
   deterministic, because each distinct tree is scored only once.

Then run either of the engine's two search loops:

```python
from GP import GPConfig, genetic_programming
from GP.pair_breeding import PairBreedingConfig, evolve
from GP.primitives import FUNCTIONS

# Generic loop: tournament selection, elitism, stops early at target_fitness.
result = genetic_programming(fitness, terminals, FUNCTIONS, GPConfig(seed=0))
print(result.best, result.best_fitness)

# Gil-Gala et al.'s pair breeding, as used for the TSP: not elitist, so it
# returns the best tree of every generation for you to choose from.
result = evolve(fitness, terminals, FUNCTIONS, PairBreedingConfig(), seed=0)
print(result.candidates[-1], result.generation_history[-1])
```

[`symreg/`](symreg/) is a complete example in under 70 lines:
`problem.py` holds the data and terminals, `fitness.py` the mean absolute
error, and `main.py` runs the generic loop. `tests/test_pair_breeding.py`
also solves it with pair breeding, and
`tests/test_problem_independence.py` checks that `GP/` and `symreg/` never
load TSP code.

## TSP experiments

Experiments are defined in `experiments/configs.py` and run with
`experiments/run.py`, one process per CPU core:

```bash
python -m experiments.demo                 # paired uniform/mixed live demo
python -m experiments.demo --generations 50 # show progress through a longer run
python -m experiments.demo --seed 7 --out /tmp/tsp-demo
python -m experiments.run smoke             # whole pipeline in about a second
python -m experiments.run layout_diversity  # 30 runs × 2 conditions, about 1 hour on 8 cores
python -m experiments.run gp_study_smoke    # the GP study's pipeline in seconds
python -m experiments.run gp_study          # 30 runs × 7 conditions, about 2.5 hours on 8 cores
python -m experiments.run layout_diversity --runs 5 --workers 4
python -m experiments.run gp_study --resume results/gp_study-<timestamp>  # after an interruption
```

The demo runs small, paired GP jobs for uniform-only and uniform-plus-clustered
training. Both use the same GP seed, validation maps, and display map. It prints
training progress, compares both final tours with nearest neighbour, and shows
the full study's 30-run comparison from the saved results. The live run is an
illustration, not evidence for the research conclusion. It saves
`tour_comparison.png`. Use the options to change the seed, population,
generations, or output directory. Pass the generation count as
`--generations 50`, not as a bare `50`.

The experiments (all defined in `experiments/configs.py`):

- `layout_diversity`: the main question. Condition A trains on 10 uniform
  maps, condition B on 5 uniform + 5 clustered. Both are tested on unseen
  uniform and clustered maps of 50, 100 and 200 cities.
- `gp_study`: GP against random search with the same evaluation budget
  (14,480 distinct trees, the mean used by condition A's GP runs), a
  sensitivity study (population 100 / 400, mutation rate 0.1, maximum depth
  17) and an ablation (training on raw mean tour length, Gil-Gala et al.'s
  original fitness, instead of the NN-normalised ratio). All conditions train
  on condition A's maps and are compared with `gp_default`, which is the same
  as condition A.

### Results

Committed in `results/` with their tables and figures (30 runs per condition,
lengths are GP / nearest-neighbour, lower is better).

See the [test and benchmark report](docs/benchmark_report.md) for the full
statistical analysis, interpretation, literature context, and limitations.
See [design and architecture](docs/architecture.md) for the module diagrams,
GP design, parameter choices, and documented changes from the earlier plan.

- [`layout_diversity-993d1b8`](results/layout_diversity-993d1b8): both
  conditions beat nearest neighbour on every test group. Adding clustered
  training maps (B) helps significantly only on clustered 50-city maps
  (Holm p = 0.007, A12 = 0.75). Median TSPLIB gap to optimal: A 18.5%,
  B 16.8% (nearest neighbour 25.7%, nearest insertion 18.6%).
- [`gp_study`](results/gp_study): GP reaches a better training fitness than random search with
  the same budget (median 0.897 vs 0.926) and is significantly better on TSPLIB
  (median gap 18.5% vs 19.6%, Holm p = 0.036, A12 = 0.28), but not on the
  generated test maps after Holm correction. No sensitivity or ablation
  setting differs significantly from the default. Population 100 matches it
  at half the evaluations.

To add or change a configuration, edit `experiments/configs.py`: each
`Condition` can set its own `TSPGPConfig` (population, generations, mutation
rate, depth limits, fitness) or use `method="random_search"` with a `budget`.

### Reproducing our results

Every run is reproducible from its seed. Run `r` of every condition uses
seed `r` (0-29) for GP and its training maps. Validation and test maps have
fixed seeds (see the top of `experiments/configs.py`). Each results
directory's `metadata.json` records the settings and the git commit that
produced it. To reproduce a results directory, check out that commit and run
the same experiment, then the analysis:

```bash
git checkout <commit from metadata.json>
python -m experiments.run layout_diversity
python -m experiments.analyse results/layout_diversity-<timestamp>
python -m experiments.tsplib_eval results/layout_diversity-<timestamp>
```

The records should match the committed `runs.jsonl` exactly, apart from
`runtime_seconds`.

Each experiment writes a new directory, `results/<experiment>-<timestamp>/`:
`metadata.json` (settings, git commit, library versions) and `runs.jsonl`
(one record per run: the selected rule, fitness history, and GP and
nearest-neighbour tour lengths on every test map). Commit your code before a
long run so the recorded commit identifies exactly what produced the results.

To analyse a results directory (this also works while the experiment is still running):

```bash
python -m experiments.analyse results/<experiment>-<timestamp>
```

This prints summary and comparison tables and writes `summary.csv`
(including the success rate: the share of runs whose rule gives shorter
tours than nearest neighbour),
`comparison.csv`, `baselines.csv` (each condition against nearest insertion),
`convergence.png` and `test_ratios.png` into that directory.
The comparison uses a Wilcoxon rank-sum test with Holm correction across the
test groups, and the Vargha–Delaney A12 effect size.

To test an experiment's saved rules on TSPLIB instances (12 instances,
51-280 cities, in `tsp/data/tsplib/`, about ten seconds, no GP rerun):

```bash
python -m experiments.tsplib_eval results/<experiment>-<timestamp>
```

Each rule builds its tour on the instance fitted to the 0-100 training square
(shape unchanged). Tours are measured with TSPLIB's rounded distances on the
original coordinates, so gaps to the published optima are exact. This writes
`tsplib_runs.csv`, `tsplib_summary.csv`, `tsplib_comparison.csv` and
`tsplib_gaps.png`.

### Tour animations

Two MP4 animations show saved rules building tours on the unseen generated
test maps, one city per frame (a few seconds each, no GP rerun):

```bash
python -m experiments.animate results/layout_diversity-993d1b8 gp-vs-nn    # one rule beside nearest neighbour
python -m experiments.animate results/layout_diversity-993d1b8 hypothesis  # A against B, uniform and clustered maps
```

`gp-vs-nn` shades each unvisited city by the rule's priority, so you can see
each decision. `hypothesis` shows nearest neighbour and both conditions' rules
on a uniform and a clustered map. Runs and maps are chosen by fixed rules, not
by eye: the median run of each condition, on the map whose result is closest
to the median. The videos illustrate the results; the statistical evidence is
in the benchmark report. Options: `--condition`, `--layout`, `--cities`,
`--fps`.

## AI declaration

We used AI tools to assist with parts of the code implementation, test creation and debugging. The tools provided suggestions and drafts, we reviewed and tested the material, changed or rejected suggestions that did not fit our requirements. We made the final design decisions using our own judgment, including the research question, GP approach, fitness adaptation, experimental setup, and interpretation of results.
