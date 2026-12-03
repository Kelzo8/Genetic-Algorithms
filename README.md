# Genetic-Algorithms

## Exercises

Early standalone exercises live in `exercises/`. They don't use the GP engine.

```bash
python exercises/onemax_ga.py               # GA on OneMax
python exercises/symbolic_regression_gp.py  # first standalone GP (symbolic regression)
```

OneMax's default settings are in `exercises/config.example.py`. To use local
settings, copy it to `exercises/config.py` and edit that file; it is ignored by Git.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Genetic programming

The GP engine lives in the `GP/` package; each problem is a separate package
that supplies its own terminals and fitness function. Run everything from the
repository root:

```bash
python -m symreg.main     # symbolic regression sanity check (seed in GP/gp_config.py)
python -m pytest          # unit tests
```

## TSP experiments

Experiments are defined in `experiments/configs.py` and run with
`experiments/run.py`, one process per CPU core:

```bash
python -m experiments.run smoke             # whole pipeline in about a second
python -m experiments.run layout_diversity  # 30 runs × 2 conditions, about 1 hour on 8 cores
python -m experiments.run gp_study_smoke    # the GP study's pipeline in seconds
python -m experiments.run gp_study          # 30 runs × 7 conditions, about 2.5 hours on 8 cores
python -m experiments.run layout_diversity --runs 5 --workers 4
python -m experiments.run gp_study --resume results/gp_study-<timestamp>  # after an interruption
```

The experiments (all defined in `experiments/configs.py`):

- `layout_diversity`: the main question. Condition A trains on 10 uniform
  maps, condition B on 5 uniform + 5 clustered; both are tested on unseen
  uniform and clustered maps of 50, 100 and 200 cities.
- `gp_study`: GP against random search with the same evaluation budget
  (14,480 distinct trees, the mean used by condition A's GP runs), a
  sensitivity study (population 100 / 400, mutation rate 0.1, maximum depth
  17) and an ablation (training on raw mean tour length, Gil-Gala et al.'s
  original fitness, instead of the NN-normalised ratio). All conditions train
  on condition A's maps and are compared with `gp_default`, which is the same
  as condition A.

### Results

Committed in `results/` with their tables and figures (30 runs per condition;
lengths are GP / nearest-neighbour, lower is better).

- [`layout_diversity-993d1b8`](results/layout_diversity-993d1b8): both
  conditions beat nearest neighbour on every test group. Adding clustered
  training maps (B) helps significantly only on clustered 50-city maps
  (Holm p = 0.007, A12 = 0.75). Median TSPLIB gap to optimal: A 18.5%,
  B 16.8% (nearest neighbour 25.7%, nearest insertion 18.6%).
- [`gp_study`](results/gp_study) (seeds 0-14 and 15-29 run on two machines,
  then merged): GP reaches a better training fitness than random search with
  the same budget (median 0.897 vs 0.926) and is significantly better on TSPLIB
  (median gap 18.5% vs 19.6%, Holm p = 0.036, A12 = 0.28), but not on the
  generated test maps after Holm correction. No sensitivity or ablation
  setting differs significantly from the default; population 100 matches it
  at half the evaluations.

To add or change a configuration, edit `experiments/configs.py`: each
`Condition` can set its own `TSPGPConfig` (population, generations, mutation
rate, depth limits, fitness) or use `method="random_search"` with a `budget`.

### Splitting a run across two machines

Each run depends only on its seed, so an experiment can be split by seed.
Both machines must be on the same commit with `requirements.txt` installed:

```bash
python -m experiments.run gp_study --seeds 0-14  --out results/gp_study-seeds-0-14    # machine 1
python -m experiments.run gp_study --seeds 15-29 --out results/gp_study-seeds-15-29   # machine 2
python -m experiments.merge results/gp_study results/gp_study-seeds-0-14 results/gp_study-seeds-15-29
```

`merge` refuses parts from different experiment definitions or commits, and
checks every run is present exactly once. Analyse the merged directory as
usual. Runs on different processors can differ in the last digits of
floating-point results; the merged `metadata.json` records which machine type
ran which seeds.

### Reproducing our results

Every run is reproducible from its seed. Run `r` of every condition uses
seed `r` (0-29) for GP and its training maps; validation and test maps have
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

This prints summary and comparison tables and writes `summary.csv`,
`comparison.csv`, `baselines.csv` (each condition against nearest insertion),
`convergence.png` and `test_ratios.png` into that directory.
The comparison uses a Wilcoxon rank-sum test with Holm correction across the
test groups, and the Vargha–Delaney A12 effect size.

To test an experiment's saved rules on TSPLIB instances (12 instances,
51-280 cities, in `tsp/data/tsplib/`; about ten seconds, no GP rerun):

```bash
python -m experiments.tsplib_eval results/<experiment>-<timestamp>
```

Each rule builds its tour on the instance fitted to the 0-100 training square
(shape unchanged); tours are measured with TSPLIB's rounded distances on the
original coordinates, so gaps to the published optima are exact. This writes
`tsplib_runs.csv`, `tsplib_summary.csv`, `tsplib_comparison.csv` and
`tsplib_gaps.png`.
