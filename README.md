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
python -m experiments.run layout_diversity  # 30 runs × 2 conditions, ~30-35 min on 8 cores
python -m experiments.run layout_diversity --runs 5 --workers 4
```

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
