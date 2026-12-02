"""Run an experiment: every (condition, seed) pair, in parallel.

    python -m experiments.run smoke                  # check the pipeline (seconds)
    python -m experiments.run layout_diversity       # the full study
    python -m experiments.run layout_diversity --runs 5 --workers 4

Results go to a new directory (default results/<experiment>-<timestamp>/):
  metadata.json  the experiment settings, git commit and library versions
  runs.jsonl     one JSON record per run, written as each run finishes, so
                 an interrupted experiment keeps the runs that completed

Each record stores the selected rule, so it can be tested later on new maps
(e.g. TSPLIB) without rerunning GP: GP.tree.from_json(record["rule"]).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from GP.tree import to_string
from tsp.baselines import nearest_neighbour_tour
from tsp.constructor import construct_tour
from tsp.gp import run_tsp_gp
from tsp.primitives import FUNCTIONS, tsp_terminals

from .configs import EXPERIMENTS, ExperimentConfig, test_maps, training_maps, validation_maps


def run_job(experiment: ExperimentConfig, condition_name: str, seed: int) -> dict:
    """Evolve one rule and measure it on every test map; return a JSON-ready record."""
    condition = experiment.condition(condition_name)
    training = [spec.build() for spec in training_maps(experiment, condition, seed)]
    validation = [spec.build() for spec in validation_maps(experiment)]

    result = run_tsp_gp(training, validation, seed=seed, config=experiment.gp)

    terminals = tsp_terminals()
    test_results = []
    for spec in test_maps(experiment):
        instance = spec.build()
        gp_tour = construct_tour(result.selected_rule, instance, terminals, FUNCTIONS)
        test_results.append({
            "layout": spec.layout,
            "n_cities": spec.n_cities,
            "seed": spec.seed,
            "gp_length": instance.tour_length(gp_tour),
            "nn_length": instance.tour_length(nearest_neighbour_tour(instance)),
        })

    return {
        "experiment": experiment.name,
        "condition": condition_name,
        "seed": seed,
        "rule": result.selected_rule,
        "rule_text": to_string(result.selected_rule),
        "training_fitness": result.best_training_fitness,
        "validation_fitness": result.validation_fitness,
        "generation_history": result.generation_history,
        "evaluations": result.evaluations,
        "runtime_seconds": result.runtime_seconds,
        "test": test_results,
    }


def _git_commit() -> str | None:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


def _metadata(experiment: ExperimentConfig) -> dict:
    return {
        "experiment": asdict(experiment),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def run_experiment(
    experiment: ExperimentConfig,
    out_dir: Path,
    workers: int | None = None,
    quiet: bool = False,
) -> Path:
    """Run every (condition, seed) pair and write the results to out_dir.

    out_dir must not exist yet, so earlier results are never overwritten.
    workers=None uses every CPU core; workers=1 runs in this process.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "metadata.json").write_text(json.dumps(_metadata(experiment), indent=2))

    jobs = [
        (condition.name, seed)
        for condition in experiment.conditions
        for seed in range(experiment.n_runs)
    ]

    with open(out_dir / "runs.jsonl", "w") as runs_file:
        def save(done: int, record: dict) -> None:
            runs_file.write(json.dumps(record) + "\n")
            runs_file.flush()
            if not quiet:
                print(
                    f"[{done}/{len(jobs)}] {record['condition']} seed {record['seed']}: "
                    f"validation {record['validation_fitness']:.4f}, "
                    f"{record['runtime_seconds']:.0f}s"
                )

        if workers == 1:
            for done, (condition_name, seed) in enumerate(jobs, start=1):
                save(done, run_job(experiment, condition_name, seed))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_job, experiment, c, s) for c, s in jobs]
                for done, future in enumerate(as_completed(futures), start=1):
                    save(done, future.result())

    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--runs", type=int, help="override the number of seeded runs")
    parser.add_argument("--workers", type=int, help="worker processes (default: all cores)")
    parser.add_argument("--out", type=Path, help="results directory (must not exist)")
    args = parser.parse_args(argv)

    experiment = EXPERIMENTS[args.experiment]
    if args.runs is not None:
        experiment = replace(experiment, n_runs=args.runs)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or Path("results") / f"{experiment.name}-{timestamp}"

    run_experiment(experiment, out_dir, workers=args.workers)
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
