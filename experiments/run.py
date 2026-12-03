"""Run an experiment: every (condition, seed) pair, in parallel.

    python -m experiments.run smoke                  # check the pipeline (seconds)
    python -m experiments.run layout_diversity       # the full study
    python -m experiments.run layout_diversity --runs 5 --workers 4
    python -m experiments.run gp_study --resume results/gp_study-...  # after an interruption
    python -m experiments.run gp_study --seeds 0-14   # one machine's half; see merge.py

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
from tsp.random_search import run_tsp_random_search

from .configs import (
    EXPERIMENTS,
    ExperimentConfig,
    estimated_evaluations,
    gp_config,
    test_maps,
    training_maps,
    validation_maps,
)


def run_job(experiment: ExperimentConfig, condition_name: str, seed: int) -> dict:
    """Evolve one rule and measure it on every test map; return a JSON-ready record."""
    condition = experiment.condition(condition_name)
    config = gp_config(experiment, condition)
    training = [spec.build() for spec in training_maps(experiment, condition, seed)]
    validation = [spec.build() for spec in validation_maps(experiment)]

    if condition.method == "random_search":
        result = run_tsp_random_search(training, validation, seed=seed,
                                       budget=condition.budget, config=config)
    else:
        result = run_tsp_gp(training, validation, seed=seed, config=config)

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
        "method": condition.method,
        "config": asdict(config),
        "seed": seed,
        "rule": result.selected_rule,
        "rule_text": to_string(result.selected_rule),
        "training_fitness": result.best_training_fitness,
        "validation_fitness": result.validation_fitness,
        "generation_history": result.generation_history,
        "evaluations": result.evaluations,
        "evaluations_history": result.evaluations_history,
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


def _metadata(experiment: ExperimentConfig, seeds: list[int]) -> dict:
    return {
        "experiment": asdict(experiment),
        "seeds": seeds,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),   # processor type and OS, not the computer's name
        "platform": platform.platform(),
    }


def parse_seeds(text: str) -> list[int]:
    """Seeds from the command line: "15-29" (inclusive), "0,2,4" or "7"."""
    if "-" in text:
        first, last = (int(part) for part in text.split("-"))
        return list(range(first, last + 1))
    return [int(part) for part in text.split(",")]


def _finished_runs(runs_path: Path) -> list[str]:
    """Complete record lines in runs.jsonl; a line cut off mid-write is dropped."""
    lines = []
    for line in runs_path.read_text().splitlines():
        try:
            json.loads(line)
        except json.JSONDecodeError:
            continue
        lines.append(line)
    return lines


def _prepare_resume(experiment: ExperimentConfig, out_dir: Path) -> tuple[set, list[int]]:
    """Check out_dir holds this experiment; return the (condition, seed) pairs
    done and the seeds this directory is responsible for."""
    metadata_path = out_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["experiment"] != json.loads(json.dumps(asdict(experiment))):
        raise ValueError(f"{out_dir} holds results of a different experiment definition")
    metadata.setdefault("resumed_at", []).append(datetime.now().isoformat(timespec="seconds"))
    metadata_path.write_text(json.dumps(metadata, indent=2))

    runs_path = out_dir / "runs.jsonl"
    lines = _finished_runs(runs_path) if runs_path.exists() else []
    runs_path.write_text("".join(line + "\n" for line in lines))
    done = {(r["condition"], r["seed"]) for r in map(json.loads, lines)}
    return done, metadata.get("seeds", list(range(experiment.n_runs)))


def run_experiment(
    experiment: ExperimentConfig,
    out_dir: Path,
    workers: int | None = None,
    quiet: bool = False,
    resume: bool = False,
    seeds: list[int] | None = None,
) -> Path:
    """Run every (condition, seed) pair and write the results to out_dir.

    seeds: run only these seeds (default: all), e.g. to split an experiment
    across machines; merge.py combines the parts.
    out_dir must not exist yet, so earlier results are never overwritten,
    unless resume=True: then out_dir must hold this same experiment, and only
    its seeds' runs not yet recorded are run and appended.
    workers=None uses every CPU core; workers=1 runs in this process.
    """
    out_dir = Path(out_dir)
    if resume:
        done, seeds = _prepare_resume(experiment, out_dir)
    else:
        seeds = list(range(experiment.n_runs)) if seeds is None else list(seeds)
        if len(set(seeds)) != len(seeds) or not all(0 <= s < experiment.n_runs for s in seeds):
            raise ValueError(f"seeds must be distinct and between 0 and {experiment.n_runs - 1}")
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "metadata.json").write_text(
            json.dumps(_metadata(experiment, seeds), indent=2))
        done = set()

    # Costliest conditions first, so long runs do not start last and leave
    # cores idle at the end (the sort is stable: condition order otherwise).
    by_cost = sorted(experiment.conditions,
                     key=lambda c: estimated_evaluations(experiment, c), reverse=True)
    jobs = [
        (condition.name, seed)
        for condition in by_cost
        for seed in seeds
        if (condition.name, seed) not in done
    ]

    with open(out_dir / "runs.jsonl", "a") as runs_file:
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
    parser.add_argument("--resume", type=Path, metavar="DIR",
                        help="finish an interrupted run of this experiment in DIR")
    parser.add_argument("--seeds", type=parse_seeds, metavar="SEEDS",
                        help='run only these seeds, e.g. "0-14" (default: all)')
    args = parser.parse_args(argv)

    experiment = EXPERIMENTS[args.experiment]
    if args.runs is not None:
        experiment = replace(experiment, n_runs=args.runs)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.resume or args.out or Path("results") / f"{experiment.name}-{timestamp}"

    run_experiment(experiment, out_dir, workers=args.workers,
                   resume=args.resume is not None, seeds=args.seeds)
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
