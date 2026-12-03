"""Reading a results directory written by run.py, and writing CSV tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def load_runs(results_dir: Path) -> list[dict]:
    with open(Path(results_dir) / "runs.jsonl") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_metadata(results_dir: Path) -> dict:
    path = Path(results_dir) / "metadata.json"
    return json.loads(path.read_text()) if path.exists() else {}


def condition_order(results_dir: Path, records) -> list[str]:
    """Conditions in the order the experiment defines them, if known."""
    present = {record["condition"] for record in records}
    experiment = read_metadata(results_dir).get("experiment")
    if experiment is not None:
        return [c["name"] for c in experiment["conditions"] if c["name"] in present]
    return sorted(present)


def load_experiment(results_dir: Path) -> tuple[list[dict], list[str], dict]:
    """The run records, the conditions present (in experiment order) and the
    experiment definition from metadata.json ({} if there is none)."""
    records = load_runs(results_dir)
    if not records:
        raise ValueError(f"no runs recorded in {Path(results_dir) / 'runs.jsonl'}")
    experiment = read_metadata(results_dir).get("experiment", {})
    return records, condition_order(results_dir, records), experiment


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
