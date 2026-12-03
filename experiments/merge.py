"""Merge the parts of an experiment that was split across machines.

    # machine 1                                      # machine 2
    python -m experiments.run gp_study --seeds 0-14  python -m experiments.run gp_study --seeds 15-29

    python -m experiments.merge results/gp_study results/gp_study-<A> results/gp_study-<B>

The parts must come from the same experiment definition and git commit, and
together must hold every (condition, seed) run exactly once. The merged
directory can then be analysed like any other. Its metadata.json lists which
seeds each part ran, and on what machine. (Runs on different machines can
differ in the last digits of floating-point results; each run is still
reproducible on the machine type that produced it.)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .analyse import load_runs, read_metadata

PART_DETAILS = ("seeds", "started_at", "python", "numpy", "machine", "platform")


def merge_results(out_dir: Path, parts: list[Path]) -> Path:
    """Check the parts belong together and write them to a new out_dir."""
    parts = [Path(part) for part in parts]
    metadata = [read_metadata(part) for part in parts]
    experiment, commit = metadata[0]["experiment"], metadata[0].get("git_commit")
    for part, meta in zip(parts, metadata):
        if meta["experiment"] != experiment:
            raise ValueError(f"{part} holds a different experiment definition")
        if meta.get("git_commit") != commit:
            raise ValueError(f"{part} was run from commit {meta.get('git_commit')}, "
                             f"not {commit}")

    records, source = [], {}
    for part in parts:
        for record in load_runs(part):
            key = (record["condition"], record["seed"])
            if key in source:
                raise ValueError(f"run {key} is recorded more than once "
                                 f"({source[key]} and {part})")
            source[key] = part
            records.append(record)

    expected = {(c["name"], seed) for c in experiment["conditions"]
                for seed in range(experiment["n_runs"])}
    missing = sorted(expected - source.keys())
    if missing:
        raise ValueError(f"{len(missing)} runs are missing, e.g. {missing[:3]}")

    order = {c["name"]: i for i, c in enumerate(experiment["conditions"])}
    records.sort(key=lambda r: (order[r["condition"]], r["seed"]))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out_dir / "metadata.json").write_text(json.dumps({
        "experiment": experiment,
        "git_commit": commit,
        "merged_at": datetime.now().isoformat(timespec="seconds"),
        "parts": [{"source": part.name, **{k: meta.get(k) for k in PART_DETAILS}}
                  for part, meta in zip(parts, metadata)],
    }, indent=2))
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="merged results directory (must not exist)")
    parser.add_argument("parts", type=Path, nargs="+", help="results directories to merge")
    args = parser.parse_args(argv)
    out_dir = merge_results(args.out_dir, args.parts)
    print(f"Merged {len(args.parts)} parts into {out_dir}")


if __name__ == "__main__":
    main()
