"""Each command in the README runs end to end, through its main() function,
on the smoke experiment."""

import pytest

from experiments import analyse, animate, run, tsplib_eval
from experiments.configs import SMOKE


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("command_line") / "smoke"
    run.main(["smoke", "--out", str(out_dir), "--workers", "1"])
    return out_dir


def test_run_writes_one_record_per_condition_and_seed(smoke_results):
    records = (smoke_results / "runs.jsonl").read_text().splitlines()

    assert len(records) == len(SMOKE.conditions) * SMOKE.n_runs
    assert (smoke_results / "metadata.json").exists()


def test_analyse_writes_its_tables_and_figures(smoke_results):
    analyse.main([str(smoke_results)])

    for name in ("summary.csv", "comparison.csv", "baselines.csv",
                 "convergence.png", "test_ratios.png"):
        assert (smoke_results / name).exists(), name


def test_tsplib_eval_writes_its_tables_and_figure(smoke_results):
    tsplib_eval.main([str(smoke_results)])

    for name in ("tsplib_runs.csv", "tsplib_summary.csv", "tsplib_gaps.png"):
        assert (smoke_results / name).exists(), name


def test_animate_writes_a_video(smoke_results):
    animate.main([str(smoke_results), "gp-vs-nn", "--cities", str(SMOKE.test_sizes[0])])

    assert list(smoke_results.glob("*.mp4"))
