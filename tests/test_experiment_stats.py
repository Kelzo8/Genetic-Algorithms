"""Statistics shared by the analyses, checked against values worked out by hand."""

import math

import pytest

from experiments.stats import (
    a12_magnitude,
    comparison_pairs,
    describe,
    holm,
    rank_sum,
    vargha_delaney_a12,
    with_holm,
)


# --- Vargha-Delaney A12 -------------------------------------------------

def test_a12_is_one_half_for_identical_samples():
    assert vargha_delaney_a12([1, 2, 3], [1, 2, 3]) == 0.5


def test_a12_is_one_when_every_first_value_is_larger():
    assert vargha_delaney_a12([5, 6], [1, 2, 3]) == 1.0


def test_a12_counts_ties_as_half():
    # 3>1, 3>2, 3=3, 4>1, 4>2, 4>3  ->  5.5 of 6 comparisons
    assert math.isclose(vargha_delaney_a12([3, 4], [1, 2, 3]), 5.5 / 6)


@pytest.mark.parametrize(
    "a12, label",
    [(0.5, "negligible"), (0.53, "negligible"), (0.6, "small"),
     (0.4, "small"), (0.62, "small"), (0.38, "small"), (0.66, "medium"),
     (0.68, "medium"), (0.75, "large"), (0.2, "large")],
)
def test_a12_magnitude_uses_vargha_delaney_thresholds(a12, label):
    assert a12_magnitude(a12) == label


# --- Holm correction ----------------------------------------------------

def test_holm_adjusts_p_values_and_keeps_their_order():
    adjusted = holm([0.01, 0.04, 0.03])

    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_never_reports_a_p_value_above_one():
    assert holm([0.5, 0.6]) == [1.0, 1.0]


# --- Descriptive statistics ---------------------------------------------

def test_describe_reports_best_worst_mean_median_and_sample_std():
    stats = describe([3.0, 1.0, 2.0])

    assert stats == {"n": 3, "best": 1.0, "worst": 3.0,
                     "mean": 2.0, "median": 2.0, "std": 1.0}


def test_describe_reports_no_spread_for_a_single_run():
    assert math.isnan(describe([2.0])["std"])


# --- Comparing two samples ------------------------------------------------

def test_rank_sum_detects_samples_that_never_overlap():
    result = rank_sum([10, 11, 12, 13, 14, 15], [1, 2, 3, 4, 5, 6])

    assert result["a12"] == 1.0
    assert result["p"] < 0.01


def test_with_holm_corrects_across_the_rows_and_labels_each_effect():
    rows = with_holm([{"p": 0.01, "a12": 0.9}, {"p": 0.04, "a12": 0.52}])

    assert [row["p_holm"] for row in rows] == pytest.approx([0.02, 0.04])
    assert [row["magnitude"] for row in rows] == ["large", "negligible"]


# --- Which conditions to compare ------------------------------------------

def test_conditions_are_compared_with_the_reference_when_one_is_set():
    assert comparison_pairs(["ref", "a", "b"], "ref") == [("ref", "a"), ("ref", "b")]


def test_every_pair_is_compared_when_there_is_no_reference():
    assert comparison_pairs(["x", "a", "b"], None) == [("x", "a"), ("x", "b"), ("a", "b")]
