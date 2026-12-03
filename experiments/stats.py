"""Statistics shared by the analyses: descriptive statistics and comparisons.

Two conditions are compared with the Wilcoxon rank-sum test (computed as the
equivalent Mann-Whitney U test, two-sided), Holm-corrected across the groups
of one comparison, with the Vargha-Delaney A12 effect size.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import mannwhitneyu


def vargha_delaney_a12(x, y) -> float:
    """Probability that a value from x is larger than one from y (ties count half)."""
    x = np.asarray(x, dtype=float)[:, None]
    y = np.asarray(y, dtype=float)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def a12_magnitude(a12: float) -> str:
    """Vargha & Delaney's labels: distance from 0.5 of 0.06, 0.14 and 0.21."""
    distance = abs(a12 - 0.5)
    if distance < 0.06:
        return "negligible"
    if distance < 0.14:
        return "small"
    if distance < 0.21:
        return "medium"
    return "large"


def holm(p_values) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def describe(values) -> dict:
    """Best (lowest), worst, mean, median and sample standard deviation."""
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "best": float(values.min()),
        "worst": float(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=1)) if values.size > 1 else math.nan,
    }


def rank_sum(x, y) -> dict:
    """Two-sided rank-sum p-value and A12 (the probability x is larger)."""
    return {"p": float(mannwhitneyu(x, y, alternative="two-sided").pvalue),
            "a12": vargha_delaney_a12(x, y)}


def with_holm(rows: list[dict]) -> list[dict]:
    """Add p_holm (corrected across these rows) and the A12 magnitude to each row."""
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row["p_holm"] = adjusted
        row["magnitude"] = a12_magnitude(row["a12"])
    return rows


def comparison_pairs(conditions, reference: str | None) -> list[tuple[str, str]]:
    """Compare every condition with the reference, or every pair if there is none."""
    if reference is not None:
        return [(reference, c) for c in conditions if c != reference]
    return list(itertools.combinations(conditions, 2))
