import numpy as np


def protected_div(a, b):
    """Divide values, returning 1 where the denominator is near zero."""
    denominator = np.asarray(b, dtype=float)
    safe = np.abs(denominator) > 1e-12
    numerator = np.asarray(a, dtype=float)
    return np.where(safe, numerator / np.where(safe, denominator, 1.0), 1.0)


def protected_sqrt(value):
    """Take the square root of the input magnitude."""
    return np.sqrt(np.abs(value))


def protected_exp(value):
    """Exponentiate after clipping to a finite numeric range."""
    return np.exp(np.clip(value, -60.0, 60.0))


def protected_log(value):
    """Take the log of the input magnitude with a small positive floor."""
    return np.log(np.maximum(np.abs(value), 1e-12))


def max0(value):
    return np.maximum(value, 0.0)


def min0(value):
    return np.minimum(value, 0.0)


FUNCTIONS = {
    "+": (np.add, 2),
    "-": (np.subtract, 2),
    "/": (protected_div, 2),
    "max": (np.maximum, 2),
    "min": (np.minimum, 2),
    "neg": (np.negative, 1),
    "square": (np.square, 1),
    "sqrt": (protected_sqrt, 1),
    "exp": (protected_exp, 1),
    "log": (protected_log, 1),
    "max0": (max0, 1),
    "min0": (min0, 1),
}


def tsp_terminals():
    """Return distance features and constants from 0.1 through 1.0."""
    return ["D_cn", "D_in", "D_c", *(step / 10 for step in range(1, 11))]
