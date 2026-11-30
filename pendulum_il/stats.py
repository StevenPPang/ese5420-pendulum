"""Error bars (course Sections 4B and 4C): standard errors and the percentile bootstrap over training seeds.

Inputs: per-seed values (one number per training run) and a numpy random generator for the bootstrap.
Outputs: plain floats. The module is imported, not run:
    from pendulum_il.stats import bootstrap_ci, mean_se
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# One-sided level of the zero-success bound: (1 - p)^n = 0.05 gives the 95% upper bound.
ZERO_SUCCESS_ALPHA = 0.05


# ---- Standard errors ----
def mean_se(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Mean and its standard error over independent runs.

    Args:
        values: One number per run (at least two).

    Returns:
        The mean and the sample standard deviation (ddof = 1) divided by sqrt(number of runs).
    """
    sample = np.asarray(values, dtype=float)
    return float(sample.mean()), float(sample.std(ddof=1) / np.sqrt(len(sample)))


def binomial_se(p: float, n: int) -> float:
    """Standard error of a success rate p measured on n independent starts: sqrt(p(1-p)/n) (<= 0.5/sqrt(n))."""
    return float(np.sqrt(p * (1 - p) / n))


def zero_success_upper95(n: int) -> float:
    """Exact one-sided 95% upper bound on a success rate when 0 of n trials succeed.

    When 0 of n trials succeed, sqrt(p(1-p)/n) = 0 is useless as an error bar. The exact one-sided 95% upper
    bound solves (1 - p)^n = 0.05, i.e. p = 1 - 0.05^(1/n) ~ 3/n (the 'rule of three').
    """
    return float(1 - ZERO_SUCCESS_ALPHA ** (1 / n))


# ---- Bootstrap ----
def bootstrap_ci(values: Sequence[float] | np.ndarray, rng: np.random.Generator, b: int = 10_000,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean, resampling whole training runs (seeds) with replacement.

    Args:
        values: One number per training run.
        rng: Random generator; it is advanced by one draw of b x len(values) integers.
        b: Number of resamples.
        level: Coverage of the interval (0.95 gives the 2.5% and 97.5% quantiles).

    Returns:
        The lower and upper end of the interval.
    """
    sample = np.asarray(values, dtype=float)
    resampled_runs = rng.integers(0, len(sample), size=(b, len(sample)))  # (b, n_runs) indices into sample
    means = sample[resampled_runs].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_bootstrap_ci(a: Sequence[float] | np.ndarray, b_vals: Sequence[float] | np.ndarray,
                        rng: np.random.Generator, b: int = 10_000, level: float = 0.95) -> tuple[float, float]:
    """Interval for mean(a - b) when a and b come from the same training runs: resample runs, keep pairs.

    Args:
        a: One number per training run for the first method.
        b_vals: The second method's numbers for the same runs, in the same order.
        rng: Random generator; advanced as in bootstrap_ci.
        b: Number of resamples.
        level: Coverage of the interval.

    Returns:
        The lower and upper end of the interval for the mean difference.
    """
    differences = np.asarray(a, dtype=float) - np.asarray(b_vals, dtype=float)
    return bootstrap_ci(differences, rng, b, level)
