"""Random forest and MLP pipelines, their preset grids, and grouped CV on a given fold assignment.

Every step that learns from data sits inside a scikit-learn Pipeline that is refit on the training folds only (the
MLP's StandardScaler included), and predictions are clipped to the torque limit before any error is computed,
exactly as in the ridge baseline. The grids are the eight preset settings per method fixed in the design.

Inputs: training pairs X (n, 2), targets y (n,) and a fold number per pair (from baseline.trajectory_folds).
Outputs: CV rows in the format of baseline.cross_validate and fitted pipelines. The module is imported, not run:
    from pendulum_il.compare import grouped_cv, make_mlp, make_rf
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .baseline import N_FOLDS, CVRow, Setting, clipped_mse
from .data import MASTER_SEED

# ---- Grids and fixed hyperparameters ----
RF_FIXED = {"n_estimators": 200, "max_features": 1.0, "bootstrap": True}
RF_GRID = [{"max_depth": d, "min_samples_leaf": m} for d, m in product((4, 8, 16, None), (1, 10))]
MLP_FIXED = {"activation": "relu", "solver": "adam", "batch_size": 200, "max_iter": 300,
             "early_stopping": False, "tol": 1e-4}
MLP_GRID = [{"width": w, "alpha": a, "learning_rate_init": lr}
            for w, a, lr in product((16, 64), (1e-4, 1e-2), (1e-3, 1e-2))]

# Children 0-3 of the master seed are data.streams(); child 4 is the bootstrap stream of run_baseline.py.
# Child 5 is new: it gives the RF and MLP random states, so streams 0-4 are untouched.
MODEL_STREAM = 5


# ---- Random states ----
def model_seed_children(n_seeds: int, master: int = MASTER_SEED) -> list[np.random.SeedSequence]:
    """One SeedSequence per training seed from the new model stream (child 5 of the master seed)."""
    return np.random.SeedSequence(master).spawn(MODEL_STREAM + 1)[MODEL_STREAM].spawn(n_seeds)


def random_states(child: np.random.SeedSequence) -> tuple[int, int]:
    """Integer random states (RF, MLP) for one training seed; every fold and the refit use the same value."""
    rf_state, mlp_state = child.generate_state(2)
    return int(rf_state), int(mlp_state)


# ---- Models ----
def make_rf(max_depth: int | None, min_samples_leaf: int, random_state: int, n_jobs: int = -1) -> Pipeline:
    """Random forest on the raw (theta, omega) inputs; trees need no scaling.

    Trees are grown in parallel (each tree has its own seed, so the fit does not depend on n_jobs);
    fit_counted() makes predict serial.
    """
    return Pipeline([("rf", RandomForestRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                                  random_state=random_state, n_jobs=n_jobs, **RF_FIXED))])


def make_mlp(width: int, alpha: float, learning_rate_init: float, random_state: int) -> Pipeline:
    """Two hidden layers of equal width; the scaler is part of the pipeline, so it is fit on training folds only."""
    return Pipeline([("scale", StandardScaler()),
                     ("mlp", MLPRegressor(hidden_layer_sizes=(width, width), alpha=alpha,
                                          learning_rate_init=learning_rate_init, random_state=random_state,
                                          **MLP_FIXED))])


def fit_counted(model: Any, X: np.ndarray, y: np.ndarray) -> tuple[Any, int]:
    """Fit the model and return it with its number of convergence warnings (MLP at max_iter), so I can log them.

    A forest's parallel predict sums the trees in thread order, which changes the last bits from run to run. After
    fitting, I switch its predict to one job, so it sums in tree order and repeated runs are bit-identical.

    Args:
        model: An unfitted pipeline or estimator.
        X: Training states, shape (n, 2).
        y: Expert torques, shape (n,).

    Returns:
        The fitted model (the same object) and the number of ConvergenceWarnings its fit raised. Every other
        warning is raised again, so it still reaches the caller.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    n_convergence_warnings = 0
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            n_convergence_warnings += 1
        else:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    final_step = model[-1] if isinstance(model, Pipeline) else model
    if isinstance(final_step, RandomForestRegressor):
        final_step.set_params(n_jobs=1)
    return model, n_convergence_warnings


# ---- Cross-validation ----
def grouped_cv(make: Callable[..., Any], grid: Sequence[Setting], X: np.ndarray, y: np.ndarray, fold: np.ndarray,
               k: int = N_FOLDS) -> list[CVRow]:
    """CV on a fixed fold assignment (whole trajectories per fold).

    Args:
        make: Builds an unfitted model from one setting's keywords (make_rf or make_mlp with its random state).
        grid: The settings to try.
        X: Training states, shape (n, 2).
        y: Expert torques, shape (n,).
        fold: Fold number (0..k-1) of every pair, shape (n,).
        k: Number of folds.

    Returns:
        One row per setting, in the format of baseline.cross_validate: mean clipped CV MSE, its SE over the k
        folds, per-fold values, and the number of non-converged fits ("n_not_converged").
    """
    rows = []
    for setting in grid:
        fold_errors, n_not_converged = [], 0
        for held_out in range(k):
            train, validation = fold != held_out, fold == held_out
            model, n_warnings = fit_counted(make(**setting), X[train], y[train])
            n_not_converged += n_warnings
            fold_errors.append(clipped_mse(model, X[validation], y[validation]))
        fold_errors = np.array(fold_errors)
        rows.append({**setting, "cv_mse": float(fold_errors.mean()),
                     "cv_se": float(fold_errors.std(ddof=1) / np.sqrt(k)), "fold_mse": fold_errors.tolist(),
                     "n_not_converged": n_not_converged})
    return rows


def pick_lowest(rows: Sequence[CVRow]) -> CVRow:
    """Setting with the lowest mean CV MSE (the first one on a tie, as min() does in baseline.pick)."""
    return min(rows, key=lambda row: row["cv_mse"])


# ---- Paired bootstrap ----
def paired_bootstrap_joint(ref: Sequence[float] | np.ndarray, others: Mapping[str, Sequence[float] | np.ndarray],
                           rng: np.random.Generator, b: int = 10_000,
                           level: float = 0.95) -> dict[str, tuple[float, float, float]]:
    """Mean and percentile interval of mean(other - ref) for several methods at once.

    One set of resampled seeds is drawn and used for every method, so the methods are resampled jointly and each
    difference stays paired.

    Args:
        ref: The reference method's value per training seed.
        others: The other methods' values per training seed, by method name, in the same seed order.
        rng: Random generator; it is advanced by one draw of b x n_seeds integers.
        b: Number of resamples.
        level: Coverage of the interval.

    Returns:
        Per method name, (mean difference on the data, lower end, upper end).
    """
    ref = np.asarray(ref, dtype=float)
    resampled_seeds = rng.integers(0, len(ref), size=(b, len(ref)))  # (b, n_seeds), shared by every method
    quantiles = [(1 - level) / 2, 1 - (1 - level) / 2]
    intervals = {}
    for name, values in others.items():
        differences = np.asarray(values, dtype=float) - ref
        lo, hi = np.quantile(differences[resampled_seeds].mean(axis=1), quantiles)
        intervals[name] = (float(differences.mean()), float(lo), float(hi))
    return intervals
