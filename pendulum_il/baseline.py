"""Ridge baseline with polynomial features, tuned by 5-fold cross-validation grouped by trajectory.

Every step that learns from data (polynomial expansion has no parameters, but the scaler does, and so does ridge)
sits inside a scikit-learn Pipeline that is refit on the training folds only, so nothing from a validation fold
leaks into the fit. Predictions are clipped to the torque limit before any error is computed, exactly as the
controller would clip them.

Inputs: training pairs X (n, 2) = (theta, omega), targets y (n,) = expert torque, and groups (n,) = trajectory
index of each pair. Outputs: CV rows (one dict per setting) and fitted pipelines. The module is imported, not run:
    from pendulum_il.baseline import cross_validate, make_model, pick
"""
from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .sim import U_MAX

# A setting is one candidate of a grid, e.g. {"degree": 3, "alpha": 0.01}. A CV row is a setting plus its
# results: "cv_mse", "cv_se" and "fold_mse" (other modules add their own counters).
Setting = dict[str, Any]
CVRow = dict[str, Any]

# Eight candidate settings, fixed before any result was seen (the proposal's "eight settings per method").
DEGREES = (1, 2, 3, 5)
ALPHAS = (1e-2, 1e1)
GRID = [{"degree": d, "alpha": a} for d, a in product(DEGREES, ALPHAS)]
N_FOLDS = 5


# ---- Model ----
def make_model(degree: int, alpha: float) -> Pipeline:
    """Unfitted ridge pipeline: polynomial features of (theta, omega), standard scaling, ridge with penalty alpha."""
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), Ridge(alpha=alpha))


def clipped_mse(model: Any, X: np.ndarray, y: np.ndarray) -> float:
    """Mean squared torque error (N^2 m^2) of a fitted model, with its prediction clipped to +-U_MAX first.

    Args:
        model: Anything fitted with predict().
        X: States, shape (n, 2).
        y: Expert torques at those states, shape (n,).
    """
    return float(np.mean((np.clip(model.predict(X), -U_MAX, U_MAX) - y) ** 2))


def as_policy(model: Any) -> Callable[[np.ndarray], np.ndarray]:
    """The fitted model as a controller for sim.rollout: predict, then clip to the torque limit."""
    return lambda x: np.clip(model.predict(np.asarray(x)), -U_MAX, U_MAX)


# ---- Cross-validation ----
def trajectory_folds(groups: np.ndarray, rng: np.random.Generator, k: int = N_FOLDS) -> np.ndarray:
    """Assign whole trajectories to k folds at random (sizes differ by at most one trajectory).

    Args:
        groups: Trajectory index of every pair, shape (n,).
        rng: Random generator; it is advanced by exactly one permutation of the trajectory indices.
        k: Number of folds.

    Returns:
        The fold number (0..k-1) of every pair, shape (n,); pairs of one trajectory share a fold.
    """
    trajectory_ids = np.unique(groups)
    shuffled_ids = rng.permutation(trajectory_ids)
    fold_of = {trajectory: position % k for position, trajectory in enumerate(shuffled_ids)}
    return np.array([fold_of[g] for g in groups])


def cross_validate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                   grid: list[Setting] = GRID, k: int = N_FOLDS) -> list[CVRow]:
    """Grouped k-fold CV of every ridge setting of the grid on one fold assignment.

    Args:
        X: Training states, shape (n, 2).
        y: Expert torques, shape (n,).
        groups: Trajectory index of every pair, shape (n,).
        rng: Random generator; its only use is the one fold draw of trajectory_folds.
        grid: The settings to try, each {"degree": ..., "alpha": ...}.
        k: Number of folds.

    Returns:
        One row per setting, in grid order: the setting, mean CV MSE ("cv_mse"), its standard error over the k
        folds ("cv_se") and the per-fold values ("fold_mse").
    """
    fold = trajectory_folds(groups, rng, k)
    rows = []
    for setting in grid:
        fold_errors = []
        for held_out in range(k):
            train, validation = fold != held_out, fold == held_out
            model = make_model(**setting).fit(X[train], y[train])
            fold_errors.append(clipped_mse(model, X[validation], y[validation]))
        fold_errors = np.array(fold_errors)
        rows.append({**setting, "cv_mse": float(fold_errors.mean()),
                     "cv_se": float(fold_errors.std(ddof=1) / np.sqrt(k)), "fold_mse": fold_errors.tolist()})
    return rows


def pick(rows: list[CVRow], degree: int | None = None) -> CVRow:
    """Setting with the lowest mean CV MSE (optionally restricted to one degree); the first one on a tie."""
    candidates = [row for row in rows if degree is None or row["degree"] == degree]
    return min(candidates, key=lambda row: row["cv_mse"])
