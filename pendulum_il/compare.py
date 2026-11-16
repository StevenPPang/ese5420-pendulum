"""Random forest and MLP pipelines, their preset grids, and grouped CV on a given fold assignment.

Every step that learns from data sits inside a scikit-learn Pipeline that is refit on the training folds only (the
MLP's StandardScaler included), and predictions are clipped to the torque limit before any error is computed,
exactly as in the ridge baseline. The grids are the eight preset settings per method fixed in the design.
"""
from __future__ import annotations

import warnings
from itertools import product

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .baseline import N_FOLDS, clipped_mse
from .data import MASTER_SEED

RF_FIXED = {"n_estimators": 200, "max_features": 1.0, "bootstrap": True}
RF_GRID = [{"max_depth": d, "min_samples_leaf": m} for d, m in product((4, 8, 16, None), (1, 10))]
MLP_FIXED = {"activation": "relu", "solver": "adam", "batch_size": 200, "max_iter": 300,
             "early_stopping": False, "tol": 1e-4}
MLP_GRID = [{"width": w, "alpha": a, "learning_rate_init": lr}
            for w, a, lr in product((16, 64), (1e-4, 1e-2), (1e-3, 1e-2))]

# Children 0-3 of the master seed are data.streams(); child 4 is the bootstrap stream of run_baseline.py.
# Child 5 is new: it gives the RF and MLP random states, so streams 0-4 are untouched.
MODEL_STREAM = 5


def model_seed_children(n_seeds, master=MASTER_SEED):
    """One SeedSequence per training seed from the new model stream (child 5 of the master seed)."""
    return np.random.SeedSequence(master).spawn(MODEL_STREAM + 1)[MODEL_STREAM].spawn(n_seeds)


def random_states(child):
    """Integer random states (RF, MLP) for one training seed; every fold and the refit use the same value."""
    rf, mlp = child.generate_state(2)
    return int(rf), int(mlp)


def make_rf(max_depth, min_samples_leaf, random_state, n_jobs=-1):
    """Random forest on the raw (theta, omega) inputs; trees need no scaling. Trees are grown in parallel
    (each tree has its own seed, so the fit does not depend on n_jobs); fit_counted() makes predict serial."""
    return Pipeline([("rf", RandomForestRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                                  random_state=random_state, n_jobs=n_jobs, **RF_FIXED))])


def make_mlp(width, alpha, learning_rate_init, random_state):
    """Two hidden layers of equal width; the scaler is part of the pipeline, so it is fit on training folds only."""
    return Pipeline([("scale", StandardScaler()),
                     ("mlp", MLPRegressor(hidden_layer_sizes=(width, width), alpha=alpha,
                                          learning_rate_init=learning_rate_init, random_state=random_state,
                                          **MLP_FIXED))])


def fit_counted(model, X, y):
    """Fit the model and return it with its number of convergence warnings (MLP at max_iter), so I can log them.
    A forest's parallel predict sums the trees in thread order, which changes the last bits from run to run. After
    fitting, I switch its predict to one job, so it sums in tree order and repeated runs are bit-identical."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    n = 0
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            n += 1
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    final = model[-1] if isinstance(model, Pipeline) else model
    if isinstance(final, RandomForestRegressor):
        final.set_params(n_jobs=1)
    return model, n


def grouped_cv(make, grid, X, y, fold, k=N_FOLDS):
    """CV on a fixed fold assignment (whole trajectories per fold). One row per setting, in the format of
    baseline.cross_validate: mean clipped CV MSE, its SE over the k folds, per-fold values, non-converged fits."""
    rows = []
    for setting in grid:
        errs, not_conv = [], 0
        for f in range(k):
            tr, va = fold != f, fold == f
            model, n = fit_counted(make(**setting), X[tr], y[tr])
            not_conv += n
            errs.append(clipped_mse(model, X[va], y[va]))
        errs = np.array(errs)
        rows.append({**setting, "cv_mse": float(errs.mean()), "cv_se": float(errs.std(ddof=1) / np.sqrt(k)),
                     "fold_mse": errs.tolist(), "n_not_converged": not_conv})
    return rows


def pick_lowest(rows):
    """Setting with the lowest mean CV MSE (the first one on a tie, as min() does in baseline.pick)."""
    return min(rows, key=lambda r: r["cv_mse"])


def paired_bootstrap_joint(ref, others, rng, b=10_000, level=0.95):
    """Mean and percentile interval of mean(other - ref) for several methods at once. One set of resampled seeds is
    drawn and used for every method, so the methods are resampled jointly and each difference stays paired."""
    ref = np.asarray(ref, dtype=float)
    idx = rng.integers(0, len(ref), size=(b, len(ref)))
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    out = {}
    for name, vals in others.items():
        d = np.asarray(vals, dtype=float) - ref
        lo, hi = np.quantile(d[idx].mean(axis=1), q)
        out[name] = (float(d.mean()), float(lo), float(hi))
    return out
