"""Helpers of the size run: seed streams, the wide ridge grid, ridge CV with counted warnings, closed-loop margins
at several angle tolerances, and the near-upright probe diagnostics of a fitted model.

Seed streams (children k of a fresh SeedSequence(MASTER_SEED).spawn(9)):
  0-3 data.streams(); 4 bootstrap of run_baseline.py and run_compare.py; 5 forest and MLP random states at
  40 trajectories (all as committed); 6 training sets of sizes 10, 20, 80, 160 (6 -> size in that order -> set 0..9
  -> [data generator, model random states]); 7 bootstrap of the relation analysis; 8 pilot training sets of the
  wide ridge grid (8 -> size in the order 10, 20, 40, 80, 160 -> pilot set 0..2, each the data generator).
  Nothing here draws from children 0-5 in a new way.

Linear map behind spec_radius. sim.step first updates the velocity, then the angle with the NEW velocity
(semi-implicit Euler). Linearized at upright (sin theta -> theta, no clipping, no velocity limit), with the torque
u = k_theta*theta + k_omega*omega computed from the current state, and dt = 0.05 s:
    omega' = omega + (15*theta + 3*u)*dt          = a*dt*theta + b*omega,   a = 15 + 3*k_theta, b = 1 + 3*k_omega*dt
    theta' = theta + omega'*dt                    = (1 + a*dt^2)*theta + b*dt*omega
so x' = A x with A = [[1 + a*dt^2, b*dt], [a*dt, b]], det A = b, trace A = 1 + b + a*dt^2. Both eigenvalues lie
inside the unit circle iff |b| < 1, a < 0 and a*dt^2 > -2*(1 + b) (Jury conditions for z^2 - trace*z + det).
The spectral radius is descriptive only: it is not monotone in the quality of the slope, so gain_error (the relative
distance of the fitted gains from the expert's) is the slope measure that can be ranked.

Inputs: training pairs and fitted models from the callers (run_sizes.py, pilot_ridge_grid.py). Outputs: plain
dicts, lists and arrays; nothing is written to disk. The module is imported, not run:
    from pendulum_il import sizes as sz
"""
from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Callable
from functools import partial
from itertools import product
from typing import Any

import numpy as np
from scipy.linalg import LinAlgWarning

from .baseline import GRID, CVRow, Setting, as_policy, clipped_mse, cross_validate, pick, trajectory_folds
from .compare import MLP_GRID, RF_GRID, grouped_cv, make_mlp, make_rf, model_seed_children, pick_lowest, random_states
from .data import MASTER_SEED, streams
from .sim import A_GAIN, B_GAIN, DT, K_LQR, TAIL, U_MAX, W_TOL, expert, rollout

# ---- Design of the size run ----
SIZES = (10, 20, 40, 80, 160)       # training trajectories per training set
COMMITTED_SIZE = 40
NEW_SIZES = (10, 20, 80, 160)       # order of the children of stream 6
N_SETS = 10
NEW_SIZE_STREAM, RELATION_BOOT_STREAM, PILOT_STREAM = 6, 7, 8
PILOT_SETS = 3
MODELS = ("ridge_degree1", "ridge_cv", "ridge_wide", "rf", "mlp")
TOLERANCES = (0.05, 0.1, 0.2, 0.5)  # angle tolerances (rad); the velocity tolerance stays W_TOL = 0.5 rad/s

# The wide ridge grid W: the only place where it is defined. The pilot rule (DESIGN section 3) may switch on one
# extension each, once; after the pilot of record W is frozen.
W_DEGREES = (1, 2, 3, 5, 7, 9, 11, 13, 15)
W_ALPHAS = (1e-6, 1e-4, 1e-2, 1.0, 1e2)
W_EXTRA_DEGREES = (17, 19, 21)
W_EXTRA_ALPHA = 1e-8
W_EXTEND = {"degree": True, "alpha": True}


def wide_grid(extend_degree: bool = False, extend_alpha: bool = False) -> list[Setting]:
    """The wide grid as a list of settings (degree-major order), optionally with the extensions of the pilot rule."""
    degrees = W_DEGREES + (W_EXTRA_DEGREES if extend_degree else ())
    alphas = ((W_EXTRA_ALPHA,) if extend_alpha else ()) + W_ALPHAS
    return [{"degree": d, "alpha": a} for d, a in product(degrees, alphas)]


W = wide_grid(W_EXTEND["degree"], W_EXTEND["alpha"])
W_QUICK = [g for g in W if g["degree"] in (1, 5) and g["alpha"] in (1e-4, 1.0)]   # chain check only

PROBE_BOXES = {"primary": (0.05, 0.25), "large": (0.10, 0.50), "small": (0.025, 0.125)}  # (|theta|, |omega|) max
PROBE_N = 41                        # probe points per axis
# the expert's gains in the sign of u = K_theta*theta + K_omega*omega (sim.expert computes u = -K_LQR x)
EXPERT_GAIN = (float(-K_LQR[0]), float(-K_LQR[1]))


# ---- Seed streams ----
def master_child(i: int, master: int = MASTER_SEED) -> np.random.SeedSequence:
    """Child i of the master SeedSequence (a fresh object each call, so spawning it never shifts other users)."""
    return np.random.SeedSequence(master).spawn(i + 1)[i]


def training_children(size: int, n_sets: int = N_SETS,
                      committed_size: int = COMMITTED_SIZE) -> list[tuple[np.random.SeedSequence, ...]]:
    """(data SeedSequence, model SeedSequence) per training set.

    The committed size uses stream 3 and stream 5 exactly as run_compare.py; every other size uses its own branch
    of stream 6.

    Args:
        size: Training trajectories per set; one of NEW_SIZES unless it equals committed_size.
        n_sets: Number of training sets wanted (the first n_sets of the N_SETS children).
        committed_size: The size whose seeds are those of run_compare.py.

    Returns:
        One (data SeedSequence, model SeedSequence) pair per training set, in set order.
    """
    if size == committed_size:
        return list(zip(streams()["train"].spawn(n_sets), model_seed_children(n_sets)))
    size_branch = master_child(NEW_SIZE_STREAM).spawn(len(NEW_SIZES))[NEW_SIZES.index(size)]
    return [tuple(set_child.spawn(2)) for set_child in size_branch.spawn(N_SETS)[:n_sets]]


def pilot_children(size: int, n_sets: int = PILOT_SETS) -> list[np.random.SeedSequence]:
    """Data SeedSequences of the pilot training sets of one size (stream 8, used for nothing else)."""
    return master_child(PILOT_STREAM).spawn(len(SIZES))[SIZES.index(size)].spawn(PILOT_SETS)[:n_sets]


# ---- Warnings ----
def is_ill_conditioned(w: warnings.WarningMessage) -> bool:
    """True for the solver's ill-conditioning or singular-matrix warnings."""
    text = str(w.message).lower()
    return issubclass(w.category, LinAlgWarning) or "ill-conditioned" in text or "singular" in text


def counted(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, int]:
    """Call fn and return (its result, number of ill-conditioning warnings). Every other warning is passed on."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    n_ill_conditioned = 0
    for warning in caught:
        if is_ill_conditioned(warning):
            n_ill_conditioned += 1
        else:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    return result, n_ill_conditioned


# ---- Selection ----
def ridge_rows(X: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
               grid: list[Setting]) -> list[CVRow]:
    """Grouped CV of ridge settings with baseline.cross_validate, one call per setting on a copy of rng.

    Every setting sees the folds that one cross_validate call on rng draws, and rng itself is not consumed.

    Args:
        X: Training states, shape (n, 2).
        y: Expert torques, shape (n,).
        groups: Trajectory index of every pair, shape (n,).
        rng: Random generator; only copies of it are used, so it is left as it was.
        grid: The ridge settings to try.

    Returns:
        One CV row per setting, in grid order. Each row also carries its ill-conditioning warnings (5 fold fits)
        under "n_ill_conditioned" and its wall time under "seconds".
    """
    rows = []
    for setting in grid:
        started = time.perf_counter()
        (row,), n_ill_conditioned = counted(cross_validate, X, y, groups, copy.deepcopy(rng), grid=[setting])
        rows.append({**row, "n_ill_conditioned": n_ill_conditioned, "seconds": time.perf_counter() - started})
    return rows


def select_all(X: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
               model_child: np.random.SeedSequence, wide: list[Setting] | None = W,
               rf_grid: list[Setting] = RF_GRID, mlp_grid: list[Setting] = MLP_GRID) -> dict[str, Any]:
    """Choose every model's setting for one training set from training data only (no test argument).

    The folds and the draws follow run_compare.select: the one fold draw of cross_validate is the only use of rng,
    and rf and MLP get the same folds. ridge_wide reuses those folds and draws nothing. wide=None leaves it out.

    Args:
        X: Training states, shape (n, 2).
        y: Expert torques, shape (n,).
        groups: Trajectory index of every pair, shape (n,).
        rng: The training set's data generator; it is advanced by exactly one fold draw.
        model_child: SeedSequence that gives the forest's and the MLP's random states.
        wide: The wide ridge grid, or None to leave ridge_wide out.
        rf_grid: The forest settings to try.
        mlp_grid: The MLP settings to try.

    Returns:
        A dict with "fold" (fold number per pair, shape (n,)), "rows" (CV rows per family: "ridge",
        "ridge_wide" if asked, "rf", "mlp"), "chosen" (the chosen CV row per model), "rs" (the random states
        under "rf" and "mlp") and "cv_seconds" (wall time of the CV behind each model).

    Raises:
        RuntimeError: If the fold draw on rng differs from the one made on its copy.
    """
    fold = trajectory_folds(groups, copy.deepcopy(rng))
    rows, cv_seconds = {"ridge": ridge_rows(X, y, groups, rng, GRID)}, {}
    if wide is not None:
        rows["ridge_wide"] = ridge_rows(X, y, groups, rng, wide)
    drawn = trajectory_folds(groups, rng)  # advances rng exactly as the single cross_validate call of select() did
    if not np.array_equal(drawn, fold):
        raise RuntimeError("fold draw differs from the copied generator")
    rf_state, mlp_state = random_states(model_child)
    started = time.perf_counter()
    rows["rf"] = grouped_cv(partial(make_rf, random_state=rf_state), rf_grid, X, y, fold)
    cv_seconds["rf"] = time.perf_counter() - started
    started = time.perf_counter()
    rows["mlp"] = grouped_cv(partial(make_mlp, random_state=mlp_state), mlp_grid, X, y, fold)
    cv_seconds["mlp"] = time.perf_counter() - started
    chosen = {"ridge_degree1": pick(rows["ridge"], degree=1), "ridge_cv": pick(rows["ridge"]),
              "rf": pick_lowest(rows["rf"]), "mlp": pick_lowest(rows["mlp"])}
    cv_seconds["ridge_degree1"] = sum(row["seconds"] for row in candidate_rows("ridge_degree1", rows))
    cv_seconds["ridge_cv"] = sum(row["seconds"] for row in rows["ridge"])
    if wide is not None:
        chosen["ridge_wide"] = pick_lowest(rows["ridge_wide"])
        cv_seconds["ridge_wide"] = sum(row["seconds"] for row in rows["ridge_wide"])
    return {"fold": fold, "rows": rows, "chosen": chosen, "rs": {"rf": rf_state, "mlp": mlp_state},
            "cv_seconds": cv_seconds}


def candidate_rows(model: str, rows: dict[str, list[CVRow]]) -> list[CVRow]:
    """The CV rows a model chose from.

    Args:
        model: One of MODELS.
        rows: The CV rows per family, as select_all returns them under "rows".
    """
    if model == "ridge_degree1":
        return [row for row in rows["ridge"] if row["degree"] == 1]
    return rows["ridge" if model == "ridge_cv" else model]


# ---- Closed loop ----
def margins(states: np.ndarray, tail: int = TAIL) -> tuple[np.ndarray, np.ndarray]:
    """Largest |theta| and largest |omega| over the last `tail` sampled states of each start.

    Args:
        states: Rollout states, shape (n_starts, steps + 1, 2).
        tail: Number of final states to look at.

    Returns:
        Two arrays of shape (n_starts,): the largest |theta| (rad) and the largest |omega| (rad/s).
    """
    tail_states = states[:, -tail:, :]  # (n_starts, tail, 2)
    return np.abs(tail_states[..., 0]).max(axis=1), np.abs(tail_states[..., 1]).max(axis=1)


def success_at(m_theta: np.ndarray, m_omega: np.ndarray, tau: float, w_tol: float = W_TOL) -> np.ndarray:
    """Success at angle tolerance tau from the margins: every tail state inside both tolerances.

    Args:
        m_theta: Largest tail |theta| per start (rad), shape (n_starts,).
        m_omega: Largest tail |omega| per start (rad/s), shape (n_starts,).
        tau: Angle tolerance (rad).
        w_tol: Velocity tolerance (rad/s).

    Returns:
        Boolean array of shape (n_starts,).
    """
    return (m_theta < tau) & (m_omega < w_tol)


def evaluate(model: Any, test: dict[str, Any]) -> dict[str, Any]:
    """Clipped test torque MSE and the closed-loop margins (one batched predict per time step over all starts).

    Args:
        model: A fitted model with predict().
        test: The fixed test sets: "X" (n_pairs, 2) and "y" (n_pairs,) for the torque MSE, "x0" (n_starts, 2)
            for the closed loop.

    Returns:
        A dict with "test_mse", the margins "m_theta" and "m_omega" (each (n_starts,)) and the rollout
        "states" (n_starts, steps + 1, 2).
    """
    test_mse = clipped_mse(model, test["X"], test["y"])
    states, _ = rollout(as_policy(model), test["x0"])
    m_theta, m_omega = margins(states)
    return {"test_mse": test_mse, "m_theta": m_theta, "m_omega": m_omega, "states": states}


# ---- Near-upright diagnostics ----
def probe_grid(theta_max: float, omega_max: float, n: int = PROBE_N) -> np.ndarray:
    """n x n grid over |theta| <= theta_max, |omega| <= omega_max, edges included; rows are (theta, omega).

    Returns:
        The probe points, shape (n*n, 2), theta-major.
    """
    theta, omega = np.meshgrid(np.linspace(-theta_max, theta_max, n), np.linspace(-omega_max, omega_max, n),
                               indexing="ij")
    return np.column_stack([theta.ravel(), omega.ravel()])


def share_in_box(X: np.ndarray, box: str) -> float:
    """Share of the states X (rows theta, omega) inside a probe box, edges included. Describes a data set only.

    Args:
        X: States, shape (n, 2).
        box: A key of PROBE_BOXES.
    """
    theta_max, omega_max = PROBE_BOXES[box]
    X = np.asarray(X, dtype=float)
    return float(np.mean((np.abs(X[:, 0]) <= theta_max) & (np.abs(X[:, 1]) <= omega_max)))


def linear_map(k_theta: float, k_omega: float, dt: float = DT) -> np.ndarray:
    """One-step map of sim.step linearized at upright under u = k_theta*theta + k_omega*omega (see module text).

    Returns:
        The 2 x 2 matrix A of x' = A x, with x = (theta, omega).
    """
    a = A_GAIN + B_GAIN * k_theta
    b = 1.0 + B_GAIN * k_omega * dt
    return np.array([[1.0 + a * dt * dt, b * dt], [a * dt, b]])


def spectral_radius(k_theta: float, k_omega: float, dt: float = DT) -> float:
    """Largest eigenvalue modulus of linear_map; below 1 means the linearized closed loop is stable."""
    return float(np.max(np.abs(np.linalg.eigvals(linear_map(k_theta, k_omega, dt)))))


def gain_error(k_theta: float, k_omega: float, expert_gain: tuple[float, float] = EXPERT_GAIN) -> float:
    """Relative distance of (k_theta, k_omega) from the expert's gains: 0 for the expert, larger for any weaker or
    stronger slope."""
    K_theta, K_omega = expert_gain
    return float(np.hypot((k_theta - K_theta) / K_theta, (k_omega - K_omega) / K_omega))


def probe_diagnostics(model: Any, box: str = "primary") -> dict[str, float | int]:
    """Near-upright diagnostics of a fitted model on one probe box.

    near_mse against the expert, least-squares plane u = c + k_theta*theta + k_omega*omega of the model's clipped
    torque with its RMS residual, the gains' distance from the expert's, and the spectral radius of the linearized
    closed loop with those gains. The plane fit is the local slope for every model (a forest's torque is piecewise
    constant, so a finite difference would be meaningless); plane_rms shows when the plane describes a model badly.

    Args:
        model: A fitted model with predict().
        box: A key of PROBE_BOXES.

    Returns:
        A dict with "near_mse", "gain_theta", "gain_omega", "offset", "plane_rms", "gain_error", "spec_radius"
        and "lin_stable" (1 if the spectral radius is below 1, else 0).
    """
    probe_points = probe_grid(*PROBE_BOXES[box])                                          # (PROBE_N^2, 2)
    u = np.clip(np.asarray(model.predict(probe_points), dtype=float).reshape(-1), -U_MAX, U_MAX)
    near_mse = float(np.mean((u - expert(probe_points)) ** 2))
    design = np.column_stack([np.ones(len(probe_points)), probe_points])                 # columns 1, theta, omega
    (offset, k_theta, k_omega), *_ = np.linalg.lstsq(design, u, rcond=None)
    plane_rms = float(np.sqrt(np.mean((u - design @ np.array([offset, k_theta, k_omega])) ** 2)))
    radius = spectral_radius(k_theta, k_omega)
    return {"near_mse": near_mse, "gain_theta": float(k_theta), "gain_omega": float(k_omega),
            "offset": float(offset), "plane_rms": plane_rms, "gain_error": gain_error(k_theta, k_omega),
            "spec_radius": radius, "lin_stable": int(radius < 1.0)}
