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
"""
from __future__ import annotations

import copy
import time
import warnings
from functools import partial
from itertools import product

import numpy as np
from scipy.linalg import LinAlgWarning

from .baseline import GRID, as_policy, clipped_mse, cross_validate, pick, trajectory_folds
from .compare import MLP_GRID, RF_GRID, grouped_cv, make_mlp, make_rf, model_seed_children, pick_lowest, random_states
from .data import MASTER_SEED, streams
from .sim import A_GAIN, B_GAIN, DT, K_LQR, TAIL, U_MAX, W_TOL, expert, rollout

SIZES = (10, 20, 40, 80, 160)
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


def wide_grid(extend_degree=False, extend_alpha=False):
    """The wide grid as a list of settings (degree-major order), optionally with the extensions of the pilot rule."""
    degrees = W_DEGREES + (W_EXTRA_DEGREES if extend_degree else ())
    alphas = ((W_EXTRA_ALPHA,) if extend_alpha else ()) + W_ALPHAS
    return [{"degree": d, "alpha": a} for d, a in product(degrees, alphas)]


W = wide_grid(W_EXTEND["degree"], W_EXTEND["alpha"])
W_QUICK = [g for g in W if g["degree"] in (1, 5) and g["alpha"] in (1e-4, 1.0)]   # chain check only

PROBE_BOXES = {"primary": (0.05, 0.25), "large": (0.10, 0.50), "small": (0.025, 0.125)}  # (|theta|, |omega|) max
PROBE_N = 41
# the expert's gains in the sign of u = K_theta*theta + K_omega*omega (sim.expert computes u = -K_LQR x)
EXPERT_GAIN = (float(-K_LQR[0]), float(-K_LQR[1]))


# ---- seed streams
def master_child(i, master=MASTER_SEED):
    """Child i of the master SeedSequence (a fresh object each call, so spawning it never shifts other users)."""
    return np.random.SeedSequence(master).spawn(i + 1)[i]


def training_children(size, n_sets=N_SETS, committed_size=COMMITTED_SIZE):
    """(data SeedSequence, model SeedSequence) per training set. The committed size uses stream 3 and stream 5
    exactly as run_compare.py; every other size uses its own branch of stream 6."""
    if size == committed_size:
        return list(zip(streams()["train"].spawn(n_sets), model_seed_children(n_sets)))
    branch = master_child(NEW_SIZE_STREAM).spawn(len(NEW_SIZES))[NEW_SIZES.index(size)]
    return [tuple(c.spawn(2)) for c in branch.spawn(N_SETS)[:n_sets]]


def pilot_children(size, n_sets=PILOT_SETS):
    """Data SeedSequences of the pilot training sets of one size (stream 8, used for nothing else)."""
    return master_child(PILOT_STREAM).spawn(len(SIZES))[SIZES.index(size)].spawn(PILOT_SETS)[:n_sets]


# ---- warnings
def is_ill_conditioned(w):
    """True for the solver's ill-conditioning or singular-matrix warnings."""
    text = str(w.message).lower()
    return issubclass(w.category, LinAlgWarning) or "ill-conditioned" in text or "singular" in text


def counted(fn, *args, **kwargs):
    """Call fn and return (its result, number of ill-conditioning warnings). Every other warning is passed on."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    n = 0
    for w in caught:
        if is_ill_conditioned(w):
            n += 1
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return out, n


# ---- selection
def ridge_rows(X, y, groups, rng, grid):
    """Grouped CV of ridge settings with baseline.cross_validate, one call per setting on a copy of rng: every
    setting sees the folds that one cross_validate call on rng draws, and rng itself is not consumed. Each row also
    carries its ill-conditioning warnings (5 fold fits) and its wall time."""
    rows = []
    for setting in grid:
        t = time.perf_counter()
        (row,), n = counted(cross_validate, X, y, groups, copy.deepcopy(rng), grid=[setting])
        rows.append({**row, "n_ill_conditioned": n, "seconds": time.perf_counter() - t})
    return rows


def select_all(X, y, groups, rng, model_child, wide=W, rf_grid=RF_GRID, mlp_grid=MLP_GRID):
    """Choose every model's setting for one training set from training data only (no test argument).
    The folds and the draws follow run_compare.select: the one fold draw of cross_validate is the only use of rng,
    and rf and MLP get the same folds. ridge_wide reuses those folds and draws nothing. wide=None leaves it out."""
    fold = trajectory_folds(groups, copy.deepcopy(rng))
    rows, secs = {"ridge": ridge_rows(X, y, groups, rng, GRID)}, {}
    if wide is not None:
        rows["ridge_wide"] = ridge_rows(X, y, groups, rng, wide)
    drawn = trajectory_folds(groups, rng)  # advances rng exactly as the single cross_validate call of select() did
    if not np.array_equal(drawn, fold):
        raise RuntimeError("fold draw differs from the copied generator")
    rs_rf, rs_mlp = random_states(model_child)
    t = time.perf_counter()
    rows["rf"] = grouped_cv(partial(make_rf, random_state=rs_rf), rf_grid, X, y, fold)
    secs["rf"] = time.perf_counter() - t
    t = time.perf_counter()
    rows["mlp"] = grouped_cv(partial(make_mlp, random_state=rs_mlp), mlp_grid, X, y, fold)
    secs["mlp"] = time.perf_counter() - t
    chosen = {"ridge_degree1": pick(rows["ridge"], degree=1), "ridge_cv": pick(rows["ridge"]),
              "rf": pick_lowest(rows["rf"]), "mlp": pick_lowest(rows["mlp"])}
    secs["ridge_degree1"] = sum(r["seconds"] for r in candidate_rows("ridge_degree1", rows))
    secs["ridge_cv"] = sum(r["seconds"] for r in rows["ridge"])
    if wide is not None:
        chosen["ridge_wide"] = pick_lowest(rows["ridge_wide"])
        secs["ridge_wide"] = sum(r["seconds"] for r in rows["ridge_wide"])
    return {"fold": fold, "rows": rows, "chosen": chosen, "rs": {"rf": rs_rf, "mlp": rs_mlp}, "cv_seconds": secs}


def candidate_rows(model, rows):
    """The CV rows a model chose from."""
    if model == "ridge_degree1":
        return [r for r in rows["ridge"] if r["degree"] == 1]
    return rows["ridge" if model == "ridge_cv" else model]


# ---- closed loop
def margins(states, tail=TAIL):
    """Largest |theta| and largest |omega| over the last `tail` sampled states of each start."""
    t = states[:, -tail:, :]
    return np.abs(t[..., 0]).max(axis=1), np.abs(t[..., 1]).max(axis=1)


def success_at(m_theta, m_omega, tau, w_tol=W_TOL):
    """Success at angle tolerance tau from the margins: every tail state inside both tolerances."""
    return (m_theta < tau) & (m_omega < w_tol)


def evaluate(model, test):
    """Clipped test torque MSE and the closed-loop margins (one batched predict per time step over all starts)."""
    mse = clipped_mse(model, test["X"], test["y"])
    states, _ = rollout(as_policy(model), test["x0"])
    m_theta, m_omega = margins(states)
    return {"test_mse": mse, "m_theta": m_theta, "m_omega": m_omega, "states": states}


# ---- near-upright diagnostics
def probe_grid(theta_max, omega_max, n=PROBE_N):
    """n x n grid over |theta| <= theta_max, |omega| <= omega_max, edges included; rows are (theta, omega)."""
    th, w = np.meshgrid(np.linspace(-theta_max, theta_max, n), np.linspace(-omega_max, omega_max, n), indexing="ij")
    return np.column_stack([th.ravel(), w.ravel()])


def share_in_box(X, box):
    """Share of the states X (rows theta, omega) inside a probe box, edges included. Describes a data set only."""
    theta_max, omega_max = PROBE_BOXES[box]
    X = np.asarray(X, dtype=float)
    return float(np.mean((np.abs(X[:, 0]) <= theta_max) & (np.abs(X[:, 1]) <= omega_max)))


def linear_map(k_theta, k_omega, dt=DT):
    """One-step map of sim.step linearized at upright under u = k_theta*theta + k_omega*omega (see module text)."""
    a = A_GAIN + B_GAIN * k_theta
    b = 1.0 + B_GAIN * k_omega * dt
    return np.array([[1.0 + a * dt * dt, b * dt], [a * dt, b]])


def spectral_radius(k_theta, k_omega, dt=DT):
    return float(np.max(np.abs(np.linalg.eigvals(linear_map(k_theta, k_omega, dt)))))


def gain_error(k_theta, k_omega, expert_gain=EXPERT_GAIN):
    """Relative distance of (k_theta, k_omega) from the expert's gains: 0 for the expert, larger for any weaker or
    stronger slope."""
    K_theta, K_omega = expert_gain
    return float(np.hypot((k_theta - K_theta) / K_theta, (k_omega - K_omega) / K_omega))


def probe_diagnostics(model, box="primary"):
    """near_mse against the expert, least-squares plane u = c + k_theta*theta + k_omega*omega of the model's clipped
    torque with its RMS residual, the gains' distance from the expert's, and the spectral radius of the linearized
    closed loop with those gains. The plane fit is the local slope for every model (a forest's torque is piecewise
    constant, so a finite difference would be meaningless); plane_rms shows when the plane describes a model badly."""
    G = probe_grid(*PROBE_BOXES[box])
    u = np.clip(np.asarray(model.predict(G), dtype=float).reshape(-1), -U_MAX, U_MAX)
    near = float(np.mean((u - expert(G)) ** 2))
    design = np.column_stack([np.ones(len(G)), G])
    (c, k_th, k_w), *_ = np.linalg.lstsq(design, u, rcond=None)
    plane_rms = float(np.sqrt(np.mean((u - design @ np.array([c, k_th, k_w])) ** 2)))
    rho = spectral_radius(k_th, k_w)
    return {"near_mse": near, "gain_theta": float(k_th), "gain_omega": float(k_w), "offset": float(c),
            "plane_rms": plane_rms, "gain_error": gain_error(k_th, k_w), "spec_radius": rho,
            "lin_stable": int(rho < 1.0)}
