"""Tests of the size run: the committed size-40 models reproduce, seed streams and disjoint training sets, margins
against sim.success(), probe diagnostics on known controllers, leakage guards for the wide ridge grid, a
repeatable quick run, the pilot of the wide grid, and clipping of torques above the limit.

Run:  python -m pytest -q -rxs test_sizes.py
      SIZES_ALL_SEEDS=1 python -m pytest -q -rxs test_sizes.py -k committed     (all ten committed seeds)

What the tests cover: run_sizes.py (run_set, run_and_write, check_out, test_set_description), pendulum_il.sizes
(seed streams, selection, margins, probe diagnostics) and pilot_ridge_grid.py. The sections (a) to (h) below follow
the list above.

What they need: results/compare_per_seed.csv and results/compare_log.txt next to this file (the committed size-40
numbers and the environment that produced them). They write only into pytest's temporary folder.

How many tests: 26 by default, with committed seed 0 only; 35 with SIZES_ALL_SEEDS=1, with all ten committed seeds,
which is how step 4 of the README runs them. In my last full session (Windows 11) step 4, all six test files, took
about 8 minutes.

The reproduction test of section (a) asks that ridge match the committed numbers everywhere, and that the forest
and the MLP match in the committed environment (Python, numpy, scikit-learn and operating system as in
results/compare_log.txt). In any other environment it reports a forest or MLP difference as an expected failure
(xfail) and names the differing and the matching values.

Names used throughout: `fold` is the array with the fold index (0 to 4) of every training pair, `f` is the fold
held out, `groups` is the array with the trajectory index of every training pair, and `u` is a torque.
"""
from __future__ import annotations

import copy
import csv
import inspect
import json
import os
import platform
import re
import warnings
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest
import sklearn
from scipy.linalg import LinAlgWarning
from sklearn.preprocessing import PolynomialFeatures

import pilot_ridge_grid as pilot
import run_compare as rc
import run_sizes as rs
from pendulum_il import baseline
from pendulum_il import compare
from pendulum_il import data as data_module
from pendulum_il import sizes as sz
from pendulum_il.compare import MLP_GRID, RF_GRID, model_seed_children, random_states
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts, streams
from pendulum_il.sim import K_LQR, U_MAX, expert, rollout, step, success

HERE = Path(__file__).parent
# the committed seeds that the reproduction test of section (a) runs
SEEDS = list(range(10)) if os.environ.get("SIZES_ALL_SEEDS") == "1" else [0]
# sizes of the test sets in test_selection_does_not_depend_on_the_test_sets (the format of run_sizes.QUICK)
TINY = {"sizes": (5,), "n_sets": 1, "n_test_traj": 4, "n_test_starts": 20, "committed_size": 5, "quick": True}
# the columns of sizes_points.csv as written in INTERFACE.txt (typed here on purpose, not taken from run_sizes)
INTERFACE_COLUMNS = (
    "size seed model setting n_train_pairs frac_train_clipped cv_mse test_mse success success_tol005 "
    "success_tol020 success_tol050 "
    "near_mse gain_theta gain_omega offset plane_rms gain_error spec_radius lin_stable "
    "near_mse_large gain_theta_large gain_omega_large offset_large plane_rms_large gain_error_large "
    "spec_radius_large lin_stable_large "
    "near_mse_small gain_theta_small gain_omega_small offset_small plane_rms_small gain_error_small "
    "spec_radius_small lin_stable_small "
    "n_not_converged n_ill_conditioned seconds").split()
# the columns of a size-run point that are compared with the committed size-40 numbers
COMPARED = ("cv_mse", "test_mse", "success")


# ---- Stand-in models and helpers ----
class Linear:
    """u = c + k_theta*theta + k_omega*omega."""
    def __init__(self, k_theta: float, k_omega: float, c: float = 0.0) -> None:
        self.k_theta, self.k_omega, self.c = k_theta, k_omega, c

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self.c + self.k_theta * X[:, 0] + self.k_omega * X[:, 1]


class Expert:
    """The expert of sim.py behind the predict interface of a fitted model."""
    def predict(self, X: np.ndarray) -> np.ndarray:
        return expert(np.asarray(X, dtype=float))


class Sign:
    """Piecewise-constant torque: -1 for theta > 0, +1 otherwise."""
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.asarray(X)[:, 0] > 0, -1.0, 1.0)


class Constant:
    """A fitted-model stand-in whose raw output is the constant c, whatever it is fit on."""
    def __init__(self, c: float, **_: object) -> None:
        self.c = c

    def fit(self, X: np.ndarray, y: np.ndarray) -> Constant:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.c, dtype=float)


def close(a: float | str, b: float | str, rtol: float = 1e-9) -> bool:
    """True if two numbers, or texts of numbers as read from a CSV file, agree to the relative tolerance rtol."""
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=0.0))


# ---- (a) the committed size-40 models ----
@pytest.fixture(scope="module")
def full_test() -> dict:
    """The shared test sets at full size (100 test trajectories, 500 closed-loop starts), built once."""
    return rc.make_test_sets(rc.FULL)


def committed_environment() -> tuple[str, str, str, str]:
    """(python, numpy, sklearn, OS) of the committed run, from its log."""
    text = (HERE / "results" / "compare_log.txt").read_text(encoding="utf-8")
    get = lambda key: re.search(rf"'{key}': '([^']+)'", text).group(1)  # noqa: E731
    return get("python"), get("numpy"), get("sklearn"), re.search(r"platform (\w+)", text).group(1)


def this_environment() -> tuple[str, str, str, str]:
    """(python, numpy, sklearn, OS) of the interpreter that runs the tests."""
    return platform.python_version(), np.__version__, sklearn.__version__, platform.system()


@pytest.mark.parametrize("seed", SEEDS)
def test_committed_size40_models_reproduce(seed: int, full_test: dict) -> None:
    """Ridge must match everywhere; forest and MLP must match in the committed environment.

    I rerun one committed seed through the size run at 40 trajectories and compare it with its row of
    results/compare_per_seed.csv: the random states, the number of training pairs, the clipped share, and per
    method the chosen setting, the CV MSE, the test MSE and the success rate. The size run must contain the
    comparison unchanged.
    """
    with open(HERE / "results" / "compare_per_seed.csv", encoding="utf-8") as fh:
        committed = list(csv.DictReader(fh))[seed]
    data_child, model_child = sz.training_children(40)[seed]
    points, _, _, info = rs.run_set(40, seed, data_child, model_child, full_test, sz.W_QUICK)
    assert (info["rf_random_state"], info["mlp_random_state"]) == (int(committed["rf_random_state"]),
                                                                   int(committed["mlp_random_state"]))
    by_model = {point["model"]: point for point in points}
    assert by_model["ridge_cv"]["n_train_pairs"] == int(committed["n_train_pairs"])
    assert close(by_model["ridge_cv"]["frac_train_clipped"], committed["frac_train_clipped"])
    differing, matching = [], []
    for method in rc.METHODS:
        want = ", ".join(f"{key}={committed[f'{method}_{key}']}" for key in rc.PARAMS[method])
        checks = {"setting": by_model[method]["setting"] == want}
        checks.update({column: close(by_model[method][column], committed[f"{method}_{column}"])
                       for column in COMPARED})
        for column, ok in checks.items():
            (matching if ok else differing).append(f"{method}.{column}")
    print(f"seed {seed}: matching {matching}; differing {differing}")
    assert not [name for name in differing if name.startswith("ridge")], differing
    if differing:
        if this_environment() == committed_environment():
            pytest.fail(f"forest/MLP differ in the committed environment: {differing}")
        pytest.xfail(f"environment {this_environment()} is not the committed {committed_environment()}; "
                     f"differing: {differing}; matching: {matching}")


def test_size40_equals_run_compare_in_this_environment(full_test: dict) -> None:
    """Independent of the platform: the size run and run_compare.run give bit-equal numbers for seed 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # its summary of one seed has no standard error
        res, _ = rc.run(dict(rc.FULL, n_seeds=1), test=full_test, say=lambda *a: None)
    compare_row = res["per_seed"][0]
    data_child, model_child = sz.training_children(40)[0]
    points, _, _, _ = rs.run_set(40, 0, data_child, model_child, full_test, sz.W_QUICK)
    for point in points:
        model = point["model"]
        if model == "ridge_wide":   # run_compare has no wide grid to compare with
            continue
        assert point["setting"] == ", ".join(f"{key}={compare_row[f'{model}_{key}']}" for key in rc.PARAMS[model])
        for column in COMPARED:
            assert point[column] == compare_row[f"{model}_{column}"], (model, column)


# ---- (b) seed streams and disjoint training sets ----
def test_old_streams_unchanged_and_new_streams_distinct() -> None:
    """The streams that existed before the size run are the same children of the master seed as before, and the
    size-40 training sets use them as committed. Every stream of the size run (9 master children, 50 data and 50
    model streams, 15 pilot streams) and every pair of model random states is distinct."""
    master_children = np.random.SeedSequence(MASTER_SEED).spawn(9)
    state_of = lambda seq: tuple(seq.generate_state(4))  # noqa: E731
    existing = streams()
    assert [state_of(existing[name]) for name in ("check", "test_traj", "test_starts", "train")] == [
        state_of(child) for child in master_children[:4]]
    # every child the project draws through master_child, the bootstrap stream 4 included
    assert [state_of(sz.master_child(i)) for i in range(9)] == [state_of(child) for child in master_children]
    assert [state_of(child) for child in model_seed_children(10)] == [
        state_of(child) for child in master_children[5].spawn(10)]
    children_40 = sz.training_children(40)
    assert [state_of(data_child) for data_child, _ in children_40] == [
        state_of(child) for child in streams()["train"].spawn(10)]
    assert [state_of(model_child) for _, model_child in children_40] == [
        state_of(child) for child in model_seed_children(10)]
    # the quick run's first sets are the first sets of the full run
    assert [state_of(data_child) for data_child, _ in sz.training_children(10, 2)] == [
        state_of(data_child) for data_child, _ in sz.training_children(10)[:2]]
    every = [state_of(child) for child in master_children] + [
        state_of(child) for size in sz.SIZES for pair in sz.training_children(size) for child in pair]
    every += [state_of(child) for size in sz.SIZES for child in sz.pilot_children(size)]
    assert len(every) == len(set(every)) == 9 + 50 * 2 + 15
    states = [random_states(model_child) for size in sz.SIZES for _, model_child in sz.training_children(size)]
    assert len(set(states)) == 50


def test_stream_layout_of_section_2_and_65_distinct_data_streams() -> None:
    """Spawn keys follow the stated layout (built from fresh spawn(9) children, each spawned once), and the 50
    training-set data streams and the 15 pilot streams are 65 distinct streams."""
    master_children = np.random.SeedSequence(MASTER_SEED).spawn(9)
    state_of = lambda seq: tuple(seq.generate_state(4))  # noqa: E731
    # once: a second spawn() on master_children[6] would give children 4..7
    branches = master_children[6].spawn(4)
    for j, size in enumerate(sz.NEW_SIZES):
        expect = branches[j].spawn(10)
        for i, (data_child, model_child) in enumerate(sz.training_children(size)):
            assert data_child.spawn_key == (6, j, i, 0) and model_child.spawn_key == (6, j, i, 1)
            kids = expect[i].spawn(2)
            assert data_child.entropy == model_child.entropy == MASTER_SEED and (
                state_of(data_child), state_of(model_child)) == (state_of(kids[0]), state_of(kids[1]))
    for i, (data_child, model_child) in enumerate(sz.training_children(40)):
        assert data_child.spawn_key == (3, i) and model_child.spawn_key == (5, i)
    assert sz.SIZES == (10, 20, 40, 80, 160) and sz.NEW_SIZES == (10, 20, 80, 160) and sz.PILOT_SETS == 3
    for j, size in enumerate(sz.SIZES):
        assert [child.spawn_key for child in sz.pilot_children(size)] == [(8, j, k) for k in range(3)]
    data_streams = [state_of(data_child) for size in sz.SIZES for data_child, _ in sz.training_children(size)]
    pilot_streams = [state_of(child) for size in sz.SIZES for child in sz.pilot_children(size)]
    assert len(data_streams) == 50 and len(pilot_streams) == 15 and len(set(data_streams + pilot_streams)) == 65


def test_training_sets_share_no_start() -> None:
    """No start state appears twice among the training sets of the size run and of the pilot, the 100 test
    trajectories and the 500 closed-loop test starts. No model is therefore tested on a start it was trained on."""
    starts = []
    for size in sz.SIZES:
        for data_child, _ in sz.training_children(size):
            starts.append(expert_starts(np.random.default_rng(data_child), size)[0])
        for pilot_child in sz.pilot_children(size):
            starts.append(expert_starts(np.random.default_rng(pilot_child), size)[0])
    train_starts = np.concatenate(starts)  # (4030, 2): the five sizes add up to 310 starts, 10 + 3 sets each
    assert len(train_starts) == 10 * 310 + 3 * 310
    test_traj = expert_starts(np.random.default_rng(streams()["test_traj"]), 100)[0]
    test_starts = expert_starts(np.random.default_rng(streams()["test_starts"]), 500)[0]
    all_starts = np.concatenate([train_starts, test_traj, test_starts])
    assert len(np.unique(all_starts, axis=0)) == len(all_starts)


# ---- (c) margins against sim.success() ----
def test_success_at_01_from_margins_equals_sim_success() -> None:
    """Success at tolerance 0.1 computed from the margins equals sim.success() start by start, for four controllers
    that succeed on some starts and fail on others, and a wider tolerance never lowers the rate. sizes.evaluate
    then gives the test MSE and the success rate of run_compare.evaluate, so both runs measure the same thing."""
    rng = np.random.default_rng(5)
    x0 = np.column_stack([rng.uniform(-np.pi, np.pi, 400), rng.uniform(-8, 8, 400)])  # (400, 2)
    seen = set()
    for policy in (expert, Linear(-6.0, -1.0).predict, Linear(-0.9 * K_LQR[0], -0.4 * K_LQR[1]).predict,
                   Linear(0.0, 0.0, 0.05).predict):
        states, _ = rollout(policy, x0)  # (400, 201, 2): start, time step, (theta, omega)
        m_theta, m_omega = sz.margins(states)  # each (400,)
        ok = sz.success_at(m_theta, m_omega, 0.1)
        assert np.array_equal(ok, success(states))
        seen |= set(ok.tolist())
        rates = [sz.success_at(m_theta, m_omega, tau).mean() for tau in sz.TOLERANCES]
        assert rates == sorted(rates)
    assert seen == {True, False}
    test = rc.make_test_sets({"n_test_traj": 4, "n_test_starts": 60})
    model = Linear(-0.8 * K_LQR[0], -0.8 * K_LQR[1])
    evaluation = sz.evaluate(model, test)
    mse, success_rate = rc.evaluate(model, test)
    assert evaluation["test_mse"] == mse and sz.success_at(
        evaluation["m_theta"], evaluation["m_omega"], 0.1).mean() == success_rate


# ---- (d) probe diagnostics on known controllers ----
def test_linear_map_is_the_jacobian_of_sim_step() -> None:
    """sizes.linear_map equals the central-difference Jacobian of sim.step at upright under the torque
    u = k_theta*theta + k_omega*omega, for four pairs of gains. The spectral radius is computed from this map."""
    for k_theta, k_omega in ((-K_LQR[0], -K_LQR[1]), (-4.0, -1.0), (0.0, 0.0), (-30.0, -5.0)):
        one_step = lambda x: step(x, k_theta * x[0] + k_omega * x[1])  # noqa: E731
        eps = 1e-7
        J = np.column_stack([(one_step(np.array(axis) * eps) - one_step(-np.array(axis) * eps)) / (2 * eps)
                             for axis in ((1.0, 0.0), (0.0, 1.0))])  # (2, 2)
        assert np.allclose(J, sz.linear_map(k_theta, k_omega), rtol=1e-6, atol=1e-7)


def test_probe_of_the_expert() -> None:
    """The probe of the expert itself on the primary box, where it is unsaturated: zero near_mse, the expert's
    gains, no offset, a stable linearized loop, and zero gain error and plane residual."""
    diag = sz.probe_diagnostics(Expert(), "primary")
    assert np.all(np.abs(sz.probe_grid(*sz.PROBE_BOXES["primary"]) @ K_LQR) < U_MAX)  # unsaturated on this box
    assert diag["near_mse"] == 0.0
    assert np.allclose([diag["gain_theta"], diag["gain_omega"]], -K_LQR, rtol=1e-9, atol=1e-12)
    assert abs(diag["offset"]) < 1e-12
    assert diag["lin_stable"] == 1 and diag["spec_radius"] < 1
    assert diag["gain_error"] < 1e-9 and diag["plane_rms"] < 1e-12


def test_probe_of_a_too_weak_slope() -> None:
    """The probe reads a controller whose angle slope is too weak to beat gravity as unstable (spectral radius
    above 1), and iterating its linear map does make the state grow. With the same damping, the slope -6 is stable."""
    weak = Linear(-4.0, -K_LQR[1])          # slope above -5 N m/rad: gravity wins
    diag = sz.probe_diagnostics(weak, "primary")
    assert np.isclose(diag["gain_theta"], -4.0) and np.isclose(diag["gain_omega"], -K_LQR[1])
    assert diag["spec_radius"] > 1 and diag["lin_stable"] == 0
    A = sz.linear_map(diag["gain_theta"], diag["gain_omega"])
    x, norms = np.array([0.01, 0.0]), []
    for _ in range(1000):
        x = A @ x
        norms.append(np.linalg.norm(x))
    assert norms[-1] > 1e4 * 0.01 and norms[-1] > norms[499] > norms[99]
    # the same damping with a slope below -5 is stable
    assert sz.spectral_radius(-6.0, -K_LQR[1]) < 1


def test_probe_of_a_constant_offset() -> None:
    """The probe of a constant torque 0.3 gives the offset 0.3, zero gains, its mean squared distance from the
    expert as near_mse, and the unstable loop of zero gains."""
    diag = sz.probe_diagnostics(Linear(0.0, 0.0, 0.3), "primary")
    probe_points = sz.probe_grid(*sz.PROBE_BOXES["primary"])  # (41 * 41, 2): rows (theta, omega)
    assert np.isclose(diag["offset"], 0.3) and abs(diag["gain_theta"]) < 1e-9 and abs(diag["gain_omega"]) < 1e-9
    assert np.isclose(diag["near_mse"], np.mean((0.3 - expert(probe_points)) ** 2))
    assert diag["lin_stable"] == 0 and np.isclose(diag["spec_radius"], sz.spectral_radius(0.0, 0.0))


def test_probe_slope_of_a_piecewise_constant_model_is_the_plane_fit() -> None:
    """For a piecewise-constant torque (as a forest gives) the probe's angle gain is the slope of the least-squares
    plane, which is finite, and the probe grid is 41 x 41 points over the stated primary box."""
    diag = sz.probe_diagnostics(Sign(), "primary")
    probe_points = sz.probe_grid(*sz.PROBE_BOXES["primary"])  # (41 * 41, 2): rows (theta, omega)
    u = Sign().predict(probe_points)
    theta = probe_points[:, 0]
    # on a symmetric grid the plane's theta slope is sum(u*theta)/sum(theta^2)
    assert np.isclose(diag["gain_theta"], np.sum(u * theta) / np.sum(theta ** 2)) and np.isfinite(diag["gain_theta"])
    assert set(sz.PROBE_BOXES) == {"primary", "large", "small"} and len(probe_points) == 41 * 41
    assert np.isclose(probe_points[:, 0].max(), 0.05) and np.isclose(probe_points[:, 1].min(), -0.25)


def test_gain_error_is_zero_for_the_expert_and_grows_with_any_deviation() -> None:
    """gain_error is 0 at the expert's gains and grows with the deviation, for weaker and for stronger slopes alike.
    That makes it a slope measure that can be ranked, which the spectral radius is not."""
    K_theta, K_omega = sz.EXPERT_GAIN
    assert K_theta < 0 and K_omega < 0 and (K_theta, K_omega) == (-K_LQR[0], -K_LQR[1])
    assert sz.gain_error(K_theta, K_omega) == 0.0
    # the formula, one axis at a time
    assert np.isclose(sz.gain_error(0.5 * K_theta, K_omega), 0.5) and np.isclose(
        sz.gain_error(K_theta, 3.0 * K_omega), 2.0)
    # scaled expert slopes, read through the plane fit on the primary box (all of them unsaturated there)
    probe_points = sz.probe_grid(*sz.PROBE_BOXES["primary"])  # (41 * 41, 2): rows (theta, omega)
    err = {}
    for scale in (0.5, 0.8, 1.0, 1.25, 1.5):
        assert np.all(np.abs(scale * (probe_points @ K_LQR)) < U_MAX)
        err[scale] = sz.probe_diagnostics(Linear(scale * K_theta, scale * K_omega), "primary")["gain_error"]
        assert np.isclose(err[scale], np.sqrt(2) * abs(scale - 1), rtol=1e-9, atol=1e-12)
    assert err[1.0] < 1e-9
    assert err[0.8] > 0 and err[1.25] > 0                     # weaker and stronger both count
    assert err[0.5] > err[0.8] and err[1.5] > err[1.25]        # the larger deviation counts more
    # where the spectral radius ranks a stronger slope above the expert, gain_error does not
    assert sz.spectral_radius(3 * K_theta, 3 * K_omega) < sz.spectral_radius(K_theta, K_omega)
    assert sz.gain_error(3 * K_theta, 3 * K_omega) > sz.gain_error(K_theta, K_omega)


def test_plane_rms_is_zero_for_a_linear_controller_and_positive_for_a_step() -> None:
    """plane_rms is 0 for an unsaturated linear controller on every probe box, and for a step in theta it is the
    RMS residual of the least-squares plane. It shows when the plane describes a model badly."""
    linear = Linear(-0.6 * K_LQR[0], -0.6 * K_LQR[1], 0.1)
    for box, (theta_max, omega_max) in sz.PROBE_BOXES.items():
        # inside the torque limit on the box
        assert 0.6 * (theta_max * K_LQR[0] + omega_max * K_LQR[1]) + 0.1 < U_MAX
        assert sz.probe_diagnostics(linear, box)["plane_rms"] < 1e-12, box
    sign_diag = sz.probe_diagnostics(Sign(), "primary")
    probe_points = sz.probe_grid(*sz.PROBE_BOXES["primary"])  # (41 * 41, 2): rows (theta, omega)
    u = Sign().predict(probe_points)
    design = np.column_stack([np.ones(len(probe_points)), probe_points])  # (41 * 41, 3): columns 1, theta, omega
    coef = np.linalg.lstsq(design, u, rcond=None)[0]
    assert np.isclose(sign_diag["plane_rms"], np.sqrt(np.mean((u - design @ coef) ** 2)))
    assert sign_diag["plane_rms"] > 0.3


def test_share_of_test_pairs_in_the_boxes() -> None:
    """The description of the test sets gives their sizes and, per probe box, the share of the test pairs inside
    it: the shares grow with the box, and the primary share equals a count made here."""
    test = rc.make_test_sets({"n_test_traj": 4, "n_test_starts": 20})
    description = rs.test_set_description(test)
    shares = description["test_pairs_in_box"]
    assert description["n_test_pairs"] == len(test["y"]) == 4 * 200 and description["n_test_starts"] == 20
    assert set(shares) == set(sz.PROBE_BOXES)
    assert 0.0 < shares["small"] < shares["primary"] < shares["large"] < 1.0
    X = test["X"]
    inside = (np.abs(X[:, 0]) <= 0.05) & (np.abs(X[:, 1]) <= 0.25)
    assert shares["primary"] == inside.mean()


def test_warning_counter() -> None:
    """sizes.counted returns the result of the call with the number of ill-conditioning warnings, and passes every
    other warning on."""
    def noisy() -> int:
        warnings.warn("Ill-conditioned matrix (rcond=1e-20)", LinAlgWarning)
        warnings.warn("something else", UserWarning)
        return 7
    with warnings.catch_warnings(record=True) as outer:
        warnings.simplefilter("always")
        result, n_ill = sz.counted(noisy)
    assert (result, n_ill) == (7, 1) and [warning.category for warning in outer] == [UserWarning]


# ---- (e) leakage guards for ridge_wide ----
def small_data(n: int = 6, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A small expert dataset of n trajectories.

    Returns:
        X (n * 200, 2), the states (theta, omega); y (n * 200,), the expert torque; groups (n * 200,), the
        trajectory index of every pair.
    """
    x0, _, _ = expert_starts(np.random.default_rng(seed), n, batch=200)
    return expert_dataset(x0)


def test_selection_has_no_test_argument() -> None:
    """Neither select_all nor ridge_rows has a parameter for test data, so selection cannot be handed a test set."""
    assert not [name for name in inspect.signature(sz.select_all).parameters if "test" in name or "x0" in name]
    assert not [name for name in inspect.signature(sz.ridge_rows).parameters if "test" in name or "x0" in name]


class Recorder:
    """Wraps the real ridge pipeline and records what it is fit on and asked to predict."""
    # one entry per call: ("fit", X, mean held by the scaler, mean of the polynomial features of X) or ("predict", X)
    log = []

    def __init__(self, degree: int, alpha: float) -> None:
        self.degree, self.pipe = degree, baseline.make_pipeline(
            PolynomialFeatures(degree, include_bias=False), baseline.StandardScaler(), baseline.Ridge(alpha=alpha))

    def fit(self, X: np.ndarray, y: np.ndarray) -> Recorder:
        self.pipe.fit(X, y)
        features = PolynomialFeatures(self.degree, include_bias=False).fit_transform(X)
        Recorder.log.append(("fit", X.copy(), self.pipe[1].mean_.copy(), features.mean(axis=0)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Recorder.log.append(("predict", X.copy()))
        return self.pipe.predict(X)


def test_ridge_wide_folds_are_whole_trajectories_and_the_scaler_is_fit_inside(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The folds of select_all keep whole trajectories together, and ridge_rows fits each of its five models on
    the rows outside the fold only, the scaler included (its mean is the mean of those rows, not of all rows)."""
    X, y, groups = small_data()
    rng = np.random.default_rng(11)
    selection = sz.select_all(X, y, groups, copy.deepcopy(rng), model_seed_children(1)[0], sz.W_QUICK[:1],
                              RF_GRID[:1], MLP_GRID[:1])
    fold = selection["fold"]
    for traj in np.unique(groups):
        assert len(np.unique(fold[groups == traj])) == 1
    assert set(fold) == set(range(5))
    monkeypatch.setattr(baseline, "make_model", Recorder)
    Recorder.log.clear()
    sz.ridge_rows(X, y, groups, copy.deepcopy(rng), [{"degree": 3, "alpha": 1e-2}])
    fits = [entry for entry in Recorder.log if entry[0] == "fit"]
    preds = [entry for entry in Recorder.log if entry[0] == "predict"]
    assert len(fits) == len(preds) == 5
    full_mean = PolynomialFeatures(3, include_bias=False).fit_transform(X).mean(axis=0)
    for f in range(5):
        assert np.array_equal(fits[f][1], X[fold != f]) and np.array_equal(preds[f][1], X[fold == f])
        assert np.allclose(fits[f][2], fits[f][3]) and not np.allclose(fits[f][2], full_mean)


def test_ridge_wide_draws_no_random_numbers_and_changes_no_other_model() -> None:
    """Selection with and without the wide ridge grid leaves the generator in the same state (the state after one
    cross_validate call, as in run_compare.select) and gives the same folds, CV rows and choices for every other
    model. Adding ridge_wide therefore cannot change the committed models."""
    X, y, groups = small_data()
    child = model_seed_children(1)[0]
    rng_without, rng_with = np.random.default_rng(4), np.random.default_rng(4)
    without_wide = sz.select_all(X, y, groups, rng_without, child, None, RF_GRID[:2], MLP_GRID[:1])
    with_wide = sz.select_all(X, y, groups, rng_with, child, sz.W_QUICK, RF_GRID[:2], MLP_GRID[:1])
    assert rng_without.bit_generator.state == rng_with.bit_generator.state
    ref_rng = np.random.default_rng(4)
    baseline.cross_validate(X, y, groups, ref_rng)                 # what run_compare.select consumes
    assert ref_rng.bit_generator.state == rng_without.bit_generator.state
    drop_seconds = lambda rows: [{k: v for k, v in row.items() if k != "seconds"} for row in rows]  # noqa: E731
    for family in ("ridge", "rf", "mlp"):
        assert drop_seconds(without_wide["rows"][family]) == drop_seconds(with_wide["rows"][family])
    for method in ("ridge_degree1", "ridge_cv", "rf", "mlp"):
        assert drop_seconds([without_wide["chosen"][method]]) == drop_seconds([with_wide["chosen"][method]])
    assert np.array_equal(without_wide["fold"], with_wide["fold"])
    # the ridge rows equal one cross_validate call on the same generator, fold by fold
    ref_rows = baseline.cross_validate(X, y, groups, np.random.default_rng(4))
    assert [row["fold_mse"] for row in ref_rows] == [row["fold_mse"] for row in without_wide["rows"]["ridge"]]


def test_selection_does_not_depend_on_the_test_sets() -> None:
    """Two runs of one training set that differ only in their test sets give the same CV rows, settings and CV
    errors, while their test MSE differs. The chosen settings cannot depend on test data."""
    data_child, model_child = sz.training_children(5, 1, committed_size=5)[0]
    test_a = rc.make_test_sets(TINY)
    rng = np.random.default_rng(99)
    X_b, y_b, _ = expert_dataset(expert_starts(rng, 4, batch=500)[0])
    test_b = {"X": X_b, "y": y_b, "x0": expert_starts(rng, 20, batch=500)[0], "acceptance": test_a["acceptance"]}
    points_a, cv_a, _, _ = rs.run_set(5, 0, data_child, model_child, test_a, sz.W_QUICK, RF_GRID[:2], MLP_GRID[:1])
    points_b, cv_b, _, _ = rs.run_set(5, 0, data_child, model_child, test_b, sz.W_QUICK, RF_GRID[:2], MLP_GRID[:1])
    assert cv_a == cv_b
    assert [(point["model"], point["setting"], point["cv_mse"]) for point in points_a] == [
        (point["model"], point["setting"], point["cv_mse"]) for point in points_b]
    assert any(point_a["test_mse"] != point_b["test_mse"] for point_a, point_b in zip(points_a, points_b))


# ---- (f) the quick run is repeatable and writes the interface ----
def read_points(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a points CSV file as text: (the header row, the data rows)."""
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def test_quick_run_twice_gives_identical_points(tmp_path: Path) -> None:
    """Two quick runs give identical points (apart from the seconds column), CV tables and margins, and the points
    file has the columns of INTERFACE.txt with rates and diagnostics that are consistent with one another. The
    quick run also refuses to write into results/, so it cannot overwrite the numbers of the paper."""
    with pytest.raises(ValueError):
        rs.check_out(rs.QUICK, HERE / "results")
    for name in ("a", "b"):
        rs.run_and_write(rs.QUICK, tmp_path / name, echo=False)
    header, rows_a = read_points(tmp_path / "a" / "sizes_points.csv")
    header_b, rows_b = read_points(tmp_path / "b" / "sizes_points.csv")
    assert header == header_b == INTERFACE_COLUMNS == rs.COLUMNS
    n_rows = len(rs.QUICK["sizes"]) * rs.QUICK["n_sets"] * len(sz.MODELS)
    assert len(rows_a) == len(rows_b) == n_rows
    keep = [i for i, column in enumerate(header) if column != "seconds"]
    assert [[row[i] for i in keep] for row in rows_a] == [[row[i] for i in keep] for row in rows_b]
    assert (tmp_path / "a" / "sizes_cv_table.csv").read_text() == (tmp_path / "b" / "sizes_cv_table.csv").read_text()
    margins_a, margins_b = np.load(tmp_path / "a" / "sizes_margins.npz"), np.load(tmp_path / "b" / "sizes_margins.npz")
    for key in ("m_theta", "m_omega"):
        assert margins_a[key].dtype == np.float32 and margins_a[key].shape == (n_rows, rs.QUICK["n_test_starts"])
        assert np.array_equal(margins_a[key], margins_b[key])
    for filename in ("sizes.json", "sizes_log.txt"):
        assert (tmp_path / "a" / filename).exists()
    info = json.loads((tmp_path / "a" / "sizes.json").read_text(encoding="utf-8"))
    assert info["n_test_starts"] == rs.QUICK["n_test_starts"]
    assert info["n_test_pairs"] == rs.QUICK["n_test_traj"] * 200
    # the written shares equal shares computed here from the quick test set
    X_test = rc.make_test_sets(rs.QUICK)["X"]
    assert info["test_pairs_in_box"] == {box: sz.share_in_box(X_test, box) for box in sz.PROBE_BOXES}
    column_index = {column: header.index(column) for column in header}
    n_starts = rs.QUICK["n_test_starts"]
    for row in rows_a:
        value = lambda column: float(row[column_index[column]])  # noqa: E731
        # each rate is a whole number of starts out of n_starts, and a wider tolerance never succeeds less
        rates = [value(column) for column in ("success_tol005", "success", "success_tol020", "success_tol050")]
        assert all(abs(rate * n_starts - round(rate * n_starts)) < 1e-9 for rate in rates)
        assert rates == sorted(rates)
        for suffix in rs.BOX_SUFFIX.values():
            # the written gain error, spectral radius and stability flag follow from the written gains
            assert close(value("gain_error" + suffix),
                         sz.gain_error(value("gain_theta" + suffix), value("gain_omega" + suffix)), 1e-12)
            assert close(value("spec_radius" + suffix),
                         sz.spectral_radius(value("gain_theta" + suffix), value("gain_omega" + suffix)), 1e-12)
            assert int(row[column_index["lin_stable" + suffix]]) == int(value("spec_radius" + suffix) < 1.0)


# ---- (g) the pilot of the wide grid ----
def forbid(*_: object, **__: object) -> NoReturn:
    """Stands in for every way to a test set or a test stream; the pilot must never call it."""
    raise AssertionError("the pilot touched a test set or a test stream")


@pytest.fixture
def pilot_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, dict[str, list]]:
    """Both pilot commands at size 10, writing into tmp_path, with every way to a test set blocked and every
    generator the pilot builds recorded.

    Returns:
        (the folder the pilot wrote into, {"candidate" or "default": the seeds of the generators that run built}).
    """
    monkeypatch.setattr(pilot, "HERE", tmp_path)
    monkeypatch.setattr(rc, "make_test_sets", forbid)
    monkeypatch.setattr(data_module, "streams", forbid)
    monkeypatch.setattr(sz, "streams", forbid)
    seeds, real_rng = [], np.random.default_rng

    def recording_rng(seed: object = None, *args: object, **kwargs: object) -> np.random.Generator:
        seeds.append(seed)
        return real_rng(seed, *args, **kwargs)
    monkeypatch.setattr(np.random, "default_rng", recording_rng)
    runs = {}
    for name, argv in (("candidate", ["--candidate", "--sizes", "10"]), ("default", ["--sizes", "10"])):
        seeds.clear()
        pilot.main(argv)
        runs[name] = list(seeds)
    return tmp_path / "results_pilot_partial", runs


def read_dicts(path: Path) -> list[dict[str, str]]:
    """Read a CSV file as text: one dict per data row, keyed by the header."""
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_pilot_uses_stream_8_only_and_no_test_set(pilot_runs: tuple) -> None:
    """Every generator the pilot builds is seeded with a pilot child of stream 8, in order, and the pilot writes
    its four files into its partial folder only. The pilot therefore cannot have seen a test set or a training set
    of the size run."""
    out, runs = pilot_runs
    want = [child.spawn_key for child in sz.pilot_children(10)]
    assert want == [(8, 0, k) for k in range(sz.PILOT_SETS)]
    for name, seeds in runs.items():
        assert all(isinstance(seed, np.random.SeedSequence) and seed.entropy == MASTER_SEED for seed in seeds), name
        assert [seed.spawn_key for seed in seeds] == want, name
    assert sorted(path.name for path in out.iterdir()) == ["pilot_ridge_grid.csv", "pilot_ridge_grid_first.csv",
                                                           "pilot_ridge_grid_first_log.txt", "pilot_ridge_grid_log.txt"]
    assert not (out.parent / "results").exists()


def test_pilot_candidate_and_default_differ_only_by_the_extensions(pilot_runs: tuple) -> None:
    """The table of the candidate grid and the table of the frozen grid W hold their grids in order, the frozen
    table adds only settings of the extensions that W_EXTEND switches on, and the settings both share have equal
    rows (apart from the best flag). Both logs name their command and their extensions."""
    out, _ = pilot_runs
    first, frozen = read_dicts(out / "pilot_ridge_grid_first.csv"), read_dicts(out / "pilot_ridge_grid.csv")
    setting_of = lambda row: (int(row["degree"]), float(row["alpha"]))  # noqa: E731
    candidate = {(setting["degree"], setting["alpha"]) for setting in sz.wide_grid()}
    assert [setting_of(row) for row in first] == [
        (setting["degree"], setting["alpha"]) for setting in sz.wide_grid()]
    assert [setting_of(row) for row in frozen] == [(setting["degree"], setting["alpha"]) for setting in sz.W]
    extra = [setting_of(row) for row in frozen if setting_of(row) not in candidate]
    for degree, alpha in extra:
        assert (sz.W_EXTEND["degree"] and degree in sz.W_EXTRA_DEGREES) or (
            sz.W_EXTEND["alpha"] and alpha == sz.W_EXTRA_ALPHA)
    assert len(frozen) == len(first) + len(extra)
    frozen_by_setting = {setting_of(row): row for row in frozen}
    for row in first:
        same = frozen_by_setting[setting_of(row)]
        assert {k: v for k, v in row.items() if k != "best"} == {k: v for k, v in same.items() if k != "best"}
    log_first = (out / "pilot_ridge_grid_first_log.txt").read_text(encoding="utf-8")
    log_frozen = (out / "pilot_ridge_grid_log.txt").read_text(encoding="utf-8")
    assert log_first.startswith("command: python pilot_ridge_grid.py --candidate --sizes 10;")
    assert log_frozen.startswith("command: python pilot_ridge_grid.py --sizes 10;")
    assert f"({len(first)} settings), extensions switched on: {pilot.NO_EXTENSION}" in log_first
    assert f"({len(frozen)} settings), extensions switched on: {sz.W_EXTEND}" in log_frozen


def bowl_table(grid: list[dict], degree: int, alpha: float) -> dict:
    """A hand-made pilot table for one size whose mean CV MSE is lowest at (degree, alpha); its best row."""
    rows = [{"degree": setting["degree"], "alpha": setting["alpha"],
             "mean_cv_mse": 0.01 + (setting["degree"] - degree) ** 2 + np.log10(setting["alpha"] / alpha) ** 2}
            for setting in grid]
    return min(rows, key=lambda row: row["mean_cv_mse"])


def test_pilot_verdict_on_three_hand_made_tables() -> None:
    """The pilot rule on tables whose best setting I place by hand: inside the grid (W stays as it is), on an edge
    before the extension (the extensions are asked for, once), and on an edge after the extension (W stays, and
    the paper says so). The printed rule lines are checked with the verdict."""
    no_ext, both = dict(pilot.NO_EXTENSION), {"degree": True, "alpha": True}
    candidate, extended = sz.wide_grid(), sz.wide_grid(True, True)
    # 1. inside the grid: no edge, W stays as it is
    best = {10: bowl_table(candidate, 5, 1e-2), 160: bowl_table(candidate, 13, 1e-4)}
    edges, extend = pilot.verdict(best, candidate)
    assert extend == no_ext and not any(hit for size_edges in edges.values() for hit in size_edges.values())
    assert pilot.rule_lines(extend, no_ext) == ["rule: no best setting on an edge; W is frozen as it is"]
    # 2. on an edge before the extension: both extensions are asked for, once
    best = {10: bowl_table(candidate, 5, 1e-2), 160: bowl_table(candidate, 15, 1e-6)}
    assert (best[160]["degree"], best[160]["alpha"]) == (15, 1e-6)
    edges, extend = pilot.verdict(best, candidate)
    assert edges[160] == {"highest_degree": True, "smallest_alpha": True} and extend == both
    assert edges[10] == {"highest_degree": False, "smallest_alpha": False}
    assert pilot.rule_lines(extend, no_ext)[0].startswith("rule: extend W once (degree, alpha)")
    lines = pilot.rule_lines(extend, no_ext, candidate=True, frozen=both)
    assert lines[0] == "rule: extend W once (degree, alpha)" and "as the rule asks" in lines[1]
    assert "the rule asks for" in pilot.rule_lines(extend, no_ext, candidate=True, frozen=no_ext)[1]
    _, only_alpha = pilot.verdict({160: bowl_table(candidate, 9, 1e-6)}, candidate)
    assert only_alpha == {"degree": False, "alpha": True}
    # 3. on an edge after the extension: W stays, and the paper says so
    best = {10: bowl_table(extended, 5, 1e-2), 160: bowl_table(extended, 21, 1e-8)}
    edges, extend = pilot.verdict(best, extended)
    assert edges[160] == {"highest_degree": True, "smallest_alpha": True} and extend == both
    assert pilot.rule_lines(extend, both) == [
        "rule: still on an edge after the extension (degree, alpha): W stays; the paper says so"]
    # the old edges are no edges of the extended grid
    _, extend = pilot.verdict({160: bowl_table(extended, 15, 1e-6)}, extended)
    assert extend == no_ext


# ---- (h) torques above the limit are clipped everywhere an error or a rollout is computed ----
BIG = 5.0 * U_MAX  # a raw model output far above the torque limit


def test_clipping_in_the_cv_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model whose raw output is +BIG or -BIG gets, fold by fold, the CV error of the clipped torque and not the
    error of the raw output, in the ridge CV (baseline.cross_validate) and in the forest and MLP CV (grouped_cv)."""
    X, y, groups = small_data()
    assert np.abs(y).max() <= U_MAX
    fold = baseline.trajectory_folds(groups, np.random.default_rng(7))
    for c in (BIG, -BIG):   # c: the raw constant output of the stand-in model
        want = [float(np.mean((np.sign(c) * U_MAX - y[fold == f]) ** 2)) for f in range(5)]
        raw = [float(np.mean((c - y[fold == f]) ** 2)) for f in range(5)]
        # ridge and wide ridge: baseline.cross_validate builds its models with make_model
        monkeypatch.setattr(baseline, "make_model", lambda degree, alpha, c=c: Constant(c))
        (row,) = sz.ridge_rows(X, y, groups, np.random.default_rng(7), [{"degree": 1, "alpha": 1.0}])
        assert row["fold_mse"] == want and row["fold_mse"] != raw
        # forest and MLP: compare.grouped_cv on the same folds
        (row,) = compare.grouped_cv(lambda c=c, **_: Constant(c), [{}], X, y, fold)
        assert row["fold_mse"] == want and close(row["cv_mse"], np.mean(want), 1e-12)


def test_clipping_in_the_test_mse_and_the_closed_loop() -> None:
    """sizes.evaluate scores a constant output of BIG as U_MAX in the test MSE, and its rollout of a controller
    whose raw torque exceeds the limit is the rollout of the torque clipped by hand, state by state."""
    test = rc.make_test_sets({"n_test_traj": 2, "n_test_starts": 30})
    evaluation = sz.evaluate(Constant(BIG), test)
    assert evaluation["test_mse"] == float(np.mean((U_MAX - test["y"]) ** 2))
    assert evaluation["test_mse"] < float(np.mean((BIG - test["y"]) ** 2))
    strong = Linear(-10.0 * K_LQR[0], -10.0 * K_LQR[1])
    assert np.abs(strong.predict(test["x0"])).max() > U_MAX
    assert np.abs(baseline.as_policy(strong)(test["x0"])).max() <= U_MAX
    states, torques = rollout(baseline.as_policy(strong), test["x0"])  # (30, 201, 2) and (30, 200)
    assert np.abs(torques).max() <= U_MAX and np.isclose(np.abs(torques).max(), U_MAX)
    evaluation = sz.evaluate(strong, test)
    assert np.array_equal(evaluation["states"], states)
    clipped_by_hand, _ = rollout(lambda x: np.clip(strong.predict(x), -U_MAX, U_MAX), test["x0"])
    assert np.array_equal(evaluation["states"], clipped_by_hand)


def test_clipping_in_the_probe_diagnostics() -> None:
    """The probe computes near_mse and the plane fit from the clipped torque of a model, not from its raw output:
    for a controller that saturates on the primary box they equal the values I compute here from the clipped
    torque."""
    strong = Linear(-10.0 * K_LQR[0], -10.0 * K_LQR[1])
    probe_points = sz.probe_grid(*sz.PROBE_BOXES["primary"])  # (41 * 41, 2): rows (theta, omega)
    raw = strong.predict(probe_points)
    assert np.abs(raw).max() > U_MAX
    u = np.clip(raw, -U_MAX, U_MAX)
    diag = sz.probe_diagnostics(strong, "primary")
    assert close(diag["near_mse"], np.mean((u - expert(probe_points)) ** 2), 1e-12)
    assert not np.isclose(diag["near_mse"], np.mean((raw - expert(probe_points)) ** 2))
    design = np.column_stack([np.ones(len(probe_points)), probe_points])  # (41 * 41, 3): columns 1, theta, omega
    coef = np.linalg.lstsq(design, u, rcond=None)[0]
    assert np.allclose([diag["offset"], diag["gain_theta"], diag["gain_omega"]], coef, rtol=1e-12, atol=1e-12)
    assert diag["plane_rms"] > 0.0 and abs(diag["gain_theta"]) < 10.0 * K_LQR[0]
    assert close(sz.probe_diagnostics(Constant(BIG), "primary")["offset"], U_MAX, 1e-12)
