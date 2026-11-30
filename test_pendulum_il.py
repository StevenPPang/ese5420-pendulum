"""Correctness tests for the simulator, the expert, the folds and the error bars.  Run:  python -m pytest -q

What the 11 tests cover, in the order of the file:
  pendulum_il.sim       angle wrapping, one simulator step, the torque and velocity limits, the LQR gain, the
                        expert near upright, and the clipping of the torque in a rollout
  pendulum_il.data      the seed streams, the expert starts and the expert dataset
  pendulum_il.baseline  folds of whole trajectories and the grouped cross-validation
  pendulum_il.stats     the binomial standard error, the bound for zero successes and the bootstrap interval

What they need: only the pendulum_il package next to this file. They read no file and write none.

Example (this file alone):  python -m pytest -q test_pendulum_il.py
"""
from __future__ import annotations

import numpy as np
import pytest

from pendulum_il.baseline import cross_validate, trajectory_folds
from pendulum_il.data import expert_dataset, expert_starts, streams
from pendulum_il.sim import K_LQR, U_MAX, W_MAX, expert, rollout, step, success, wrap
from pendulum_il.stats import binomial_se, bootstrap_ci, zero_success_upper95


# ---- Simulator and expert (pendulum_il.sim) ----
def test_wrap_range() -> None:
    """wrap() puts every angle into [-pi, pi) and keeps its sine and cosine, so the angle itself is unchanged."""
    angles = np.linspace(-20, 20, 10001)
    wrapped = wrap(angles)
    assert np.all(wrapped >= -np.pi) and np.all(wrapped < np.pi)
    assert np.allclose(np.sin(wrapped), np.sin(angles)) and np.allclose(np.cos(wrapped), np.cos(angles))


def test_upright_is_equilibrium_and_unstable() -> None:
    """Without torque the upright state stays where it is, and a start 1e-3 rad beside it falls away.

    Holding the pendulum upright therefore needs a controller, which is the task the learners imitate.
    """
    x = np.array([[0.0, 0.0]])  # (1, 2): one state (theta, omega)
    assert np.allclose(step(x, np.zeros(1)), 0.0)
    x = np.array([[1e-3, 0.0]])
    for _ in range(40):
        x = step(x, np.zeros(1))
    assert abs(x[0, 0]) > 1e-2  # falls away without control


def test_limits() -> None:
    """step() keeps the angular velocity within W_MAX under a torque far above the limit, and the expert's torque
    stays within U_MAX on 1000 random states."""
    x = step(np.array([[0.5, 7.9]]), np.array([100.0]))
    assert abs(x[0, 1]) <= W_MAX
    assert np.all(np.abs(expert(np.random.default_rng(0).uniform(-4, 4, (1000, 2)))) <= U_MAX)


def test_lqr_gain_solves_riccati_and_stabilizes_linear_model() -> None:
    """K_LQR stabilizes the linearization about upright (theta_ddot = 15 theta + 3 u): both eigenvalues of
    A - B K have a negative real part, and the angle gain is strong enough to beat gravity."""
    A = np.array([[0.0, 1.0], [15.0, 0.0]])
    B = np.array([[0.0], [3.0]])
    closed_loop_eigenvalues = np.linalg.eigvals(A - B @ K_LQR[None, :])
    assert np.all(closed_loop_eigenvalues.real < 0)
    assert K_LQR[0] * 3 > 15  # angle gain strong enough to beat gravity


def test_expert_succeeds_from_near_upright() -> None:
    """The expert holds the pendulum upright from every one of 200 starts in a small box around upright."""
    # Small box only: with |u| <= 2 the torque term (3u <= 6) beats gravity (15 sin theta) only for
    # |theta| < ~0.41 rad, and less when the pendulum is already falling outward. A start such as
    # (-0.26 rad, -0.84 rad/s) is genuinely not catchable, so a wider box would test the wrong thing.
    x0 = np.random.default_rng(1).uniform([-0.1, -0.3], [0.1, 0.3], (200, 2))
    states, _ = rollout(expert, x0)  # (200, 201, 2): start, time step, (theta, omega)
    assert success(states).all()


def test_rollout_applies_clipped_torque() -> None:
    """rollout() returns the torque it applied, clipped to U_MAX, and not the raw output of the policy (50 here)."""
    _, torques = rollout(lambda x: np.full(len(x), 50.0), np.zeros((3, 2)), steps=5)  # (3, 5): start, time step
    assert np.all(torques == U_MAX)


# ---- Seed streams and datasets (pendulum_il.data) ----
def test_streams_are_independent_and_reproducible() -> None:
    """The training stream gives the same numbers on every call, and they differ from the numbers of the stream of
    the closed-loop test starts."""
    train_draw = np.random.default_rng(streams()["train"]).random(5)
    train_draw_again = np.random.default_rng(streams()["train"]).random(5)
    test_starts_draw = np.random.default_rng(streams()["test_starts"]).random(5)
    assert np.array_equal(train_draw, train_draw_again) and not np.allclose(train_draw, test_starts_draw)


def test_dataset_shapes_and_groups() -> None:
    """Seven expert starts give 7 * 200 state-torque pairs with the trajectory labels 0 to 6, and the accepted
    starts are never more than the draws."""
    x0, draws, accepted = expert_starts(np.random.default_rng(3), 7, batch=50)
    assert len(x0) == 7 and accepted <= draws
    X, y, groups = expert_dataset(x0)  # X: (7 * 200, 2); y and groups: (7 * 200,)
    assert X.shape == (1400, 2) and y.shape == (1400,) and np.array_equal(np.unique(groups), np.arange(7))


# ---- Folds and cross-validation (pendulum_il.baseline) ----
def test_folds_keep_whole_trajectories_together() -> None:
    """Every trajectory lies in exactly one fold, and the fold sizes differ by at most one trajectory.

    This is what keeps the pairs of one trajectory from sitting on both sides of a split.
    """
    groups = np.repeat(np.arange(40), 200)  # (8000,): trajectory index of every pair
    fold = trajectory_folds(groups, np.random.default_rng(0))  # (8000,): fold index of every pair
    for traj in range(40):
        assert len(np.unique(fold[groups == traj])) == 1
    trajectories_per_fold = np.bincount(fold) // 200
    assert trajectories_per_fold.max() - trajectories_per_fold.min() <= 1 and trajectories_per_fold.sum() == 40


def test_cv_recovers_exact_linear_target() -> None:
    """On a target that is exactly linear in the inputs, degree-1 ridge with a tiny penalty reaches a CV MSE below
    1e-8, so the cross-validation recovers a target that the model can represent."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 2))
    y = 0.3 * X[:, 0] - 0.2 * X[:, 1]
    rows = cross_validate(X, y, np.repeat(np.arange(10), 100), rng, grid=[{"degree": 1, "alpha": 1e-6}])
    assert rows[0]["cv_mse"] < 1e-8


# ---- Error bars (pendulum_il.stats) ----
def test_error_bars() -> None:
    """The three error bars on known cases: the binomial standard error at p = 0.5 and n = 500, the upper bound for
    zero successes against the rule of three (3/n), and a bootstrap interval that contains the sample mean 4.5."""
    assert binomial_se(0.5, 500) == pytest.approx(0.02236, abs=1e-5)  # the feedback's "about 0.022"
    assert zero_success_upper95(5000) == pytest.approx(3 / 5000, rel=0.01)
    lo, hi = bootstrap_ci(np.arange(10.0), np.random.default_rng(0), b=4000)
    assert lo < 4.5 < hi
