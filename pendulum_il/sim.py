"""Pendulum simulator, LQR expert, batched rollouts and the success test.

Everything here is deterministic: randomness enters only through the starting states that callers pass in.
Angles are measured from upright (theta = 0 is the inverted position), wrapped to [-pi, pi).

Inputs: none. The constants below are those of Gymnasium's Pendulum-v1 and the success rule of the design.
Outputs: none. The module only defines functions and the expert's gain K_LQR; it is imported, not run:
    from pendulum_il.sim import expert, rollout, success
A state is always the pair (theta in rad, omega in rad/s); a batch of n states is an array of shape (n, 2).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import solve_continuous_are

# A policy maps a batch of states (n, 2) to n torques (N m); rollout() calls it once per time step.
Policy = Callable[[np.ndarray], np.ndarray]

# ---- Constants ----
# Gymnasium Pendulum-v1 constants
G, M, L = 10.0, 1.0, 1.0   # gravity (m/s^2), mass (kg), length (m)
DT = 0.05            # s per step
U_MAX = 2.0          # torque limit
W_MAX = 8.0          # angular-velocity limit (rad/s)
T_STEPS = 200        # 10 s horizon
TAIL = 20            # success is judged on the last 20 sampled states (1 s)
TH_TOL, W_TOL = 0.1, 0.5     # success tolerances: |theta| in rad, |omega| in rad/s

A_GAIN = 3 * G / (2 * L)     # 15: gravity term of theta_ddot
B_GAIN = 3.0 / (M * L ** 2)  # 3: torque term of theta_ddot


# ---- Dynamics ----
def wrap(th: np.ndarray | float) -> np.ndarray | float:
    """Map angles to [-pi, pi).

    Args:
        th: Angle or array of angles (rad), any shape.

    Returns:
        The same angles wrapped to [-pi, pi), same shape.
    """
    return (th + np.pi) % (2 * np.pi) - np.pi


def step(x: np.ndarray, u: np.ndarray | float) -> np.ndarray:
    """One Gymnasium Pendulum-v1 step (semi-implicit Euler) for a batch of states x[..., (theta, omega)].

    The velocity is updated first and the angle then moves with the NEW velocity. The torque is clipped to
    +-U_MAX and the new velocity to +-W_MAX, as Gymnasium does.

    Args:
        x: States, shape (..., 2), last axis (theta in rad, omega in rad/s).
        u: Torques (N m), shape (...) matching the batch, or one number.

    Returns:
        The next states, shape (..., 2), with theta wrapped to [-pi, pi).
    """
    theta, omega = x[..., 0], x[..., 1]
    u = np.clip(u, -U_MAX, U_MAX)
    omega_next = np.clip(omega + (A_GAIN * np.sin(theta) + B_GAIN * u) * DT, -W_MAX, W_MAX)
    theta_next = wrap(theta + omega_next * DT)
    return np.stack([theta_next, omega_next], axis=-1)


# ---- Expert ----
def lqr_gain(q: tuple[float, float] = (10.0, 1.0), r: float = 1.0) -> np.ndarray:
    """LQR on the continuous-time linearization about upright: theta_ddot = 15 theta + 3 u.

    Args:
        q: Diagonal of the state cost matrix Q, (weight on theta, weight on omega).
        r: Torque cost R (a 1 x 1 matrix).

    Returns:
        The gain K, shape (2,), for the control law u = -K x.
    """
    A = np.array([[0.0, 1.0], [A_GAIN, 0.0]])
    B = np.array([[0.0], [B_GAIN]])
    Q, R = np.diag(q), np.array([[r]])
    P = solve_continuous_are(A, B, Q, R)
    return (np.linalg.solve(R, B.T @ P)).ravel()  # u = -K x


K_LQR = lqr_gain()


def expert(x: np.ndarray) -> np.ndarray:
    """Clipped LQR torque for a batch of states (the 'answer key' the learners imitate).

    Args:
        x: States, shape (n, 2) or one state of shape (2,); the angle may be unwrapped.

    Returns:
        Torques (N m), shape (n,), clipped to +-U_MAX.
    """
    x = np.atleast_2d(x)
    wrapped = np.column_stack([wrap(x[:, 0]), x[:, 1]])  # (n, 2), so the gain always sees an angle in [-pi, pi)
    return np.clip(-(wrapped @ K_LQR), -U_MAX, U_MAX)


# ---- Closed loop ----
def rollout(policy: Policy, x0: np.ndarray, steps: int = T_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Run many starts at once. policy maps an (n, 2) state batch to n torques (one call per time step).

    Args:
        policy: Controller under test; called once per time step with the current states of all starts.
        x0: Starting states, shape (n, 2).
        steps: Number of time steps of DT seconds each.

    Returns:
        The states, shape (n, steps + 1, 2) (the start included), and the torques actually applied,
        shape (n, steps), already clipped.
    """
    x = np.asarray(x0, dtype=float)
    states, torques = [x], []
    for _ in range(steps):
        u = np.clip(np.asarray(policy(x), dtype=float).reshape(-1), -U_MAX, U_MAX)
        torques.append(u)
        x = step(x, u)
        states.append(x)
    return np.stack(states, axis=1), np.stack(torques, axis=1)


def success(states: np.ndarray) -> np.ndarray:
    """True where |theta| < 0.1 rad and |omega| < 0.5 rad/s at every one of the last 20 sampled states.

    Args:
        states: Rollout states, shape (n, steps + 1, 2).

    Returns:
        Boolean array of shape (n,), one verdict per start.
    """
    tail = states[:, -TAIL:, :]  # (n, TAIL, 2): the last second of each rollout
    return np.all((np.abs(tail[..., 0]) < TH_TOL) & (np.abs(tail[..., 1]) < W_TOL), axis=1)
