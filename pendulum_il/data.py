"""Seeds, starting states and datasets.

One master seed is split with numpy's SeedSequence into independent streams, so the training data, the test
trajectories and the closed-loop test starts never share random numbers:
  stream 0: Gymnasium check and the expert-coverage estimate
  stream 1: the 100 test trajectories (torque MSE)
  stream 2: the 500 closed-loop test starts
  stream 3: training data, split again into one child per training seed

Inputs: none besides the master seed below. Outputs: none; the module is imported, not run:
    from pendulum_il.data import expert_dataset, expert_starts, streams
"""
from __future__ import annotations

import numpy as np

from .sim import T_STEPS, W_MAX, expert, rollout, success

MASTER_SEED = 20261109


# ---- Seed streams ----
def streams(master: int = MASTER_SEED) -> dict[str, np.random.SeedSequence]:
    """Split the master seed into the four data streams listed in the module text.

    Args:
        master: The master seed.

    Returns:
        The streams under the keys "check", "test_traj", "test_starts" and "train" (children 0 to 3).
    """
    check, test_traj, test_starts, train = np.random.SeedSequence(master).spawn(4)
    return {"check": check, "test_traj": test_traj, "test_starts": test_starts, "train": train}


# ---- Starting states ----
def uniform_starts(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw n starts uniformly over the whole state box: theta in [-pi, pi), omega in [-W_MAX, W_MAX).

    Args:
        rng: Random generator; it is advanced by 2 n draws (all angles first, then all velocities).
        n: Number of starts.

    Returns:
        Starting states, shape (n, 2).
    """
    return np.column_stack([rng.uniform(-np.pi, np.pi, n), rng.uniform(-W_MAX, W_MAX, n)])


def expert_starts(rng: np.random.Generator, n: int, batch: int = 4000) -> tuple[np.ndarray, int, int]:
    """Rejection sampling: draw uniform starts, keep those the expert stabilizes, until n are kept.

    Args:
        rng: Random generator; it is advanced by whole batches, so the same n and batch always consume the
            same number of draws.
        n: Number of starts to keep.
        batch: Uniform starts drawn (and rolled out under the expert) per round.

    Returns:
        The first n kept starts, shape (n, 2); the number of uniform draws it took; and the number of those
        the expert stabilized (so the acceptance rate can be reported).
    """
    kept_batches, draws = [], 0
    while sum(len(kept) for kept in kept_batches) < n:
        x0 = uniform_starts(rng, batch)
        draws += batch
        states, _ = rollout(expert, x0)
        kept_batches.append(x0[success(states)])
    accepted = int(sum(len(kept) for kept in kept_batches))
    kept_starts = np.concatenate(kept_batches)
    return kept_starts[:n], draws, accepted


# ---- Datasets ----
def expert_dataset(x0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expert trajectories from the given starts, as (state, torque) pairs.

    Args:
        x0: Starting states, shape (n, 2).

    Returns:
        Inputs X, shape (n*200, 2) = (theta, omega) at t = 0..199; targets y, shape (n*200,) = expert torque at
        those states; and groups, shape (n*200,) = trajectory index of each pair (for grouped folds).
    """
    states, torques = rollout(expert, x0, T_STEPS)
    n = len(x0)
    X = states[:, :-1, :].reshape(-1, 2)   # drop the final state: no torque is applied there
    y = torques.reshape(-1)
    groups = np.repeat(np.arange(n), T_STEPS)
    return X, y, groups
