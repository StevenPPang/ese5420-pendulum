"""Step 1: check this simulator against Gymnasium's Pendulum-v1, and measure how many uniform starts the expert
stabilizes.  Run:  python check_gym.py   (writes results/check_gym.json)

Inputs: none (no command-line options, no data files). Every random number comes from the "check" stream of
MASTER_SEED in pendulum_il/data.py.
Outputs: results/check_gym.json (results/ is created if it is missing); the same JSON text is printed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from pendulum_il.data import expert_starts, streams, uniform_starts
from pendulum_il.sim import K_LQR, T_STEPS, U_MAX, expert, rollout, step, success, wrap
from pendulum_il.stats import binomial_se

# ---- Configuration ----
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
N_COVERAGE_STARTS = 4000    # accepted starts to collect for the coverage estimate (and the size of one batch)


# ---- Comparison with Gymnasium ----
def _float32_torque(u: float) -> float:
    """Round a torque to float32 and back. Gymnasium stores the action as float32: give both the same value."""
    return float(np.float32(u))


def _one_step_check(env: gym.Env, rng: np.random.Generator, n_runs: int) -> tuple[float, list[dict[str, Any]]]:
    """(a) One-step check: from Gymnasium's own state, does this step() give Gymnasium's next state?

    Runs alternate between expert torques (even runs) and uniform random torques (odd runs).

    Args:
        env: The Gymnasium Pendulum-v1 environment.
        rng: The generator; per run it gives the reset seed, the start and, in odd runs, one torque per step.
        n_runs: Number of runs of T_STEPS steps each.

    Returns:
        (the largest one-step difference over all runs, one dict per run with its kind of torques and its largest
        one-step difference). A difference is the larger of |theta| [rad] (wrapped) and |omega| [rad/s].
    """
    worst, runs = 0.0, []
    for run_index in range(n_runs):
        env.reset(seed=int(rng.integers(1 << 31)))
        env.unwrapped.state = uniform_starts(rng, 1)[0].copy()
        use_expert = run_index % 2 == 0
        run_max = 0.0
        for _ in range(T_STEPS):
            before = np.array(env.unwrapped.state, dtype=float)
            u = float(expert(before)[0]) if use_expert else float(rng.uniform(-U_MAX, U_MAX))
            u = _float32_torque(u)
            ours = step(before, u)
            env.step(np.array([u], dtype=np.float32))
            theta_gym, omega_gym = env.unwrapped.state
            run_max = max(run_max, float(abs(wrap(theta_gym - ours[0]))), float(abs(omega_gym - ours[1])))
        worst = max(worst, run_max)
        runs.append({"torques": "expert" if use_expert else "random", "one_step_max_abs_diff": run_max})
    return worst, runs


def _gym_expert_run(env: gym.Env, start: np.ndarray) -> np.ndarray:
    """Run the expert in Gymnasium from one start for T_STEPS steps.

    Args:
        env: The Gymnasium Pendulum-v1 environment.
        start: The starting state (2,) = (theta [rad], omega [rad/s]).

    Returns:
        The visited states (T_STEPS + 1, 2), the start included, with the angle wrapped to [-pi, pi).
    """
    env.reset(seed=0)
    env.unwrapped.state = start.copy()
    states = [start.copy()]
    for _ in range(T_STEPS):
        u = _float32_torque(float(expert(np.array(env.unwrapped.state))[0]))
        env.step(np.array([u], dtype=np.float32))
        states.append(np.array(env.unwrapped.state, dtype=float))
    states = np.array(states)
    states[:, 0] = wrap(states[:, 0])
    return states


def _outcome_check(env: gym.Env, rng: np.random.Generator, n_agree: int) -> dict[str, Any]:
    """(b) Outcome check: from the same starts, do the two simulators agree on whether the expert succeeds?

    Args:
        env: The Gymnasium Pendulum-v1 environment.
        rng: The generator; it gives the n_agree uniform starts in one draw.
        n_agree: Number of starts.

    Returns:
        The agreement rate, both success rates, and how far apart the two simulators' states get over whole runs
        (the largest absolute difference in theta [rad, wrapped] or omega [rad/s] of each run: its median, its
        maximum, and the number of runs above 0.1).
    """
    x0 = uniform_starts(rng, n_agree)                   # (n_agree, 2)
    ours_ok = success(rollout(expert, x0)[0])           # (n_agree,) boolean
    gym_ok, max_divergence = [], []
    for start in x0:
        gym_states = _gym_expert_run(env, start)        # (T_STEPS + 1, 2)
        gym_ok.append(bool(success(gym_states[None])[0]))
        our_states = rollout(expert, start[None])[0][0]
        max_divergence.append(float(np.max(np.abs(np.column_stack([wrap(gym_states[:, 0] - our_states[:, 0]),
                                                                   gym_states[:, 1] - our_states[:, 1]])))))
    agreement = float(np.mean(ours_ok == np.array(gym_ok)))
    max_divergence = np.array(max_divergence)           # (n_agree,)
    return {"starts": n_agree, "agreement": agreement, "ours_success": float(ours_ok.mean()),
            "gym_success": float(np.mean(gym_ok)),
            "whole_run_max_state_diff_median": float(np.median(max_divergence)),
            "whole_run_max_state_diff_max": float(max_divergence.max()),
            "whole_runs_diverging_above_0.1": int(np.sum(max_divergence > 0.1))}


def compare_with_gym(rng: np.random.Generator, n_runs: int = 6,
                     n_agree: int = 200) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:
    """(a) One-step check: from Gymnasium's own state, does this step() give Gymnasium's next state?
    (b) Outcome check: from the same starts, do the two simulators agree on whether the expert succeeds?
    Long multi-step comparisons are not meaningful when the pendulum swings chaotically: float rounding
    (1e-16) grows until the two copies separate, even though every individual step agrees.

    Args:
        rng: The generator; (a) draws from it first, then (b).
        n_runs: Number of runs of the one-step check.
        n_agree: Number of starts of the outcome check.

    Returns:
        (the largest one-step difference of (a), the per-run results of (a), the results of (b)).
    """
    env = gym.make("Pendulum-v1", g=10.0)
    worst, runs = _one_step_check(env, rng, n_runs)
    outcome = _outcome_check(env, rng, n_agree)
    env.close()
    return worst, runs, outcome


# ---- Entry point ----
def main() -> None:
    """Run both checks and the coverage estimate, write results/check_gym.json and print it."""
    rng = np.random.default_rng(streams()["check"])
    worst, runs, outcome = compare_with_gym(rng)
    # coverage: the share of uniform starts that the expert stabilizes, from the rejection sampler's own counts
    _, draws, accepted = expert_starts(rng, N_COVERAGE_STARTS, batch=N_COVERAGE_STARTS)
    accepted_fraction = accepted / draws
    report = {
        "lqr_gain_K": K_LQR.tolist(),
        "gym_one_step_max_abs_diff": worst,
        "gym_runs": runs,
        "gym_outcome_agreement": outcome,
        "coverage_draws": draws,
        "coverage_accepted": accepted,
        "expert_success_fraction_uniform_starts": accepted_fraction,
        "expert_success_fraction_se": binomial_se(accepted_fraction, draws),
    }
    (OUT / "check_gym.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
