"""Ridge (degree 1 and CV-chosen), random forest and MLP in one run at 40 training trajectories.

Run:  python run_compare.py            full design: 10 seeds x 40 trajectories, 100 test trajectories, 500 starts
      python run_compare.py --quick    chain check only: 2 seeds x 5 trajectories, 20 test trajectories, 50 starts
The full run writes results/compare.json, results/compare_per_seed.csv, results/compare_cv_table.csv,
results/compare_log.txt, then paper/numbers.tex and paper/fig_prelim.pdf (through make_paper_numbers.py).
The quick run writes the same files to results_quick/ and paper_quick/, so it cannot overwrite the paper numbers.

Per training seed I draw the data and the folds exactly as run_baseline.py does, select every method's setting by
5-fold CV on those same folds (select() receives no test data), and only then refit on all training trajectories
and evaluate on the shared test sets.

Inputs: the optional flag --quick. Every random number comes from MASTER_SEED in pendulum_il/data.py.
make_paper_numbers.py also reads results/check_gym.json (written by check_gym.py) when that file exists.
Outputs: the files above. Every printed line is also in compare_log.txt.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np
import scipy
import sklearn

from pendulum_il.baseline import GRID, as_policy, clipped_mse, cross_validate, make_model, pick, trajectory_folds
from pendulum_il.compare import (MLP_FIXED, MLP_GRID, RF_FIXED, RF_GRID, fit_counted, grouped_cv, make_mlp, make_rf,
                                 model_seed_children, paired_bootstrap_joint, pick_lowest, random_states)
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts, streams
from pendulum_il.sim import K_LQR, U_MAX, rollout, success
from pendulum_il.stats import binomial_se, bootstrap_ci, mean_se, zero_success_upper95

# ---- Configuration ----
HERE = Path(__file__).parent
METHODS = ("ridge_degree1", "ridge_cv", "rf", "mlp")
REFERENCE = "ridge_cv"      # every other method is compared with this one
# the tuned parameters of each method, in the order they are written to the tables and the log
PARAMS = {"ridge_degree1": ("degree", "alpha"), "ridge_cv": ("degree", "alpha"),
          "rf": ("max_depth", "min_samples_leaf"), "mlp": ("width", "alpha", "learning_rate_init")}
FULL = {"n_seeds": 10, "n_train_traj": 40, "n_test_traj": 100, "n_test_starts": 500}
QUICK = {"n_seeds": 2, "n_train_traj": 5, "n_test_traj": 20, "n_test_starts": 50}
CLIP_TOLERANCE = 1e-9   # N m: a torque this close to the limit U_MAX counts as clipped
GAIN_STEP = 1e-4        # rad or rad/s: half-width of the finite difference that measures the gain at upright

Row = dict[str, Any]        # one row of a table, a chosen setting, or the record of one training seed
Config = dict[str, Any]     # the sizes of a run: FULL, QUICK, or a dict with the same keys
TestSets = dict[str, Any]   # "X", "y", "x0" and "acceptance", as make_test_sets() returns them
Say = Callable[..., Any]    # the logger: takes the parts of one line, as print does


# ---- Test sets, selection and evaluation ----
def make_test_sets(cfg: Config) -> TestSets:
    """The shared test sets, from their own streams (identical to run_baseline.py at full size).

    Args:
        cfg: The sizes of the run; I read "n_test_traj" and "n_test_starts".

    Returns:
        A dict with "X" (n_pairs, 2) = (theta [rad], omega [rad/s]) and "y" (n_pairs,) = expert torque [N m] of the
        held-out expert trajectories, "x0" (n_test_starts, 2) = the closed-loop starting states, and "acceptance",
        the numbers of uniform draws and of accepted starts of the two rejection samplers.
    """
    seed_streams = streams()
    x0_traj, traj_draws, traj_accepted = expert_starts(np.random.default_rng(seed_streams["test_traj"]),
                                                       cfg["n_test_traj"])
    X, y, _ = expert_dataset(x0_traj)
    x0_closed_loop, starts_draws, starts_accepted = expert_starts(
        np.random.default_rng(seed_streams["test_starts"]), cfg["n_test_starts"])
    return {"X": X, "y": y, "x0": x0_closed_loop,
            "acceptance": {"test_traj_draws": traj_draws, "test_traj_accepted": traj_accepted,
                           "test_starts_draws": starts_draws, "test_starts_accepted": starts_accepted}}


def select(X: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
           model_child: np.random.SeedSequence, methods: tuple[str, ...] = METHODS,
           ) -> tuple[np.ndarray, dict[str, Row], dict[str, list[Row]], dict[str, int]]:
    """CV selection for one training seed, from training data only. It uses the folds that
    baseline.cross_validate draws from rng (I copy the generator first), so every method sees the same folds.

    Args:
        X: Training inputs (n_pairs, 2) = (theta [rad], omega [rad/s]).
        y: Expert torques (n_pairs,) [N m].
        groups: Trajectory index of every pair (n_pairs,).
        rng: The data generator of this training seed. cross_validate advances it by one fold draw.
        model_child: The SeedSequence that gives the random states of the forest and the MLP.
        methods: The methods to select for. The two ridge models are always cross-validated.

    Returns:
        (fold, chosen, rows, random states): the fold index of every pair (n_pairs,), the chosen CV row per method,
        all CV rows per family ("ridge", "rf", "mlp"), and {"rf": ..., "mlp": ...} integer random states.
    """
    fold = trajectory_folds(groups, copy.deepcopy(rng))
    rows = {"ridge": cross_validate(X, y, groups, rng)}
    chosen = {"ridge_degree1": pick(rows["ridge"], degree=1), "ridge_cv": pick(rows["ridge"])}
    rf_state, mlp_state = random_states(model_child)
    if "rf" in methods:
        rows["rf"] = grouped_cv(partial(make_rf, random_state=rf_state), RF_GRID, X, y, fold)
        chosen["rf"] = pick_lowest(rows["rf"])
    if "mlp" in methods:
        rows["mlp"] = grouped_cv(partial(make_mlp, random_state=mlp_state), MLP_GRID, X, y, fold)
        chosen["mlp"] = pick_lowest(rows["mlp"])
    return fold, {method: chosen[method] for method in methods}, rows, {"rf": rf_state, "mlp": mlp_state}


def build(method: str, setting: Row, rs: dict[str, int]) -> Any:
    """Unfitted pipeline for a chosen setting.

    Args:
        method: One of METHODS.
        setting: The chosen CV row; I read the parameters that PARAMS lists for the method.
        rs: The random states {"rf": ..., "mlp": ...} that select() returns.

    Returns:
        The scikit-learn pipeline, not yet fitted.
    """
    if method.startswith("ridge"):
        return make_model(setting["degree"], setting["alpha"])
    if method == "rf":
        return make_rf(setting["max_depth"], setting["min_samples_leaf"], random_state=rs["rf"])
    return make_mlp(setting["width"], setting["alpha"], setting["learning_rate_init"], random_state=rs["mlp"])


def evaluate(model: Any, test: TestSets) -> tuple[float, float]:
    """Clipped test torque MSE, then the closed loop: one batched predict per time step over all starts.

    Args:
        model: A fitted model with predict() on rows (theta, omega).
        test: The test sets; I read "X", "y" and "x0".

    Returns:
        (test torque MSE [N^2 m^2], closed-loop success rate over the starts in test["x0"]).
    """
    mse = clipped_mse(model, test["X"], test["y"])
    states, _ = rollout(as_policy(model), test["x0"])       # (n_starts, T_STEPS + 1, 2)
    return mse, float(success(states).mean())


# ---- One training seed ----
def _gains_at_upright(model: Any) -> tuple[float, float]:
    """Local gain at upright by finite difference, as in run_baseline.py.

    Args:
        model: A fitted pipeline with predict() on rows (theta, omega).

    Returns:
        (d(u)/d(theta) [N m per rad], d(u)/d(omega) [N m per rad/s]) by central differences of half-width GAIN_STEP.
    """
    step = GAIN_STEP
    gain_theta = float((model.predict([[step, 0.0]])[0] - model.predict([[-step, 0.0]])[0]) / (2 * step))
    gain_omega = float((model.predict([[0.0, step]])[0] - model.predict([[0.0, -step]])[0]) / (2 * step))
    return gain_theta, gain_omega


def _evaluation_fields(method: str, setting: Row, model: Any, test: TestSets) -> Row:
    """Evaluate one refitted model on the test sets.

    Args:
        method: One of METHODS; it prefixes every key of the result.
        setting: The chosen CV row of the method.
        model: The model refitted on all training trajectories.
        test: The test sets of make_test_sets().

    Returns:
        The chosen parameters, CV error, test MSE and success rate of this method, in the column order of
        compare_per_seed.csv.
    """
    mse, success_rate = evaluate(model, test)
    fields = {f"{method}_{param}": setting[param] for param in PARAMS[method]}
    fields.update({f"{method}_cv_mse": setting["cv_mse"], f"{method}_cv_se": setting["cv_se"],
                   f"{method}_test_mse": mse, f"{method}_success": success_rate,
                   f"{method}_success_binom_se": binomial_se(success_rate, len(test["x0"]))})
    return fields


def _run_seed(seed: int, data_child: np.random.SeedSequence, model_child: np.random.SeedSequence, cfg: Config,
              methods: tuple[str, ...], test: TestSets) -> tuple[Row, list[Row], int, int]:
    """Draw one training set, select every method's setting by CV, then refit and evaluate every method.

    Args:
        seed: Index of the training seed.
        data_child: SeedSequence of the generator that draws the training starts first and the folds second.
        model_child: SeedSequence of the random states of the forest and the MLP.
        cfg: The sizes of the run; I read "n_train_traj".
        methods: The methods to run.
        test: The test sets of make_test_sets(); they are used only after every setting is chosen.

    Returns:
        (the per-seed record, the rows of this seed for compare_cv_table.csv, the number of uniform draws of the
        rejection sampler, the number of starts it accepted).
    """
    seed_start = time.time()
    rng = np.random.default_rng(data_child)
    x0, draws, accepted = expert_starts(rng, cfg["n_train_traj"])
    X, y, groups = expert_dataset(x0)       # X (n_pairs, 2), y (n_pairs,), groups (n_pairs,) trajectory index
    _fold, chosen, rows, model_states = select(X, y, groups, rng, model_child, methods)
    cv_seconds = time.time() - seed_start
    cv_table_rows = [{"seed": seed, "family": family, **{k: v for k, v in row.items() if k != "fold_mse"}}
                     for family, family_rows in rows.items() for row in family_rows]
    record = {"seed": seed, "n_train_pairs": len(y),
              "frac_train_clipped": float(np.mean(np.abs(y) >= U_MAX - CLIP_TOLERANCE)),
              "rf_random_state": model_states["rf"], "mlp_random_state": model_states["mlp"]}
    # the test sets are used only from here on, after every method's setting is fixed for this seed
    for method in methods:
        setting = chosen[method]
        # refit on all training trajectories
        model, refit_not_converged = fit_counted(build(method, setting, model_states), X, y)
        record.update(_evaluation_fields(method, setting, model, test))
        if method.startswith("ridge"):
            record[f"{method}_gain_theta"], record[f"{method}_gain_omega"] = _gains_at_upright(model)
        else:
            record[f"{method}_cv_not_converged"] = sum(row["n_not_converged"] for row in rows[method])
            record[f"{method}_refit_not_converged"] = refit_not_converged
    record["seconds_cv"] = round(cv_seconds, 1)
    record["seconds_total"] = round(time.time() - seed_start, 1)
    return record, cv_table_rows, draws, accepted


# ---- Summary over the seeds ----
def _summarize_method(method: str, per_seed: list[Row], n_starts: int, boot: np.random.Generator) -> Row:
    """Means, standard errors and bootstrap intervals of one method over the training seeds.

    Args:
        method: One of METHODS.
        per_seed: The per-seed records.
        n_starts: Number of closed-loop test starts.
        boot: The bootstrap generator. I draw the test-MSE resamples first and the success resamples second.

    Returns:
        The summary of this method as it is stored in compare.json.
    """
    test_mses = [record[f"{method}_test_mse"] for record in per_seed]
    successes = [record[f"{method}_success"] for record in per_seed]
    mse_mean, mse_se = mean_se(test_mses)
    success_mean, success_se = mean_se(successes)
    stats = {
        "test_mse_mean": mse_mean, "test_mse_se_over_seeds": mse_se,
        "test_mse_boot95": bootstrap_ci(test_mses, boot),
        "success_mean": success_mean, "success_se_over_seeds": success_se,
        "success_boot95": bootstrap_ci(successes, boot),
        "success_binom_se_single_run": binomial_se(success_mean, n_starts),
        "success_upper95_if_zero_single_run": zero_success_upper95(n_starts) if max(successes) == 0 else None,
        "cv_mse_chosen_mean": mean_se([record[f"{method}_cv_mse"] for record in per_seed])[0],
        "settings_chosen": [{param: record[f"{method}_{param}"] for param in PARAMS[method]}
                            for record in per_seed],
    }
    if method.startswith("ridge"):
        stats["gain_theta_mean"] = mean_se([record[f"{method}_gain_theta"] for record in per_seed])[0]
        stats["gain_omega_mean"] = mean_se([record[f"{method}_gain_omega"] for record in per_seed])[0]
    return stats


def _differences_vs_reference(per_seed: list[Row], methods: tuple[str, ...],
                              boot: np.random.Generator) -> dict[str, Row]:
    """Paired differences (method minus REFERENCE) in test MSE and in success, with joint bootstrap intervals.

    Args:
        per_seed: The per-seed records.
        methods: The methods of the run.
        boot: The bootstrap generator. I draw the resamples for the MSE first and for the success second.

    Returns:
        One dict per method other than REFERENCE: the mean difference and its 95% interval, for both measures.
    """
    others = [method for method in methods if method != REFERENCE]
    mse_diff = paired_bootstrap_joint(
        [record[f"{REFERENCE}_test_mse"] for record in per_seed],
        {method: [record[f"{method}_test_mse"] for record in per_seed] for method in others}, boot)
    success_diff = paired_bootstrap_joint(
        [record[f"{REFERENCE}_success"] for record in per_seed],
        {method: [record[f"{method}_success"] for record in per_seed] for method in others}, boot)
    # each entry of mse_diff and success_diff is (mean difference, lower bound, upper bound)
    return {method: {"test_mse_diff_mean": mse_diff[method][0],
                     "test_mse_paired_boot95": list(mse_diff[method][1:]),
                     "success_diff_mean": success_diff[method][0],
                     "success_paired_boot95": list(success_diff[method][1:])}
            for method in others}


# ---- The whole comparison ----
def run(cfg: Config, methods: tuple[str, ...] = METHODS, test: TestSets | None = None,
        say: Say = print) -> tuple[Row, list[Row]]:
    """Run the whole comparison and return (results dict, CV rows). Pass `test` only to check that
    selection does not depend on the test sets.

    Args:
        cfg: The sizes of the run: "n_seeds", "n_train_traj", "n_test_traj", "n_test_starts".
        methods: The methods to run; REFERENCE must be among them.
        test: Test sets to use in place of make_test_sets(cfg).
        say: The logger; it receives one line for the test sets and one line per training seed.

    Returns:
        (results, cv_rows): the content of compare.json (main() adds "quick", "started" and "versions" to its
        "settings") and the rows of compare_cv_table.csv.
    """
    start_time = time.time()
    seed_streams = streams()
    if test is None:
        test = make_test_sets(cfg)
    n_starts = len(test["x0"])
    say(f"test MSE set: {cfg['n_test_traj']} expert trajectories -> {len(test['y'])} pairs; "
        f"closed-loop set: {n_starts} starts")
    per_seed, cv_rows = [], []
    draws_total = accepted_total = 0
    seed_children = zip(seed_streams["train"].spawn(cfg["n_seeds"]), model_seed_children(cfg["n_seeds"]))
    for seed, (data_child, model_child) in enumerate(seed_children):
        record, cv_table_rows, draws, accepted = _run_seed(seed, data_child, model_child, cfg, methods, test)
        draws_total += draws
        accepted_total += accepted
        cv_rows += cv_table_rows
        per_seed.append(record)
        say(f"seed {seed} ({record['seconds_total']} s): " + " | ".join(
            f"{method}: " + ", ".join(f"{param}={record[f'{method}_{param}']}" for param in PARAMS[method])
            + f", MSE {record[f'{method}_test_mse']:.4f}, success {record[f'{method}_success']:.3f}"
            for method in methods))

    # stream 4 of the master seed: bootstrap only, drawn in the same order as in run_baseline.py for the ridge models
    boot = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(5)[4])
    summary = {}
    for method in methods:
        summary[method] = _summarize_method(method, per_seed, n_starts, boot)
    differences = _differences_vs_reference(per_seed, methods, boot)
    clipped = [record["frac_train_clipped"] for record in per_seed]
    results = {
        "settings": {"master_seed": MASTER_SEED, **cfg, "n_train_pairs": per_seed[0]["n_train_pairs"],
                     "n_test_pairs": len(test["y"]), "methods": list(methods), "reference": REFERENCE,
                     "grids": {"ridge": GRID, "rf": RF_GRID, "mlp": MLP_GRID},
                     "fixed": {"rf": RF_FIXED, "mlp": MLP_FIXED},
                     "seed_streams": "SeedSequence(master).spawn: 0-3 data.streams(), 4 bootstrap, 5 RF/MLP states"},
        "expert_acceptance": {"train_draws": draws_total, "train_accepted": accepted_total, **test["acceptance"]},
        "expert_gain": {"theta": float(-K_LQR[0]), "omega": float(-K_LQR[1])},
        "summary": summary, "differences_vs_ridge_cv": differences,
        "diagnostics": {"frac_train_clipped_mean": float(np.mean(clipped)),
                        "frac_train_clipped_range": [min(clipped), max(clipped)]},
        "per_seed": per_seed, "runtime_s": round(time.time() - start_time, 1),
    }
    return results, cv_rows


# ---- Output files and log lines ----
def write_outputs(results: Row, cv_rows: list[Row], log: list[str], out: Path) -> None:
    """compare.json, the per-seed and CV tables, and the log.

    Args:
        results: The results dict of run().
        cv_rows: The CV rows of run().
        log: The logged lines, written to compare_log.txt one per line.
        out: The folder to write to; it is created if it is missing.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, rows in (("compare_per_seed.csv", results["per_seed"]), ("compare_cv_table.csv", cv_rows)):
        # the families have different parameters, so the columns are the union of the keys in first-seen order
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, restval="")
            writer.writeheader()
            writer.writerows([{key: ("None" if value is None else value) for key, value in row.items()}
                              for row in rows])
    (out / "compare_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def _make_logger(log: list[str]) -> Say:
    """Return say(*parts), which prints one line at once (flushed) and appends the same line to `log`.

    Args:
        log: The list that collects the lines; write_outputs() writes it to compare_log.txt.

    Returns:
        The logger. It joins its arguments with single spaces, as print does.
    """
    def say(*parts: Any) -> None:
        print(*parts, flush=True)
        log.append(" ".join(str(part) for part in parts))

    return say


def _log_summary(say: Say, results: Row) -> None:
    """Log one line per method, one line per difference from REFERENCE, and the runtime.

    Args:
        say: The logger.
        results: The results dict of run().
    """
    for method, stats in results["summary"].items():
        mse_low, mse_high = stats["test_mse_boot95"]
        success_low, success_high = stats["success_boot95"]
        say(f"{method}: test MSE {stats['test_mse_mean']:.4f} +/- {stats['test_mse_se_over_seeds']:.4f} "
            f"(SE over seeds), 95% boot {mse_low:.4f}-{mse_high:.4f} | success {stats['success_mean']:.3f}"
            f" +/- {stats['success_se_over_seeds']:.3f}, 95% boot {success_low:.3f}-{success_high:.3f}")
    for method, diff in results["differences_vs_ridge_cv"].items():
        mse_low, mse_high = diff["test_mse_paired_boot95"]
        success_low, success_high = diff["success_paired_boot95"]
        say(f"{method} minus {REFERENCE}: MSE {diff['test_mse_diff_mean']:+.4f} (paired 95% boot "
            f"{mse_low:+.4f} to {mse_high:+.4f}), success "
            f"{diff['success_diff_mean']:+.3f} ({success_low:+.3f} to {success_high:+.3f})")
    say(f"runtime {results['runtime_s']} s ({results['runtime_s'] / 60:.1f} min)")


# ---- Entry point ----
def main() -> None:
    """Parse the command line, run the comparison, log its summary and write every file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="reduced sizes to check the chain (not results)")
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL
    out = HERE / ("results_quick" if args.quick else "results")
    paper = HERE / ("paper_quick" if args.quick else "paper")
    log: list[str] = []
    say = _make_logger(log)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    say(f"command: python run_compare.py{' --quick' if args.quick else ''}; started {started}")
    say(f"sizes: {cfg}" + (" (QUICK: chain check, not results)" if args.quick else ""))
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}
    say(f"versions: {versions}; platform {platform.platform()}")
    results, cv_rows = run(cfg, say=say)
    results["settings"].update({"quick": args.quick, "started": started, "versions": versions})
    _log_summary(say, results)
    write_outputs(results, cv_rows, log, out)
    # NOTE: make_paper_numbers stays imported here, not at the top: importing it selects matplotlib's Agg backend
    # and loads pyplot, and at the top that would happen on every `import run_compare` (run_sizes.py, the tests).
    import make_paper_numbers
    make_paper_numbers.write(out, paper, HERE / "results" / "check_gym.json")


if __name__ == "__main__":
    sys.exit(main())
