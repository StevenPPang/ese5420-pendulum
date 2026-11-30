"""Steps 2-3 of the instructor's first steps: fixed test sets, 10 training seeds x 40 expert trajectories, ridge
tuned by grouped 5-fold CV, then test torque MSE and closed-loop success with error bars.

Run:  python run_baseline.py
Writes results/results.json, results/per_seed.csv, results/cv_table.csv, results/run_log.txt and baseline.png.
The test sets are generated first from their own seed streams and are only *used* after every model choice
(the CV pick) has been made for that training seed.

Inputs: none (no command-line options, no data files). Every random number comes from MASTER_SEED in
pendulum_il/data.py; the sizes of the run are the constants below.
Outputs: the five files above (results/ is created if it is missing). Every printed line is also in run_log.txt.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")  # must run before pyplot is imported: the figure is written to a file, never shown
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from matplotlib.axes import Axes

from pendulum_il.baseline import GRID, as_policy, clipped_mse, cross_validate, make_model, pick
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts, streams
from pendulum_il.sim import K_LQR, U_MAX, expert, rollout, success
from pendulum_il.stats import binomial_se, bootstrap_ci, mean_se, paired_bootstrap_ci, zero_success_upper95

# ---- Configuration ----
HERE = Path(__file__).parent
OUT = HERE / "results"
N_TRAIN_TRAJ = 40
N_SEEDS = 10
N_TEST_TRAJ = 100
N_TEST_STARTS = 500
MODELS = ("ridge_degree1", "ridge_cv")
CLIP_TOLERANCE = 1e-9   # N m: a torque this close to the limit U_MAX counts as clipped
GAIN_STEP = 1e-4        # rad or rad/s: half-width of the finite difference that measures the gain at upright

Row = dict[str, Any]        # one row of a table, or the record of one training seed
TestSets = dict[str, Any]   # "X", "y", "x0" and "acceptance", as _make_test_sets() returns them
Say = Callable[..., Any]    # the logger: takes the parts of one line, as print does


# ---- Logging ----
def _make_logger(log: list[str]) -> Say:
    """Return say(*parts), which prints one line and appends the same line to `log`.

    Args:
        log: The list that collects the lines; main() writes it to results/run_log.txt at the end.

    Returns:
        The logger. It joins its arguments with single spaces, as print does.
    """
    def say(*parts: Any) -> None:
        print(*parts)
        log.append(" ".join(str(part) for part in parts))

    return say


# ---- Test sets ----
def _make_test_sets(seed_streams: dict[str, np.random.SeedSequence]) -> TestSets:
    """Build the two fixed test sets, each from its own seed stream.

    Args:
        seed_streams: The streams of data.streams(); I use "test_traj" and "test_starts".

    Returns:
        A dict with "X" (n_pairs, 2) = (theta [rad], omega [rad/s]) and "y" (n_pairs,) = expert torque [N m] of the
        N_TEST_TRAJ held-out expert trajectories, "x0" (N_TEST_STARTS, 2) = the closed-loop starting states, and
        "acceptance", the numbers of uniform draws and of accepted starts of the two rejection samplers.
    """
    x0_traj, traj_draws, traj_accepted = expert_starts(np.random.default_rng(seed_streams["test_traj"]),
                                                       N_TEST_TRAJ)
    X_test, y_test, _ = expert_dataset(x0_traj)
    x0_closed_loop, starts_draws, starts_accepted = expert_starts(
        np.random.default_rng(seed_streams["test_starts"]), N_TEST_STARTS)
    return {"X": X_test, "y": y_test, "x0": x0_closed_loop,
            "acceptance": {"test_traj_draws": traj_draws, "test_traj_accepted": traj_accepted,
                           "test_starts_draws": starts_draws, "test_starts_accepted": starts_accepted}}


# ---- One training seed ----
def _unclipped_refit_diagnostic(X: np.ndarray, y: np.ndarray, x0_closed_loop: np.ndarray) -> Row:
    """Diagnostic only (not a baseline, not tuned): degree-1 ridge fit on the unclipped pairs alone.

    Args:
        X: Training inputs (n_pairs, 2) = (theta [rad], omega [rad/s]).
        y: Expert torques (n_pairs,) [N m].
        x0_closed_loop: Closed-loop test starts (n_starts, 2).

    Returns:
        "diag_unclipped_coef", the two fitted coefficients in torque per rad and per rad/s, and
        "diag_unclipped_success", the closed-loop success rate of that fit on the test starts.
    """
    unclipped = np.abs(y) < U_MAX - CLIP_TOLERANCE      # (n_pairs,) True where the expert is not at the limit
    model = make_model(1, 0.01).fit(X[unclipped], y[unclipped])     # degree 1, alpha 0.01
    # pipeline steps: [PolynomialFeatures, StandardScaler, Ridge]; model[1] is the scaler
    coef = model[-1].coef_ / model[1].scale_      # undo the scaler -> torque per rad, per rad/s
    success_rate = float(success(rollout(as_policy(model), x0_closed_loop)[0]).mean())
    return {"diag_unclipped_coef": coef.tolist(), "diag_unclipped_success": success_rate}


def _gains_at_upright(model: Any) -> tuple[float, float]:
    """Local gain of the learned controller at upright (finite difference; diagnostic only).

    Args:
        model: A fitted pipeline with predict() on rows (theta, omega).

    Returns:
        (d(u)/d(theta) [N m per rad], d(u)/d(omega) [N m per rad/s]) by central differences of half-width GAIN_STEP.
    """
    step = GAIN_STEP
    gain_theta = float((model.predict([[step, 0.0]])[0] - model.predict([[-step, 0.0]])[0]) / (2 * step))
    gain_omega = float((model.predict([[0.0, step]])[0] - model.predict([[0.0, -step]])[0]) / (2 * step))
    return gain_theta, gain_omega


def _refit_and_evaluate(name: str, setting: Row, X: np.ndarray, y: np.ndarray, test: TestSets) -> Row:
    """Refit one chosen setting on the whole training set and evaluate it on the test sets.

    Args:
        name: "ridge_degree1" or "ridge_cv"; it prefixes every key of the result.
        setting: The CV row that pick() chose: "degree", "alpha", "cv_mse", "cv_se".
        X: Training inputs (n_pairs, 2).
        y: Expert torques (n_pairs,) [N m].
        test: The test sets of _make_test_sets().

    Returns:
        The fields of this model in the per-seed record, in the column order of per_seed.csv.
    """
    model = make_model(setting["degree"], setting["alpha"]).fit(X, y)          # refit on all 40 trajectories
    test_mse = clipped_mse(model, test["X"], test["y"])                        # test set touched here only
    states, _ = rollout(as_policy(model), test["x0"])                          # one batched predict per step
    success_rate = float(success(states).mean())
    gain_theta, gain_omega = _gains_at_upright(model)
    return {f"{name}_degree": setting["degree"], f"{name}_alpha": setting["alpha"],
            f"{name}_cv_mse": setting["cv_mse"], f"{name}_cv_se": setting["cv_se"],
            f"{name}_test_mse": test_mse, f"{name}_success": success_rate,
            f"{name}_success_binom_se": binomial_se(success_rate, N_TEST_STARTS),
            f"{name}_gain_theta": gain_theta, f"{name}_gain_omega": gain_omega}


def _run_seed(seed: int, child: np.random.SeedSequence, test: TestSets) -> tuple[Row, list[Row], int, int]:
    """Draw one training set, choose the ridge settings by CV, then refit and evaluate both models.

    One generator, seeded from `child`, gives the training starts first and the CV folds second.

    Args:
        seed: Index of the training seed (0 to N_SEEDS - 1).
        child: The SeedSequence of this training seed.
        test: The test sets of _make_test_sets(); they are used only after both settings are chosen.

    Returns:
        (the per-seed record, the rows of this seed for cv_table.csv, the number of uniform draws of the rejection
        sampler, the number of starts it accepted).
    """
    rng = np.random.default_rng(child)
    x0, draws, accepted = expert_starts(rng, N_TRAIN_TRAJ)
    X, y, groups = expert_dataset(x0)       # X (n_pairs, 2), y (n_pairs,), groups (n_pairs,) trajectory index
    cv_rows = cross_validate(X, y, groups, rng)
    cv_table_rows = [{"seed": seed, **{key: value for key, value in row.items() if key != "fold_mse"}}
                     for row in cv_rows]
    chosen = {"ridge_degree1": pick(cv_rows, degree=1), "ridge_cv": pick(cv_rows)}
    record = {"seed": seed, "n_train_pairs": len(y),
              "frac_train_clipped": float(np.mean(np.abs(y) >= U_MAX - CLIP_TOLERANCE))}
    record.update(_unclipped_refit_diagnostic(X, y, test["x0"]))
    for name, setting in chosen.items():
        record.update(_refit_and_evaluate(name, setting, X, y, test))
    return record, cv_table_rows, draws, accepted


def _run_all_seeds(train_stream: np.random.SeedSequence, test: TestSets,
                   say: Say) -> tuple[list[Row], list[Row], dict[str, int]]:
    """Run every training seed in order and log one line per seed.

    Args:
        train_stream: The "train" stream of data.streams(); I spawn one child per training seed from it.
        test: The test sets of _make_test_sets().
        say: The logger.

    Returns:
        (the per-seed records, all rows of cv_table.csv, the draw and acceptance counts summed over the seeds).
    """
    per_seed, cv_rows_all = [], []
    draws_total = accepted_total = 0
    for seed, child in enumerate(train_stream.spawn(N_SEEDS)):
        record, cv_table_rows, draws, accepted = _run_seed(seed, child, test)
        draws_total += draws
        accepted_total += accepted
        cv_rows_all += cv_table_rows
        per_seed.append(record)
        say(f"seed {seed}: CV picked degree {record['ridge_cv_degree']}, alpha {record['ridge_cv_alpha']:g} | "
            f"deg1: MSE {record['ridge_degree1_test_mse']:.4f}, success {record['ridge_degree1_success']:.3f} | "
            f"CV: MSE {record['ridge_cv_test_mse']:.4f}, success {record['ridge_cv_success']:.3f}")
    return per_seed, cv_rows_all, {"train_draws": draws_total, "train_accepted": accepted_total}


# ---- Summary over the seeds ----
def _summarize_model(name: str, per_seed: list[Row], boot: np.random.Generator) -> Row:
    """Means, standard errors and bootstrap intervals of one model over the training seeds.

    Args:
        name: "ridge_degree1" or "ridge_cv".
        per_seed: The per-seed records.
        boot: The bootstrap generator. I draw the test-MSE resamples first and the success resamples second.

    Returns:
        The summary of this model as it is stored in results.json.
    """
    test_mses = [record[f"{name}_test_mse"] for record in per_seed]
    successes = [record[f"{name}_success"] for record in per_seed]
    mse_mean, mse_se = mean_se(test_mses)
    success_mean, success_se = mean_se(successes)
    return {
        "test_mse_mean": mse_mean, "test_mse_se_over_seeds": mse_se,
        "test_mse_boot95": bootstrap_ci(test_mses, boot),
        "success_mean": success_mean, "success_se_over_seeds": success_se,
        "success_boot95": bootstrap_ci(successes, boot),
        "success_binom_se_single_run": binomial_se(success_mean, N_TEST_STARTS),
        # The 500 test starts are independent draws, but every seed rolls out the SAME 500 starts, so the
        # 10 seeds are not 5000 independent trials: the exact bound is the one for a single run of 500.
        "success_upper95_if_zero_single_run": (zero_success_upper95(N_TEST_STARTS)
                                               if max(successes) == 0 else None),
        "gain_theta_mean": mean_se([record[f"{name}_gain_theta"] for record in per_seed])[0],
        "gain_omega_mean": mean_se([record[f"{name}_gain_omega"] for record in per_seed])[0],
        "degrees_chosen": [record[f"{name}_degree"] for record in per_seed],
        "alphas_chosen": [record[f"{name}_alpha"] for record in per_seed],
    }


def _summarize_diagnostics(per_seed: list[Row]) -> Row:
    """Share of clipped training pairs and the unclipped-only refit, over the training seeds.

    Args:
        per_seed: The per-seed records.

    Returns:
        The "diagnostics" block of results.json. The relative error compares the refit coefficients with -K_LQR,
        the expert's gains in the sign of u = k_theta*theta + k_omega*omega.
    """
    clipped = [record["frac_train_clipped"] for record in per_seed]
    refit_coefs = [record["diag_unclipped_coef"] for record in per_seed]       # (n_seeds, 2)
    return {
        "frac_train_clipped_mean": mean_se(clipped)[0],
        "frac_train_clipped_range": [min(clipped), max(clipped)],
        "unclipped_refit_coef_mean": np.mean(refit_coefs, axis=0).tolist(),
        "unclipped_refit_max_rel_err_vs_K": float(max(np.max(np.abs((np.array(coef) + K_LQR) / K_LQR))
                                                      for coef in refit_coefs)),
        "unclipped_refit_success_per_seed": [record["diag_unclipped_success"] for record in per_seed],
    }


def _summarize(per_seed: list[Row]) -> Row:
    """Summarize both models, the diagnostics and the paired difference between the models.

    NOTE: the order of the calls below fixes the order of the bootstrap draws, so it must not change.

    Args:
        per_seed: The per-seed records.

    Returns:
        The "summary" block of results.json.
    """
    # stream 4 (5th child of the master seed): bootstrap resampling only; streams 0-3 are built in data.streams()
    boot = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(5)[4])
    summary = {}
    for name in MODELS:
        summary[name] = _summarize_model(name, per_seed, boot)
    summary["diagnostics"] = _summarize_diagnostics(per_seed)
    summary["difference_cv_minus_degree1"] = {
        "test_mse_paired_boot95": paired_bootstrap_ci([record["ridge_cv_test_mse"] for record in per_seed],
                                                      [record["ridge_degree1_test_mse"] for record in per_seed],
                                                      boot),
        "success_paired_boot95": paired_bootstrap_ci([record["ridge_cv_success"] for record in per_seed],
                                                     [record["ridge_degree1_success"] for record in per_seed],
                                                     boot),
    }
    return summary


# ---- Output files and log lines ----
def _write_csv(path: Path, rows: list[Row]) -> None:
    """Write `rows` to a CSV file; the columns are the keys of the first row, in their order.

    Args:
        path: The file to write.
        rows: The table, one dict per row, all with the same keys.
    """
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _log_summary(say: Say, summary: Row, runtime_s: float) -> None:
    """Log one line per model, the expert's gains, the diagnostics and the runtime.

    Args:
        say: The logger.
        summary: The summary of _summarize().
        runtime_s: Wall time of the run in seconds, as stored in results.json.
    """
    for name in MODELS:
        stats = summary[name]
        mse_low, mse_high = stats["test_mse_boot95"]
        success_low, success_high = stats["success_boot95"]
        bound = stats["success_upper95_if_zero_single_run"]
        bound_text = (f", exact one-sided 95% upper bound for one run (0 of {N_TEST_STARTS} rollouts, same starts "
                      f"for every seed) {bound:.4f} = {100 * bound:.1f}%" if bound is not None else "")
        say(f"{name}: test MSE {stats['test_mse_mean']:.4f} ± {stats['test_mse_se_over_seeds']:.4f} "
            f"(SE over seeds), 95% boot {mse_low:.4f}-{mse_high:.4f} | success "
            f"{stats['success_mean']:.3f} ± {stats['success_se_over_seeds']:.3f} (seeds), binomial SE of one run "
            f"{stats['success_binom_se_single_run']:.3f}, 95% boot {success_low:.3f}-{success_high:.3f}"
            + bound_text
            + f" | gain at upright d(u)/d(theta) {stats['gain_theta_mean']:.2f}, "
              f"d(u)/d(omega) {stats['gain_omega_mean']:.2f}")
    say(f"expert gain at upright: d(u)/d(theta) {-K_LQR[0]:.2f}, d(u)/d(omega) {-K_LQR[1]:.2f}; "
        f"holding upright needs d(u)/d(theta) < -5 (3*K_theta > 15)")
    diagnostics = summary["diagnostics"]
    clipped_low, clipped_high = diagnostics["frac_train_clipped_range"]
    say(f"diagnostics: clipped training pairs {100 * diagnostics['frac_train_clipped_mean']:.1f}% "
        f"(range {100 * clipped_low:.1f}-{100 * clipped_high:.1f}%); "
        f"unclipped-only degree-1 refit coef {np.round(diagnostics['unclipped_refit_coef_mean'], 3).tolist()} "
        f"(max rel. error vs -K {100 * diagnostics['unclipped_refit_max_rel_err_vs_K']:.3f}%), success per seed "
        f"{diagnostics['unclipped_refit_success_per_seed']}")
    say(f"runtime {runtime_s} s")


# ---- Figure ----
def _plot_mse_vs_success(ax: Axes, per_seed: list[Row], summary: Row) -> None:
    """Panel A: test MSE against closed-loop success, one faint point per seed and the mean +- SE per model.

    Args:
        ax: The axes to draw on.
        per_seed: The per-seed records.
        summary: The summary of _summarize().
    """
    style = {"ridge_degree1": ("C0", "o", "Ridge, degree 1"), "ridge_cv": ("C3", "s", "Ridge, CV-chosen degree")}
    for name, (color, marker, label) in style.items():
        test_mses = [record[f"{name}_test_mse"] for record in per_seed]
        successes = [record[f"{name}_success"] for record in per_seed]
        ax.scatter(test_mses, successes, color=color, marker=marker, alpha=0.3, s=18)
        stats = summary[name]
        ax.errorbar(stats["test_mse_mean"], stats["success_mean"], xerr=stats["test_mse_se_over_seeds"],
                    yerr=stats["success_se_over_seeds"], color=color, marker=marker, ms=8, capsize=4,
                    label=f"{label} (mean ± SE, {len(per_seed)} seeds)")
    ax.axhline(1.0, color="0.5", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.08)
    ax.text(ax.get_xlim()[0], 1.01, " expert: MSE 0, success 1.00", va="bottom", fontsize=8, color="0.4")
    ax.set_xlabel("test torque MSE, 100 held-out expert trajectories [(N·m)²]")
    ax.set_ylabel("closed-loop success rate (500 fixed starts)")
    ax.set_title("A. Imitation error vs closed-loop success (40 traj.)")
    ax.legend(fontsize=8, loc="center left")
    ax.grid(alpha=0.3, which="both")


def _plot_cv_curve(ax: Axes, cv_rows_all: list[Row]) -> None:
    """Panel B: CV MSE against polynomial degree, one curve per penalty (mean over the seeds, bar = SE over seeds).

    Args:
        ax: The axes to draw on.
        cv_rows_all: The rows of cv_table.csv: "seed", "degree", "alpha", "cv_mse", "cv_se".
    """
    alphas = sorted({row["alpha"] for row in cv_rows_all})
    degrees = sorted({row["degree"] for row in cv_rows_all})
    for alpha_index, alpha in enumerate(alphas):
        means, standard_errors = [], []
        for degree in degrees:
            cv_mses = [row["cv_mse"] for row in cv_rows_all if row["alpha"] == alpha and row["degree"] == degree]
            means.append(np.mean(cv_mses))
            standard_errors.append(np.std(cv_mses, ddof=1) / np.sqrt(len(cv_mses)))
        # each penalty's curve is shifted sideways (by +-0.04 for the two penalties of GRID) so the bars stay apart
        ax.errorbar(np.array(degrees) + (alpha_index - 0.5) * 0.08, means, yerr=standard_errors, marker="o",
                    capsize=3, label=f"penalty α = {alpha:g}")
    ax.set_yscale("log")
    ax.set_xticks(degrees)
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel("5-fold CV MSE (folds grouped by trajectory)")
    ax.set_title("B. Cross-validation curve (mean ± SE over 10 seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")


def figure(per_seed: list[Row], summary: Row, cv_rows_all: list[Row]) -> None:
    """Left: the project's key figure (test MSE vs closed-loop success), baseline only for now.
    Right: the 5-fold CV curve that chose the setting (mean over the 10 seeds, error bar = SE over seeds).

    Args:
        per_seed: The per-seed records.
        summary: The summary of _summarize().
        cv_rows_all: The rows of cv_table.csv.

    Side effects:
        Writes baseline.png next to this script.
    """
    fig, (scatter_ax, cv_ax) = plt.subplots(1, 2, figsize=(11, 4.4))
    _plot_mse_vs_success(scatter_ax, per_seed, summary)
    _plot_cv_curve(cv_ax, cv_rows_all)
    fig.tight_layout()
    fig.savefig(HERE / "baseline.png", dpi=150)


# ---- Entry point ----
def main() -> None:
    """Run the baseline, write the result files and the log, and draw the figure."""
    start_time = time.time()
    OUT.mkdir(exist_ok=True)
    log: list[str] = []
    say = _make_logger(log)
    seed_streams = streams()

    # --- fixed test sets (separate streams; built once, used once per model at the very end)
    test = _make_test_sets(seed_streams)
    expert_states, _ = rollout(expert, test["x0"])      # (N_TEST_STARTS, T_STEPS + 1, 2)
    say(f"test MSE set: {N_TEST_TRAJ} expert trajectories -> {len(test['y'])} pairs; "
        f"closed-loop set: {N_TEST_STARTS} starts; expert success on them = {success(expert_states).mean():.3f}")

    per_seed, cv_rows_all, train_acceptance = _run_all_seeds(seed_streams["train"], test, say)
    summary = _summarize(per_seed)
    results = {
        "settings": {"master_seed": MASTER_SEED, "n_train_traj": N_TRAIN_TRAJ, "n_seeds": N_SEEDS,
                     "n_test_traj": N_TEST_TRAJ, "n_test_starts": N_TEST_STARTS, "grid": GRID,
                     "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__}},
        "expert_acceptance": {**train_acceptance, **test["acceptance"]},
        "summary": summary, "per_seed": per_seed, "runtime_s": round(time.time() - start_time, 1),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    _write_csv(OUT / "per_seed.csv", per_seed)
    _write_csv(OUT / "cv_table.csv", cv_rows_all)
    _log_summary(say, summary, results["runtime_s"])
    (OUT / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    figure(per_seed, summary, cv_rows_all)


if __name__ == "__main__":
    main()
