"""Ridge (degree 1 and CV-chosen), random forest and MLP in one run at 40 training trajectories.

Run:  python run_compare.py            full design: 10 seeds x 40 trajectories, 100 test trajectories, 500 starts
      python run_compare.py --quick    chain check only: 2 seeds x 5 trajectories, 20 test trajectories, 50 starts
The full run writes results/compare.json, results/compare_per_seed.csv, results/compare_cv_table.csv,
results/compare_log.txt, then paper/numbers.tex and paper/fig_prelim.pdf (through make_paper_numbers.py).
The quick run writes the same files to results_quick/ and paper_quick/, so it cannot overwrite the paper numbers.

Per training seed I draw the data and the folds exactly as run_baseline.py does, select every method's setting by
5-fold CV on those same folds (select() receives no test data), and only then refit on all training trajectories
and evaluate on the shared test sets.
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

import matplotlib
import numpy as np
import scipy
import sklearn

from pendulum_il.baseline import GRID, as_policy, clipped_mse, cross_validate, make_model, pick, trajectory_folds
from pendulum_il.compare import (MLP_FIXED, MLP_GRID, RF_FIXED, RF_GRID, fit_counted, grouped_cv, make_mlp, make_rf,
                                 model_seed_children, paired_bootstrap_joint, pick_lowest, random_states)
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts, streams
from pendulum_il.sim import K_LQR, U_MAX, expert, rollout, success
from pendulum_il.stats import binomial_se, bootstrap_ci, mean_se, zero_success_upper95

HERE = Path(__file__).parent
METHODS = ("ridge_degree1", "ridge_cv", "rf", "mlp")
REFERENCE = "ridge_cv"
PARAMS = {"ridge_degree1": ("degree", "alpha"), "ridge_cv": ("degree", "alpha"),
          "rf": ("max_depth", "min_samples_leaf"), "mlp": ("width", "alpha", "learning_rate_init")}
FULL = {"n_seeds": 10, "n_train_traj": 40, "n_test_traj": 100, "n_test_starts": 500}
QUICK = {"n_seeds": 2, "n_train_traj": 5, "n_test_traj": 20, "n_test_starts": 50}


def make_test_sets(cfg):
    """The shared test sets, from their own streams (identical to run_baseline.py at full size)."""
    s = streams()
    x0_traj, d1, a1 = expert_starts(np.random.default_rng(s["test_traj"]), cfg["n_test_traj"])
    X, y, _ = expert_dataset(x0_traj)
    x0_cl, d2, a2 = expert_starts(np.random.default_rng(s["test_starts"]), cfg["n_test_starts"])
    return {"X": X, "y": y, "x0": x0_cl, "acceptance": {"test_traj_draws": d1, "test_traj_accepted": a1,
                                                       "test_starts_draws": d2, "test_starts_accepted": a2}}


def select(X, y, groups, rng, model_child, methods=METHODS):
    """CV selection for one training seed, from training data only. It uses the folds that
    baseline.cross_validate draws from rng (I copy the generator first), so every method sees the same folds."""
    fold = trajectory_folds(groups, copy.deepcopy(rng))
    rows = {"ridge": cross_validate(X, y, groups, rng)}
    chosen = {"ridge_degree1": pick(rows["ridge"], degree=1), "ridge_cv": pick(rows["ridge"])}
    rs_rf, rs_mlp = random_states(model_child)
    if "rf" in methods:
        rows["rf"] = grouped_cv(partial(make_rf, random_state=rs_rf), RF_GRID, X, y, fold)
        chosen["rf"] = pick_lowest(rows["rf"])
    if "mlp" in methods:
        rows["mlp"] = grouped_cv(partial(make_mlp, random_state=rs_mlp), MLP_GRID, X, y, fold)
        chosen["mlp"] = pick_lowest(rows["mlp"])
    return fold, {m: chosen[m] for m in methods}, rows, {"rf": rs_rf, "mlp": rs_mlp}


def build(method, setting, rs):
    """Unfitted pipeline for a chosen setting."""
    if method.startswith("ridge"):
        return make_model(setting["degree"], setting["alpha"])
    if method == "rf":
        return make_rf(setting["max_depth"], setting["min_samples_leaf"], random_state=rs["rf"])
    return make_mlp(setting["width"], setting["alpha"], setting["learning_rate_init"], random_state=rs["mlp"])


def evaluate(model, test):
    """Clipped test torque MSE, then the closed loop: one batched predict per time step over all starts."""
    mse = clipped_mse(model, test["X"], test["y"])
    states, _ = rollout(as_policy(model), test["x0"])
    return mse, float(success(states).mean())


def run(cfg, methods=METHODS, test=None, say=print):
    """Run the whole comparison and return (results dict, CV rows). Pass `test` only to check that
    selection does not depend on the test sets."""
    t0 = time.time()
    s = streams()
    if test is None:
        test = make_test_sets(cfg)
    n_starts = len(test["x0"])
    say(f"test MSE set: {cfg['n_test_traj']} expert trajectories -> {len(test['y'])} pairs; "
        f"closed-loop set: {n_starts} starts")
    per_seed, cv_rows = [], []
    draws_total = acc_total = 0
    for i, (child, mchild) in enumerate(zip(s["train"].spawn(cfg["n_seeds"]), model_seed_children(cfg["n_seeds"]))):
        ts = time.time()
        rng = np.random.default_rng(child)
        x0, draws, acc = expert_starts(rng, cfg["n_train_traj"])
        draws_total += draws
        acc_total += acc
        X, y, groups = expert_dataset(x0)
        fold, chosen, rows, rs = select(X, y, groups, rng, mchild, methods)
        t_cv = time.time() - ts
        for family, rr in rows.items():
            for r in rr:
                cv_rows.append({"seed": i, "family": family, **{k: v for k, v in r.items() if k != "fold_mse"}})
        rec = {"seed": i, "n_train_pairs": len(y), "frac_train_clipped": float(np.mean(np.abs(y) >= U_MAX - 1e-9)),
               "rf_random_state": rs["rf"], "mlp_random_state": rs["mlp"]}
        # the test sets are used only from here on, after every method's setting is fixed for this seed
        for m in methods:
            row = chosen[m]
            model, not_conv = fit_counted(build(m, row, rs), X, y)     # refit on all training trajectories
            mse, p = evaluate(model, test)
            rec.update({f"{m}_{k}": row[k] for k in PARAMS[m]})
            rec.update({f"{m}_cv_mse": row["cv_mse"], f"{m}_cv_se": row["cv_se"], f"{m}_test_mse": mse,
                        f"{m}_success": p, f"{m}_success_binom_se": binomial_se(p, n_starts)})
            if m.startswith("ridge"):
                e = 1e-4  # local gain at upright by finite difference, as in run_baseline.py
                rec[f"{m}_gain_theta"] = float((model.predict([[e, 0.0]])[0] - model.predict([[-e, 0.0]])[0]) / (2 * e))
                rec[f"{m}_gain_omega"] = float((model.predict([[0.0, e]])[0] - model.predict([[0.0, -e]])[0]) / (2 * e))
            else:
                rec[f"{m}_cv_not_converged"] = sum(r["n_not_converged"] for r in rows[m])
                rec[f"{m}_refit_not_converged"] = not_conv
        rec["seconds_cv"] = round(t_cv, 1)
        rec["seconds_total"] = round(time.time() - ts, 1)
        per_seed.append(rec)
        say(f"seed {i} ({rec['seconds_total']} s): " + " | ".join(
            f"{m}: " + ", ".join(f"{k}={rec[f'{m}_{k}']}" for k in PARAMS[m])
            + f", MSE {rec[f'{m}_test_mse']:.4f}, success {rec[f'{m}_success']:.3f}" for m in methods))

    # stream 4 of the master seed: bootstrap only, drawn in the same order as in run_baseline.py for the ridge models
    boot = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(5)[4])
    summary = {}
    for m in methods:
        mse = [r[f"{m}_test_mse"] for r in per_seed]
        suc = [r[f"{m}_success"] for r in per_seed]
        m_mse, se_mse = mean_se(mse)
        m_suc, se_suc = mean_se(suc)
        summary[m] = {
            "test_mse_mean": m_mse, "test_mse_se_over_seeds": se_mse, "test_mse_boot95": bootstrap_ci(mse, boot),
            "success_mean": m_suc, "success_se_over_seeds": se_suc, "success_boot95": bootstrap_ci(suc, boot),
            "success_binom_se_single_run": binomial_se(m_suc, n_starts),
            "success_upper95_if_zero_single_run": zero_success_upper95(n_starts) if max(suc) == 0 else None,
            "cv_mse_chosen_mean": mean_se([r[f"{m}_cv_mse"] for r in per_seed])[0],
            "settings_chosen": [{k: r[f"{m}_{k}"] for k in PARAMS[m]} for r in per_seed],
        }
        if m.startswith("ridge"):
            summary[m]["gain_theta_mean"] = mean_se([r[f"{m}_gain_theta"] for r in per_seed])[0]
            summary[m]["gain_omega_mean"] = mean_se([r[f"{m}_gain_omega"] for r in per_seed])[0]
    others = [m for m in methods if m != REFERENCE]
    d_mse = paired_bootstrap_joint([r[f"{REFERENCE}_test_mse"] for r in per_seed],
                                   {m: [r[f"{m}_test_mse"] for r in per_seed] for m in others}, boot)
    d_suc = paired_bootstrap_joint([r[f"{REFERENCE}_success"] for r in per_seed],
                                   {m: [r[f"{m}_success"] for r in per_seed] for m in others}, boot)
    differences = {m: {"test_mse_diff_mean": d_mse[m][0], "test_mse_paired_boot95": list(d_mse[m][1:]),
                       "success_diff_mean": d_suc[m][0], "success_paired_boot95": list(d_suc[m][1:])}
                   for m in others}
    clipped = [r["frac_train_clipped"] for r in per_seed]
    results = {
        "settings": {"master_seed": MASTER_SEED, **cfg, "n_train_pairs": per_seed[0]["n_train_pairs"],
                     "n_test_pairs": len(test["y"]), "methods": list(methods), "reference": REFERENCE,
                     "grids": {"ridge": GRID, "rf": RF_GRID, "mlp": MLP_GRID},
                     "fixed": {"rf": RF_FIXED, "mlp": MLP_FIXED},
                     "seed_streams": "SeedSequence(master).spawn: 0-3 data.streams(), 4 bootstrap, 5 RF/MLP states"},
        "expert_acceptance": {"train_draws": draws_total, "train_accepted": acc_total, **test["acceptance"]},
        "expert_gain": {"theta": float(-K_LQR[0]), "omega": float(-K_LQR[1])},
        "summary": summary, "differences_vs_ridge_cv": differences,
        "diagnostics": {"frac_train_clipped_mean": float(np.mean(clipped)),
                        "frac_train_clipped_range": [min(clipped), max(clipped)]},
        "per_seed": per_seed, "runtime_s": round(time.time() - t0, 1),
    }
    return results, cv_rows


def write_outputs(results, cv_rows, log, out):
    """compare.json, the per-seed and CV tables, and the log."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, rows in (("compare_per_seed.csv", results["per_seed"]), ("compare_cv_table.csv", cv_rows)):
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows([{k: ("None" if v is None else v) for k, v in r.items()} for r in rows])
    (out / "compare_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="reduced sizes to check the chain (not results)")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    out = HERE / ("results_quick" if args.quick else "results")
    paper = HERE / ("paper_quick" if args.quick else "paper")
    log = []
    say = lambda *a: (print(*a, flush=True), log.append(" ".join(str(x) for x in a)))  # noqa: E731
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    say(f"command: python run_compare.py{' --quick' if args.quick else ''}; started {started}")
    say(f"sizes: {cfg}" + (" (QUICK: chain check, not results)" if args.quick else ""))
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}
    say(f"versions: {versions}; platform {platform.platform()}")
    results, cv_rows = run(cfg, say=say)
    results["settings"].update({"quick": args.quick, "started": started, "versions": versions})
    for m, v in results["summary"].items():
        say(f"{m}: test MSE {v['test_mse_mean']:.4f} +/- {v['test_mse_se_over_seeds']:.4f} (SE over seeds), "
            f"95% boot {v['test_mse_boot95'][0]:.4f}-{v['test_mse_boot95'][1]:.4f} | success {v['success_mean']:.3f}"
            f" +/- {v['success_se_over_seeds']:.3f}, 95% boot {v['success_boot95'][0]:.3f}-{v['success_boot95'][1]:.3f}")
    for m, v in results["differences_vs_ridge_cv"].items():
        say(f"{m} minus {REFERENCE}: MSE {v['test_mse_diff_mean']:+.4f} (paired 95% boot "
            f"{v['test_mse_paired_boot95'][0]:+.4f} to {v['test_mse_paired_boot95'][1]:+.4f}), success "
            f"{v['success_diff_mean']:+.3f} ({v['success_paired_boot95'][0]:+.3f} to {v['success_paired_boot95'][1]:+.3f})")
    say(f"runtime {results['runtime_s']} s ({results['runtime_s'] / 60:.1f} min)")
    write_outputs(results, cv_rows, log, out)
    import make_paper_numbers
    make_paper_numbers.write(out, paper, HERE / "results" / "check_gym.json")


if __name__ == "__main__":
    sys.exit(main())
