"""Size run: five models (ridge degree 1, CV ridge, wide-grid ridge, random forest, MLP) at 10, 20, 40, 80 and 160
training trajectories, 10 training sets per size, one row per fitted model (250 rows).

Run:  python run_sizes.py            full design -> results/sizes_points.csv, sizes_cv_table.csv, sizes.json,
                                     sizes_log.txt, sizes_margins.npz
      python run_sizes.py --quick    chain check only (2 sets of sizes 5 and 10, 20 test trajectories, 50 starts,
                                     4 wide-grid settings) -> results_quick/; it can never write to results/
At the committed size (40; 5 in the quick run) the training data, folds and random states are drawn exactly as in
run_compare.py, so the four committed models give the committed numbers again. Every setting is chosen from the
training set alone; the test sets are used only after all five settings of that training set are fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import scipy
import sklearn

import run_compare as rc
from pendulum_il import sizes as sz
from pendulum_il.baseline import GRID
from pendulum_il.compare import MLP_FIXED, MLP_GRID, RF_FIXED, RF_GRID, fit_counted
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts
from pendulum_il.sim import K_LQR, TAIL, U_MAX, W_TOL, expert, rollout

HERE = Path(__file__).parent
FULL = {"sizes": sz.SIZES, "n_sets": sz.N_SETS, "n_test_traj": 100, "n_test_starts": 500, "committed_size": 40,
        "quick": False}
QUICK = {"sizes": (5, 10), "n_sets": 2, "n_test_traj": 20, "n_test_starts": 50, "committed_size": 5, "quick": True}
PARAMS = {**rc.PARAMS, "ridge_wide": ("degree", "alpha")}
TOL_COLUMN = {0.05: "success_tol005", 0.1: "success", 0.2: "success_tol020", 0.5: "success_tol050"}
BOX_SUFFIX = {"primary": "", "large": "_large", "small": "_small"}
DIAG = ("near_mse", "gain_theta", "gain_omega", "offset", "plane_rms", "gain_error", "spec_radius", "lin_stable")
COLUMNS = (["size", "seed", "model", "setting", "n_train_pairs", "frac_train_clipped", "cv_mse", "test_mse",
            "success", "success_tol005", "success_tol020", "success_tol050"]
           + [d + s for s in BOX_SUFFIX.values() for d in DIAG]
           + ["n_not_converged", "n_ill_conditioned", "seconds"])
CV_COLUMNS = ["size", "seed", "family", "setting", "cv_mse", "cv_se", "n_not_converged", "n_ill_conditioned"]
FAMILY_PARAMS = {"ridge": PARAMS["ridge_cv"], "ridge_wide": PARAMS["ridge_wide"], "rf": PARAMS["rf"],
                 "mlp": PARAMS["mlp"]}


def setting_text(params, row):
    return ", ".join(f"{k}={row[k]}" for k in params)


def run_set(size, seed, data_child, model_child, test, wide, rf_grid=RF_GRID, mlp_grid=MLP_GRID):
    """One training set: draw starts and folds, choose all five settings from the training data, then refit each
    model and evaluate it. Returns (points rows, CV rows, margins array (5, 2, n_starts), info)."""
    rng = np.random.default_rng(data_child)
    x0, draws, accepted = expert_starts(rng, size)
    X, y, groups = expert_dataset(x0)
    sel = sz.select_all(X, y, groups, rng, model_child, wide, rf_grid, mlp_grid)
    cv_rows = [{"size": size, "seed": seed, "family": fam, "setting": setting_text(FAMILY_PARAMS[fam], r),
                "cv_mse": r["cv_mse"], "cv_se": r["cv_se"], "n_not_converged": r.get("n_not_converged", 0),
                "n_ill_conditioned": r.get("n_ill_conditioned", 0)} for fam, rr in sel["rows"].items() for r in rr]
    frac_clipped = float(np.mean(np.abs(y) >= U_MAX - 1e-9))
    points, marg = [], []
    # the test sets are used only from here on, after every model's setting is fixed for this training set
    for m in sz.MODELS:
        t = time.perf_counter()
        row = sel["chosen"][m]
        (model, not_conv), n_ill = sz.counted(fit_counted, rc.build(m, row, sel["rs"]), X, y)
        ev = sz.evaluate(model, test)
        rec = {"size": size, "seed": seed, "model": m, "setting": setting_text(PARAMS[m], row),
               "n_train_pairs": len(y), "frac_train_clipped": frac_clipped, "cv_mse": row["cv_mse"],
               "test_mse": ev["test_mse"]}
        for tau, col in TOL_COLUMN.items():
            rec[col] = float(np.mean(sz.success_at(ev["m_theta"], ev["m_omega"], tau)))
        for box, suffix in BOX_SUFFIX.items():
            d = sz.probe_diagnostics(model, box)
            rec.update({k + suffix: d[k] for k in DIAG})
        cand = sz.candidate_rows(m, sel["rows"])
        rec["n_not_converged"] = sum(r.get("n_not_converged", 0) for r in cand) + not_conv
        rec["n_ill_conditioned"] = sum(r.get("n_ill_conditioned", 0) for r in cand) + n_ill
        rec["seconds"] = sel["cv_seconds"][m] + time.perf_counter() - t
        points.append({c: rec[c] for c in COLUMNS})
        marg.append(np.stack([ev["m_theta"], ev["m_omega"]]))
    info = {"size": size, "seed": seed, "draws": draws, "accepted": accepted, "kept": size,
            "rf_random_state": sel["rs"]["rf"], "mlp_random_state": sel["rs"]["mlp"]}
    return points, cv_rows, np.stack(marg), info


def test_set_description(test):
    """Sizes of the test sets and the share of the torque-MSE test pairs inside each probe box (description only)."""
    return {"n_test_starts": int(len(test["x0"])), "n_test_pairs": int(len(test["y"])),
            "test_pairs_in_box": {box: sz.share_in_box(test["X"], box) for box in sz.PROBE_BOXES}}


def run(cfg, test=None, say=print):
    """The whole size run. Pass `test` only to check that selection does not depend on the test sets."""
    t0 = time.perf_counter()
    if test is None:
        test = rc.make_test_sets(cfg)
    wide = sz.W_QUICK if cfg["quick"] else sz.W
    say(f"test MSE set: {cfg['n_test_traj']} expert trajectories -> {len(test['y'])} pairs; "
        f"closed-loop set: {len(test['x0'])} starts; wide grid: {len(wide)} settings")
    states, _ = rollout(expert, test["x0"])
    e_th, e_w = sz.margins(states)
    expert_success = {str(tau): float(np.mean(sz.success_at(e_th, e_w, tau))) for tau in sz.TOLERANCES}
    say(f"expert success on the test starts by angle tolerance: {expert_success}")
    points, cv_rows, margins, sets, per_size = [], [], [], [], {}
    for size in cfg["sizes"]:
        acc = {"draws": 0, "accepted": 0, "kept": 0}
        for i, (dchild, mchild) in enumerate(sz.training_children(size, cfg["n_sets"], cfg["committed_size"])):
            ts = time.perf_counter()
            p, c, mg, info = run_set(size, i, dchild, mchild, test, wide)
            points += p
            cv_rows += c
            margins.append(mg)
            sets.append(info)
            for k in acc:
                acc[k] += info[k]
            say(f"size {size} set {i} ({time.perf_counter() - ts:.1f} s): " + " | ".join(
                f"{r['model']}: {r['setting']}, MSE {r['test_mse']:.4f}, success {r['success']:.3f}, "
                f"slope {r['gain_theta']:.2f}, gain error {r['gain_error']:.3f}, plane rms {r['plane_rms']:.3f}, "
                f"rho {r['spec_radius']:.3f}" for r in p))
        per_size[str(size)] = acc
    total = {k: sum(v[k] for v in per_size.values()) for k in ("draws", "accepted", "kept")}
    margins = np.concatenate(margins)            # (n_points, 2, n_starts), row order of points
    described = test_set_description(test)      # after every model is fitted; it feeds no choice
    say(f"test pairs inside the probe boxes: {described['test_pairs_in_box']} of {described['n_test_pairs']}")
    info = {
        "settings": {"master_seed": MASTER_SEED, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                     "models": list(sz.MODELS), "reference": "ridge_cv", "angle_tolerances": list(sz.TOLERANCES),
                     "omega_tolerance": W_TOL, "tail_states": TAIL, "probe_boxes": sz.PROBE_BOXES,
                     "probe_points_per_axis": sz.PROBE_N,
                     "grids": {"ridge": GRID, "ridge_wide": wide, "ridge_wide_extension": sz.W_EXTEND,
                               "rf": RF_GRID, "mlp": MLP_GRID},
                     "fixed": {"rf": RF_FIXED, "mlp": MLP_FIXED},
                     "seed_streams": "children k of a fresh SeedSequence(master).spawn(9): 0-3 data.streams(), "
                                     "4 bootstrap (run_compare), 5 RF/MLP states at the committed size, "
                                     "6 new sizes (10, 20, 80, 160) -> 10 sets -> [data, model states], "
                                     "7 relation bootstrap, 8 pilot (10, 20, 40, 80, 160) -> 3 sets -> data"},
        **described,
        "expert_acceptance": {"per_size": per_size, "total": total, "test": test["acceptance"]},
        "expert_success": expert_success,
        "expert_gain": {"theta": sz.EXPERT_GAIN[0], "omega": sz.EXPERT_GAIN[1]},
        "expert_probe": {box: sz.probe_diagnostics(_Expert(), box) for box in sz.PROBE_BOXES},
        "training_sets": sets,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    return {"points": points, "cv_rows": cv_rows, "margins": margins, "info": info}


class _Expert:
    """The expert as a model with predict(), for its own probe diagnostics."""
    def predict(self, X):
        return expert(np.asarray(X, dtype=float))


def check_out(cfg, out):
    """The quick run may never write into results/."""
    if cfg["quick"] and Path(out).resolve() == (HERE / "results").resolve():
        raise ValueError("the quick run cannot write to results/")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: ("None" if r[k] is None else r[k]) for k in fields} for r in rows])


def write_all(res, cfg, out, log):
    """The five files of the size run (INTERFACE.txt)."""
    check_out(cfg, out)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sizes_points.csv", res["points"], COLUMNS)
    write_csv(out / "sizes_cv_table.csv", res["cv_rows"], CV_COLUMNS)
    m = res["margins"].astype(np.float32)
    np.savez(out / "sizes_margins.npz", m_theta=m[:, 0, :], m_omega=m[:, 1, :])
    (out / "sizes.json").write_text(json.dumps(res["info"], indent=2), encoding="utf-8")
    (out / "sizes_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def run_and_write(cfg, out, echo=True):
    """Run with a log and write every file; returns the result dict."""
    check_out(cfg, out)
    log = []

    def say(*a):
        line = " ".join(str(x) for x in a)
        log.append(line)
        if echo:
            print(line, flush=True)

    started = datetime.now().astimezone().isoformat(timespec="seconds")
    say(f"command: python run_sizes.py{' --quick' if cfg['quick'] else ''}; started {started}")
    say(f"design: {cfg}" + (" (QUICK: chain check, not results)" if cfg["quick"] else ""))
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}
    say(f"versions: {versions}; platform {platform.platform()}")
    res = run(cfg, say=say)
    res["info"]["settings"].update({"started": started, "versions": versions})
    pts = res["points"]
    say(f"points: {len(pts)}; ill-conditioning warnings (ridge, CV + refit): "
        f"{sum(p['n_ill_conditioned'] for p in pts)}; MLP fits at the iteration limit: "
        f"{sum(p['n_not_converged'] for p in pts)}")
    say(f"runtime {res['info']['runtime_s']} s ({res['info']['runtime_s'] / 60:.1f} min)")
    write_all(res, cfg, out, log)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="reduced sizes to check the chain (not results)")
    args = ap.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    run_and_write(cfg, HERE / ("results_quick" if args.quick else "results"))


if __name__ == "__main__":
    sys.exit(main())
