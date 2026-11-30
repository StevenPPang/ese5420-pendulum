"""Size run: five models (ridge degree 1, CV ridge, wide-grid ridge, random forest, MLP) at 10, 20, 40, 80 and 160
training trajectories, 10 training sets per size, one row per fitted model (250 rows).

Run:  python run_sizes.py            full design -> results/sizes_points.csv, sizes_cv_table.csv, sizes.json,
                                     sizes_log.txt, sizes_margins.npz
      python run_sizes.py --quick    chain check only (2 sets of sizes 5 and 10, 20 test trajectories, 50 starts,
                                     4 wide-grid settings) -> results_quick/; it can never write to results/
At the committed size (40; 5 in the quick run) the training data, folds and random states are drawn exactly as in
run_compare.py, so the four committed models give the committed numbers again. Every setting is chosen from the
training set alone; the test sets are used only after all five settings of that training set are fixed.

Inputs: the optional flag --quick. Every random number comes from MASTER_SEED in pendulum_il/data.py; the wide
ridge grid is W (W_QUICK in the quick run) of pendulum_il/sizes.py.
Outputs: the five files above. Every printed line is also in sizes_log.txt.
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
from typing import Any, Callable

import matplotlib
import numpy as np
import scipy
import sklearn

import run_compare
from pendulum_il import sizes as sz     # `sz` as in the tests and pilot_ridge_grid.py; "sizes" names the list of sizes
from pendulum_il.baseline import GRID
from pendulum_il.compare import MLP_FIXED, MLP_GRID, RF_FIXED, RF_GRID, fit_counted
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts
from pendulum_il.sim import TAIL, U_MAX, W_TOL, expert, rollout

# ---- Configuration ----
HERE = Path(__file__).parent
FULL = {"sizes": sz.SIZES, "n_sets": sz.N_SETS, "n_test_traj": 100, "n_test_starts": 500, "committed_size": 40,
        "quick": False}
QUICK = {"sizes": (5, 10), "n_sets": 2, "n_test_traj": 20, "n_test_starts": 50, "committed_size": 5, "quick": True}
# the tuned parameters of each model, in the order they appear in the "setting" column
PARAMS = {**run_compare.PARAMS, "ridge_wide": ("degree", "alpha")}
# angle tolerance (rad) -> column of sizes_points.csv with the success rate at that tolerance
TOL_COLUMN = {0.05: "success_tol005", 0.1: "success", 0.2: "success_tol020", 0.5: "success_tol050"}
# probe box of sizes.PROBE_BOXES -> suffix of its diagnostics columns
BOX_SUFFIX = {"primary": "", "large": "_large", "small": "_small"}
# the near-upright diagnostics of sizes.probe_diagnostics(), one column each per probe box
DIAG = ("near_mse", "gain_theta", "gain_omega", "offset", "plane_rms", "gain_error", "spec_radius", "lin_stable")
COLUMNS = (["size", "seed", "model", "setting", "n_train_pairs", "frac_train_clipped", "cv_mse", "test_mse",
            "success", "success_tol005", "success_tol020", "success_tol050"]
           + [d + s for s in BOX_SUFFIX.values() for d in DIAG]
           + ["n_not_converged", "n_ill_conditioned", "seconds"])
CV_COLUMNS = ["size", "seed", "family", "setting", "cv_mse", "cv_se", "n_not_converged", "n_ill_conditioned"]
# the tuned parameters of each CV family (the two committed ridge models share the family "ridge")
FAMILY_PARAMS = {"ridge": PARAMS["ridge_cv"], "ridge_wide": PARAMS["ridge_wide"], "rf": PARAMS["rf"],
                 "mlp": PARAMS["mlp"]}
CLIP_TOLERANCE = 1e-9   # N m: a torque this close to the limit U_MAX counts as clipped (as in run_compare.py)

Row = dict[str, Any]        # one row of a table, a chosen setting, or the description of one training set
Config = dict[str, Any]     # the design of a run: FULL, QUICK, or a dict with the same keys
TestSets = dict[str, Any]   # "X", "y", "x0" and "acceptance", as run_compare.make_test_sets() returns them
Say = Callable[..., Any]    # the logger: takes the parts of one line, as print does


# ---- One training set ----
def setting_text(params: tuple[str, ...], row: Row) -> str:
    """A setting as the text of the "setting" column, e.g. "degree=3, alpha=0.01".

    Args:
        params: Names of the tuned parameters, in the order to write them.
        row: A CV row that holds a value for each of them.

    Returns:
        "name=value" for every parameter, joined by ", ".
    """
    return ", ".join(f"{k}={row[k]}" for k in params)


def _fit_and_evaluate(model_name: str, selection: Row, X: np.ndarray, y: np.ndarray,
                      test: TestSets) -> tuple[Row, np.ndarray]:
    """Refit one model with its chosen setting on the whole training set and evaluate it.

    Args:
        model_name: One of sizes.MODELS.
        selection: The result of sizes.select_all() for this training set.
        X: Training inputs (n_pairs, 2) = (theta [rad], omega [rad/s]).
        y: Expert torques (n_pairs,) [N m].
        test: The test sets.

    Returns:
        (the columns of sizes_points.csv that depend on the model, the closed-loop margins (2, n_starts): row 0 is
        the largest |theta| [rad] and row 1 the largest |omega| [rad/s] over the last states of each start).
        "seconds" is the CV time of the model plus the time of this call.
    """
    fit_start = time.perf_counter()
    setting = selection["chosen"][model_name]
    (model, refit_not_converged), refit_ill_conditioned = sz.counted(
        fit_counted, run_compare.build(model_name, setting, selection["rs"]), X, y)
    evaluation = sz.evaluate(model, test)
    measured = {"setting": setting_text(PARAMS[model_name], setting), "cv_mse": setting["cv_mse"],
                "test_mse": evaluation["test_mse"]}
    for tau, column in TOL_COLUMN.items():
        measured[column] = float(np.mean(sz.success_at(evaluation["m_theta"], evaluation["m_omega"], tau)))
    for box, suffix in BOX_SUFFIX.items():
        diagnostics = sz.probe_diagnostics(model, box)
        measured.update({name + suffix: diagnostics[name] for name in DIAG})
    # warnings of the CV fits this model chose from, plus those of the refit
    candidates = sz.candidate_rows(model_name, selection["rows"])
    measured["n_not_converged"] = sum(row.get("n_not_converged", 0) for row in candidates) + refit_not_converged
    measured["n_ill_conditioned"] = (sum(row.get("n_ill_conditioned", 0) for row in candidates)
                                     + refit_ill_conditioned)
    measured["seconds"] = selection["cv_seconds"][model_name] + time.perf_counter() - fit_start
    return measured, np.stack([evaluation["m_theta"], evaluation["m_omega"]])


def run_set(size: int, seed: int, data_child: np.random.SeedSequence, model_child: np.random.SeedSequence,
            test: TestSets, wide: list[Row], rf_grid: list[Row] = RF_GRID,
            mlp_grid: list[Row] = MLP_GRID) -> tuple[list[Row], list[Row], np.ndarray, Row]:
    """One training set: draw starts and folds, choose all five settings from the training data, then refit each
    model and evaluate it. Returns (points rows, CV rows, margins array (5, 2, n_starts), info).

    Args:
        size: Number of training trajectories.
        seed: Index of the training set within its size.
        data_child: SeedSequence of the generator that draws the starts first and the folds second.
        model_child: SeedSequence of the random states of the forest and the MLP.
        test: The test sets, as run_compare.make_test_sets() returns them.
        wide: The settings of the wide ridge grid.
        rf_grid: The forest settings to cross-validate.
        mlp_grid: The MLP settings to cross-validate.

    Returns:
        points: One row per model of sizes.MODELS, with the keys COLUMNS.
        cv_rows: One row per family and setting, with the keys CV_COLUMNS.
        margins: (5, 2, n_starts); axis 1 is (largest |theta|, largest |omega|) over the last states of a rollout.
        info: Size, seed, draw and acceptance counts of the rejection sampler, and the two random states.
    """
    rng = np.random.default_rng(data_child)
    x0, draws, accepted = expert_starts(rng, size)
    X, y, groups = expert_dataset(x0)       # X (n_pairs, 2), y (n_pairs,), groups (n_pairs,) trajectory index
    selection = sz.select_all(X, y, groups, rng, model_child, wide, rf_grid, mlp_grid)
    cv_rows = [{"size": size, "seed": seed, "family": family, "setting": setting_text(FAMILY_PARAMS[family], row),
                "cv_mse": row["cv_mse"], "cv_se": row["cv_se"], "n_not_converged": row.get("n_not_converged", 0),
                "n_ill_conditioned": row.get("n_ill_conditioned", 0)}
               for family, family_rows in selection["rows"].items() for row in family_rows]
    shared = {"size": size, "seed": seed, "n_train_pairs": len(y),
              "frac_train_clipped": float(np.mean(np.abs(y) >= U_MAX - CLIP_TOLERANCE))}
    points, margins = [], []
    # the test sets are used only from here on, after every model's setting is fixed for this training set
    for model_name in sz.MODELS:
        measured, model_margins = _fit_and_evaluate(model_name, selection, X, y, test)
        record = {**shared, "model": model_name, **measured}
        points.append({column: record[column] for column in COLUMNS})
        margins.append(model_margins)
    info = {"size": size, "seed": seed, "draws": draws, "accepted": accepted, "kept": size,
            "rf_random_state": selection["rs"]["rf"], "mlp_random_state": selection["rs"]["mlp"]}
    return points, cv_rows, np.stack(margins), info


# ---- The whole size run ----
def test_set_description(test: TestSets) -> Row:
    """Sizes of the test sets and the share of the torque-MSE test pairs inside each probe box (description only).

    Args:
        test: The test sets; I read "X", "y" and "x0".

    Returns:
        "n_test_starts", "n_test_pairs" and "test_pairs_in_box" (one share per box of sizes.PROBE_BOXES).
    """
    return {"n_test_starts": int(len(test["x0"])), "n_test_pairs": int(len(test["y"])),
            "test_pairs_in_box": {box: sz.share_in_box(test["X"], box) for box in sz.PROBE_BOXES}}


class _Expert:
    """The expert as a model with predict(), for its own probe diagnostics."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Expert torque [N m] for rows (theta, omega) of X; returns shape (n,)."""
        return expert(np.asarray(X, dtype=float))


def _design_settings(cfg: Config, wide: list[Row]) -> Row:
    """The "settings" block of sizes.json: the design, the tolerances, the grids and the seed streams.

    Args:
        cfg: The design of the run.
        wide: The wide ridge grid in use.

    Returns:
        A JSON-ready dict (the tuples of cfg become lists). run_and_write() adds "started" and "versions".
    """
    return {"master_seed": MASTER_SEED, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "models": list(sz.MODELS), "reference": "ridge_cv", "angle_tolerances": list(sz.TOLERANCES),
            "omega_tolerance": W_TOL, "tail_states": TAIL, "probe_boxes": sz.PROBE_BOXES,
            "probe_points_per_axis": sz.PROBE_N,
            "grids": {"ridge": GRID, "ridge_wide": wide, "ridge_wide_extension": sz.W_EXTEND,
                      "rf": RF_GRID, "mlp": MLP_GRID},
            "fixed": {"rf": RF_FIXED, "mlp": MLP_FIXED},
            "seed_streams": "children k of a fresh SeedSequence(master).spawn(9): 0-3 data.streams(), "
                            "4 bootstrap (run_compare), 5 RF/MLP states at the committed size, "
                            "6 new sizes (10, 20, 80, 160) -> 10 sets -> [data, model states], "
                            "7 relation bootstrap, 8 pilot (10, 20, 40, 80, 160) -> 3 sets -> data"}


def run(cfg: Config, test: TestSets | None = None, say: Say = print) -> Row:
    """The whole size run. Pass `test` only to check that selection does not depend on the test sets.

    Args:
        cfg: The design: "sizes", "n_sets", "n_test_traj", "n_test_starts", "committed_size", "quick".
        test: Test sets to use in place of run_compare.make_test_sets(cfg).
        say: The logger; it receives one line per training set and three lines about the test sets.

    Returns:
        A dict with "points" (rows of sizes_points.csv), "cv_rows" (rows of sizes_cv_table.csv), "margins"
        (n_points, 2, n_starts) in the row order of "points", and "info" (the content of sizes.json).
    """
    start_time = time.perf_counter()
    if test is None:
        test = run_compare.make_test_sets(cfg)
    wide = sz.W_QUICK if cfg["quick"] else sz.W
    say(f"test MSE set: {cfg['n_test_traj']} expert trajectories -> {len(test['y'])} pairs; "
        f"closed-loop set: {len(test['x0'])} starts; wide grid: {len(wide)} settings")
    expert_states, _ = rollout(expert, test["x0"])                  # (n_starts, T_STEPS + 1, 2)
    expert_theta, expert_omega = sz.margins(expert_states)          # (n_starts,) each
    expert_success = {str(tau): float(np.mean(sz.success_at(expert_theta, expert_omega, tau)))
                      for tau in sz.TOLERANCES}
    say(f"expert success on the test starts by angle tolerance: {expert_success}")
    points, cv_rows, margin_blocks, training_sets, per_size = [], [], [], [], {}
    for size in cfg["sizes"]:
        acceptance = {"draws": 0, "accepted": 0, "kept": 0}
        children = sz.training_children(size, cfg["n_sets"], cfg["committed_size"])
        for set_index, (data_child, model_child) in enumerate(children):
            set_start = time.perf_counter()
            set_points, set_cv_rows, set_margins, set_info = run_set(size, set_index, data_child, model_child,
                                                                     test, wide)
            points += set_points
            cv_rows += set_cv_rows
            margin_blocks.append(set_margins)
            training_sets.append(set_info)
            for key in acceptance:
                acceptance[key] += set_info[key]
            say(f"size {size} set {set_index} ({time.perf_counter() - set_start:.1f} s): " + " | ".join(
                f"{r['model']}: {r['setting']}, MSE {r['test_mse']:.4f}, success {r['success']:.3f}, "
                f"slope {r['gain_theta']:.2f}, gain error {r['gain_error']:.3f}, plane rms {r['plane_rms']:.3f}, "
                f"rho {r['spec_radius']:.3f}" for r in set_points))
        per_size[str(size)] = acceptance
    total = {key: sum(counts[key] for counts in per_size.values()) for key in ("draws", "accepted", "kept")}
    margins = np.concatenate(margin_blocks)     # (n_points, 2, n_starts), row order of points
    described = test_set_description(test)      # after every model is fitted; it feeds no choice
    say(f"test pairs inside the probe boxes: {described['test_pairs_in_box']} of {described['n_test_pairs']}")
    info = {
        "settings": _design_settings(cfg, wide),
        **described,
        "expert_acceptance": {"per_size": per_size, "total": total, "test": test["acceptance"]},
        "expert_success": expert_success,
        "expert_gain": {"theta": sz.EXPERT_GAIN[0], "omega": sz.EXPERT_GAIN[1]},
        "expert_probe": {box: sz.probe_diagnostics(_Expert(), box) for box in sz.PROBE_BOXES},
        "training_sets": training_sets,
        "runtime_s": round(time.perf_counter() - start_time, 1),
    }
    return {"points": points, "cv_rows": cv_rows, "margins": margins, "info": info}


# ---- Output files ----
def check_out(cfg: Config, out: Path | str) -> None:
    """The quick run may never write into results/.

    Args:
        cfg: The design of the run; I read "quick".
        out: The folder the run is about to write to.

    Raises:
        ValueError: If a quick run would write to results/.
    """
    if cfg["quick"] and Path(out).resolve() == (HERE / "results").resolve():
        raise ValueError("the quick run cannot write to results/")


def write_csv(path: Path | str, rows: list[Row], fields: list[str]) -> None:
    """Write the columns `fields` of `rows` to a CSV file; a value of None is written as the text "None".

    Args:
        path: The file to write.
        rows: The table, one dict per row; every row holds every field.
        fields: The columns, in the order to write them.
    """
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: ("None" if row[k] is None else row[k]) for k in fields} for row in rows])


def write_all(res: Row, cfg: Config, out: Path | str, log: list[str]) -> None:
    """The five files of the size run (INTERFACE.txt).

    Args:
        res: The result dict of run().
        cfg: The design of the run (for the check that a quick run stays out of results/).
        out: The folder to write to; it is created if it is missing.
        log: The logged lines, written to sizes_log.txt one per line.

    Raises:
        ValueError: If a quick run would write to results/.
    """
    check_out(cfg, out)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sizes_points.csv", res["points"], COLUMNS)
    write_csv(out / "sizes_cv_table.csv", res["cv_rows"], CV_COLUMNS)
    margins = res["margins"].astype(np.float32)     # (n_points, 2, n_starts), stored in single precision
    np.savez(out / "sizes_margins.npz", m_theta=margins[:, 0, :], m_omega=margins[:, 1, :])
    (out / "sizes.json").write_text(json.dumps(res["info"], indent=2), encoding="utf-8")
    (out / "sizes_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def _make_logger(log: list[str], echo: bool) -> Say:
    """Return say(*parts), which appends one line to `log` and, if `echo`, prints it at once (flushed).

    Args:
        log: The list that collects the lines; write_all() writes it to sizes_log.txt.
        echo: Whether to print each line as well.

    Returns:
        The logger. It joins its arguments with single spaces, as print does.
    """
    def say(*parts: Any) -> None:
        line = " ".join(str(part) for part in parts)
        log.append(line)
        if echo:
            print(line, flush=True)

    return say


def run_and_write(cfg: Config, out: Path | str, echo: bool = True) -> Row:
    """Run with a log and write every file; returns the result dict.

    Args:
        cfg: The design of the run (FULL or QUICK).
        out: The folder to write to.
        echo: Whether to print the log lines while the run goes on.

    Returns:
        The result dict of run(), with "started" and "versions" added to its info["settings"].

    Raises:
        ValueError: If a quick run would write to results/ (checked before the run starts).
    """
    check_out(cfg, out)
    log: list[str] = []
    say = _make_logger(log, echo)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    say(f"command: python run_sizes.py{' --quick' if cfg['quick'] else ''}; started {started}")
    say(f"design: {cfg}" + (" (QUICK: chain check, not results)" if cfg["quick"] else ""))
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}
    say(f"versions: {versions}; platform {platform.platform()}")
    res = run(cfg, say=say)
    res["info"]["settings"].update({"started": started, "versions": versions})
    points = res["points"]
    say(f"points: {len(points)}; ill-conditioning warnings (ridge, CV + refit): "
        f"{sum(point['n_ill_conditioned'] for point in points)}; MLP fits at the iteration limit: "
        f"{sum(point['n_not_converged'] for point in points)}")
    say(f"runtime {res['info']['runtime_s']} s ({res['info']['runtime_s'] / 60:.1f} min)")
    write_all(res, cfg, out, log)
    return res


# ---- Entry point ----
def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the full design, or the quick chain check with --quick.

    Args:
        argv: The command-line arguments; None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="reduced sizes to check the chain (not results)")
    args = parser.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    run_and_write(cfg, HERE / ("results_quick" if args.quick else "results"))


if __name__ == "__main__":
    sys.exit(main())
