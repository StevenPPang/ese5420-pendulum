"""Pilot of the wide ridge grid W: grouped five-fold CV MSE of every setting of W on 3 pilot training sets per size,
drawn from stream 8 of the master seed (used for nothing else). It builds and reads no test set.

Run:  python pilot_ridge_grid.py --candidate     candidate grid, no extension (whatever W_EXTEND says)
                                                 -> results/pilot_ridge_grid_first.csv, _first_log.txt
      python pilot_ridge_grid.py                 W as frozen in pendulum_il/sizes.py (with the extensions that
                                                 W_EXTEND switches on) -> results/pilot_ridge_grid.csv, _log.txt
      python pilot_ridge_grid.py --sizes 10 20   a subset (not the pilot of record) -> results_pilot_partial/
                                                 (combines with --candidate)
A session runs the first command, then the second; sizes.py is never edited in between. For each size the script
prints the setting with the lowest mean CV MSE over the pilot sets and whether it sits on the highest degree or the
smallest alpha of the grid in use, then the verdict of the rule in DESIGN section 3. With --candidate it also says
whether W_EXTEND in sizes.py switches on exactly the extensions the rule asks for.
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn

from pendulum_il import sizes as sz
from pendulum_il.data import expert_dataset, expert_starts

HERE = Path(__file__).parent
NO_EXTENSION = {"degree": False, "alpha": False}


def run(sizes, grid, say=print, n_sets=sz.PILOT_SETS):
    """Return the table (one row per size and setting) and the best row per size."""
    table, best = [], {}
    for size in sizes:
        per_set = []
        for j, child in enumerate(sz.pilot_children(size, n_sets)):
            ts = time.perf_counter()
            rng = np.random.default_rng(child)
            x0, draws, _ = expert_starts(rng, size)      # starts, then the folds (inside ridge_rows), as in the run
            X, y, groups = expert_dataset(x0)
            rows = sz.ridge_rows(X, y, groups, rng, grid)
            per_set.append(rows)
            say(f"size {size} pilot set {j} ({time.perf_counter() - ts:.1f} s): {draws} uniform draws, "
                f"ill-conditioning warnings {sum(r['n_ill_conditioned'] for r in rows)}")
        rows_size = []
        for k, s in enumerate(grid):
            vals = [rows[k]["cv_mse"] for rows in per_set]
            rows_size.append({"size": size, "degree": s["degree"], "alpha": s["alpha"],
                              "mean_cv_mse": float(np.mean(vals)),
                              **{f"cv_mse_set{j}": v for j, v in enumerate(vals)},
                              "n_ill_conditioned": sum(rows[k]["n_ill_conditioned"] for rows in per_set)})
        b = min(rows_size, key=lambda r: r["mean_cv_mse"])
        for r in rows_size:
            r["best"] = int(r is b)
        best[size] = b
        table += rows_size
    return table, best


def verdict(best, grid):
    """Edges of the grid hit by the best settings, per size, and the extensions the rule asks for."""
    d_max = max(g["degree"] for g in grid)
    a_min = min(g["alpha"] for g in grid)
    edges = {size: {"highest_degree": b["degree"] == d_max, "smallest_alpha": b["alpha"] == a_min}
             for size, b in best.items()}
    return edges, {"degree": any(e["highest_degree"] for e in edges.values()),
                   "alpha": any(e["smallest_alpha"] for e in edges.values())}


def rule_lines(extend, switched_on, candidate=False, frozen=None):
    """The verdict of the rule as printed lines. extend: the extensions the best settings ask for on the grid in
    use; switched_on: the extensions that grid already has. On the candidate grid I also compare the request with
    `frozen` (W_EXTEND of sizes.py), which the pilot without --candidate uses."""
    asks = [k for k, v in extend.items() if v and not switched_on[k]]
    stays = [k for k, v in extend.items() if v and switched_on[k]]
    lines = []
    if asks and candidate:
        lines.append(f"rule: extend W once ({', '.join(asks)})")
    elif asks:
        lines.append(f"rule: extend W once ({', '.join(asks)}): set W_EXTEND in pendulum_il/sizes.py, "
                     f"then repeat the pilot")
    if stays:
        lines.append(f"rule: still on an edge after the extension ({', '.join(stays)}): W stays; the paper says so")
    if not asks and not stays:
        lines.append("rule: no best setting on an edge; W is frozen as it is")
    if candidate:
        wanted = {k: k in asks for k in frozen}
        if wanted == dict(frozen):
            lines.append(f"W_EXTEND in pendulum_il/sizes.py is {dict(frozen)}, as the rule asks; "
                         f"next: python pilot_ridge_grid.py")
        else:
            lines.append(f"W_EXTEND in pendulum_il/sizes.py is {dict(frozen)}, the rule asks for {wanted}: "
                         f"set it so before python pilot_ridge_grid.py")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(sz.SIZES), choices=sz.SIZES)
    ap.add_argument("--candidate", action="store_true",
                    help="candidate grid without extensions -> pilot_ridge_grid_first.csv, _first_log.txt")
    args = ap.parse_args(argv)
    partial_run = sorted(args.sizes) != sorted(sz.SIZES)
    out = HERE / ("results_pilot_partial" if partial_run else "results")
    out.mkdir(parents=True, exist_ok=True)
    if args.candidate:
        grid, switched_on, stem = sz.wide_grid(), dict(NO_EXTENSION), "pilot_ridge_grid_first"
    else:
        grid, switched_on, stem = sz.W, sz.W_EXTEND, "pilot_ridge_grid"
    log = []

    def say(*a):
        line = " ".join(str(x) for x in a)
        log.append(line)
        print(line, flush=True)

    t0 = time.perf_counter()
    say(f"command: python pilot_ridge_grid.py{' --candidate' if args.candidate else ''}"
        f"{' --sizes ' + ' '.join(map(str, args.sizes)) if partial_run else ''}"
        f"; started {datetime.now().astimezone().isoformat(timespec='seconds')}"
        + (" (PARTIAL: not the pilot of record)" if partial_run else ""))
    say(f"versions: python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
        f"sklearn {sklearn.__version__}")
    say(f"W: degrees {sorted({g['degree'] for g in grid})} x alphas {sorted({g['alpha'] for g in grid})} "
        f"({len(grid)} settings), extensions switched on: {switched_on}")
    table, best = run(args.sizes, grid, say)
    edges, extend = verdict(best, grid)
    for size, b in best.items():
        e = edges[size]
        say(f"size {size}: best degree={b['degree']}, alpha={b['alpha']}, mean CV MSE {b['mean_cv_mse']:.6g}; "
            f"on highest degree: {e['highest_degree']}, on smallest alpha: {e['smallest_alpha']}")
    counts = {(g["degree"], g["alpha"]): sum(r["n_ill_conditioned"] for r in table
                                            if (r["degree"], r["alpha"]) == (g["degree"], g["alpha"])) for g in grid}
    text = ", ".join(f"degree {d}, alpha {a:g}: {n}" for (d, a), n in counts.items() if n)
    say(f"ill-conditioning warnings by setting (sum over sizes and sets): {text or 'none'}")
    for line in rule_lines(extend, switched_on, args.candidate, sz.W_EXTEND):
        say(line)
    say(f"runtime {time.perf_counter() - t0:.1f} s")
    fields = list(table[0].keys())
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    (out / f"{stem}_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
