"""Relation between test torque MSE and closed-loop success over every fitted model of the size run.

Run:  python analyze_relation.py           reads results/sizes_points.csv, 10,000 resamples
      python analyze_relation.py --quick   reads results_quick/sizes_points.csv, 1,000 resamples (chain check only)
Writes relation.json, relation_table.csv, summary_by_size.csv and relation_log.txt next to its input. The
confirmatory statistics K1 to K4 come first in each of them. Two runs on the same input give byte-identical files
except the 'started' time stamp (relation.json and the log's first line).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from pendulum_il.relation import N_STARTS, SUMMARY_FIELDS, TABLE_FIELDS, analyze, flat_table

HERE = Path(__file__).parent
FULL_BOOT, QUICK_BOOT = 10_000, 1_000
TEXT_COLUMNS = ("model", "setting")
INT_COLUMNS = ("size", "seed")


def read_points(path):
    """Read sizes_points.csv with Python's own float parser, so every value written with repr comes back exactly."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = {}
    for c in raw.columns:
        if c in TEXT_COLUMNS:
            cols[c] = raw[c]
        elif c in INT_COLUMNS:
            cols[c] = raw[c].map(int)
        else:
            cols[c] = raw[c].map(lambda v: float(v) if v != "" else float("nan")).astype(float)
    return pd.DataFrame(cols)


def _write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows([{k: ("" if r[k] is None else r[k]) for k in fields} for r in rows])


def run(folder, n_boot, command, started, n_starts=N_STARTS):
    """Analyze folder/sizes_points.csv and write the four result files into the same folder."""
    folder = Path(folder)
    src = folder / "sizes_points.csv"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    points = read_points(src)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "pandas": pd.__version__}
    results = analyze(points, n_boot=n_boot, n_starts=n_starts)
    results["settings"].update({"command": command, "started": started, "input": f"{folder.name}/sizes_points.csv",
                                "input_sha256": sha, "versions": versions})
    (folder / "relation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(folder / "relation_table.csv", TABLE_FIELDS, flat_table(results))
    _write_csv(folder / "summary_by_size.csv", SUMMARY_FIELDS, results["summary_by_size"])
    st = results["settings"]
    log = [f"command: {command}; started {started}",
           f"versions: {versions}; platform {platform.system()}",
           f"input: {st['input']}, sha256 {sha}",
           f"points: {st['n_points']} (sizes {st['sizes']}, models {st['models']}, training sets per size "
           f"{st['training_sets_per_size']})",
           f"bootstrap: {n_boot} resamples, {st['bootstrap']['stream']}, training sets drawn within each size, "
           f"approximate 95% percentile intervals; not estimable when more than 10% of resamples are undefined",
           f"zero-success bound uses {n_starts} test starts: {1 - 0.05 ** (1 / n_starts):.5f}",
           "headline (confirmatory K1 to K4 first, then exploratory; primary probe box; negative rho = lower "
           "predictor goes with higher success):"]
    log += ["  " + line for line in results["headline"]]
    (folder / "relation_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="results_quick/ and 1,000 resamples (not results)")
    ap.add_argument("--n-starts", type=int, default=N_STARTS, help="test starts per model for the zero-success bound")
    args = ap.parse_args(argv)
    folder = HERE / ("results_quick" if args.quick else "results")
    command = "python analyze_relation.py" + (" --quick" if args.quick else "")
    if args.n_starts != N_STARTS:
        command += f" --n-starts {args.n_starts}"
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    results = run(folder, QUICK_BOOT if args.quick else FULL_BOOT, command, started, args.n_starts)
    print("\n".join(results["headline"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
