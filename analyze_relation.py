"""Relation between test torque MSE and closed-loop success over every fitted model of the size run.

Run:  python analyze_relation.py           reads results/sizes_points.csv, 10,000 resamples
      python analyze_relation.py --quick   reads results_quick/sizes_points.csv, 1,000 resamples (chain check only)
Writes relation.json, relation_table.csv, summary_by_size.csv and relation_log.txt next to its input. The
confirmatory statistics K1 to K4 come first in each of them. Two runs on the same input give byte-identical files
except the 'started' time stamp (relation.json and the log's first line).

Input:  sizes_points.csv of the size run (run_sizes.py), one row per fitted model.
Output: the four files above, and the headline lines (K1 to K4 first) on the terminal. The statistics themselves
are computed in pendulum_il/relation.py; this script reads, calls and writes.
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
from typing import Any

import numpy as np
import pandas as pd
import scipy

from pendulum_il.relation import N_STARTS, SUMMARY_FIELDS, TABLE_FIELDS, analyze, flat_table

HERE = Path(__file__).parent
FULL_BOOT, QUICK_BOOT = 10_000, 1_000  # bootstrap resamples of the full run and of the --quick chain check
TEXT_COLUMNS = ("model", "setting")
INT_COLUMNS = ("size", "seed")


# ---- Reading and writing ----
def _parse_float(text: str) -> float:
    """One CSV cell as a float; an empty cell is nan."""
    return float(text) if text != "" else float("nan")


def read_points(path: Path | str) -> pd.DataFrame:
    """Read sizes_points.csv with Python's own float parser, so every value written with repr comes back exactly.

    Args:
        path: The sizes_points.csv of one size run.

    Returns:
        One row per fitted model, columns in file order: TEXT_COLUMNS as strings, INT_COLUMNS as int and every
        other column as float64 (an empty cell becomes nan).
    """
    # Every cell stays text here, so pandas' own number parser never touches a value.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    columns = {}
    for name in raw.columns:
        if name in TEXT_COLUMNS:
            columns[name] = raw[name]
        elif name in INT_COLUMNS:
            columns[name] = raw[name].map(int)
        else:
            columns[name] = raw[name].map(_parse_float).astype(float)
    return pd.DataFrame(columns)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    """Write `rows` to `path` with the columns `fields`, LF line ends; None (undefined) becomes an empty cell."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows([{key: ("" if row[key] is None else row[key]) for key in fields} for row in rows])


def _log_lines(results: dict[str, Any], n_boot: int, n_starts: int) -> list[str]:
    """The lines of relation_log.txt: how the analysis was run, then the headline of `results`."""
    settings = results["settings"]
    lines = [f"command: {settings['command']}; started {settings['started']}",
             f"versions: {settings['versions']}; platform {platform.system()}",
             f"input: {settings['input']}, sha256 {settings['input_sha256']}",
             f"points: {settings['n_points']} (sizes {settings['sizes']}, models {settings['models']}, "
             f"training sets per size {settings['training_sets_per_size']})",
             f"bootstrap: {n_boot} resamples, {settings['bootstrap']['stream']}, training sets drawn within each "
             f"size, approximate 95% percentile intervals; not estimable when more than 10% of resamples are "
             f"undefined",
             f"zero-success bound uses {n_starts} test starts: {1 - 0.05 ** (1 / n_starts):.5f}",
             "headline (confirmatory K1 to K4 first, then exploratory; primary probe box; negative rho = lower "
             "predictor goes with higher success):"]
    return lines + ["  " + line for line in results["headline"]]


# ---- Analysis of one folder ----
def run(folder: Path | str, n_boot: int, command: str, started: str, n_starts: int = N_STARTS) -> dict[str, Any]:
    """Analyze folder/sizes_points.csv and write the four result files into the same folder.

    Args:
        folder: Folder that holds sizes_points.csv; the four files are written next to it.
        n_boot: Number of bootstrap resamples of the training sets.
        command: The command line of this run, stored in relation.json and in the log.
        started: Start time as ISO text, stored in relation.json and in the log's first line (the only field
            that differs between two runs on the same input).
        n_starts: Test starts per model, used for the upper bound of a success rate when every start failed.

    Returns:
        The results of pendulum_il.relation.analyze, with command, started, input, input_sha256 and versions
        added to results["settings"].

    Side effects: writes relation.json, relation_table.csv, summary_by_size.csv and relation_log.txt to `folder`.
    """
    folder = Path(folder)
    source = folder / "sizes_points.csv"
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    points = read_points(source)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "pandas": pd.__version__}
    results = analyze(points, n_boot=n_boot, n_starts=n_starts)
    results["settings"].update({"command": command, "started": started, "input": f"{folder.name}/sizes_points.csv",
                                "input_sha256": sha, "versions": versions})
    (folder / "relation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(folder / "relation_table.csv", TABLE_FIELDS, flat_table(results))
    _write_csv(folder / "summary_by_size.csv", SUMMARY_FIELDS, results["summary_by_size"])
    log = _log_lines(results, n_boot, n_starts)
    (folder / "relation_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    return results


# ---- Entry point ----
def main(argv: list[str] | None = None) -> int:
    """Run the analysis on results/ (or results_quick/ with --quick) and print the headline; returns exit code 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="results_quick/ and 1,000 resamples (not results)")
    parser.add_argument("--n-starts", type=int, default=N_STARTS,
                        help="test starts per model for the zero-success bound")
    args = parser.parse_args(argv)
    folder = HERE / ("results_quick" if args.quick else "results")
    # The stored command names only the options that differ from the default run.
    command = "python analyze_relation.py" + (" --quick" if args.quick else "")
    if args.n_starts != N_STARTS:
        command += f" --n-starts {args.n_starts}"
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    results = run(folder, QUICK_BOOT if args.quick else FULL_BOOT, command, started, args.n_starts)
    print("\n".join(results["headline"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
