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

Inputs: the optional flags --candidate and --sizes. The grid, its extensions, the sizes and the pilot seed stream
all come from pendulum_il/sizes.py.
Outputs: one CSV table (a row per size and setting) and one log with every printed line, named as above.
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import scipy
import sklearn

from pendulum_il import sizes as sz     # `sz` because "sizes" names the list of training-set sizes below
from pendulum_il.data import expert_dataset, expert_starts

# ---- Configuration ----
HERE = Path(__file__).parent
NO_EXTENSION = {"degree": False, "alpha": False}    # the candidate grid has neither extension of the rule

Row = dict[str, Any]            # one row of a table, or one setting of the grid ("degree", "alpha")
Edges = dict[str, bool]         # "highest_degree" and "smallest_alpha": is a best setting on that edge of the grid?
Say = Callable[..., Any]        # the logger: takes the parts of one line, as print does


# ---- Cross-validation on the pilot sets ----
def _cross_validate_pilot_sets(size: int, grid: list[Row], say: Say, n_sets: int) -> list[list[Row]]:
    """Draw the pilot training sets of one size and cross-validate every setting of the grid on each.

    Args:
        size: Number of training trajectories per pilot set.
        grid: The ridge settings.
        say: The logger; it receives one line per pilot set.
        n_sets: Number of pilot sets.

    Returns:
        Per pilot set, the CV rows of sizes.ridge_rows() in the order of the grid: shape (n_sets, len(grid)).
    """
    per_set = []
    for set_index, child in enumerate(sz.pilot_children(size, n_sets)):
        set_start = time.perf_counter()
        rng = np.random.default_rng(child)
        x0, draws, _ = expert_starts(rng, size)      # starts, then the folds (inside ridge_rows), as in the run
        X, y, groups = expert_dataset(x0)            # X (n_pairs, 2), y (n_pairs,), groups (n_pairs,)
        rows = sz.ridge_rows(X, y, groups, rng, grid)
        per_set.append(rows)
        say(f"size {size} pilot set {set_index} ({time.perf_counter() - set_start:.1f} s): {draws} uniform draws, "
            f"ill-conditioning warnings {sum(row['n_ill_conditioned'] for row in rows)}")
    return per_set


def _size_table(size: int, grid: list[Row], per_set: list[list[Row]]) -> tuple[list[Row], Row]:
    """Average the CV error of every setting over the pilot sets of one size and mark the best setting.

    Args:
        size: Number of training trajectories per pilot set.
        grid: The ridge settings.
        per_set: The CV rows of _cross_validate_pilot_sets().

    Returns:
        (one table row per setting, the row with the lowest mean CV MSE). That row has "best" = 1, the others 0;
        on a tie the first setting of the grid wins, as min() returns it.
    """
    size_rows = []
    for setting_index, setting in enumerate(grid):
        cv_mses = [rows[setting_index]["cv_mse"] for rows in per_set]       # one value per pilot set
        size_rows.append({"size": size, "degree": setting["degree"], "alpha": setting["alpha"],
                          "mean_cv_mse": float(np.mean(cv_mses)),
                          **{f"cv_mse_set{set_index}": cv_mse for set_index, cv_mse in enumerate(cv_mses)},
                          "n_ill_conditioned": sum(rows[setting_index]["n_ill_conditioned"] for rows in per_set)})
    best_row = min(size_rows, key=lambda row: row["mean_cv_mse"])
    for row in size_rows:
        row["best"] = int(row is best_row)
    return size_rows, best_row


def run(sizes: Iterable[int], grid: list[Row], say: Say = print,
        n_sets: int = sz.PILOT_SETS) -> tuple[list[Row], dict[int, Row]]:
    """Return the table (one row per size and setting) and the best row per size.

    Args:
        sizes: The training-set sizes (numbers of trajectories) to pilot, each one of sizes.SIZES.
        grid: The ridge settings, each {"degree": ..., "alpha": ...}.
        say: The logger; it receives one line per pilot set.
        n_sets: Number of pilot sets per size.

    Returns:
        (table, best): the rows of the pilot CSV ("size", "degree", "alpha", "mean_cv_mse", one "cv_mse_set<j>"
        per pilot set, "n_ill_conditioned", "best"), and the best row of each size.
    """
    table, best = [], {}
    for size in sizes:
        per_set = _cross_validate_pilot_sets(size, grid, say, n_sets)
        size_rows, best[size] = _size_table(size, grid, per_set)
        table += size_rows
    return table, best


# ---- The rule of DESIGN section 3 ----
def verdict(best: dict[int, Row], grid: list[Row]) -> tuple[dict[int, Edges], dict[str, bool]]:
    """Edges of the grid hit by the best settings, per size, and the extensions the rule asks for.

    Args:
        best: The best row of each size, as run() returns it.
        grid: The grid those rows were chosen from.

    Returns:
        (edges, extend): per size, whether its best setting has the highest degree and whether it has the smallest
        alpha of the grid; and {"degree": ..., "alpha": ...}, True where any size sits on that edge.
    """
    highest_degree = max(setting["degree"] for setting in grid)
    smallest_alpha = min(setting["alpha"] for setting in grid)
    edges = {size: {"highest_degree": best_row["degree"] == highest_degree,
                    "smallest_alpha": best_row["alpha"] == smallest_alpha}
             for size, best_row in best.items()}
    return edges, {"degree": any(edge["highest_degree"] for edge in edges.values()),
                   "alpha": any(edge["smallest_alpha"] for edge in edges.values())}


def rule_lines(extend: dict[str, bool], switched_on: dict[str, bool], candidate: bool = False,
               frozen: dict[str, bool] | None = None) -> list[str]:
    """The verdict of the rule as printed lines. extend: the extensions the best settings ask for on the grid in
    use; switched_on: the extensions that grid already has. On the candidate grid I also compare the request with
    `frozen` (W_EXTEND of sizes.py), which the pilot without --candidate uses.

    Args:
        extend: {"degree": ..., "alpha": ...} from verdict().
        switched_on: The same keys; True for an extension the grid in use already has.
        candidate: True for the pilot on the candidate grid (--candidate).
        frozen: W_EXTEND of sizes.py; needed only when `candidate` is True.

    Returns:
        The lines to log, in order.
    """
    asks = [axis for axis, on_edge in extend.items() if on_edge and not switched_on[axis]]
    stays = [axis for axis, on_edge in extend.items() if on_edge and switched_on[axis]]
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
        wanted = {axis: axis in asks for axis in frozen}
        if wanted == dict(frozen):
            lines.append(f"W_EXTEND in pendulum_il/sizes.py is {dict(frozen)}, as the rule asks; "
                         f"next: python pilot_ridge_grid.py")
        else:
            lines.append(f"W_EXTEND in pendulum_il/sizes.py is {dict(frozen)}, the rule asks for {wanted}: "
                         f"set it so before python pilot_ridge_grid.py")
    return lines


# ---- Log lines and output files ----
def _make_logger(log: list[str]) -> Say:
    """Return say(*parts), which appends one line to `log` and prints it at once (flushed).

    Args:
        log: The list that collects the lines; main() writes it to the log file at the end.

    Returns:
        The logger. It joins its arguments with single spaces, as print does.
    """
    def say(*parts: Any) -> None:
        line = " ".join(str(part) for part in parts)
        log.append(line)
        print(line, flush=True)

    return say


def _log_findings(say: Say, table: list[Row], best: dict[int, Row], grid: list[Row],
                  edges: dict[int, Edges]) -> None:
    """Log the best setting of every size and the ill-conditioning warnings of every setting.

    Args:
        say: The logger.
        table: The pilot table of run().
        best: The best row of each size.
        grid: The grid in use.
        edges: The edges of verdict().
    """
    for size, best_row in best.items():
        edge = edges[size]
        say(f"size {size}: best degree={best_row['degree']}, alpha={best_row['alpha']}, "
            f"mean CV MSE {best_row['mean_cv_mse']:.6g}; "
            f"on highest degree: {edge['highest_degree']}, on smallest alpha: {edge['smallest_alpha']}")
    # warnings per (degree, alpha), summed over the sizes and the pilot sets, in the order of the grid
    counts = {}
    for setting in grid:
        key = (setting["degree"], setting["alpha"])
        counts[key] = sum(row["n_ill_conditioned"] for row in table if (row["degree"], row["alpha"]) == key)
    text = ", ".join(f"degree {degree}, alpha {alpha:g}: {count}" for (degree, alpha), count in counts.items()
                     if count)
    say(f"ill-conditioning warnings by setting (sum over sizes and sets): {text or 'none'}")


def _write_table(path: Path, table: list[Row]) -> None:
    """Write the pilot table to a CSV file; the columns are the keys of its first row, in their order.

    Args:
        path: The file to write.
        table: The pilot table of run().
    """
    fields = list(table[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)


# ---- Entry point ----
def main(argv: list[str] | None = None) -> None:
    """Parse the command line, run the pilot on the chosen grid, log the verdict and write the table and the log.

    Args:
        argv: The command-line arguments; None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=list(sz.SIZES), choices=sz.SIZES)
    parser.add_argument("--candidate", action="store_true",
                        help="candidate grid without extensions -> pilot_ridge_grid_first.csv, _first_log.txt")
    args = parser.parse_args(argv)
    partial_run = sorted(args.sizes) != sorted(sz.SIZES)
    out = HERE / ("results_pilot_partial" if partial_run else "results")
    out.mkdir(parents=True, exist_ok=True)
    if args.candidate:
        grid, switched_on, stem = sz.wide_grid(), dict(NO_EXTENSION), "pilot_ridge_grid_first"
    else:
        grid, switched_on, stem = sz.W, sz.W_EXTEND, "pilot_ridge_grid"
    log: list[str] = []
    say = _make_logger(log)

    start_time = time.perf_counter()
    say(f"command: python pilot_ridge_grid.py{' --candidate' if args.candidate else ''}"
        f"{' --sizes ' + ' '.join(map(str, args.sizes)) if partial_run else ''}"
        f"; started {datetime.now().astimezone().isoformat(timespec='seconds')}"
        + (" (PARTIAL: not the pilot of record)" if partial_run else ""))
    say(f"versions: python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
        f"sklearn {sklearn.__version__}")
    say(f"W: degrees {sorted({setting['degree'] for setting in grid})} x "
        f"alphas {sorted({setting['alpha'] for setting in grid})} "
        f"({len(grid)} settings), extensions switched on: {switched_on}")
    table, best = run(args.sizes, grid, say)
    edges, extend = verdict(best, grid)
    _log_findings(say, table, best, grid, edges)
    for line in rule_lines(extend, switched_on, args.candidate, sz.W_EXTEND):
        say(line)
    say(f"runtime {time.perf_counter() - start_time:.1f} s")
    _write_table(out / f"{stem}.csv", table)
    (out / f"{stem}_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
