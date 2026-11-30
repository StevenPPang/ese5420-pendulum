"""Check a rerun against the committed run.

Usage:  python check_rerun.py results_committed results [--paper-old paper_committed --paper-new paper] [--tol 1e-9]

Compares every result file of the baseline, the comparison, the size run and the relation analysis and, if the
paper folders are given, paper/numbers.tex and paper/fig_facts.json:
  JSON (results.json, compare.json, check_gym.json, sizes.json, relation.json, fig_facts.json): every number within
    a relative tolerance, other values exactly;
  CSV (per_seed, cv_table, compare_per_seed, compare_cv_table, sizes_points, sizes_cv_table, pilot_ridge_grid_first,
    pilot_ridge_grid, relation_table, summary_by_size): same columns and rows, numeric cells within the tolerance;
  sizes_margins.npz: every array (m_theta, m_omega) by dtype, shape and value within the tolerance, not by file
    hash (the zip container stores write times);
  numbers.tex: the \\newcommand values exactly.
Ignored: timing fields (JSON keys runtime_s, started and any key starting with "seconds"; CSV columns starting
with "seconds"; the macro \\runtimeMin and the comment lines of numbers.tex) and input hashes:
every JSON key and CSV column whose name contains "sha256" (is_input_hash), in every file compared. These are
hashes of sizes_points.csv (settings/input_sha256 in relation.json; input/sha256, input/sha256_lf,
input/sha256_crlf and relation_json/input_sha256_in_relation_json in fig_facts.json), whose seconds column
changes with every run; sizes_points.csv itself is compared cell by cell. Log files are not compared. A file missing on either side counts as a difference.
Prints one line per file ("same", "MISSING: ..." or the number of differing values with the first five and the
largest relative difference |old - new| / max(|old|, |new|) with its place), then the ignored fields, and a last
line "RERUN MATCHES THE COMMITTED RUN" (exit code 0) or "RERUN DIFFERS: n file(s)" (exit code 1).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # for the type hints only; numpy itself is imported where an .npz file is compared
    import numpy as np

# ---- What is compared ----
RESULT_FILES = [
    "results.json", "compare.json", "check_gym.json",
    "per_seed.csv", "cv_table.csv", "compare_per_seed.csv", "compare_cv_table.csv",
    "sizes_points.csv", "sizes_cv_table.csv", "sizes.json", "sizes_margins.npz",
    "pilot_ridge_grid_first.csv", "pilot_ridge_grid.csv",
    "relation.json", "relation_table.csv", "summary_by_size.csv",
]
PAPER_FILES = ["numbers.tex", "fig_facts.json"]
JSON_FILES = [f for f in RESULT_FILES if f.endswith(".json")]
CSV_FILES = [f for f in RESULT_FILES if f.endswith(".csv")]
NPZ_FILES = [f for f in RESULT_FILES if f.endswith(".npz")]
IGNORED_MACROS = {"runtimeMin"}
# Columns that say which model or setting a CSV row belongs to; the report names them for a differing row.
KEY_COLUMNS = ("size", "seed", "model", "family", "setting", "level", "kind", "name", "variable",
               "predictor", "degree", "alpha")
MAX_SHOWN = 5  # differing values printed per file
MACRO = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$")

Difference = tuple[str, Any, Any]  # (place of the value, old value, new value)


# ---- Ignored fields and single values ----
def is_timing_key(k: str) -> bool:
    """True for a JSON key that records time: runtime_s, started, or any key starting with "seconds"."""
    return k in ("runtime_s", "started") or k.startswith("seconds")


def is_input_hash(k: str) -> bool:
    """True for a stored hash of an input file: any JSON key or CSV column whose name contains "sha256".

    The rule goes by name, in every file compared, so a hash that a later result file stores is ignored too and
    is named in the Ignored line. Such a hash changes with every run when the hashed file holds a timing column
    (sizes_points.csv has `seconds`); the hashed file itself is compared value by value.
    """
    return "sha256" in k


def is_ignored(k: str) -> bool:
    """Timing fields and input hashes: left out of the comparison and listed in the Ignored line."""
    return is_timing_key(k) or is_input_hash(k)


def _is_ignored_column(column: str) -> bool:
    """True for a CSV column left out of the comparison: a timing column ("seconds...") or an input hash."""
    return column.startswith("seconds") or is_input_hash(column)


def is_number(x: Any) -> bool:
    """True for an int or a float; a bool is not a number here."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def close(a: float, b: float, tol: float) -> bool:
    """True when two numbers are equal, both nan, or within the tolerance: |a - b| <= tol * max(|a|, |b|)."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b or abs(a - b) <= tol * max(abs(a), abs(b))


def rel_diff(a: float, b: float) -> float:
    """|a - b| / max(|a|, |b|) for two numbers that differ; inf when one is nan or infinite."""
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b))


def walk(a: Any, b: Any, tol: float, path: str, ignored: set[str]) -> Iterator[Difference]:
    """Yield (path, old, new) for every value that differs; add ignored paths to `ignored`.

    Args:
        a: Old value: a parsed JSON value (dict, list, number, string, bool or None).
        b: New value at the same place.
        tol: Relative tolerance for numbers; every other value must be equal.
        path: Place of the two values, e.g. "/summary/rf/success_boot95[0]"; "" at the top.
        ignored: Gets the path of every ignored key (see is_ignored), with list indices written as [*].
    """
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            key_path = f"{path}/{key}"
            if is_ignored(key):
                ignored.add(re.sub(r"\[\d+\]", "[*]", key_path.lstrip("/")))
            elif key not in a or key not in b:
                yield key_path, a.get(key, "<missing>"), b.get(key, "<missing>")
            else:
                yield from walk(a[key], b[key], tol, key_path, ignored)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield path, f"<{len(a)} items>", f"<{len(b)} items>"
        else:
            for i, (old_item, new_item) in enumerate(zip(a, b)):
                yield from walk(old_item, new_item, tol, f"{path}[{i}]", ignored)
    elif is_number(a) and is_number(b):
        if not close(a, b, tol):
            yield path, a, b
    elif a != b:
        yield path, a, b


def cell(s: str) -> Any:
    """A CSV cell as a number, a parsed list, or the string itself."""
    try:
        return float(s)
    except ValueError:
        pass
    if s.startswith("["):
        try:
            return json.loads(s)
        except ValueError:
            pass
    return s


# ---- Differences of one file, by kind ----
def diff_json(old: Path, new: Path, tol: float, ignored: set[str]) -> list[Difference]:
    """Differences of two JSON files (see walk); `ignored` gets the paths of the ignored keys."""
    old_value = json.loads(old.read_text(encoding="utf-8"))
    new_value = json.loads(new.read_text(encoding="utf-8"))
    return list(walk(old_value, new_value, tol, "", ignored))


def _read_rows(path: Path) -> list[list[str]]:
    """Every row of a CSV file as a list of cell texts, header first."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def diff_csv(old: Path, new: Path, tol: float, ignored: set[str],
             labels: dict[str, str] | None = None) -> list[Difference]:
    """Cell-by-cell differences; `labels` gets the key columns of every row that differs.

    Args:
        old: CSV file of the committed run.
        new: CSV file of the rerun.
        tol: Relative tolerance for numeric cells (and for numbers inside a cell that holds a list).
        ignored: Gets the names of the ignored columns (timing columns and input hashes).
        labels: If given, gets "row i" -> "size=..., seed=..." for every data row that differs (i counts from 1).

    Returns:
        (place, old, new) per difference. Different headers, or one file empty, give a single entry and no
        cell comparison; a different number of rows gives a "rows" entry and the common rows are still compared.
    """
    old_rows, new_rows = _read_rows(old), _read_rows(new)
    if not old_rows or not new_rows:
        return [] if old_rows == new_rows else [("rows", len(old_rows), len(new_rows))]
    if old_rows[0] != new_rows[0]:
        return [("columns", ",".join(old_rows[0]), ",".join(new_rows[0]))]
    columns = old_rows[0]
    ignored.update(column for column in columns if _is_ignored_column(column))
    key_indices = [j for j, column in enumerate(columns) if column in KEY_COLUMNS]
    diffs = []
    if len(old_rows) != len(new_rows):
        diffs.append(("rows", len(old_rows) - 1, len(new_rows) - 1))
    for i, (old_row, new_row) in enumerate(zip(old_rows[1:], new_rows[1:]), start=1):
        if len(old_row) != len(new_row):
            diffs.append((f"row {i}", f"<{len(old_row)} cells>", f"<{len(new_row)} cells>"))
            continue
        n_before = len(diffs)
        for column, old_text, new_text in zip(columns, old_row, new_row):
            if _is_ignored_column(column):
                continue
            # A cell can hold a list (as JSON text), so I walk it like a JSON value.
            diffs.extend((f"row {i} {column}{sub_path}", old_value, new_value)
                         for sub_path, old_value, new_value in walk(cell(old_text), cell(new_text), tol, "", set()))
        if labels is not None and len(diffs) > n_before and key_indices:
            labels[f"row {i}"] = ", ".join(f"{columns[j]}={old_row[j]}" for j in key_indices)
    return diffs


def _diff_array(name: str, a: np.ndarray, b: np.ndarray, tol: float) -> list[Difference]:
    """Differences of one array of two .npz files: dtype and shape first, then element by element.

    Args:
        name: Name of the array in the file, used in the reported place.
        a: Old array, any shape.
        b: New array.
        tol: Relative tolerance for numeric elements; two nan at the same place count as equal.
    """
    import numpy as np  # see diff_npz
    if a.dtype != b.dtype or a.shape != b.shape:
        return [(f"{name} dtype and shape", f"{a.dtype} {a.shape}", f"{b.dtype} {b.shape}")]
    if a.dtype.kind not in "fiub":  # not float, int, unsigned or bool: compared as a whole
        return [] if np.array_equal(a, b) else [(name, "<values>", "<other values>")]
    x, y = a.astype(np.float64), b.astype(np.float64)
    with np.errstate(invalid="ignore"):
        same = (x == y) | (np.abs(x - y) <= tol * np.maximum(np.abs(x), np.abs(y)))
    same |= np.isnan(x) & np.isnan(y)
    diffs = []
    for index in np.argwhere(~same):
        i = tuple(int(v) for v in index)
        diffs.append((f"{name}[{', '.join(map(str, i))}]", float(x[i]), float(y[i])))
    return diffs


def diff_npz(old: Path, new: Path, tol: float) -> list[Difference]:
    """Element-by-element differences of the arrays in two .npz files."""
    import numpy as np  # needed for this kind of file only, so the other comparisons run without it
    diffs = []
    with np.load(old, allow_pickle=False) as old_arrays, np.load(new, allow_pickle=False) as new_arrays:
        for name in sorted(set(old_arrays.files) | set(new_arrays.files)):
            if name not in old_arrays.files or name not in new_arrays.files:
                diffs.append((name, "<present>" if name in old_arrays.files else "<missing>",
                              "<present>" if name in new_arrays.files else "<missing>"))
                continue
            diffs.extend(_diff_array(name, old_arrays[name], new_arrays[name], tol))
    return diffs


def macros(path: Path, ignored: set[str]) -> dict[str, str]:
    """The \\newcommand values of a numbers.tex: macro name -> value text.

    Comment lines and lines that are not a \\newcommand are skipped. The macros of IGNORED_MACROS are left out
    and added to `ignored` with their backslash.
    """
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("%"):
            continue
        match = MACRO.match(line.strip())
        if not match:
            continue
        if match.group(1) in IGNORED_MACROS:
            ignored.add("\\" + match.group(1))
            continue
        values[match.group(1)] = match.group(2)
    return values


def diff_tex(old: Path, new: Path, tol: float, ignored: set[str]) -> list[Difference]:
    """Macros of two numbers.tex files whose value texts differ, compared exactly (`tol` is not used)."""
    old_macros, new_macros = macros(old, ignored), macros(new, ignored)
    return [("\\" + name, old_macros.get(name, "<missing>"), new_macros.get(name, "<missing>"))
            for name in sorted(set(old_macros) | set(new_macros)) if old_macros.get(name) != new_macros.get(name)]


def diff_file(name: str, old: Path, new: Path, tol: float, ignored: set[str],
              labels: dict[str, str]) -> list[Difference]:
    """Differences of one file, by its kind."""
    if name.endswith(".json"):
        return diff_json(old, new, tol, ignored)
    if name.endswith(".csv"):
        return diff_csv(old, new, tol, ignored, labels)
    if name.endswith(".npz"):
        return diff_npz(old, new, tol)
    return diff_tex(old, new, tol, ignored)


# ---- Report ----
def largest(diffs: list[Difference], labels: dict[str, str]) -> str:
    """The line with the largest relative difference among the numeric differences.

    Args:
        diffs: The differences of one file.
        labels: "row i" -> key columns of that CSV row (see diff_csv); a place in such a row is printed with them.
    """
    best = None
    for place, old_value, new_value in diffs:
        if is_number(old_value) and is_number(new_value):
            relative = rel_diff(float(old_value), float(new_value))
            if best is None or relative > best[0]:
                best = (relative, place, old_value, new_value)
    if best is None:
        return "largest relative difference: none numeric (only text, missing values or shapes differ)"
    relative, place, old_value, new_value = best
    match = re.match(r"(row \d+)(.*)$", place)
    if match and match.group(1) in labels:
        place = f"{match.group(1)} ({labels[match.group(1)]}){match.group(2)}"
    return f"largest relative difference {relative:.2e} at {place}: {old_value}  ->  {new_value}"


def check(old_dir: Path | str, new_dir: Path | str, paper_old: Path | str | None = None,
          paper_new: Path | str | None = None, tol: float = 1e-9, out: Callable[[str], Any] = print,
          files: Iterable[str] | None = None) -> int:
    """Compare the files; print the report through `out`; return the number of files that differ.

    `files` limits the result files compared (default: all of RESULT_FILES).

    Args:
        old_dir: results/ folder of the committed run.
        new_dir: results/ folder of the rerun.
        paper_old: paper/ folder of the committed run; PAPER_FILES are compared only if both paper folders are
            given.
        paper_new: paper/ folder of the rerun.
        tol: Relative tolerance for numbers.
        out: Called once per report line.
        files: Names of the result files to compare.

    Returns:
        The number of files that differ, are missing on either side or cannot be read.
    """
    names = RESULT_FILES if files is None else list(files)
    jobs = [(Path(old_dir), Path(new_dir), f) for f in names]
    if paper_old and paper_new:
        jobs += [(Path(paper_old), Path(paper_new), f) for f in PAPER_FILES]
    n_bad = 0
    ignored_all = []
    width = max(len(job[2]) for job in jobs)
    for d_old, d_new, name in jobs:
        old, new = d_old / name, d_new / name
        missing = [str(p) for p in (old, new) if not p.is_file()]
        if missing:
            n_bad += 1
            out(f"{name:<{width}}  MISSING: {', '.join(missing)}")
            continue
        ignored, labels = set(), {}
        try:
            diffs = diff_file(name, old, new, tol, ignored, labels)
        except Exception as err:  # an unreadable file is a difference, not a crash
            n_bad += 1
            out(f"{name:<{width}}  UNREADABLE: {type(err).__name__}: {err}")
            continue
        if ignored:
            ignored_all.append(f"{name}: {', '.join(sorted(ignored))}")
        if not diffs:
            out(f"{name:<{width}}  same")
            continue
        n_bad += 1
        out(f"{name:<{width}}  {len(diffs)} value(s) differ; first {min(len(diffs), MAX_SHOWN)}:")
        for place, old_value, new_value in diffs[:MAX_SHOWN]:
            out(f"    {place}: {old_value}  ->  {new_value}")
        out("    " + largest(diffs, labels))
    out(f"Ignored (timing and input hashes, relative tolerance {tol:g} for numbers): "
        + ("; ".join(ignored_all) or "none"))
    out("RERUN MATCHES THE COMMITTED RUN" if n_bad == 0 else f"RERUN DIFFERS: {n_bad} file(s)")
    return n_bad


# ---- Entry point ----
def main(argv: list[str]) -> int:
    """Read the command line, run check and return the exit code.

    Args:
        argv: Command-line arguments without the program name: two results folders and the options
            --paper-old, --paper-new and --tol, each followed by its value, in any order.

    Returns:
        0 if the rerun matches, 1 if any file differs, 2 (after printing the header of this file) if the
        arguments are not two folders, an option has no value, or only one of the two paper folders is given.
    """
    args = list(argv)
    opts = {}
    for flag in ("--paper-old", "--paper-new", "--tol"):
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                print(__doc__)
                return 2
            opts[flag] = args[i + 1]
            del args[i:i + 2]
    if len(args) != 2 or ("--paper-old" in opts) != ("--paper-new" in opts):
        print(__doc__)
        return 2
    n_bad = check(args[0], args[1], opts.get("--paper-old"), opts.get("--paper-new"),
                  float(opts.get("--tol", 1e-9)))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
