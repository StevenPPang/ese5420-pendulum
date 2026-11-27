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
import csv
import json
import math
import re
import sys
from pathlib import Path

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
KEY_COLUMNS = ("size", "seed", "model", "family", "setting", "level", "kind", "name", "variable",
               "predictor", "degree", "alpha")
MAX_SHOWN = 5
MACRO = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$")


def is_timing_key(k):
    return k in ("runtime_s", "started") or k.startswith("seconds")


def is_input_hash(k):
    """True for a stored hash of an input file: any JSON key or CSV column whose name contains "sha256".

    The rule goes by name, in every file compared, so a hash that a later result file stores is ignored too and
    is named in the Ignored line. Such a hash changes with every run when the hashed file holds a timing column
    (sizes_points.csv has `seconds`); the hashed file itself is compared value by value.
    """
    return "sha256" in k


def is_ignored(k):
    """Timing fields and input hashes: left out of the comparison and listed in the Ignored line."""
    return is_timing_key(k) or is_input_hash(k)


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def close(a, b, tol):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b or abs(a - b) <= tol * max(abs(a), abs(b))


def rel_diff(a, b):
    """|a - b| / max(|a|, |b|) for two numbers that differ; inf when one is nan or infinite."""
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b))


def walk(a, b, tol, path, ignored):
    """Yield (path, old, new) for every value that differs; add ignored paths to `ignored`."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}/{k}"
            if is_ignored(k):
                ignored.add(re.sub(r"\[\d+\]", "[*]", p.lstrip("/")))
            elif k not in a or k not in b:
                yield p, a.get(k, "<missing>"), b.get(k, "<missing>")
            else:
                yield from walk(a[k], b[k], tol, p, ignored)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield path, f"<{len(a)} items>", f"<{len(b)} items>"
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                yield from walk(x, y, tol, f"{path}[{i}]", ignored)
    elif is_number(a) and is_number(b):
        if not close(a, b, tol):
            yield path, a, b
    elif a != b:
        yield path, a, b


def cell(s):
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


def diff_json(old, new, tol, ignored):
    a = json.loads(old.read_text(encoding="utf-8"))
    b = json.loads(new.read_text(encoding="utf-8"))
    return list(walk(a, b, tol, "", ignored))


def diff_csv(old, new, tol, ignored, labels=None):
    """Cell-by-cell differences; `labels` gets the key columns of every row that differs."""
    with open(old, newline="", encoding="utf-8") as f:
        ra = list(csv.reader(f))
    with open(new, newline="", encoding="utf-8") as f:
        rb = list(csv.reader(f))
    if not ra or not rb:
        return [] if ra == rb else [("rows", len(ra), len(rb))]
    if ra[0] != rb[0]:
        return [("columns", ",".join(ra[0]), ",".join(rb[0]))]
    cols = ra[0]
    ignored.update(c for c in cols if c.startswith("seconds") or is_input_hash(c))
    keys = [j for j, c in enumerate(cols) if c in KEY_COLUMNS]
    out = []
    if len(ra) != len(rb):
        out.append(("rows", len(ra) - 1, len(rb) - 1))
    for i, (x, y) in enumerate(zip(ra[1:], rb[1:]), start=1):
        if len(x) != len(y):
            out.append((f"row {i}", f"<{len(x)} cells>", f"<{len(y)} cells>"))
            continue
        n_before = len(out)
        for c, u, v in zip(cols, x, y):
            if c.startswith("seconds") or is_input_hash(c):
                continue
            out.extend((f"row {i} {c}{p}", s, t) for p, s, t in walk(cell(u), cell(v), tol, "", set()))
        if labels is not None and len(out) > n_before and keys:
            labels[f"row {i}"] = ", ".join(f"{cols[j]}={x[j]}" for j in keys)
    return out


def diff_npz(old, new, tol):
    """Element-by-element differences of the arrays in two .npz files."""
    import numpy as np
    out = []
    with np.load(old, allow_pickle=False) as fa, np.load(new, allow_pickle=False) as fb:
        for k in sorted(set(fa.files) | set(fb.files)):
            if k not in fa.files or k not in fb.files:
                out.append((k, "<present>" if k in fa.files else "<missing>",
                            "<present>" if k in fb.files else "<missing>"))
                continue
            a, b = fa[k], fb[k]
            if a.dtype != b.dtype or a.shape != b.shape:
                out.append((f"{k} dtype and shape", f"{a.dtype} {a.shape}", f"{b.dtype} {b.shape}"))
                continue
            if a.dtype.kind not in "fiub":
                if not np.array_equal(a, b):
                    out.append((k, "<values>", "<other values>"))
                continue
            x, y = a.astype(np.float64), b.astype(np.float64)
            with np.errstate(invalid="ignore"):
                same = (x == y) | (np.abs(x - y) <= tol * np.maximum(np.abs(x), np.abs(y)))
            same |= np.isnan(x) & np.isnan(y)
            for idx in np.argwhere(~same):
                i = tuple(int(v) for v in idx)
                out.append((f"{k}[{', '.join(map(str, i))}]", float(x[i]), float(y[i])))
    return out


def macros(path, ignored):
    vals = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("%"):
            continue
        m = MACRO.match(line.strip())
        if not m:
            continue
        if m.group(1) in IGNORED_MACROS:
            ignored.add("\\" + m.group(1))
            continue
        vals[m.group(1)] = m.group(2)
    return vals


def diff_tex(old, new, tol, ignored):
    a, b = macros(old, ignored), macros(new, ignored)
    return [("\\" + k, a.get(k, "<missing>"), b.get(k, "<missing>"))
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def diff_file(name, old, new, tol, ignored, labels):
    """Differences of one file, by its kind."""
    if name.endswith(".json"):
        return diff_json(old, new, tol, ignored)
    if name.endswith(".csv"):
        return diff_csv(old, new, tol, ignored, labels)
    if name.endswith(".npz"):
        return diff_npz(old, new, tol)
    return diff_tex(old, new, tol, ignored)


def largest(diffs, labels):
    """The line with the largest relative difference among the numeric differences."""
    best = None
    for p, x, y in diffs:
        if is_number(x) and is_number(y):
            r = rel_diff(float(x), float(y))
            if best is None or r > best[0]:
                best = (r, p, x, y)
    if best is None:
        return "largest relative difference: none numeric (only text, missing values or shapes differ)"
    r, p, x, y = best
    m = re.match(r"(row \d+)(.*)$", p)
    if m and m.group(1) in labels:
        p = f"{m.group(1)} ({labels[m.group(1)]}){m.group(2)}"
    return f"largest relative difference {r:.2e} at {p}: {x}  ->  {y}"


def check(old_dir, new_dir, paper_old=None, paper_new=None, tol=1e-9, out=print, files=None):
    """Compare the files; print the report through `out`; return the number of files that differ.

    `files` limits the result files compared (default: all of RESULT_FILES).
    """
    names = RESULT_FILES if files is None else list(files)
    jobs = [(Path(old_dir), Path(new_dir), f) for f in names]
    if paper_old and paper_new:
        jobs += [(Path(paper_old), Path(paper_new), f) for f in PAPER_FILES]
    n_bad = 0
    ignored_all = []
    width = max(len(j[2]) for j in jobs)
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
        for p, x, y in diffs[:MAX_SHOWN]:
            out(f"    {p}: {x}  ->  {y}")
        out("    " + largest(diffs, labels))
    out(f"Ignored (timing and input hashes, relative tolerance {tol:g} for numbers): " + ("; ".join(ignored_all) or "none"))
    out("RERUN MATCHES THE COMMITTED RUN" if n_bad == 0 else f"RERUN DIFFERS: {n_bad} file(s)")
    return n_bad


def main(argv):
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
