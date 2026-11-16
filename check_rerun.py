"""Check a rerun against the committed run.

Usage:  python check_rerun.py results_committed results [--paper-old paper_committed --paper-new paper] [--tol 1e-9]

Compares results.json, compare.json, check_gym.json (every number within a relative tolerance, other values exactly),
the CSVs per_seed, cv_table, compare_per_seed, compare_cv_table (same columns and rows; numeric cells within the
tolerance) and, if given, the \\newcommand values of numbers.tex (exactly). Timing fields are ignored: JSON keys
runtime_s, started and any key starting with "seconds"; CSV columns starting with "seconds"; the macro \\runtimeMin
and the comment lines of numbers.tex. Prints one line per file and a last line
"RERUN MATCHES THE COMMITTED RUN" (exit code 0) or "RERUN DIFFERS: n file(s)" (exit code 1).
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

JSON_FILES = ["results.json", "compare.json", "check_gym.json"]
CSV_FILES = ["per_seed.csv", "cv_table.csv", "compare_per_seed.csv", "compare_cv_table.csv"]
IGNORED_MACROS = {"runtimeMin"}
MAX_SHOWN = 5
MACRO = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$")


def is_timing_key(k):
    return k in ("runtime_s", "started") or k.startswith("seconds")


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def close(a, b, tol):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b or abs(a - b) <= tol * max(abs(a), abs(b))


def walk(a, b, tol, path, ignored):
    """Yield (path, old, new) for every value that differs; add ignored timing paths to `ignored`."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}/{k}"
            if is_timing_key(k):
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


def diff_csv(old, new, tol, ignored):
    with open(old, newline="", encoding="utf-8") as f:
        ra = list(csv.reader(f))
    with open(new, newline="", encoding="utf-8") as f:
        rb = list(csv.reader(f))
    if not ra or not rb:
        return [] if ra == rb else [("rows", len(ra), len(rb))]
    if ra[0] != rb[0]:
        return [("columns", ",".join(ra[0]), ",".join(rb[0]))]
    cols = ra[0]
    ignored.update(c for c in cols if c.startswith("seconds"))
    out = []
    if len(ra) != len(rb):
        out.append(("rows", len(ra) - 1, len(rb) - 1))
    for i, (x, y) in enumerate(zip(ra[1:], rb[1:]), start=1):
        if len(x) != len(y):
            out.append((f"row {i}", f"<{len(x)} cells>", f"<{len(y)} cells>"))
            continue
        for c, u, v in zip(cols, x, y):
            if c.startswith("seconds"):
                continue
            out.extend((f"row {i} {c}{p}", s, t) for p, s, t in walk(cell(u), cell(v), tol, "", set()))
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


def check(old_dir, new_dir, paper_old=None, paper_new=None, tol=1e-9, out=print):
    """Compare the files; print the report through `out`; return the number of files that differ."""
    jobs = [(Path(old_dir), Path(new_dir), f, diff_json) for f in JSON_FILES]
    jobs += [(Path(old_dir), Path(new_dir), f, diff_csv) for f in CSV_FILES]
    if paper_old and paper_new:
        jobs.append((Path(paper_old), Path(paper_new), "numbers.tex", diff_tex))
    n_bad = 0
    ignored_all = []
    width = max(len(j[2]) for j in jobs)
    for d_old, d_new, name, fn in jobs:
        old, new = d_old / name, d_new / name
        missing = [str(p) for p in (old, new) if not p.is_file()]
        if missing:
            n_bad += 1
            out(f"{name:<{width}}  MISSING: {', '.join(missing)}")
            continue
        ignored = set()
        diffs = fn(old, new, tol, ignored)
        if ignored:
            ignored_all.append(f"{name}: {', '.join(sorted(ignored))}")
        if not diffs:
            out(f"{name:<{width}}  same")
            continue
        n_bad += 1
        out(f"{name:<{width}}  {len(diffs)} value(s) differ; first {min(len(diffs), MAX_SHOWN)}:")
        for p, x, y in diffs[:MAX_SHOWN]:
            out(f"    {p}: {x}  ->  {y}")
    out(f"Ignored (timing, relative tolerance {tol:g} for numbers): " + ("; ".join(ignored_all) or "none"))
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
