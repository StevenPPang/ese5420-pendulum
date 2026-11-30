"""Compare two results.json files (e.g. the committed run and your rerun).
Usage:  python compare_results.py old/results.json new/results.json [--tol 1e-9]
Prints every numeric field that differs by more than the tolerance; exit code 1 if any does.

Input:  two JSON files, taken as the first two arguments that end in ".json"; the key runtime_s is skipped.
Output: one line "path: old  vs  new" per differing field (the first 50), then the count; nothing is written.
For a whole rerun (every result file) use check_rerun.py.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from typing import Any

DEFAULT_TOL = 1e-9  # relative tolerance for numbers when --tol is not given
MAX_SHOWN = 50      # differing fields printed; the last line counts all of them

Difference = tuple[str, Any, Any]  # (path of the field, old value, new value)


def walk(a: Any, b: Any, path: str = "") -> Iterator[Difference]:
    """Yield (path, old, new) for every field of two parsed JSON values that differs.

    Two numbers differ when |a - b| > TOL * max(1, |a|, |b|); other values differ when they are not equal. A key
    in only one of two dicts is reported with "<missing>" on the other side; lists of different length are
    reported whole. The key runtime_s is skipped.

    NOTE: reads the module-level TOL, which only main() sets (from --tol); set compare_results.TOL before calling
    walk from other code.

    Args:
        a: Value from the old file (dict, list, number, string, bool or None).
        b: Value at the same place in the new file.
        path: Place of the two values, e.g. "/summary/ridge_cv/test_mse_boot95[0]"; "" at the top.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key == "runtime_s":
                continue
            if key not in a or key not in b:
                yield path + "/" + key, a.get(key, "<missing>"), b.get(key, "<missing>")
            else:
                yield from walk(a[key], b[key], path + "/" + key)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (old_item, new_item) in enumerate(zip(a, b)):
            yield from walk(old_item, new_item, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > TOL * max(1.0, abs(a), abs(b)):
            yield path, a, b
    elif a != b:
        yield path, a, b


def main(args: list[str]) -> int:
    """Compare the two files named in `args` and print the differences.

    Args:
        args: Command-line arguments without the program name.

    Returns:
        Exit code: 1 if any field differs, else 0.
    """
    global TOL
    TOL = float(args[args.index("--tol") + 1]) if "--tol" in args else DEFAULT_TOL
    files = [arg for arg in args if arg.endswith(".json")]
    old, new = (json.load(open(name, encoding="utf-8")) for name in files[:2])
    diffs = list(walk(old, new))
    for path, old_value, new_value in diffs[:MAX_SHOWN]:
        print(f"{path}: {old_value}  vs  {new_value}")
    print(f"{len(diffs)} field(s) differ (relative tolerance {TOL:g})")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
