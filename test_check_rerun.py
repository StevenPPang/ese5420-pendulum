"""Tests for check_rerun.py on copies of the committed results/ and paper/.  Run:  python -m pytest -q"""
import csv
import json
import shutil
from pathlib import Path

import pytest

import check_rerun as cr

HERE = Path(__file__).parent


@pytest.fixture
def dirs(tmp_path):
    """Two identical copies of the committed files: (old results, new results, old paper, new paper)."""
    out = []
    for name in ("results_committed", "results"):
        shutil.copytree(HERE / "results", tmp_path / name)
    for name in ("paper_committed", "paper"):
        (tmp_path / name).mkdir()
        shutil.copy(HERE / "paper" / "numbers.tex", tmp_path / name / "numbers.tex")
    for name in ("results_committed", "results", "paper_committed", "paper"):
        out.append(tmp_path / name)
    return out


def run(dirs):
    lines = []
    n_bad = cr.check(*dirs, out=lines.append)
    return n_bad, lines


def first_computed_float(obj, path=()):
    """Path to the first float in obj that is not under a timing key."""
    items = obj.items() if isinstance(obj, dict) else enumerate(obj) if isinstance(obj, list) else []
    for k, v in items:
        if isinstance(k, str) and cr.is_timing_key(k):
            continue
        if isinstance(v, float) and v != 0.0:
            return path + (k,)
        found = first_computed_float(v, path + (k,))
        if found:
            return found
    return None


def retime(obj):
    """Change every timing value in place."""
    items = obj.items() if isinstance(obj, dict) else enumerate(obj) if isinstance(obj, list) else []
    for k, v in list(items):
        if isinstance(k, str) and cr.is_timing_key(k):
            obj[k] = "2030-01-01T00:00:00+00:00" if isinstance(v, str) else v + 17.5
        else:
            retime(v)


def test_identical_copies_match(dirs):
    n_bad, lines = run(dirs)
    assert n_bad == 0
    assert lines[-1] == "RERUN MATCHES THE COMMITTED RUN"
    assert sum(line.endswith("  same") for line in lines) == 8
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 0


def test_only_timing_changed_matches(dirs):
    new_results, new_paper = dirs[1], dirs[3]
    for name in cr.JSON_FILES:
        p = new_results / name
        obj = json.loads(p.read_text(encoding="utf-8"))
        retime(obj)
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    for name in cr.CSV_FILES:
        p = new_results / name
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        idx = [i for i, c in enumerate(rows[0]) if c.startswith("seconds")]
        for row in rows[1:]:
            for i in idx:
                row[i] = "999.9"
        with open(p, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    tex = new_paper / "numbers.tex"
    lines = tex.read_text(encoding="utf-8").splitlines()
    lines = ["% Source: another run, started at another time." if s.startswith("%") else s for s in lines]
    lines = [r"\newcommand{\runtimeMin}{12.3}" if s.startswith(r"\newcommand{\runtimeMin}") else s for s in lines]
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    assert out[-1] == "RERUN MATCHES THE COMMITTED RUN"
    ignored = next(s for s in out if s.startswith("Ignored"))
    for field in ("settings/started", "per_seed[*]/seconds_cv", "seconds_total", "\\runtimeMin"):
        assert field in ignored


def test_changed_computed_value_in_compare_json_differs(dirs):
    p = dirs[1] / "compare.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    path = first_computed_float(obj)
    target = obj
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] *= 1 + 1e-6
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any(s.startswith("compare.json") and "1 value(s) differ" in s for s in out)
    assert cr.main([str(dirs[0]), str(dirs[1])]) == 1


def test_changed_macro_value_in_numbers_tex_differs(dirs):
    tex = dirs[3] / "numbers.tex"
    text = tex.read_text(encoding="utf-8")
    assert r"\newcommand{\mseRF}{" in text
    lines = [r"\newcommand{\mseRF}{0.01253}" if s.startswith(r"\newcommand{\mseRF}") else s
             for s in text.splitlines()]
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any("\\mseRF:" in s and "0.01253" in s for s in out)
