"""Tests for check_rerun.py on copies of the committed results/ and paper/.  Run:  python -m pytest -q

A file that this folder does not hold (for example in a partial copy of the repository) is replaced by a small
stand-in of the same kind, so every test runs; with the full repository every file is the committed one.

What the file covers: identical copies and copies that differ only in timing fields match; one changed computed
value in any compared file is a difference; a missing file is a difference; the line with the largest relative
difference names the right place; the input hashes of fig_facts.json (and of any other file, by name) are ignored
while the values next to them are still compared.

Needs: check_rerun.py next to this file and numpy; results/ and paper/ are read if present. The tests write only
under pytest's tmp_path.

Run this file alone:  python -m pytest -q test_check_rerun.py
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import check_rerun as cr

HERE = Path(__file__).parent
STARTED = "2026-01-01T00:00:00-05:00"
# Hashes of sizes_points.csv in the committed paper/fig_facts.json and in that file after a correct rerun (27 Nov
# 2026). The points file has a `seconds` column, so its hash changes with every run.
COMMITTED_SHA = "2edd022d26f72e381fd1c26752fb56a0ae52c7074a421d9a9d4191cc472ea6de"
COMMITTED_SHA_LF = "8267614825a293f484f271db413f8f953f595c8e53faeb63dd0e1b047b710f38"
RERUN_SHA = "de0e59c459f9aa08a1360df80ae021bca4e4359d5b83da7c24fb2c9432a069f5"
# (block, key) in fig_facts.json -> the value of that hash after the rerun
RERUN_HASHES = {("input", "sha256"): RERUN_SHA,
                ("input", "sha256_lf"): "f23a9046fec293a7937d4535c411cf3ca1ab0b715daef890a6a8440a29c73e9f",
                ("input", "sha256_crlf"): RERUN_SHA,
                ("relation_json", "input_sha256_in_relation_json"): RERUN_SHA}
FIG_FACTS_HASHES = "input/sha256, input/sha256_crlf, input/sha256_lf, relation_json/input_sha256_in_relation_json"
# the files of the size run, the pilot and the relation analysis, and the fig_facts.json of make_figures.py
NEW_FILES = ["sizes_points.csv", "sizes_cv_table.csv", "sizes.json", "sizes_margins.npz",
             "pilot_ridge_grid_first.csv", "pilot_ridge_grid.csv", "relation.json", "relation_table.csv",
             "summary_by_size.csv", "fig_facts.json"]
# file name -> content of its stand-in: a JSON object, the rows of a CSV file, or the text of numbers.tex (the
# arrays of the .npz stand-in are drawn in write_stand_in)
STAND_INS = {
    "results.json": {"settings": {"master_seed": 20261109}, "mse": [0.0465, 0.1408], "runtime_s": 3.0},
    "compare.json": {"settings": {"started": STARTED, "versions": {"python": "3.14.5"}},
                     "per_seed": [{"seed": 0, "rf_test_mse": 0.0125, "seconds_cv": 20.5, "seconds_total": 23.1}],
                     "runtime_s": 231.8},
    "check_gym.json": {"expert_success_fraction_uniform_starts": 0.64},
    "sizes.json": {"settings": {"started": STARTED, "master_seed": 20261109},
                   "expert_acceptance": {"total": {"draws": 200000, "accepted": 128555}},
                   "training_sets": [{"size": 10, "seed": 0, "accepted": 2572}], "expert_success": {"0.1": 0.964},
                   "runtime_s": 1882.1},
    "relation.json": {"settings": {"started": STARTED, "input_sha256": "ab" * 32},
                      "confirmatory": {"K1": [{"value": -0.8398732552124373, "n_points": 160}]}},
    "fig_facts.json": {"input": {"file": "sizes_points.csv", "sha256": COMMITTED_SHA, "sha256_lf": COMMITTED_SHA_LF,
                                 "sha256_crlf": COMMITTED_SHA, "n_rows": 250},
                       "key_figure": {"n_points": 250, "n_zero_success": 101, "x_range": [0.0001, 0.2854]},
                       "relation_json": {"input_sha256_in_relation_json": COMMITTED_SHA, "same_input": True}},
    "per_seed.csv": [["seed", "test_mse", "success"], ["0", "0.0465", "0.0"], ["1", "0.0470", "0.0"]],
    "cv_table.csv": [["degree", "alpha", "cv_mse"], ["5", "0.01", "0.047"], ["5", "10.0", "0.052"]],
    "compare_per_seed.csv": [["seed", "rf_test_mse", "seconds_cv", "seconds_total"], ["0", "0.0125", "20.5", "23.1"]],
    "compare_cv_table.csv": [["seed", "family", "setting", "cv_mse"], ["0", "rf", "max_depth=None", "0.013"]],
    "sizes_points.csv": [["size", "seed", "model", "setting", "test_mse", "success", "seconds"],
                         ["10", "0", "ridge_cv", "degree=5, alpha=0.01", "0.0391", "0.0", "16.0"],
                         ["10", "0", "rf", "max_depth=None, min_samples_leaf=1", "0.0517", "0.0", "16.0"],
                         ["10", "1", "rf", "max_depth=None, min_samples_leaf=1", "0.0828", "0.0", "16.9"]],
    "sizes_cv_table.csv": [["size", "seed", "family", "setting", "cv_mse", "cv_se", "n_not_converged",
                            "n_ill_conditioned"],
                           ["10", "0", "ridge", "degree=1, alpha=0.01", "0.15", "0.01", "0", "0"]],
    "pilot_ridge_grid_first.csv": [["size", "degree", "alpha", "mean_cv_mse", "best"],
                                   ["10", "5", "0.01", "0.059", "1"]],
    "pilot_ridge_grid.csv": [["size", "degree", "alpha", "mean_cv_mse", "best"], ["160", "21", "1e-08", "0.0065", "1"]],
    "relation_table.csv": [["level", "model", "size", "predictor", "n_points", "rho", "lo", "hi", "share_undefined",
                            "label"], ["d", "rf", "10", "test_mse", "10", "-0.545", "not estimable", "not estimable",
                                       "0.111", "exploratory"]],
    "summary_by_size.csv": [["size", "kind", "name", "variable", "mean", "upper95_if_all_zero"],
                            ["10", "model", "ridge_degree1", "success", "0.0", "0.00597"]],
    "numbers.tex": "% Source: one run.\n\\newcommand{\\mseRF}{0.0125}\n\\newcommand{\\runtimeMin}{3.9}\n",
}


# ---- Stand-ins and the folders under test ----

def write_stand_in(name: str, path: Path) -> None:
    """Write a small file of the kind `name` at `path`."""
    spec = STAND_INS.get(name)
    if name.endswith(".npz"):
        rng = np.random.default_rng(0)
        np.savez(path, m_theta=rng.normal(size=(3, 4)).astype(np.float32),
                 m_omega=rng.normal(size=(3, 4)).astype(np.float32))
    elif name.endswith(".json"):
        path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    elif name.endswith(".csv"):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(spec)
    else:
        path.write_text(spec, encoding="utf-8")


def stand_ins_needed() -> list[str]:
    """Names of the files this folder lacks and the tests replace by stand-ins."""
    return [name for name in cr.RESULT_FILES if not (HERE / "results" / name).is_file()] + \
           [name for name in cr.PAPER_FILES if not (HERE / "paper" / name).is_file()]


@pytest.fixture
def dirs(tmp_path: Path) -> list[Path]:
    """Two identical copies of the committed files: (old results, new results, old paper, new paper).

    So dirs[0] and dirs[2] play the committed run, dirs[1] and dirs[3] the rerun that a test then changes.
    """
    for folder, names in (("results", cr.RESULT_FILES), ("paper", cr.PAPER_FILES)):
        base = tmp_path / f"{folder}_committed"
        base.mkdir()
        for name in names:
            src = HERE / folder / name
            if src.is_file():
                shutil.copy(src, base / name)
            else:
                write_stand_in(name, base / name)
        shutil.copytree(base, tmp_path / folder)
    return [tmp_path / folder_name for folder_name in ("results_committed", "results", "paper_committed", "paper")]


def run(dirs: list[Path]) -> tuple[int, list[str]]:
    """Run cr.check on the four folders; returns (number of files that differ, the lines of the report)."""
    lines = []
    n_bad = cr.check(*dirs, out=lines.append)
    return n_bad, lines


def folder_of(dirs: list[Path], name: str) -> Path:
    """The new-side folder that holds `name`."""
    return dirs[3] if name in cr.PAPER_FILES else dirs[1]


# ---- Finding and changing values in a file ----

def first_computed_float(obj: object, path: tuple = ()) -> tuple | None:
    """Path to the first float in obj that is not under a timing key.

    `obj` is parsed JSON; the path is the tuple of dict keys and list indices that leads to the float, and None
    means there is no such float. A float equal to 0.0 is passed over.
    """
    items = obj.items() if isinstance(obj, dict) else enumerate(obj) if isinstance(obj, list) else []
    for key, value in items:
        if isinstance(key, str) and cr.is_timing_key(key):
            continue
        if isinstance(value, float) and value != 0.0:
            return path + (key,)
        found = first_computed_float(value, path + (key,))
        if found:
            return found
    return None


def retime(obj: object) -> None:
    """Change every timing value in place."""
    items = obj.items() if isinstance(obj, dict) else enumerate(obj) if isinstance(obj, list) else []
    for key, value in list(items):
        if isinstance(key, str) and cr.is_timing_key(key):
            obj[key] = "2030-01-01T00:00:00+00:00" if isinstance(value, str) else value + 17.5
        else:
            retime(value)


def read_rows(path: Path) -> list[list[str]]:
    """Every row of a CSV file, the header first."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def write_rows(path: Path, rows: list[list[str]]) -> None:
    """Write `rows` (the header first) as a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def change_json(json_path: Path) -> None:
    """Multiply the first computed float of a JSON file (see first_computed_float) by 1 + 1e-6."""
    obj = json.loads(json_path.read_text(encoding="utf-8"))
    key_path = first_computed_float(obj)
    target = obj
    for key in key_path[:-1]:
        target = target[key]
    target[key_path[-1]] *= 1 + 1e-6
    json_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def change_csv(csv_path: Path) -> None:
    """Change the first nonzero numeric cell outside the timing columns by a relative 1e-6."""
    rows = read_rows(csv_path)
    for row in rows[1:]:
        for j, column in enumerate(rows[0]):
            if column.startswith("seconds"):
                continue
            try:
                value = float(row[j])
            except ValueError:
                continue
            if value != 0.0:
                row[j] = repr(value * (1 + 1e-6))
                write_rows(csv_path, rows)
                return
    raise AssertionError(f"no numeric cell in {csv_path}")


def change_npz(npz_path: Path, name: str = "m_omega", index: tuple[int, int] = (1, 2),
               factor: float = 1.001) -> tuple[float, float]:
    """Multiply one element of array `name` in an .npz file by `factor` (an element equal to 0 becomes 1).

    Returns:
        (old value, new value) of the element, the new one as read back from the array.
    """
    with np.load(npz_path) as npz_file:
        arrays = {key: npz_file[key].copy() for key in npz_file.files}
    old = float(arrays[name][index])
    arrays[name][index] = np.float32(old * factor if old != 0.0 else 1.0)
    np.savez(npz_path, **arrays)
    return old, float(arrays[name][index])


def as_rerun(path: Path) -> dict:
    """Put the input hashes of the real rerun into the fig_facts.json at `path`, written as make_figures.py writes it.

    Returns the object that was written.
    """
    obj = json.loads(path.read_text(encoding="utf-8"))
    for (block, key), value in RERUN_HASHES.items():
        assert key in obj[block], (block, key)
        obj[block][key] = value
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return obj


# ---- Reruns that match ----

def test_identical_copies_match(dirs: list[Path]) -> None:
    """Two identical copies give no difference, one "same" line for each of the 18 files, the closing line of a
    match, and exit code 0 from the command line."""
    n_bad, lines = run(dirs)
    assert n_bad == 0
    assert lines[-1] == "RERUN MATCHES THE COMMITTED RUN"
    assert sum(line.endswith("  same") for line in lines) == len(cr.RESULT_FILES) + len(cr.PAPER_FILES) == 18
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 0


def test_only_timing_changed_matches(dirs: list[Path]) -> None:
    """A rerun that differs only in what a correct rerun changes still matches: every timing value in the JSON
    files, the input hash in relation.json, the seconds columns, the bytes of the .npz container, and the comment
    and \\runtimeMin lines of numbers.tex. The Ignored line has to name these fields."""
    new_results, new_paper = dirs[1], dirs[3]
    for name in cr.JSON_FILES + ["fig_facts.json"]:
        path = folder_of(dirs, name) / name
        obj = json.loads(path.read_text(encoding="utf-8"))
        retime(obj)
        if name == "relation.json":
            obj["settings"]["input_sha256"] = "0" * 64
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    for name in cr.CSV_FILES:
        path = new_results / name
        rows = read_rows(path)
        seconds_columns = [i for i, column in enumerate(rows[0]) if column.startswith("seconds")]
        for row in rows[1:]:
            for i in seconds_columns:
                row[i] = "999.9"
        write_rows(path, rows)
    npz = new_results / "sizes_margins.npz"
    before = npz.read_bytes()
    with np.load(npz) as npz_file:
        arrays = {key: npz_file[key].copy() for key in npz_file.files}
    np.savez_compressed(npz, **arrays)               # the same arrays in a container with other bytes
    assert npz.read_bytes() != before
    tex = new_paper / "numbers.tex"
    lines = tex.read_text(encoding="utf-8").splitlines()
    lines = ["% Source: another run, started at another time." if line.startswith("%") else line for line in lines]
    lines = [r"\newcommand{\runtimeMin}{12.3}" if line.startswith(r"\newcommand{\runtimeMin}") else line
             for line in lines]
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    assert out[-1] == "RERUN MATCHES THE COMMITTED RUN"
    ignored = next(out_line for out_line in out if out_line.startswith("Ignored"))
    for field in ("settings/started", "per_seed[*]/seconds_cv", "seconds_total", "\\runtimeMin",
                  "sizes_points.csv: seconds", "sizes.json: runtime_s, settings/started",
                  "relation.json: settings/input_sha256, settings/started"):
        assert field in ignored


# ---- One changed value is a difference ----

def test_changed_computed_value_in_compare_json_differs(dirs: list[Path]) -> None:
    """A computed float in compare.json changed by a relative 1e-6 (above the tolerance 1e-9) is reported as one
    differing value in one file, and the command line returns exit code 1."""
    change_json(dirs[1] / "compare.json")
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any(out_line.startswith("compare.json") and "1 value(s) differ" in out_line for out_line in out)
    assert cr.main([str(dirs[0]), str(dirs[1])]) == 1


def test_changed_macro_value_in_numbers_tex_differs(dirs: list[Path]) -> None:
    """The macro values of numbers.tex are compared exactly: \\mseRF with one more digit is a difference, and the
    report names the macro and its new value."""
    tex = dirs[3] / "numbers.tex"
    text = tex.read_text(encoding="utf-8")
    assert r"\newcommand{\mseRF}{" in text
    lines = [r"\newcommand{\mseRF}{0.01253}" if line.startswith(r"\newcommand{\mseRF}") else line
             for line in text.splitlines()]
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any("\\mseRF:" in out_line and "0.01253" in out_line for out_line in out)


@pytest.mark.parametrize("name", NEW_FILES)
def test_one_changed_value_in_each_new_file_differs(dirs: list[Path], name: str) -> None:
    """In each of the ten newer files, one value changed by a small relative amount is reported as exactly one
    differing value in that file, with one line for the largest relative difference."""
    path = folder_of(dirs, name) / name
    if name.endswith(".json"):
        change_json(path)
    elif name.endswith(".csv"):
        change_csv(path)
    else:
        change_npz(path)
    n_bad, out = run(dirs)
    assert n_bad == 1, out
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any(out_line.startswith(name + " ") and "1 value(s) differ" in out_line for out_line in out), out
    assert sum("largest relative difference" in out_line for out_line in out) == 1


def test_missing_file_is_reported(dirs: list[Path]) -> None:
    """A file missing on the new side, on both sides or on the old side counts as a difference, and its line says
    MISSING with the path or paths that are absent."""
    (dirs[1] / "sizes.json").unlink()
    (dirs[0] / "relation_table.csv").unlink()
    (dirs[1] / "relation_table.csv").unlink()
    (dirs[2] / "fig_facts.json").unlink()
    n_bad, out = run(dirs)
    assert n_bad == 3
    assert out[-1] == "RERUN DIFFERS: 3 file(s)"
    line = next(out_line for out_line in out if out_line.startswith("sizes.json "))
    assert "MISSING:" in line and str(dirs[1] / "sizes.json") in line
    line = next(out_line for out_line in out if out_line.startswith("relation_table.csv "))
    assert str(dirs[0] / "relation_table.csv") in line and str(dirs[1] / "relation_table.csv") in line
    assert any(out_line.startswith("fig_facts.json ") and "MISSING:" in out_line for out_line in out)


# ---- Where the difference is and how large ----

def test_npz_array_differing_in_one_element_is_caught(dirs: list[Path]) -> None:
    """The .npz file is compared element by element: one element of m_theta changed by a factor 1.001 is reported
    with its array name and index, and the largest relative difference is that of the two stored values."""
    old, new = change_npz(dirs[1] / "sizes_margins.npz", "m_theta", (0, 3), 1.001)
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert any(out_line.startswith("sizes_margins.npz ") and "1 value(s) differ" in out_line for out_line in out)
    assert any(out_line.strip().startswith("m_theta[0, 3]:") for out_line in out)
    rel_diff = abs(old - new) / max(abs(old), abs(new))
    assert any(f"largest relative difference {rel_diff:.2e} at m_theta[0, 3]" in out_line for out_line in out)


def test_largest_difference_is_right_for_a_planted_change(dirs: list[Path]) -> None:
    """With two planted changes in sizes_points.csv (a forest row by a factor 1.01, another row by 1 + 1e-6), the
    largest-difference line shows the larger one, 9.90e-03, with its row number, its key columns and its column."""
    path = dirs[1] / "sizes_points.csv"
    rows = read_rows(path)
    cols = rows[0]
    j_mse, j_model = cols.index("test_mse"), cols.index("model")
    i_rf = next(i for i, row in enumerate(rows) if i > 0 and row[j_model] == "rf")
    i_other = next(i for i, row in enumerate(rows) if i > 0 and i != i_rf)
    old_rf, old_other = float(rows[i_rf][j_mse]), float(rows[i_other][j_mse])
    rows[i_rf][j_mse] = repr(old_rf * 1.01)
    rows[i_other][j_mse] = repr(old_other * (1 + 1e-6))
    write_rows(path, rows)
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert any(out_line.startswith("sizes_points.csv ") and "2 value(s) differ" in out_line for out_line in out)
    new_rf = float(rows[i_rf][j_mse])
    rel_diff = abs(old_rf - new_rf) / max(abs(old_rf), abs(new_rf))
    line = next(out_line for out_line in out if "largest relative difference" in out_line)
    assert line.strip().startswith(f"largest relative difference {rel_diff:.2e} at row {i_rf} (")
    assert "model=rf" in line and line.split(")")[-2:][-1].startswith(" test_mse:")
    assert f"{rel_diff:.2e}" == "9.90e-03"


# ---- Input hashes ----

def test_rerun_with_new_input_hashes_matches(dirs: list[Path]) -> None:
    """The real pair: a correct rerun's fig_facts.json differs from the committed one only in four input hashes."""
    as_rerun(dirs[3] / "fig_facts.json")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    assert any(out_line.startswith("fig_facts.json ") and out_line.endswith("  same") for out_line in out), out
    assert sum(out_line.endswith("  same") for out_line in out) == 18
    assert out[-1] == "RERUN MATCHES THE COMMITTED RUN"
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 0


def test_changed_count_in_fig_facts_still_differs(dirs: list[Path]) -> None:
    """Only the hashes are ignored: a count next to them in the same block is still compared."""
    path = dirs[3] / "fig_facts.json"
    obj = as_rerun(path)
    n_rows = obj["input"]["n_rows"]
    obj["input"]["n_rows"] = n_rows - 1
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 1, out
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any(out_line.startswith("fig_facts.json ") and "1 value(s) differ" in out_line for out_line in out), out
    assert any(out_line.strip() == f"/input/n_rows: {n_rows}  ->  {n_rows - 1}" for out_line in out), out
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 1


def test_ignored_line_names_the_input_hashes(dirs: list[Path]) -> None:
    """The Ignored line says what was left out: it starts with the fixed wording and the tolerance, and lists the
    four hashes of fig_facts.json and the input hash of relation.json by name."""
    as_rerun(dirs[3] / "fig_facts.json")
    n_bad, out = run(dirs)
    ignored = next(out_line for out_line in out if out_line.startswith("Ignored"))
    assert ignored.startswith("Ignored (timing and input hashes, relative tolerance 1e-09 for numbers): ")
    assert ignored.endswith("; fig_facts.json: " + FIG_FACTS_HASHES)
    assert "; relation.json: settings/input_sha256, settings/started;" in ignored


def test_input_hash_stored_by_another_result_file_is_ignored(dirs: list[Path]) -> None:
    """The rule goes by name, not by file: a hash that a result file stores later is ignored and named."""
    for folder, value in ((dirs[0], COMMITTED_SHA), (dirs[1], RERUN_SHA)):
        path = folder / "sizes.json"
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["settings"]["points_sha256"] = value
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    ignored = next(out_line for out_line in out if out_line.startswith("Ignored"))
    assert "sizes.json: runtime_s, settings/points_sha256, settings/started;" in ignored
