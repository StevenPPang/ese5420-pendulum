"""Tests for check_rerun.py on copies of the committed results/ and paper/.  Run:  python -m pytest -q

A file that this folder does not hold (for example in a partial copy of the repository) is replaced by a small
stand-in of the same kind, so every test runs; with the full repository every file is the committed one.
"""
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
RERUN_HASHES = {("input", "sha256"): RERUN_SHA,
                ("input", "sha256_lf"): "f23a9046fec293a7937d4535c411cf3ca1ab0b715daef890a6a8440a29c73e9f",
                ("input", "sha256_crlf"): RERUN_SHA,
                ("relation_json", "input_sha256_in_relation_json"): RERUN_SHA}
FIG_FACTS_HASHES = "input/sha256, input/sha256_crlf, input/sha256_lf, relation_json/input_sha256_in_relation_json"
NEW_FILES = ["sizes_points.csv", "sizes_cv_table.csv", "sizes.json", "sizes_margins.npz",
             "pilot_ridge_grid_first.csv", "pilot_ridge_grid.csv", "relation.json", "relation_table.csv",
             "summary_by_size.csv", "fig_facts.json"]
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
                            "n_ill_conditioned"], ["10", "0", "ridge", "degree=1, alpha=0.01", "0.15", "0.01", "0", "0"]],
    "pilot_ridge_grid_first.csv": [["size", "degree", "alpha", "mean_cv_mse", "best"], ["10", "5", "0.01", "0.059", "1"]],
    "pilot_ridge_grid.csv": [["size", "degree", "alpha", "mean_cv_mse", "best"], ["160", "21", "1e-08", "0.0065", "1"]],
    "relation_table.csv": [["level", "model", "size", "predictor", "n_points", "rho", "lo", "hi", "share_undefined",
                            "label"], ["d", "rf", "10", "test_mse", "10", "-0.545", "not estimable", "not estimable",
                                       "0.111", "exploratory"]],
    "summary_by_size.csv": [["size", "kind", "name", "variable", "mean", "upper95_if_all_zero"],
                            ["10", "model", "ridge_degree1", "success", "0.0", "0.00597"]],
    "numbers.tex": "% Source: one run.\n\\newcommand{\\mseRF}{0.0125}\n\\newcommand{\\runtimeMin}{3.9}\n",
}


def write_stand_in(name, path):
    """Write a small file of the kind `name` at `path`."""
    spec = STAND_INS.get(name)
    if name.endswith(".npz"):
        rng = np.random.default_rng(0)
        np.savez(path, m_theta=rng.normal(size=(3, 4)).astype(np.float32),
                 m_omega=rng.normal(size=(3, 4)).astype(np.float32))
    elif name.endswith(".json"):
        path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    elif name.endswith(".csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(spec)
    else:
        path.write_text(spec, encoding="utf-8")


def stand_ins_needed():
    """Names of the files this folder lacks and the tests replace by stand-ins."""
    return [n for n in cr.RESULT_FILES if not (HERE / "results" / n).is_file()] + \
           [n for n in cr.PAPER_FILES if not (HERE / "paper" / n).is_file()]


@pytest.fixture
def dirs(tmp_path):
    """Two identical copies of the committed files: (old results, new results, old paper, new paper)."""
    for folder, names in (("results", cr.RESULT_FILES), ("paper", cr.PAPER_FILES)):
        base = tmp_path / f"{folder}_committed"
        base.mkdir()
        for n in names:
            src = HERE / folder / n
            if src.is_file():
                shutil.copy(src, base / n)
            else:
                write_stand_in(n, base / n)
        shutil.copytree(base, tmp_path / folder)
    return [tmp_path / n for n in ("results_committed", "results", "paper_committed", "paper")]


def run(dirs):
    lines = []
    n_bad = cr.check(*dirs, out=lines.append)
    return n_bad, lines


def folder_of(dirs, name):
    """The new-side folder that holds `name`."""
    return dirs[3] if name in cr.PAPER_FILES else dirs[1]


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


def read_rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def write_rows(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def change_json(p):
    obj = json.loads(p.read_text(encoding="utf-8"))
    path = first_computed_float(obj)
    target = obj
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] *= 1 + 1e-6
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def change_csv(p):
    """Change the first nonzero numeric cell outside the timing columns by a relative 1e-6."""
    rows = read_rows(p)
    for row in rows[1:]:
        for j, c in enumerate(rows[0]):
            if c.startswith("seconds"):
                continue
            try:
                v = float(row[j])
            except ValueError:
                continue
            if v != 0.0:
                row[j] = repr(v * (1 + 1e-6))
                write_rows(p, rows)
                return
    raise AssertionError(f"no numeric cell in {p}")


def change_npz(p, name="m_omega", index=(1, 2), factor=1.001):
    with np.load(p) as f:
        arrays = {k: f[k].copy() for k in f.files}
    old = float(arrays[name][index])
    arrays[name][index] = np.float32(old * factor if old != 0.0 else 1.0)
    np.savez(p, **arrays)
    return old, float(arrays[name][index])


def as_rerun(p):
    """Put the input hashes of the real rerun into the fig_facts.json at `p`, written as make_figures.py writes it."""
    obj = json.loads(p.read_text(encoding="utf-8"))
    for (block, key), value in RERUN_HASHES.items():
        assert key in obj[block], (block, key)
        obj[block][key] = value
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return obj


def test_identical_copies_match(dirs):
    n_bad, lines = run(dirs)
    assert n_bad == 0
    assert lines[-1] == "RERUN MATCHES THE COMMITTED RUN"
    assert sum(line.endswith("  same") for line in lines) == len(cr.RESULT_FILES) + len(cr.PAPER_FILES) == 18
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 0


def test_only_timing_changed_matches(dirs):
    new_results, new_paper = dirs[1], dirs[3]
    for name in cr.JSON_FILES + ["fig_facts.json"]:
        p = folder_of(dirs, name) / name
        obj = json.loads(p.read_text(encoding="utf-8"))
        retime(obj)
        if name == "relation.json":
            obj["settings"]["input_sha256"] = "0" * 64
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    for name in cr.CSV_FILES:
        p = new_results / name
        rows = read_rows(p)
        idx = [i for i, c in enumerate(rows[0]) if c.startswith("seconds")]
        for row in rows[1:]:
            for i in idx:
                row[i] = "999.9"
        write_rows(p, rows)
    npz = new_results / "sizes_margins.npz"
    before = npz.read_bytes()
    with np.load(npz) as f:
        arrays = {k: f[k].copy() for k in f.files}
    np.savez_compressed(npz, **arrays)
    assert npz.read_bytes() != before
    tex = new_paper / "numbers.tex"
    lines = tex.read_text(encoding="utf-8").splitlines()
    lines = ["% Source: another run, started at another time." if s.startswith("%") else s for s in lines]
    lines = [r"\newcommand{\runtimeMin}{12.3}" if s.startswith(r"\newcommand{\runtimeMin}") else s for s in lines]
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    assert out[-1] == "RERUN MATCHES THE COMMITTED RUN"
    ignored = next(s for s in out if s.startswith("Ignored"))
    for field in ("settings/started", "per_seed[*]/seconds_cv", "seconds_total", "\\runtimeMin",
                  "sizes_points.csv: seconds", "sizes.json: runtime_s, settings/started",
                  "relation.json: settings/input_sha256, settings/started"):
        assert field in ignored


def test_changed_computed_value_in_compare_json_differs(dirs):
    change_json(dirs[1] / "compare.json")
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


@pytest.mark.parametrize("name", NEW_FILES)
def test_one_changed_value_in_each_new_file_differs(dirs, name):
    p = folder_of(dirs, name) / name
    if name.endswith(".json"):
        change_json(p)
    elif name.endswith(".csv"):
        change_csv(p)
    else:
        change_npz(p)
    n_bad, out = run(dirs)
    assert n_bad == 1, out
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any(s.startswith(name + " ") and "1 value(s) differ" in s for s in out), out
    assert sum("largest relative difference" in s for s in out) == 1


def test_missing_file_is_reported(dirs):
    (dirs[1] / "sizes.json").unlink()
    (dirs[0] / "relation_table.csv").unlink()
    (dirs[1] / "relation_table.csv").unlink()
    (dirs[2] / "fig_facts.json").unlink()
    n_bad, out = run(dirs)
    assert n_bad == 3
    assert out[-1] == "RERUN DIFFERS: 3 file(s)"
    line = next(s for s in out if s.startswith("sizes.json "))
    assert "MISSING:" in line and str(dirs[1] / "sizes.json") in line
    line = next(s for s in out if s.startswith("relation_table.csv "))
    assert str(dirs[0] / "relation_table.csv") in line and str(dirs[1] / "relation_table.csv") in line
    assert any(s.startswith("fig_facts.json ") and "MISSING:" in s for s in out)


def test_npz_array_differing_in_one_element_is_caught(dirs):
    old, new = change_npz(dirs[1] / "sizes_margins.npz", "m_theta", (0, 3), 1.001)
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert any(s.startswith("sizes_margins.npz ") and "1 value(s) differ" in s for s in out)
    assert any(s.strip().startswith("m_theta[0, 3]:") for s in out)
    r = abs(old - new) / max(abs(old), abs(new))
    assert any(f"largest relative difference {r:.2e} at m_theta[0, 3]" in s for s in out)


def test_largest_difference_is_right_for_a_planted_change(dirs):
    p = dirs[1] / "sizes_points.csv"
    rows = read_rows(p)
    cols = rows[0]
    j_mse, j_model = cols.index("test_mse"), cols.index("model")
    i_rf = next(i for i, r in enumerate(rows) if i > 0 and r[j_model] == "rf")
    i_other = next(i for i, r in enumerate(rows) if i > 0 and i != i_rf)
    old_rf, old_other = float(rows[i_rf][j_mse]), float(rows[i_other][j_mse])
    rows[i_rf][j_mse] = repr(old_rf * 1.01)
    rows[i_other][j_mse] = repr(old_other * (1 + 1e-6))
    write_rows(p, rows)
    n_bad, out = run(dirs)
    assert n_bad == 1
    assert any(s.startswith("sizes_points.csv ") and "2 value(s) differ" in s for s in out)
    new_rf = float(rows[i_rf][j_mse])
    r = abs(old_rf - new_rf) / max(abs(old_rf), abs(new_rf))
    line = next(s for s in out if "largest relative difference" in s)
    assert line.strip().startswith(f"largest relative difference {r:.2e} at row {i_rf} (")
    assert "model=rf" in line and line.split(")")[-2:][-1].startswith(" test_mse:")
    assert f"{r:.2e}" == "9.90e-03"


def test_rerun_with_new_input_hashes_matches(dirs):
    """The real pair: a correct rerun's fig_facts.json differs from the committed one only in four input hashes."""
    as_rerun(dirs[3] / "fig_facts.json")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    assert any(s.startswith("fig_facts.json ") and s.endswith("  same") for s in out), out
    assert sum(s.endswith("  same") for s in out) == 18
    assert out[-1] == "RERUN MATCHES THE COMMITTED RUN"
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 0


def test_changed_count_in_fig_facts_still_differs(dirs):
    """Only the hashes are ignored: a count next to them in the same block is still compared."""
    p = dirs[3] / "fig_facts.json"
    obj = as_rerun(p)
    n_rows = obj["input"]["n_rows"]
    obj["input"]["n_rows"] = n_rows - 1
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 1, out
    assert out[-1] == "RERUN DIFFERS: 1 file(s)"
    assert any(s.startswith("fig_facts.json ") and "1 value(s) differ" in s for s in out), out
    assert any(s.strip() == f"/input/n_rows: {n_rows}  ->  {n_rows - 1}" for s in out), out
    assert cr.main([str(dirs[0]), str(dirs[1]), "--paper-old", str(dirs[2]), "--paper-new", str(dirs[3])]) == 1


def test_ignored_line_names_the_input_hashes(dirs):
    as_rerun(dirs[3] / "fig_facts.json")
    n_bad, out = run(dirs)
    ignored = next(s for s in out if s.startswith("Ignored"))
    assert ignored.startswith("Ignored (timing and input hashes, relative tolerance 1e-09 for numbers): ")
    assert ignored.endswith("; fig_facts.json: " + FIG_FACTS_HASHES)
    assert "; relation.json: settings/input_sha256, settings/started;" in ignored


def test_input_hash_stored_by_another_result_file_is_ignored(dirs):
    """The rule goes by name, not by file: a hash that a result file stores later is ignored and named."""
    for folder, value in ((dirs[0], COMMITTED_SHA), (dirs[1], RERUN_SHA)):
        p = folder / "sizes.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["settings"]["points_sha256"] = value
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    n_bad, out = run(dirs)
    assert n_bad == 0, out
    ignored = next(s for s in out if s.startswith("Ignored"))
    assert "sizes.json: runtime_s, settings/points_sha256, settings/started;" in ignored
