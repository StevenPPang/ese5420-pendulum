"""Checks of make_draft_numbers.py: rounding helpers, and the macros and table bodies written from the
committed result files against values read from those files in a second way.

Needs: make_draft_numbers.py next to this file, the committed results/ (the files that script reads, among them
relation_table.csv) and the committed paper/ (fig_facts.json and numbers.tex). The tests write only under
pytest's temporary folder.

Run:  python -m pytest -q test_draft_numbers.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

import make_draft_numbers as mdn

HERE = Path(__file__).parent


# ---- Rounding helpers ----

@pytest.mark.parametrize("x, text", [
    (0.0, "0"), (144.2, "144"), (47.4, "47"), (9.96, "10"), (9.94, "9.9"), (2.26, "2.3"), (0.351, "0.35"),
    (0.0996, "0.10"), (0.063, "0.063"), (-3.5, "-3.5"), (-0.004, "-0.0040"), (99.6, "100"),
])
def test_two_sig(x: float, text: str) -> None:
    """two_sig gives the expected text for zero, whole numbers from 10 upward, two significant digits below,
    rounding that carries into the next power of ten (9.96, 0.0996, 99.6) and negative values."""
    assert mdn.two_sig(x) == text


def test_corr_and_interval_rule() -> None:
    """corr prints two decimals with a sign, and 0.00 without a sign for a value that rounds to zero; an interval
    excludes zero only when both ends lie strictly on the same side of it."""
    assert mdn.corr(-0.8399) == "-0.84" and mdn.corr(0.3248) == "+0.32" and mdn.corr(-0.001) == "0.00"
    assert mdn.excludes_zero(0.0001, 0.5) and mdn.excludes_zero(-0.5, -0.0001)
    assert not mdn.excludes_zero(0.0, 0.5) and not mdn.excludes_zero(-0.5, 0.0) and not mdn.excludes_zero(-0.1, 0.1)


# ---- Macros and tables written from the committed files ----

@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str], dict[str, str]]:
    """One call of mdn.write on the committed results/ and paper/: the output folder, the macros (name to printed
    value) and the table bodies (file name to text)."""
    out = tmp_path_factory.mktemp("draft_numbers")
    macros, tables = mdn.write(HERE / "results", HERE / "paper", out)
    return out, macros, tables


def test_files_and_macro_names(written: tuple) -> None:
    """write() leaves exactly the macro file and the five table files; the macro file defines the returned macros
    in their order, each name once, and no name is already a macro of the committed numbers.tex."""
    out, macros, tables = written
    assert sorted(path.name for path in out.iterdir()) == ["numbers_analysis.tex", "tab_methods.tex",
                                                           "tab_paired.tex", "tab_persize.tex", "tab_relation.tex",
                                                           "tab_wide.tex"]
    text = (out / "numbers_analysis.tex").read_text()
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text)
    assert names == list(macros) and len(set(names)) == len(names)
    # no name may clash with the macros of the committed numbers.tex, which the paper reads as well
    old = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (HERE / "paper" / "numbers.tex").read_text())
    assert not set(old) & set(names)


def test_confirmatory_macros_equal_the_relation_table(written: tuple) -> None:
    """The macros of K1 to K4 (value and both interval ends) equal the confirmatory rows of relation_table.csv,
    read here with the csv module, within the rounding to two decimals (0.005)."""
    _, macros, _ = written
    with open(HERE / "results" / "relation_table.csv", newline="") as fh:
        conf = [table_row for table_row in csv.DictReader(fh) if table_row["label"] == "confirmatory"]
    assert [table_row["statistic"] for table_row in conf] == ["K1", "K2", "K3", "K3", "K4", "K4"]
    for name, row in zip(("kOne", "kTwo", "kThreeNear", "kThreeGain", "kFourNear", "kFourGain"), conf):
        for suffix, key in (("", "rho"), ("Lo", "lo"), ("Hi", "hi")):
            assert float(macros[name + suffix]) == pytest.approx(float(row[key]), abs=0.005 + 1e-12)


def test_counts_and_table_shapes(written: tuple) -> None:
    """The count macros nPoints, nPointsConf and nZeroAll have the values of the committed run, and each table has
    its number of data rows, counted by the column separators. The CV ridge baseline is named in both panels of the
    methods table, without a dagger, and in the relation and per-size tables."""
    _, macros, tables = written
    assert macros["nPoints"] == "250" and macros["nPointsConf"] == "160" and macros["nZeroAll"] == "140"
    assert macros["wideGeHalf"] == macros["wideStable"]
    rows = [line for line in tables["tab_methods.tex"].splitlines() if line.count("&") == 5]
    # the baseline is in both panels
    assert len(rows) == 10 and sum("CV ridge (baseline)" in line for line in rows) == 2
    # the reference has no dagger
    assert not any("dagger" in line.replace("ddagger", "") for line in rows if "CV ridge" in line)
    assert "CV ridge (baseline)" in tables["tab_relation.tex"] and "CV ridge (baseline)" in tables["tab_persize.tex"]
    assert sum(line.count("&") == 5 for line in tables["tab_paired.tex"].splitlines()) == 10
    assert sum(line.count("&") == 7 for line in tables["tab_wide.tex"].splitlines()) == 5
