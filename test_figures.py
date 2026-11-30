"""Checks of make_figures.py on the real result files and on a reduced copy (2 training sets, 2 sizes).

Run:  python -m pytest test_figures.py   (results folder: FIG_RESULTS if set, else results/ next to this file)

What the file covers: the figure files and fig_facts.json are written; nothing drawn comes closer than MIN_EDGE_PT
to an edge of the canvas, and save() stops a figure that does; the counts and ranges in fig_facts.json equal those
taken directly from the points table; the means agree with relation.json; a second run writes the same bytes.

Needs: make_figures.py next to this file, matplotlib and pandas, and sizes_points.csv in the results folder
(relation.json there is used if present). The tests write only under pytest's temporary folders.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import make_figures as mf

RESULTS = Path(os.environ.get("FIG_RESULTS", Path(__file__).parent / "results"))
STEMS = ("fig_relation", "fig_rivals", "fig_seeds", "fig_tolerance")


# ---- Fixtures: the real points, one real run, a reduced input ----

@pytest.fixture(scope="module")
def points() -> pd.DataFrame:
    """The real points table, read directly."""
    return pd.read_csv(RESULTS / "sizes_points.csv")


@pytest.fixture(scope="module")
def real(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, dict[str, dict[str, float]]]:
    """One run on the real files: output folder, facts, and the measured edge gaps."""
    out = tmp_path_factory.mktemp("paper")
    mf.main(["--results", str(RESULTS), "--out", str(out)])
    gaps = {stem: dict(mf.EDGE_GAPS_PT[stem]) for stem in STEMS}     # {stem: {side: gap in pt}}
    return out, json.loads((out / "fig_facts.json").read_text(encoding="utf-8")), gaps


@pytest.fixture(scope="module")
def quick(tmp_path_factory: pytest.TempPathFactory, points: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    """A quick-size results folder: the first two training sets at the smallest and largest size.

    Returns the folder (it holds sizes_points.csv only) and the rows that were kept.
    """
    sizes = sorted(points["size"].unique())
    keep = points[points["size"].isin([sizes[0], sizes[-1]]) & points["seed"].isin([0, 1])]
    folder = tmp_path_factory.mktemp("results_quick")
    keep.to_csv(folder / "sizes_points.csv", index=False)
    return folder, keep


def files_ok(out: Path) -> None:
    """Every figure file and the facts file exist and are not empty."""
    for stem in STEMS:
        for ext in ("pdf", "png"):
            path = out / f"{stem}.{ext}"
            assert path.exists() and path.stat().st_size > 0, path
    assert (out / "fig_facts.json").stat().st_size > 0


# ---- Files and canvas edges ----

def test_real_files_written(real: tuple) -> None:
    """The run on the real result files writes the four figures as PDF and PNG and the facts file, none empty."""
    files_ok(real[0])


def test_nothing_touches_the_canvas_edge(real: tuple) -> None:
    """Every figure of the real run keeps at least MIN_EDGE_PT between what is drawn and each of the four edges of
    the canvas, so no label is cut off."""
    for stem, gaps in real[2].items():
        assert set(gaps) == {"left", "bottom", "right", "top"}
        assert min(gaps.values()) >= mf.MIN_EDGE_PT, (stem, gaps)


def test_edge_guard_stops_a_cut_label(tmp_path: Path) -> None:
    """save() raises a ValueError that names the left side for a figure whose y label lies outside the canvas, and
    writes neither the PDF nor the PNG."""
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    fig.subplots_adjust(left=0.02)
    ax.set_ylabel("a label outside the canvas")
    with pytest.raises(ValueError, match="left"):
        mf.save(fig, tmp_path, "cut")
    assert not (tmp_path / "cut.pdf").exists() and not (tmp_path / "cut.png").exists()


# ---- Reduced input ----

def test_quick_run(quick: tuple, tmp_path: Path) -> None:
    """The script also runs on the reduced points file, which has no relation.json next to it: every file is
    written, the counts follow the reduced table, and the relation_json block is None."""
    folder, keep = quick
    mf.main(["--results", str(folder), "--out", str(tmp_path)])
    files_ok(tmp_path)
    facts = json.loads((tmp_path / "fig_facts.json").read_text(encoding="utf-8"))
    assert facts["fig_relation"]["n_points"] == len(keep)
    assert facts["fig_seeds"]["n_sets_per_model_size"] == 2
    assert facts["relation_json"] is None


# ---- Facts against the points table ----

def test_zero_counts_relation(real: tuple, points: pd.DataFrame) -> None:
    """The facts of the key figure (points, points per model, points at exactly 0 success in all and per model)
    equal the counts taken directly from the points table. These are the counts a caption needs."""
    facts = real[1]["fig_relation"]
    direct = (points["success"] == 0).groupby(points["model"]).sum().astype(int).to_dict()
    assert facts["n_zero_by_model"] == direct
    assert facts["n_zero_success"] == int((points["success"] == 0).sum())
    assert facts["n_points"] == len(points)
    assert facts["n_points_by_model"] == points["model"].value_counts().astype(int).to_dict()


def test_panel_counts_rivals(real: tuple, points: pd.DataFrame) -> None:
    """For both panels of the rivals figure, the number of points and the data range in the facts equal those of
    the column in the points table."""
    panels = real[1]["fig_rivals"]["panels"]
    for col in ("gain_error", "near_mse"):
        assert panels[col]["n_points"] == int(points[col].notna().sum())
        assert panels[col]["data_min"] == points[col].min() and panels[col]["data_max"] == points[col].max()


def test_zero_counts_seeds(real: tuple, points: pd.DataFrame) -> None:
    """The number of training sets at exactly 0 success per model and size in the facts of the per-seed figure
    equals the count in the points table."""
    n_zero = real[1]["fig_seeds"]["n_zero_by_model_size"]
    for (model, size), group in points.groupby(["model", "size"]):
        assert n_zero[model][f"{size:g}"] == int((group["success"] == 0).sum()), (model, size)


def test_zero_counts_tolerance(real: tuple, points: pd.DataFrame) -> None:
    """The tolerance figure uses the largest training size, and its zero counts per model and tolerance equal the
    counts of the matching success column in the points table."""
    facts = real[1]["fig_tolerance"]
    largest = points[points["size"] == points["size"].max()]
    assert facts["training_size"] == int(points["size"].max())
    for tol, col in mf.TOLERANCES.items():
        for model, group in largest.groupby("model"):
            assert facts["n_zero_by_model_tolerance"][model][f"{tol:g}"] == int((group[col] == 0).sum()), (model, tol)


def test_means_match_relation_json(real: tuple) -> None:
    """When relation.json lies next to the points file, it was computed from the same input and its per-size mean
    success rates differ from those of the points table by less than 1e-12. Skipped without relation.json."""
    relation = real[1]["relation_json"]
    if relation is None:
        pytest.skip("no relation.json next to the points file")
    assert relation["same_input"]
    assert relation["means_compared"] > 0 and relation["max_abs_diff_of_mean_success"] < 1e-12


# ---- Repeatability ----

def test_two_runs_identical(real: tuple, tmp_path: Path) -> None:
    """A second run on the same input writes byte-identical PDF, PNG and facts files."""
    mf.main(["--results", str(RESULTS), "--out", str(tmp_path)])
    for stem in STEMS:
        for ext in ("png", "pdf"):
            assert (tmp_path / f"{stem}.{ext}").read_bytes() == (real[0] / f"{stem}.{ext}").read_bytes(), stem
    assert (tmp_path / "fig_facts.json").read_bytes() == (real[0] / "fig_facts.json").read_bytes()
