"""Checks of make_figures.py on the real result files and on a reduced copy (2 training sets, 2 sizes).

Run:  python -m pytest test_figures.py   (results folder: FIG_RESULTS if set, else results/ next to this file)
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import make_figures as mf

RESULTS = Path(os.environ.get("FIG_RESULTS", Path(__file__).parent / "results"))
STEMS = ("fig_relation", "fig_rivals", "fig_seeds", "fig_tolerance")


@pytest.fixture(scope="module")
def points():
    """The real points table, read directly."""
    return pd.read_csv(RESULTS / "sizes_points.csv")


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """One run on the real files: output folder, facts, and the measured edge gaps."""
    out = tmp_path_factory.mktemp("paper")
    mf.main(["--results", str(RESULTS), "--out", str(out)])
    gaps = {s: dict(mf.EDGE_GAPS_PT[s]) for s in STEMS}
    return out, json.loads((out / "fig_facts.json").read_text(encoding="utf-8")), gaps


@pytest.fixture(scope="module")
def quick(tmp_path_factory, points):
    """A quick-size results folder: the first two training sets at the smallest and largest size."""
    sizes = sorted(points["size"].unique())
    keep = points[points["size"].isin([sizes[0], sizes[-1]]) & points["seed"].isin([0, 1])]
    folder = tmp_path_factory.mktemp("results_quick")
    keep.to_csv(folder / "sizes_points.csv", index=False)
    return folder, keep


def files_ok(out):
    """Every figure file and the facts file exist and are not empty."""
    for stem in STEMS:
        for ext in ("pdf", "png"):
            p = out / f"{stem}.{ext}"
            assert p.exists() and p.stat().st_size > 0, p
    assert (out / "fig_facts.json").stat().st_size > 0


def test_real_files_written(real):
    files_ok(real[0])


def test_nothing_touches_the_canvas_edge(real):
    for stem, gaps in real[2].items():
        assert set(gaps) == {"left", "bottom", "right", "top"}
        assert min(gaps.values()) >= mf.MIN_EDGE_PT, (stem, gaps)


def test_edge_guard_stops_a_cut_label(tmp_path):
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    fig.subplots_adjust(left=0.02)
    ax.set_ylabel("a label outside the canvas")
    with pytest.raises(ValueError, match="left"):
        mf.save(fig, tmp_path, "cut")
    assert not (tmp_path / "cut.pdf").exists() and not (tmp_path / "cut.png").exists()


def test_quick_run(quick, tmp_path):
    folder, keep = quick
    mf.main(["--results", str(folder), "--out", str(tmp_path)])
    files_ok(tmp_path)
    f = json.loads((tmp_path / "fig_facts.json").read_text(encoding="utf-8"))
    assert f["fig_relation"]["n_points"] == len(keep)
    assert f["fig_seeds"]["n_sets_per_model_size"] == 2
    assert f["relation_json"] is None


def test_zero_counts_relation(real, points):
    f = real[1]["fig_relation"]
    direct = (points["success"] == 0).groupby(points["model"]).sum().astype(int).to_dict()
    assert f["n_zero_by_model"] == direct
    assert f["n_zero_success"] == int((points["success"] == 0).sum())
    assert f["n_points"] == len(points)
    assert f["n_points_by_model"] == points["model"].value_counts().astype(int).to_dict()


def test_panel_counts_rivals(real, points):
    p = real[1]["fig_rivals"]["panels"]
    for col in ("gain_error", "near_mse"):
        assert p[col]["n_points"] == int(points[col].notna().sum())
        assert p[col]["data_min"] == points[col].min() and p[col]["data_max"] == points[col].max()


def test_zero_counts_seeds(real, points):
    z = real[1]["fig_seeds"]["n_zero_by_model_size"]
    for (m, s), g in points.groupby(["model", "size"]):
        assert z[m][f"{s:g}"] == int((g["success"] == 0).sum()), (m, s)


def test_zero_counts_tolerance(real, points):
    f = real[1]["fig_tolerance"]
    big = points[points["size"] == points["size"].max()]
    assert f["training_size"] == int(points["size"].max())
    for t, col in mf.TOLERANCES.items():
        for m, g in big.groupby("model"):
            assert f["n_zero_by_model_tolerance"][m][f"{t:g}"] == int((g[col] == 0).sum()), (m, t)


def test_means_match_relation_json(real):
    r = real[1]["relation_json"]
    if r is None:
        pytest.skip("no relation.json next to the points file")
    assert r["same_input"]
    assert r["means_compared"] > 0 and r["max_abs_diff_of_mean_success"] < 1e-12


def test_two_runs_identical(real, tmp_path):
    mf.main(["--results", str(RESULTS), "--out", str(tmp_path)])
    for stem in STEMS:
        for ext in ("png", "pdf"):
            assert (tmp_path / f"{stem}.{ext}").read_bytes() == (real[0] / f"{stem}.{ext}").read_bytes(), stem
    assert (tmp_path / "fig_facts.json").read_bytes() == (real[0] / "fig_facts.json").read_bytes()
