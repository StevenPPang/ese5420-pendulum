"""Checks of make_print_figures.py on the real result files: files, page width, edge gaps, repeatability.

A fifth check changes one point so that it lies under the model legend of the key figure; the script has to stop.

Needs: make_print_figures.py and make_figures.py next to this file, matplotlib and pandas, and
results/sizes_points.csv. The tests write only under pytest's temporary folders.

Run:  python -m pytest -q test_print_figures.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import make_print_figures as mpf

RESULTS = Path(__file__).parent / "results"


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, dict[str, float]]]:
    """One call of mpf.write on the real result files: the output folder and the measured gaps to the canvas edge,
    {stem: {side: gap in pt}}."""
    out = tmp_path_factory.mktemp("print_figures")
    return out, mpf.write(RESULTS, out)


# ---- The files of one run ----

def test_eight_files_and_nothing_else(drawn: tuple) -> None:
    """The output folder holds the four print figures as PDF and PNG and no other file (no facts file)."""
    out, _ = drawn
    assert sorted(path.name for path in out.iterdir()) == sorted(f"{stem}.{ext}" for stem in mpf.STEMS
                                                                  for ext in ("pdf", "png"))


def test_nothing_is_cut_off(drawn: tuple) -> None:
    """Every print figure keeps at least MIN_EDGE_PT between what is drawn and each edge of the canvas."""
    _, gaps = drawn
    assert set(gaps) == set(mpf.STEMS)
    assert all(min(figure_gaps.values()) >= mpf.mf.MIN_EDGE_PT for figure_gaps in gaps.values()), gaps


def test_png_width_is_the_text_width(drawn: tuple) -> None:
    """Every figure is as wide as the text of the paper: the 150 dpi PNG is 150 * WIDTH_IN pixels wide. The paper
    includes the figures at this width, so the fonts set in the script are the fonts on paper."""
    out, _ = drawn
    from matplotlib import image
    for stem in mpf.STEMS:
        # imread gives (height, width, channels)
        assert image.imread(out / f"{stem}.png").shape[1] == round(150 * mpf.WIDTH_IN)   # 150 dpi preview


# ---- Repeatability and the legend guard ----

def test_same_input_same_files(drawn: tuple, tmp_path: Path) -> None:
    """A second run on the same input writes files with the same SHA-256 as the first, PDF and PNG."""
    out, _ = drawn
    mpf.write(RESULTS, tmp_path)
    for stem in mpf.STEMS:
        for ext in ("pdf", "png"):
            first, second = (out / f"{stem}.{ext}").read_bytes(), (tmp_path / f"{stem}.{ext}").read_bytes()
            assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest(), f"{stem}.{ext}"


def test_a_point_under_the_legend_stops_the_key_figure(tmp_path: Path) -> None:
    """The model legend of the key figure sits inside the axes, where the real data have no point. With one MLP
    point moved there, write() raises a ValueError instead of drawing a legend over a point."""
    import pandas as pd
    points = pd.read_csv(RESULTS / "sizes_points.csv")
    row = points.index[(points["model"] == "mlp")][0]
    points.loc[row, ["test_mse", "success"]] = [1e-4, 0.5]          # a point in the middle of the legend's region
    folder = tmp_path / "results"
    folder.mkdir()
    points.to_csv(folder / "sizes_points.csv", index=False)
    with pytest.raises(ValueError, match="under the model legend"):
        mpf.write(folder, tmp_path / "out")
