"""Draw the four figures of the analysis at the size they have in the paper, so their text is not shrunk.

Run:  python make_print_figures.py [--results DIR] [--out DIR]      (defaults: results/ and paper/)
make_figures.py draws the figures 5.5 in wide in the format of the lecture slides; placed in the paper at 56 % to
74 % of the text width, their 8 pt labels came out near 5 pt. This script draws the same data again for the page:
every figure is 5.5 in wide (the text width of the NeurIPS style) and is included at that width, so the fonts set
here (7.5 to 8.5 pt) are the fonts on paper. It reads the same sizes_points.csv through make_figures.load, uses the
same colors, marker shapes, marker areas, axis rules and the same spread of the points at exactly 0 %, and writes
fig_relation_print, fig_rivals_print, fig_seeds_print and fig_tolerance_print (vector PDF and a 150 dpi PNG each).
It writes no facts file: the counts for the captions stay those of fig_facts.json.

What differs from the slide figures, besides the size:
- the per-seed and tolerance figures are one row of five panels instead of two rows (shorter on the page);
- model names are those of the paper's tables ("CV ridge (baseline)");
- text is dark gray everywhere; the model is told by the color and shape of the markers, or by the panel title
  (the orange of degree-1 ridge has a contrast of 2.85 to 1 on white, too low for small text);
- in the key figure the model legend sits inside the axes, in the region that holds no point (no model with a
  test MSE below 1e-3 has a success under 90 %); the script stops if a point falls under that legend.

Input:    <results>/sizes_points.csv, one row per fitted model, written by run_sizes.py.
Outputs:  the four figures named above, .pdf and .png each, in <out>.
Printed:  one line with the output folder, then one line per figure with its gaps to the canvas edge.

Example:  python make_print_figures.py --results results --out paper

As in make_figures.py, d is the points table returned by make_figures.load and out is the output folder.
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.artist import Artist  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import make_figures as mf  # noqa: E402

# ---- Configuration ----

HERE = Path(__file__).parent
INK = mf.INK                         # the dark gray of all text
WIDTH_IN = 5.5                       # text width of the NeurIPS style; the paper includes the figures at this width
PRINT_LABELS = {"ridge_degree1": "Ridge, degree 1", "ridge_cv": "CV ridge (baseline)", "ridge_wide": "Ridge, wide grid",
                "rf": "Random forest", "mlp": "MLP"}
# In the narrow panels of the one-row figures the baseline's name takes two lines.
ROW_TITLES = {"ridge_cv": "CV ridge\n(baseline)"}
STEMS = ("fig_relation_print", "fig_rivals_print", "fig_seeds_print", "fig_tolerance_print")
# The slide settings with smaller fonts, thinner axes and dark gray text.
PRINT_RC = dict(mf.SLIDE_RC, **{
    "font.size": 8, "axes.titlesize": 7.6, "axes.labelsize": 8.5, "axes.labelcolor": INK, "axes.linewidth": 0.8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.fontsize": 7.5, "legend.title_fontsize": 7.5, "text.color": INK,
})


# ---- Legends ----

def model_handles(d: pd.DataFrame, counts: dict[str, int] | None = None) -> tuple[list[Line2D], list[str]]:
    """Marker-only legend handles with the table names; labels may carry the number of points at exactly 0 %.

    Args:
        d: Points table (only to know which models are present).
        counts: Points at exactly 0 % per model, from make_figures.zero_counts; None for plain model names.

    Returns:
        (handles, labels), one entry per model in the paper's order.
    """
    handles = [Line2D([], [], ls="", marker=mf.MARKERS[model], color=mf.COLORS[model], ms=5.5, mec="white", mew=0.5)
               for model in mf.models_in(d)]
    labels = [PRINT_LABELS[model] if counts is None else f"{PRINT_LABELS[model]} ({counts[model]})"
              for model in mf.models_in(d)]
    return handles, labels


def size_row(fig: Figure, areas: dict[int, float], y: float, x: float = 0.985) -> Legend:
    """One legend row at the top right: 'Training trajectories:' and a gray dot per training size.

    Args:
        fig: Figure that gets the legend.
        areas: Marker area (pt^2) per training size, from make_figures.size_areas.
        y: Top of the row, as a fraction of the figure height.
        x: Right end of the row, as a fraction of the figure width.

    Returns:
        The legend, already added to the figure.
    """
    # The first entry has no marker: it only carries the heading, so that heading and dots share one row.
    handles = [Line2D([], [], ls="", marker="")] + [
        Line2D([], [], ls="", marker="o", color="#8A8A8A", ms=math.sqrt(area), mec="white", mew=0.5)
        for area in areas.values()]
    labels = ["Training trajectories:"] + [str(size) for size in areas]
    return fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(x, y), ncol=len(labels),
                      handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0, handlelength=1.0)


def points_under(ax: Axes, artist: Artist, d: pd.DataFrame, xcol: str) -> int:
    """Number of plotted points inside the drawn box of an artist (a legend placed inside the axes).

    Side effect: draws the figure once, because the box of a legend is known only after a draw.

    Args:
        ax: Axes that hold the points and the artist, with their final scales and limits.
        artist: The artist whose box is tested.
        d: Points table; the heights come from its column y_plot.
        xcol: Column of d on the x axis.

    Returns:
        How many points have their centre inside the box (edges included).
    """
    ax.figure.canvas.draw()
    box = artist.get_window_extent()                                           # pixels
    points_px = ax.transData.transform(
        np.column_stack([d[xcol].to_numpy(dtype=float), d["y_plot"].to_numpy(dtype=float)]))      # (n_points, 2)
    return int(np.sum((points_px[:, 0] >= box.x0) & (points_px[:, 0] <= box.x1)
                      & (points_px[:, 1] >= box.y0) & (points_px[:, 1] <= box.y1)))


# ---- Success against a predictor ----

def fig_relation(d: pd.DataFrame, out: Path) -> None:
    """Key figure: success against test MSE, one dot per fitted model.

    Args:
        d: Points table.
        out: Output folder; I write fig_relation_print.pdf and fig_relation_print.png there.

    Raises:
        ValueError: If a point lies under the model legend inside the axes (nothing is written then), or from
            make_figures.save if the content comes too close to an edge of the canvas.
    """
    areas, zeros = mf.size_areas(d), mf.zero_counts(d)
    fig = plt.figure(figsize=(WIDTH_IN, 2.3))
    ax = fig.add_axes([0.14, 0.215, 0.84, 0.655])
    mf.scatter_points(ax, d, "test_mse", areas)
    mf.apply_x(ax, d["test_mse"])
    mf.success_axis_with_band(ax)
    ax.set_xlabel("Test torque MSE (N$^2$m$^2$)")
    mf.arrows(ax)
    handles, labels = model_handles(d, zeros)
    model_legend = ax.legend(handles, labels, title="Model (number at exactly 0 %)", loc="center left",
                             bbox_to_anchor=(0.012, 0.50), handletextpad=0.2, borderaxespad=0.0, alignment="left",
                             labelspacing=0.3)
    # The legend sits where no point is expected (see the header); a new result file could put one there.
    n_hidden = points_under(ax, model_legend, d, "test_mse")
    if n_hidden:
        plt.close(fig)
        raise ValueError(f"fig_relation_print: {n_hidden} point(s) lie under the model legend; move the legend")
    size_row(fig, areas, 0.98)
    mf.save(fig, out, "fig_relation_print")


def fig_rivals(d: pd.DataFrame, out: Path) -> None:
    """Success against the two near-upright predictors, same coding as the key figure.

    Args:
        d: Points table.
        out: Output folder; I write fig_rivals_print.pdf and fig_rivals_print.png there.
    """
    areas = mf.size_areas(d)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.6), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.19, top=0.80, wspace=0.10)
    for ax, column, xlabel in ((axes[0], "gain_error", "Near-upright gain error (relative)"),
                               (axes[1], "near_mse", "Near-upright torque MSE (N$^2$m$^2$)")):
        mf.scatter_points(ax, d, column, areas)
        mf.apply_x(ax, d[column])
        mf.success_axis_with_band(ax, label=ax is axes[0])
        ax.set_xlabel(xlabel)
        mf.arrows(ax)
    handles, labels = model_handles(d)
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.98), ncol=len(labels), handletextpad=0.1,
               columnspacing=0.9, borderaxespad=0.0)
    size_row(fig, areas, 0.905)
    mf.save(fig, out, "fig_rivals_print")


# ---- Single training sets, one panel per model ----

def strip_row(d: pd.DataFrame, centres: Sequence[float], column_of: mf.ColumnOf, xlabel: str, ylabel: str,
              xticklabels: Sequence[str], stem: str, out: Path, height: float) -> None:
    """One row of panels, one per model: the training sets as single dots, their mean as a bar.

    Args:
        d: Points table (all sizes for the per-seed figure, the largest size only for the tolerance figure).
        centres: x positions of the strips of every panel, ascending (training sizes or tolerances).
        column_of: column_of(rows of one model, centre) gives the success values (0..1) of one strip.
        xlabel: Label below all panels.
        ylabel: Label left of all panels.
        xticklabels: One tick label per centre.
        stem: File name without extension; I write <out>/<stem>.pdf and <out>/<stem>.png.
        out: Output folder.
        height: Height of the figure (in); its width is WIDTH_IN.
    """
    models = mf.models_in(d)
    fig, axes = plt.subplots(1, len(models), figsize=(WIDTH_IN, height), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.275, top=0.80, wspace=0.13)
    for ax, model in zip(np.atleast_1d(axes), models):
        for centre in centres:
            mf.strip(ax, centre, 100.0 * column_of(d[d["model"] == model], centre).to_numpy(), mf.COLORS[model])
        ax.set_xscale("log", base=2)
        ax.set_xlim(centres[0] / mf.LOG_PAD, centres[-1] * mf.LOG_PAD)
        ax.set_xticks(centres)
        ax.set_xticklabels(xticklabels, fontsize=6.6)
        ax.minorticks_off()
        ax.set_ylim(*mf.Y_LIM_STRIP)
        ax.set_yticks(range(0, 101, 25))
        ax.set_title(ROW_TITLES.get(model, PRINT_LABELS[model]), color=INK, loc="left", pad=5, linespacing=1.0)
        mf.arrows(ax)
    fig.supxlabel(xlabel, fontsize=8.5, color=INK, y=0.03)
    fig.supylabel(ylabel, fontsize=8.5, color=INK, x=0.012)
    mf.save(fig, out, stem)


def fig_seeds(d: pd.DataFrame, out: Path) -> None:
    """Success per model and training size, the ten training sets as single dots.

    Args:
        d: Points table.
        out: Output folder; I write fig_seeds_print.pdf and fig_seeds_print.png there.
    """
    sizes = [int(size) for size in sorted(d["size"].unique())]
    strip_row(d, sizes, lambda model_rows, size: model_rows.loc[model_rows["size"] == size, "success"],
              "Training set size (trajectories)", "Success at 0.1 rad (%)", [str(size) for size in sizes],
              "fig_seeds_print", out, 1.82)


def fig_tolerance(d: pd.DataFrame, out: Path) -> None:
    """Success at the four angle tolerances by model, at the largest training size (tick labels .05 to .5).

    Args:
        d: Points table.
        out: Output folder; I write fig_tolerance_print.pdf and fig_tolerance_print.png there.
    """
    largest_rows = d[d["size"] == int(d["size"].max())]
    tolerances = sorted(mf.TOLERANCES)
    strip_row(largest_rows, tolerances, lambda model_rows, tolerance: model_rows[mf.TOLERANCES[tolerance]],
              "Angle tolerance of the success test (rad)", "Success rate (%)",
              [f"{tolerance:g}".lstrip("0") for tolerance in tolerances], "fig_tolerance_print", out, 1.82)


# ---- Entry point ----

def write(results: str | Path, out: str | Path) -> dict[str, dict[str, float]]:
    """Draw the four print figures from <results>/sizes_points.csv into <out>; return the measured edge gaps.

    Args:
        results: Folder that holds sizes_points.csv.
        out: Output folder; I create it if it does not exist.

    Returns:
        {stem: {"left": gap, "bottom": gap, "right": gap, "top": gap}} in pt, one entry per stem of STEMS.

    Raises:
        ValueError: If a point lies under the model legend of the key figure, or if a figure comes within
            make_figures.MIN_EDGE_PT of an edge of its canvas.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, _ = mf.load(results)
    with plt.rc_context(PRINT_RC):
        fig_relation(d, out)
        fig_rivals(d, out)
        fig_seeds(d, out)
        fig_tolerance(d, out)
    return {stem: dict(mf.EDGE_GAPS_PT[stem]) for stem in STEMS}


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry: draw the figures, then print the output folder and the edge gaps of each figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(HERE / "results"))
    parser.add_argument("--out", default=str(HERE / "paper"))
    args = parser.parse_args(argv)
    gaps_by_stem = write(args.results, args.out)
    print(f"wrote 4 print figures (PDF + PNG) to {args.out}")
    for stem, gaps in gaps_by_stem.items():
        print(f"{stem}: gap to the canvas edge (pt) " + ", ".join(f"{side} {gap:.1f}" for side, gap in gaps.items()))


if __name__ == "__main__":
    main()
