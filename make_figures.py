"""Draw the four figures of the analysis from the result files of one run.

Run:  python make_figures.py [--results DIR] [--out DIR]      (defaults: results/ and paper/)
Reads <results>/sizes_points.csv and, if present, <results>/relation.json (only to copy the confirmatory
correlations into fig_facts.json and to cross-check the per-size means). Writes fig_relation, fig_rivals,
fig_seeds and fig_tolerance as vector PDF with a 150 dpi PNG preview each, and fig_facts.json with every count
and range a caption needs. Nothing is typed by hand. The vertical spread of the points at exactly 0 % uses a
fixed seed and the files carry no time stamps, so the same input gives the same files. Before saving, I measure
the gap between the drawn content and each edge of the canvas and stop if any gap is below MIN_EDGE_PT.

Inputs:
    <results>/sizes_points.csv   one row per fitted model, written by run_sizes.py. I use the columns model, size,
                                 seed, test_mse, gain_error, near_mse and the four success columns of TOLERANCES.
    <results>/relation.json      optional, written by analyze_relation.py.
Outputs, all in <out>:
    fig_relation, fig_rivals, fig_seeds, fig_tolerance      .pdf and .png each
    fig_facts.json               blocks: input, fig_relation, fig_rivals, fig_seeds, fig_tolerance, relation_json
Printed: one line with the output folder and the number of points, then one line per figure with its edge gaps.

Example:  python make_figures.py --results results_quick --out paper_quick

In every function, d is the points table returned by load and out is the output folder. make_print_figures.py
draws the same data at the size of the page with the helpers of this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---- Types ----

Facts = dict[str, Any]                                   # one block of fig_facts.json, ready for json.dumps
Values = pd.Series | np.ndarray | Sequence[float]        # the values of one plotted column
ColumnOf = Callable[[pd.DataFrame, float], pd.Series]    # (rows of one model, strip centre) -> success in 0..1

# ---- Configuration ----

HERE = Path(__file__).parent
POINTS_FILE = "sizes_points.csv"   # the one input table, inside the results folder
GRAY = "#555555"                   # axes, ticks and arrowheads
DARK = "#222222"                   # the bar at the mean
INK = "#333333"                    # axis labels and the text of the key
MODELS = ("ridge_degree1", "ridge_cv", "ridge_wide", "rf", "mlp")       # the paper's order
LABELS = {"ridge_degree1": "Ridge, degree 1", "ridge_cv": "Ridge, CV-chosen", "ridge_wide": "Ridge, wide grid",
          "rf": "Random forest", "mlp": "MLP"}
# Slide blue, green and dark red first, then the orange of the earlier figure and the slides' gray-blue.
COLORS = {"mlp": "#2E6DB4", "rf": "#1B7A3E", "ridge_cv": "#9B0D14", "ridge_degree1": "#D9822B",
          "ridge_wide": "#5B6C8F"}
# A second cue for gray print: one marker shape per model.
MARKERS = {"mlp": "o", "rf": "s", "ridge_cv": "^", "ridge_degree1": "v", "ridge_wide": "D"}
# Angle tolerance of the success test (rad) -> its column in the points table; 0.1 rad is the primary one.
TOLERANCES = {0.05: "success_tol005", 0.1: "success", 0.2: "success_tol020", 0.5: "success_tol050"}
JITTER_SEED = 5420                 # seed of the vertical spread of the points at exactly 0 %
ZERO_BAND = (-17.0, -4.0)          # y range (%) in which the points at exactly 0 % are spread
Y_LIM_BAND = (-20.0, 110.0)        # y limits (%) of the panels with the band
Y_LIM_STRIP = (-6.0, 110.0)        # y limits (%) of the strip panels, which have no band
PDF_META = {"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None}      # no time stamps
PNG_META = {"Software": None}
PNG_DPI = 150                      # resolution of the PNG preview
PT_PER_INCH = 72.0
LOG_RATIO = 100.0                  # a predictor spanning more than this factor gets a log axis
LOG_PAD = 1.6                      # a log axis reaches this factor beyond the smallest and the largest value
MIN_EDGE_PT = 2.5                  # least gap (pt) between the drawn content and any edge of the canvas
EDGE_GAPS_PT: dict[str, dict[str, float]] = {}     # gap per side of each figure saved by this process

SLIDE_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": GRAY, "axes.linewidth": 1.0, "axes.labelcolor": INK, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 0, "xtick.minor.width": 0,
    "ytick.minor.size": 0, "ytick.minor.width": 0, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.title_fontsize": 8, "legend.frameon": False,
}


# ---- The points table ----

def load(results: str | Path) -> tuple[pd.DataFrame, bytes]:
    """Points table in a fixed order, with the plotted success (%) of the 0 % points spread in ZERO_BAND.

    Args:
        results: Folder that holds sizes_points.csv.

    Returns:
        (d, raw). d has one row per fitted model, sorted by model (in the order of MODELS), size and seed, with
        a fresh index and one added column y_plot: the success at 0.1 rad in percent, except that a point at
        exactly 0 % gets a height inside ZERO_BAND. raw is the file as bytes, for the hashes of input_facts.
    """
    raw = (Path(results) / POINTS_FILE).read_bytes()
    d = pd.read_csv(Path(results) / POINTS_FILE)
    model_rank = {model: i for i, model in enumerate(MODELS)}
    d = d.assign(_rank=d["model"].map(model_rank)).sort_values(["_rank", "size", "seed"]).drop(columns="_rank")
    d = d.reset_index(drop=True)
    # One draw per row, used or not: the height of a point at 0 % depends only on the position of its row.
    uniform = np.random.default_rng(JITTER_SEED).uniform(size=len(d))          # (n_points,), in [0, 1)
    success_pct = 100.0 * d["success"].to_numpy()                              # (n_points,)
    # The heights run from 1.5 % above the lower end of the band to 1.5 % below its upper end.
    d["y_plot"] = np.where(success_pct == 0.0,
                           ZERO_BAND[0] + 1.5 + uniform * (ZERO_BAND[1] - ZERO_BAND[0] - 3.0), success_pct)
    return d, raw


def models_in(d: pd.DataFrame) -> list[str]:
    """The models present, in the paper's order."""
    return [model for model in MODELS if model in set(d["model"])]


def size_areas(d: pd.DataFrame) -> dict[int, float]:
    """Marker area (pt^2) per training size: larger sets, larger dots.

    Returns:
        {training size: area}, sizes ascending; the smallest size gets 10 pt^2 and each next one 12 pt^2 more.
    """
    return {int(size): 10.0 + 12.0 * rank for rank, size in enumerate(sorted(d["size"].unique()))}


def zero_counts(d: pd.DataFrame, col: str = "success") -> dict[str, int]:
    """Points at exactly 0 per model.

    Args:
        d: Points table.
        col: Success column to count in (one of the values of TOLERANCES).

    Returns:
        {model: number of rows with d[col] == 0}, models in the paper's order.
    """
    return {model: int((d.loc[d["model"] == model, col] == 0).sum()) for model in models_in(d)}


# ---- Axes ----

def arrows(ax: Axes) -> None:
    """Arrowheads at the ends of the left and bottom axes, as on the slides."""
    ax.plot(1, 0, ">", color=GRAY, ms=5, transform=ax.transAxes, clip_on=False)
    ax.plot(0, 1, "^", color=GRAY, ms=5, transform=ax.transAxes, clip_on=False)


def success_axis_with_band(ax: Axes, label: bool = True) -> None:
    """y axis 0..100 % with a shaded band below 0 that holds the points at exactly 0 %.

    Args:
        ax: Axes to format.
        label: Whether to write the y label (off for the right panel of a pair that shares the axis).
    """
    ax.axhspan(*ZERO_BAND, color="#EBEBEB", lw=0, zorder=0)
    band_middle = 0.5 * (ZERO_BAND[0] + ZERO_BAND[1])
    ax.set_ylim(*Y_LIM_BAND)
    ax.set_yticks([band_middle] + list(range(0, 101, 20)))
    ax.set_yticklabels(["exactly 0"] + [str(tick) for tick in range(0, 101, 20)])
    if label:
        ax.set_ylabel("Success rate at 0.1 rad (%)")


def x_scale(values: Values) -> tuple[str, float, tuple[float, float], list[float]]:
    """('log' or 'linear', max/min ratio, limits, ticks) chosen from the data.

    The axis is logarithmic when all values are positive and max/min exceeds LOG_RATIO; then the limits lie a
    factor LOG_PAD outside the data and the ticks are the whole powers of ten between them. Otherwise the axis
    is linear from 0, with ticks every half of the largest value's power of ten.

    Args:
        values: The plotted values of one predictor, shape (n_points,).

    Returns:
        (scale, ratio, (lower limit, upper limit), ticks); ratio is math.inf if the smallest value is not
        positive.
    """
    values = np.asarray(values, dtype=float)
    low, high = float(values.min()), float(values.max())
    ratio = high / low if low > 0 else math.inf
    if low > 0 and ratio > LOG_RATIO:
        limits = (low / LOG_PAD, high * LOG_PAD)
        first_decade, last_decade = math.ceil(math.log10(limits[0])), math.floor(math.log10(limits[1]))
        return "log", ratio, limits, [10.0 ** exponent for exponent in range(first_decade, last_decade + 1)]
    step = 10.0 ** math.floor(math.log10(high)) / 2.0 if high > 0 else 1.0
    top = math.ceil(high / step) * step                    # the first multiple of step at or above the data
    ticks = list(np.arange(0.0, top + step / 2, step))
    return "linear", ratio, (0.0, top * 1.08), ticks       # 8 % of room to the right of the last tick


def apply_x(ax: Axes, values: Values) -> Facts:
    """Set scale, limits and ticks of the x axis from the data; return the choice for the facts file.

    Args:
        ax: Axes to format.
        values: The plotted values of one predictor, shape (n_points,).

    Returns:
        The choice of x_scale and the range of the data, under the keys scale, max_over_min, xlim, xticks,
        data_min and data_max.
    """
    scale, ratio, limits, ticks = x_scale(values)
    if scale == "log":
        ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.minorticks_off()
    return {"scale": scale, "max_over_min": ratio, "xlim": list(limits), "xticks": ticks,
            "data_min": float(np.min(values)), "data_max": float(np.max(values))}


# ---- Points and legends ----

def scatter_points(ax: Axes, d: pd.DataFrame, xcol: str, areas: dict[int, float]) -> None:
    """One dot per fitted model: color and shape by model, area by training size (large sizes drawn first).

    Args:
        ax: Axes to draw in.
        d: Points table; the heights come from its column y_plot.
        xcol: Column of d on the x axis.
        areas: Marker area (pt^2) per training size, from size_areas.
    """
    # Large dots go first so that the small ones end up on top of them and stay visible.
    for size in sorted(areas, reverse=True):
        for model in models_in(d):
            rows = d[(d["size"] == size) & (d["model"] == model)]
            ax.scatter(rows[xcol], rows["y_plot"], s=areas[size], marker=MARKERS[model], color=COLORS[model],
                       edgecolors="white", linewidths=0.5, zorder=3)


def model_handles(d: pd.DataFrame, counts: dict[str, int] | None = None) -> tuple[list[Line2D], list[str]]:
    """Marker-only legend handles; labels optionally carry the number of points at exactly 0 %.

    Args:
        d: Points table (only to know which models are present).
        counts: Points at exactly 0 % per model, from zero_counts; None for plain model names.

    Returns:
        (handles, labels), one entry per model in the paper's order.
    """
    handles, labels = [], []
    for model in models_in(d):
        handles.append(Line2D([], [], ls="", marker=MARKERS[model], color=COLORS[model], ms=6, mec="white",
                              mew=0.5))
        labels.append(LABELS[model] if counts is None else f"{LABELS[model]} ({counts[model]})")
    return handles, labels


def color_legend_text(leg: Legend, d: pd.DataFrame) -> None:
    """Write each model name in its own color.

    Args:
        leg: A legend built from model_handles(d), so that its texts are in the paper's order.
        d: Points table.
    """
    for text, model in zip(leg.get_texts(), models_in(d)):
        text.set_color(COLORS[model])


def size_handles(areas: dict[int, float]) -> tuple[list[Line2D], list[str]]:
    """Gray dots of the marker areas, one per training size.

    Args:
        areas: Marker area (pt^2) per training size, from size_areas.

    Returns:
        (handles, labels); a Line2D marker is sized by its diameter, hence the square root of the area.
    """
    handles = [Line2D([], [], ls="", marker="o", color="#8A8A8A", ms=math.sqrt(area), mec="white", mew=0.5)
               for area in areas.values()]
    return handles, [str(size) for size in areas]


# ---- Saving ----

def edge_gaps_pt(fig: Figure) -> dict[str, float]:
    """Gap (pt) between everything drawn and each edge of the canvas; negative means cut off.

    Returns:
        The gaps under the keys left, bottom, right and top.
    """
    content_box = fig.get_tightbbox(fig.canvas.get_renderer())          # inches
    width_in, height_in = fig.get_size_inches()
    return {"left": PT_PER_INCH * content_box.x0, "bottom": PT_PER_INCH * content_box.y0,
            "right": PT_PER_INCH * (width_in - content_box.x1), "top": PT_PER_INCH * (height_in - content_box.y1)}


def save(fig: Figure, out: Path, stem: str) -> None:
    """Check the edge gaps, then write a vector PDF and a 150 dpi PNG preview, both without time stamps.

    Side effects: stores the gaps in EDGE_GAPS_PT[stem], writes <out>/<stem>.pdf and <out>/<stem>.png, and
    closes the figure, also when the check fails.

    Args:
        fig: The finished figure.
        out: Existing output folder.
        stem: File name without extension.

    Raises:
        ValueError: If the drawn content comes within MIN_EDGE_PT of an edge of the canvas; no file is written.
    """
    gaps = edge_gaps_pt(fig)
    EDGE_GAPS_PT[stem] = gaps
    if min(gaps.values()) < MIN_EDGE_PT:
        plt.close(fig)
        raise ValueError(f"{stem}: content within {MIN_EDGE_PT} pt of the canvas edge: "
                         + ", ".join(f"{side} {gap:.1f} pt" for side, gap in gaps.items()))
    fig.savefig(out / f"{stem}.pdf", metadata=PDF_META)
    fig.savefig(out / f"{stem}.png", dpi=PNG_DPI, metadata=PNG_META)
    plt.close(fig)


# ---- F1 and F2: success against a predictor ----

def fig_relation(d: pd.DataFrame, out: Path) -> Facts:
    """F1: success against test MSE, one dot per fitted model.

    Args:
        d: Points table.
        out: Output folder; I write fig_relation.pdf and fig_relation.png there.

    Returns:
        The fig_relation block of the facts file: counts of points, the x axis chosen, limits and marker areas.
    """
    areas, zeros = size_areas(d), zero_counts(d)
    fig = plt.figure(figsize=(5.5, 3.1))
    ax = fig.add_axes([0.18, 0.17, 0.48, 0.78])
    scatter_points(ax, d, "test_mse", areas)
    x_facts = apply_x(ax, d["test_mse"])
    success_axis_with_band(ax)
    ax.set_xlabel("Test torque MSE (N$^2$m$^2$)")
    arrows(ax)
    handles, labels = model_handles(d, zeros)
    model_legend = ax.legend(handles, labels, title="Model (points at exactly 0 %)", loc="upper left",
                             bbox_to_anchor=(1.03, 1.0), handletextpad=0.3, borderaxespad=0.0, alignment="left")
    color_legend_text(model_legend, d)
    ax.add_artist(model_legend)        # the second ax.legend call below would otherwise replace this legend
    handles, labels = size_handles(areas)
    ax.legend(handles, labels, title="Training trajectories", loc="lower left", bbox_to_anchor=(1.03, 0.0), ncol=1,
              handletextpad=0.3, labelspacing=0.35, borderaxespad=0.0, alignment="left")
    save(fig, out, "fig_relation")
    return {"n_points": int(len(d)),
            "n_points_by_model": {model: int((d["model"] == model).sum()) for model in models_in(d)},
            "n_zero_success": int(sum(zeros.values())), "n_zero_by_model": zeros,
            "n_full_success": int((d["success"] == 1).sum()), "x": x_facts, "ylim_pct": list(Y_LIM_BAND),
            "zero_band_pct": list(ZERO_BAND), "jitter_seed": JITTER_SEED,
            "marker_area_pt2_by_size": {str(size): area for size, area in areas.items()}}


def fig_rivals(d: pd.DataFrame, out: Path) -> Facts:
    """F2: success against the two near-upright predictors, same coding as F1.

    Args:
        d: Points table.
        out: Output folder; I write fig_rivals.pdf and fig_rivals.png there.

    Returns:
        The fig_rivals block of the facts file: per panel the x axis chosen and the number of plotted points,
        then the number of points at exactly 0 %, the limits and the rule for the log axis.
    """
    areas = size_areas(d)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.2), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.17, top=0.74, wspace=0.14)
    panels = {}
    for ax, column, xlabel in ((axes[0], "gain_error", "Near-upright gain error (relative)"),
                               (axes[1], "near_mse", "Near-upright torque MSE (N$^2$m$^2$)")):
        scatter_points(ax, d, column, areas)
        x_facts = apply_x(ax, d[column])
        success_axis_with_band(ax, label=ax is axes[0])
        ax.set_xlabel(xlabel)
        arrows(ax)
        panels[column] = dict(x_facts, n_points=int(d[column].notna().sum()))
    handles, labels = model_handles(d)
    model_legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=3,
                              handletextpad=0.3, columnspacing=1.2)
    color_legend_text(model_legend, d)
    handles, labels = size_handles(areas)
    fig.legend(handles, labels, title="Training trajectories:", loc="upper center", bbox_to_anchor=(0.55, 0.875),
               ncol=len(labels), handletextpad=0.2, columnspacing=0.9)
    save(fig, out, "fig_rivals")
    return {"panels": panels, "n_zero_success": int((d["success"] == 0).sum()), "ylim_pct": list(Y_LIM_BAND),
            "zero_band_pct": list(ZERO_BAND), "jitter_seed": JITTER_SEED, "scale_rule":
            f"log axis when max/min of the plotted values exceeds {LOG_RATIO:g}, else linear"}


# ---- F3 and F4: single training sets, one panel per model ----

def strip(ax: Axes, centre: float, values: Values, color: str, spread: float = 0.3) -> float:
    """Dots of single training sets side by side around centre (log-2 x), sorted by value; mean as a bar.

    Args:
        ax: Axes with a log-2 x axis.
        centre: x position of the middle of the strip.
        values: One value per training set (success in %), shape (n_sets,).
        color: Color of the dots.
        spread: Half width of the row of dots, in octaves (powers of two) of x; the bar reaches 0.2 further.

    Returns:
        The mean of the values.
    """
    sorted_values = np.sort(np.asarray(values, dtype=float))                   # (n_sets,)
    n_sets = len(sorted_values)
    offsets = np.linspace(-spread, spread, n_sets) if n_sets > 1 else np.zeros(1)      # (n_sets,), octaves
    bar_half_width = spread + 0.2
    mean = sorted_values.mean()
    ax.plot([centre * 2.0 ** -bar_half_width, centre * 2.0 ** bar_half_width], [mean] * 2, color=DARK, lw=1.6,
            zorder=3, solid_capstyle="butt")
    ax.scatter(centre * 2.0 ** offsets, sorted_values, s=14, color=color, edgecolors="white", linewidths=0.3,
               zorder=4, clip_on=False)
    return float(mean)


def _strip_panel(ax: Axes, model_rows: pd.DataFrame, centres: Sequence[float], column_of: ColumnOf,
                 color: str) -> tuple[dict[str, int], dict[str, float], dict[str, list[float]]]:
    """Draw the strips of one model, one per centre, and collect what a caption says about them.

    Args:
        ax: Panel of the model.
        model_rows: The rows of the points table that belong to the model.
        centres: x positions of the strips.
        column_of: Picks the success values (0..1) of one strip from model_rows.
        color: Color of the dots.

    Returns:
        (zeros, means, ranges), each keyed by f"{centre:g}": the number of values at exactly 0, the mean (%)
        and [min, max] (%).
    """
    zeros, means, ranges = {}, {}, {}
    for centre in centres:
        values_pct = 100.0 * column_of(model_rows, centre).to_numpy()          # (n_sets,)
        centre_key = f"{centre:g}"
        means[centre_key] = strip(ax, centre, values_pct, color)
        zeros[centre_key] = int((values_pct == 0).sum())
        ranges[centre_key] = [float(values_pct.min()), float(values_pct.max())]
    return zeros, means, ranges


def _draw_strip_key(key_ax: Axes, key_lines: Sequence[str]) -> None:
    """Explain dot and bar in an empty panel: a sample dot, a sample bar, and an optional note below them."""
    key_ax.plot([0.02, 0.14], [0.42, 0.42], color=DARK, lw=1.6, transform=key_ax.transAxes, clip_on=False)
    key_ax.scatter([0.08], [0.62], s=14, color=GRAY, transform=key_ax.transAxes, clip_on=False)
    for y, text in zip((0.62, 0.42), key_lines[:2]):
        key_ax.text(0.2, y, text, transform=key_ax.transAxes, va="center", fontsize=8, color=INK)
    if len(key_lines) > 2:
        key_ax.text(0.02, 0.16, key_lines[2], transform=key_ax.transAxes, va="center", fontsize=8, color=INK)


def strip_grid(d: pd.DataFrame, centres: Sequence[float], column_of: ColumnOf, xlabel: str, ylabel: str,
               xticklabels: Sequence[str], key_lines: Sequence[str]) -> tuple[Figure, Facts, Facts, Facts]:
    """2 x 3 panels (one per model, the sixth holds the key); returns fig and the per-panel facts.

    Args:
        d: Points table (all sizes for F3, the largest size only for F4).
        centres: x positions of the strips of every panel, ascending (training sizes or tolerances).
        column_of: column_of(rows of one model, centre) gives the success values (0..1) of one strip.
        xlabel: Label below all panels.
        ylabel: Label left of all panels.
        xticklabels: One tick label per centre.
        key_lines: Text of the key: what a dot is, what the bar is, and optionally a third line as a note.

    Returns:
        (fig, zeros, means, ranges). The three dictionaries are keyed by model and then by f"{centre:g}":
        the number of training sets at exactly 0, the mean success (%) and [min, max] of the success (%).
        The figure is not saved yet.
    """
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.9), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.13, top=0.94, wspace=0.12, hspace=0.45)
    axes = axes.ravel()                                    # (6,), row by row
    zeros, means, ranges = {}, {}, {}
    models = models_in(d)
    for ax, model in zip(axes, models):
        zeros[model], means[model], ranges[model] = _strip_panel(ax, d[d["model"] == model], centres, column_of,
                                                                 COLORS[model])
        ax.set_xscale("log", base=2)
        ax.set_xlim(centres[0] / LOG_PAD, centres[-1] * LOG_PAD)
        ax.set_xticks(centres)
        ax.set_xticklabels(xticklabels)
        ax.minorticks_off()
        ax.set_ylim(*Y_LIM_STRIP)
        ax.set_yticks(range(0, 101, 25))
        ax.set_title(LABELS[model], color=COLORS[model], loc="left", pad=3)
        arrows(ax)
    for ax in axes[len(models):]:
        ax.axis("off")
    if len(models) < len(axes):
        _draw_strip_key(axes[-1], key_lines)
    fig.supxlabel(xlabel, fontsize=9, color=INK, y=0.01)
    fig.supylabel(ylabel, fontsize=9, color=INK, x=0.01)
    return fig, zeros, means, ranges


def fig_seeds(d: pd.DataFrame, out: Path) -> Facts:
    """F3: success per model and training size, the training sets as single dots, the mean as a bar.

    Args:
        d: Points table.
        out: Output folder; I write fig_seeds.pdf and fig_seeds.png there.

    Returns:
        The fig_seeds block of the facts file: counts, the sizes, and per model and size the number of
        training sets at exactly 0, the mean and [min, max] of the success (%).
    """
    sizes = [int(size) for size in sorted(d["size"].unique())]
    n_sets = int(d.groupby(["model", "size"]).size().max())
    fig, zeros, means, ranges = strip_grid(
        d, sizes, lambda model_rows, size: model_rows.loc[model_rows["size"] == size, "success"],
        "Training set size (trajectories)", "Success rate at 0.1 rad (%)", [str(size) for size in sizes],
        ["one training set", f"mean of the {n_sets} sets"])
    save(fig, out, "fig_seeds")
    return {"n_points": int(len(d)), "n_sets_per_model_size": n_sets, "sizes": sizes,
            "n_zero_by_model_size": zeros, "mean_success_pct_by_model_size": means,
            "min_max_success_pct_by_model_size": ranges, "ylim_pct": list(Y_LIM_STRIP)}


def fig_tolerance(d: pd.DataFrame, out: Path) -> Facts:
    """F4: success at the four angle tolerances by model, at the largest training size, single sets shown.

    Args:
        d: Points table.
        out: Output folder; I write fig_tolerance.pdf and fig_tolerance.png there.

    Returns:
        The fig_tolerance block of the facts file: the training size used, the tolerances (rad), counts, and
        per model and tolerance the number of training sets at exactly 0, the mean and [min, max] (%).
    """
    largest_size = int(d["size"].max())
    largest_rows = d[d["size"] == largest_size]
    tolerances = sorted(TOLERANCES)
    n_sets = int(largest_rows.groupby("model").size().max())
    fig, zeros, means, ranges = strip_grid(
        largest_rows, tolerances, lambda model_rows, tolerance: model_rows[TOLERANCES[tolerance]],
        "Angle tolerance of the success test (rad)", "Success rate (%)",
        [f"{tolerance:g}" for tolerance in tolerances],
        ["one training set", f"mean of the {n_sets} sets",
         f"All panels: training sets\nof {largest_size} trajectories"])
    save(fig, out, "fig_tolerance")
    return {"training_size": largest_size, "tolerances_rad": tolerances,
            "n_points_per_tolerance": int(len(largest_rows)),
            "n_sets_per_model": n_sets, "n_zero_by_model_tolerance": zeros,
            "mean_success_pct_by_model_tolerance": means, "min_max_success_pct_by_model_tolerance": ranges,
            "ylim_pct": list(Y_LIM_STRIP)}


# ---- Facts about the input ----

def input_facts(raw: bytes, d: pd.DataFrame) -> Facts:
    """Hashes of the points file as read and with Windows or Unix line endings (copies may convert them).

    Args:
        raw: The points file as bytes, from load.
        d: Points table.

    Returns:
        The input block of the facts file: file name, the three SHA-256 hashes, and the number of rows, the
        models, the sizes and the number of seeds in the table.
    """
    lf_bytes = raw.replace(b"\r\n", b"\n")
    return {"file": POINTS_FILE, "sha256": hashlib.sha256(raw).hexdigest(),
            "sha256_lf": hashlib.sha256(lf_bytes).hexdigest(),
            "sha256_crlf": hashlib.sha256(lf_bytes.replace(b"\n", b"\r\n")).hexdigest(),
            "n_rows": int(len(d)), "models": models_in(d),
            "sizes": [int(size) for size in sorted(d["size"].unique())], "n_seeds": int(d["seed"].nunique())}


def relation_facts(results: str | Path, inp: Facts, d: pd.DataFrame) -> Facts | None:
    """Confirmatory block of relation.json, whether it was computed from this input, and a check of the means.

    The check: for every per-model, per-size mean of a success column that relation.json lists, I compute the
    same mean from the points table and keep the largest absolute difference.

    Args:
        results: Folder that may hold relation.json.
        inp: The input block from input_facts (for the three hashes of the points file).
        d: Points table.

    Returns:
        None if there is no relation.json. Otherwise the relation_json block of the facts file: the input hash
        that relation.json records, whether it equals one of my three hashes, whether it equals the hash of the
        bytes as read, the number of means compared, the largest absolute difference, and the confirmatory
        block copied as it is.
    """
    path = Path(results) / "relation.json"
    if not path.exists():
        return None
    relation = json.loads(path.read_text(encoding="utf-8"))
    max_abs_diff, n_compared = 0.0, 0
    for entry in relation.get("summary_by_size", []):
        is_success_mean_of_a_model = (entry.get("kind") == "model" and entry.get("variable") in TOLERANCES.values()
                                      and entry.get("mean") is not None)
        if is_success_mean_of_a_model:
            successes = d[(d["model"] == entry["name"]) & (d["size"] == entry["size"])][entry["variable"]]
            max_abs_diff = max(max_abs_diff, abs(float(successes.mean()) - float(entry["mean"])))
            n_compared += 1
    their_sha256 = relation.get("settings", {}).get("input_sha256")
    return {"input_sha256_in_relation_json": their_sha256,
            "same_input": their_sha256 in (inp["sha256"], inp["sha256_lf"], inp["sha256_crlf"]),
            "same_bytes_as_read": their_sha256 == inp["sha256"],
            "means_compared": n_compared, "max_abs_diff_of_mean_success": max_abs_diff,
            "confirmatory": relation.get("confirmatory")}


# ---- Entry point ----

def write(results: str | Path, out: str | Path) -> Facts:
    """Draw the four figures and write fig_facts.json; return the facts.

    Args:
        results: Folder with sizes_points.csv and, optionally, relation.json.
        out: Output folder; I create it if it does not exist.

    Returns:
        The content of fig_facts.json: the blocks input, fig_relation, fig_rivals, fig_seeds, fig_tolerance and
        relation_json (None without a relation.json).

    Raises:
        ValueError: From save, if a figure comes within MIN_EDGE_PT of an edge of its canvas.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, raw = load(results)
    inp = input_facts(raw, d)
    with plt.rc_context(SLIDE_RC):
        facts = {"input": inp, "fig_relation": fig_relation(d, out), "fig_rivals": fig_rivals(d, out),
                 "fig_seeds": fig_seeds(d, out), "fig_tolerance": fig_tolerance(d, out),
                 "relation_json": relation_facts(results, inp, d)}
    (out / "fig_facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    return facts


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry: draw the figures, then print the output folder and the edge gaps of each figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(HERE / "results"))
    parser.add_argument("--out", default=str(HERE / "paper"))
    args = parser.parse_args(argv)
    facts = write(args.results, args.out)
    print(f"wrote 4 figures (PDF + PNG) and fig_facts.json to {args.out} from {facts['input']['n_rows']} points")
    for stem, gaps in EDGE_GAPS_PT.items():
        print(f"{stem}: gap to the canvas edge (pt) " + ", ".join(f"{side} {gap:.1f}" for side, gap in gaps.items()))


if __name__ == "__main__":
    main()
