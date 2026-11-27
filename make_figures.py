"""Draw the four figures of the analysis from the result files of one run.

Run:  python make_figures.py [--results DIR] [--out DIR]      (defaults: results/ and paper/)
Reads <results>/sizes_points.csv and, if present, <results>/relation.json (only to copy the confirmatory
correlations into fig_facts.json and to cross-check the per-size means). Writes fig_relation, fig_rivals,
fig_seeds and fig_tolerance as vector PDF with a 150 dpi PNG preview each, and fig_facts.json with every count
and range a caption needs. Nothing is typed by hand. The vertical spread of the points at exactly 0 % uses a
fixed seed and the files carry no time stamps, so the same input gives the same files. Before saving, I measure
the gap between the drawn content and each edge of the canvas and stop if any gap is below MIN_EDGE_PT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).parent
GRAY = "#555555"
DARK = "#222222"
MODELS = ("ridge_degree1", "ridge_cv", "ridge_wide", "rf", "mlp")
LABELS = {"ridge_degree1": "Ridge, degree 1", "ridge_cv": "Ridge, CV-chosen", "ridge_wide": "Ridge, wide grid",
          "rf": "Random forest", "mlp": "MLP"}
# Slide blue, green and dark red first, then the orange of the earlier figure and the slides' gray-blue.
COLORS = {"mlp": "#2E6DB4", "rf": "#1B7A3E", "ridge_cv": "#9B0D14", "ridge_degree1": "#D9822B",
          "ridge_wide": "#5B6C8F"}
# A second cue for gray print: one marker shape per model.
MARKERS = {"mlp": "o", "rf": "s", "ridge_cv": "^", "ridge_degree1": "v", "ridge_wide": "D"}
TOLERANCES = {0.05: "success_tol005", 0.1: "success", 0.2: "success_tol020", 0.5: "success_tol050"}
JITTER_SEED = 5420
ZERO_BAND = (-17.0, -4.0)          # y range (%) in which the points at exactly 0 % are spread
Y_LIM_BAND = (-20.0, 110.0)
Y_LIM_STRIP = (-6.0, 110.0)
PDF_META = {"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None}
PNG_META = {"Software": None}
LOG_RATIO = 100.0                  # a predictor spanning more than this factor gets a log axis
MIN_EDGE_PT = 2.5                  # least gap (pt) between the drawn content and any edge of the canvas
EDGE_GAPS_PT = {}                  # gap per side of each figure saved by this process

SLIDE_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": GRAY, "axes.linewidth": 1.0, "axes.labelcolor": "#333333", "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 0, "xtick.minor.width": 0,
    "ytick.minor.size": 0, "ytick.minor.width": 0, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.title_fontsize": 8, "legend.frameon": False,
}


def load(results):
    """Points table in a fixed order, with the plotted success (%) of the 0 % points spread in ZERO_BAND."""
    raw = (Path(results) / "sizes_points.csv").read_bytes()
    d = pd.read_csv(Path(results) / "sizes_points.csv")
    order = {m: i for i, m in enumerate(MODELS)}
    d = d.assign(_m=d["model"].map(order)).sort_values(["_m", "size", "seed"]).drop(columns="_m")
    d = d.reset_index(drop=True)
    u = np.random.default_rng(JITTER_SEED).uniform(size=len(d))
    pct = 100.0 * d["success"].to_numpy()
    d["y_plot"] = np.where(pct == 0.0, ZERO_BAND[0] + 1.5 + u * (ZERO_BAND[1] - ZERO_BAND[0] - 3.0), pct)
    return d, raw


def models_in(d):
    """The models present, in the paper's order."""
    return [m for m in MODELS if m in set(d["model"])]


def size_areas(d):
    """Marker area (pt^2) per training size: larger sets, larger dots."""
    return {int(s): 10.0 + 12.0 * i for i, s in enumerate(sorted(d["size"].unique()))}


def arrows(ax):
    """Arrowheads at the ends of the left and bottom axes, as on the slides."""
    ax.plot(1, 0, ">", color=GRAY, ms=5, transform=ax.transAxes, clip_on=False)
    ax.plot(0, 1, "^", color=GRAY, ms=5, transform=ax.transAxes, clip_on=False)


def success_axis_with_band(ax, label=True):
    """y axis 0..100 % with a shaded band below 0 that holds the points at exactly 0 %."""
    ax.axhspan(*ZERO_BAND, color="#EBEBEB", lw=0, zorder=0)
    mid = 0.5 * (ZERO_BAND[0] + ZERO_BAND[1])
    ax.set_ylim(*Y_LIM_BAND)
    ax.set_yticks([mid] + list(range(0, 101, 20)))
    ax.set_yticklabels(["exactly 0"] + [str(v) for v in range(0, 101, 20)])
    if label:
        ax.set_ylabel("Success rate at 0.1 rad (%)")


def x_scale(values):
    """('log' or 'linear', max/min ratio, limits, ticks) chosen from the data."""
    v = np.asarray(values, dtype=float)
    lo, hi = float(v.min()), float(v.max())
    ratio = hi / lo if lo > 0 else math.inf
    if lo > 0 and ratio > LOG_RATIO:
        lim = (lo / 1.6, hi * 1.6)
        a, b = math.ceil(math.log10(lim[0])), math.floor(math.log10(lim[1]))
        return "log", ratio, lim, [10.0 ** k for k in range(a, b + 1)]
    step = 10.0 ** math.floor(math.log10(hi)) / 2.0 if hi > 0 else 1.0
    top = math.ceil(hi / step) * step
    ticks = list(np.arange(0.0, top + step / 2, step))
    return "linear", ratio, (0.0, top * 1.08), ticks


def apply_x(ax, values):
    """Set scale, limits and ticks of the x axis from the data; return the choice for the facts file."""
    kind, ratio, lim, ticks = x_scale(values)
    if kind == "log":
        ax.set_xscale("log")
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.minorticks_off()
    return {"scale": kind, "max_over_min": ratio, "xlim": list(lim), "xticks": ticks,
            "data_min": float(np.min(values)), "data_max": float(np.max(values))}


def scatter_points(ax, d, xcol, areas):
    """One dot per fitted model: color and shape by model, area by training size (large sizes drawn first)."""
    for size in sorted(areas, reverse=True):
        for m in models_in(d):
            s = d[(d["size"] == size) & (d["model"] == m)]
            ax.scatter(s[xcol], s["y_plot"], s=areas[size], marker=MARKERS[m], color=COLORS[m],
                       edgecolors="white", linewidths=0.5, zorder=3)


def model_handles(d, counts=None):
    """Marker-only legend handles; labels optionally carry the number of points at exactly 0 %."""
    hs, ls = [], []
    for m in models_in(d):
        hs.append(Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], ms=6, mec="white", mew=0.5))
        ls.append(LABELS[m] if counts is None else f"{LABELS[m]} ({counts[m]})")
    return hs, ls


def color_legend_text(leg, d):
    """Write each model name in its own color."""
    for t, m in zip(leg.get_texts(), models_in(d)):
        t.set_color(COLORS[m])


def size_handles(areas):
    """Gray dots of the marker areas, one per training size."""
    hs = [Line2D([], [], ls="", marker="o", color="#8A8A8A", ms=math.sqrt(a), mec="white", mew=0.5)
          for a in areas.values()]
    return hs, [str(s) for s in areas]


def edge_gaps_pt(fig):
    """Gap (pt) between everything drawn and each edge of the canvas; negative means cut off."""
    bb = fig.get_tightbbox(fig.canvas.get_renderer())          # inches
    w, h = fig.get_size_inches()
    return {"left": 72.0 * bb.x0, "bottom": 72.0 * bb.y0, "right": 72.0 * (w - bb.x1), "top": 72.0 * (h - bb.y1)}


def save(fig, out, stem):
    """Check the edge gaps, then write a vector PDF and a 150 dpi PNG preview, both without time stamps."""
    gaps = edge_gaps_pt(fig)
    EDGE_GAPS_PT[stem] = gaps
    if min(gaps.values()) < MIN_EDGE_PT:
        plt.close(fig)
        raise ValueError(f"{stem}: content within {MIN_EDGE_PT} pt of the canvas edge: "
                         + ", ".join(f"{k} {v:.1f} pt" for k, v in gaps.items()))
    fig.savefig(out / f"{stem}.pdf", metadata=PDF_META)
    fig.savefig(out / f"{stem}.png", dpi=150, metadata=PNG_META)
    plt.close(fig)


def zero_counts(d, col="success"):
    """Points at exactly 0 per model."""
    return {m: int((d.loc[d["model"] == m, col] == 0).sum()) for m in models_in(d)}


def fig_relation(d, out):
    """F1: success against test MSE, one dot per fitted model."""
    areas, zeros = size_areas(d), zero_counts(d)
    fig = plt.figure(figsize=(5.5, 3.1))
    ax = fig.add_axes([0.18, 0.17, 0.48, 0.78])
    scatter_points(ax, d, "test_mse", areas)
    xinfo = apply_x(ax, d["test_mse"])
    success_axis_with_band(ax)
    ax.set_xlabel("Test torque MSE (N$^2$m$^2$)")
    arrows(ax)
    hs, ls = model_handles(d, zeros)
    leg = ax.legend(hs, ls, title="Model (points at exactly 0 %)", loc="upper left", bbox_to_anchor=(1.03, 1.0),
                    handletextpad=0.3, borderaxespad=0.0, alignment="left")
    color_legend_text(leg, d)
    ax.add_artist(leg)
    hs, ls = size_handles(areas)
    ax.legend(hs, ls, title="Training trajectories", loc="lower left", bbox_to_anchor=(1.03, 0.0), ncol=1,
              handletextpad=0.3, labelspacing=0.35, borderaxespad=0.0, alignment="left")
    save(fig, out, "fig_relation")
    return {"n_points": int(len(d)), "n_points_by_model": {m: int((d["model"] == m).sum()) for m in models_in(d)},
            "n_zero_success": int(sum(zeros.values())), "n_zero_by_model": zeros,
            "n_full_success": int((d["success"] == 1).sum()), "x": xinfo, "ylim_pct": list(Y_LIM_BAND),
            "zero_band_pct": list(ZERO_BAND), "jitter_seed": JITTER_SEED,
            "marker_area_pt2_by_size": {str(k): v for k, v in areas.items()}}


def fig_rivals(d, out):
    """F2: success against the two near-upright predictors, same coding as F1."""
    areas = size_areas(d)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.2), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.17, top=0.74, wspace=0.14)
    panels = {}
    for ax, col, xl in ((axes[0], "gain_error", "Near-upright gain error (relative)"),
                        (axes[1], "near_mse", "Near-upright torque MSE (N$^2$m$^2$)")):
        scatter_points(ax, d, col, areas)
        info = apply_x(ax, d[col])
        success_axis_with_band(ax, label=ax is axes[0])
        ax.set_xlabel(xl)
        arrows(ax)
        panels[col] = dict(info, n_points=int(d[col].notna().sum()))
    hs, ls = model_handles(d)
    leg = fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=3, handletextpad=0.3,
                     columnspacing=1.2)
    color_legend_text(leg, d)
    hs, ls = size_handles(areas)
    fig.legend(hs, ls, title="Training trajectories:", loc="upper center", bbox_to_anchor=(0.55, 0.875),
               ncol=len(ls), handletextpad=0.2, columnspacing=0.9)
    save(fig, out, "fig_rivals")
    return {"panels": panels, "n_zero_success": int((d["success"] == 0).sum()), "ylim_pct": list(Y_LIM_BAND),
            "zero_band_pct": list(ZERO_BAND), "jitter_seed": JITTER_SEED, "scale_rule":
            f"log axis when max/min of the plotted values exceeds {LOG_RATIO:g}, else linear"}


def strip(ax, centre, values, color, spread=0.3):
    """Dots of single training sets side by side around centre (log-2 x), sorted by value; mean as a bar."""
    v = np.sort(np.asarray(values, dtype=float))
    off = np.linspace(-spread, spread, len(v)) if len(v) > 1 else np.zeros(1)
    w = spread + 0.2
    ax.plot([centre * 2.0 ** -w, centre * 2.0 ** w], [v.mean()] * 2, color=DARK, lw=1.6, zorder=3,
            solid_capstyle="butt")
    ax.scatter(centre * 2.0 ** off, v, s=14, color=color, edgecolors="white", linewidths=0.3, zorder=4,
               clip_on=False)
    return float(v.mean())


def strip_grid(d, centres, column_of, xlabel, ylabel, xticklabels, key_lines):
    """2 x 3 panels (one per model, the sixth holds the key); returns fig and the per-panel facts."""
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.9), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.13, top=0.94, wspace=0.12, hspace=0.45)
    axes = axes.ravel()
    zeros, means, ranges = {}, {}, {}
    ms = models_in(d)
    for ax, m in zip(axes, ms):
        zeros[m], means[m], ranges[m] = {}, {}, {}
        for c in centres:
            vals = 100.0 * column_of(d[d["model"] == m], c).to_numpy()
            key = f"{c:g}"
            means[m][key] = strip(ax, c, vals, COLORS[m])
            zeros[m][key] = int((vals == 0).sum())
            ranges[m][key] = [float(vals.min()), float(vals.max())]
        ax.set_xscale("log", base=2)
        ax.set_xlim(centres[0] / 1.6, centres[-1] * 1.6)
        ax.set_xticks(centres)
        ax.set_xticklabels(xticklabels)
        ax.minorticks_off()
        ax.set_ylim(*Y_LIM_STRIP)
        ax.set_yticks(range(0, 101, 25))
        ax.set_title(LABELS[m], color=COLORS[m], loc="left", pad=3)
        arrows(ax)
    for ax in axes[len(ms):]:
        ax.axis("off")
    if len(ms) < len(axes):
        key = axes[-1]
        key.plot([0.02, 0.14], [0.42, 0.42], color=DARK, lw=1.6, transform=key.transAxes, clip_on=False)
        key.scatter([0.08], [0.62], s=14, color=GRAY, transform=key.transAxes, clip_on=False)
        for y, text in zip((0.62, 0.42), key_lines[:2]):
            key.text(0.2, y, text, transform=key.transAxes, va="center", fontsize=8, color="#333333")
        if len(key_lines) > 2:
            key.text(0.02, 0.16, key_lines[2], transform=key.transAxes, va="center", fontsize=8, color="#333333")
    fig.supxlabel(xlabel, fontsize=9, color="#333333", y=0.01)
    fig.supylabel(ylabel, fontsize=9, color="#333333", x=0.01)
    return fig, zeros, means, ranges


def fig_seeds(d, out):
    """F3: success per model and training size, the training sets as single dots, the mean as a bar."""
    sizes = [int(s) for s in sorted(d["size"].unique())]
    n_sets = int(d.groupby(["model", "size"]).size().max())
    fig, zeros, means, ranges = strip_grid(
        d, sizes, lambda s, c: s.loc[s["size"] == c, "success"], "Training set size (trajectories)",
        "Success rate at 0.1 rad (%)", [str(s) for s in sizes],
        ["one training set", f"mean of the {n_sets} sets"])
    save(fig, out, "fig_seeds")
    return {"n_points": int(len(d)), "n_sets_per_model_size": n_sets, "sizes": sizes,
            "n_zero_by_model_size": zeros, "mean_success_pct_by_model_size": means,
            "min_max_success_pct_by_model_size": ranges, "ylim_pct": list(Y_LIM_STRIP)}


def fig_tolerance(d, out):
    """F4: success at the four angle tolerances by model, at the largest training size, single sets shown."""
    size = int(d["size"].max())
    sub = d[d["size"] == size]
    tols = sorted(TOLERANCES)
    n_sets = int(sub.groupby("model").size().max())
    fig, zeros, means, ranges = strip_grid(
        sub, tols, lambda s, c: s[TOLERANCES[c]], "Angle tolerance of the success test (rad)",
        "Success rate (%)", [f"{t:g}" for t in tols],
        ["one training set", f"mean of the {n_sets} sets", f"All panels: training sets\nof {size} trajectories"])
    save(fig, out, "fig_tolerance")
    return {"training_size": size, "tolerances_rad": tols, "n_points_per_tolerance": int(len(sub)),
            "n_sets_per_model": n_sets, "n_zero_by_model_tolerance": zeros,
            "mean_success_pct_by_model_tolerance": means, "min_max_success_pct_by_model_tolerance": ranges,
            "ylim_pct": list(Y_LIM_STRIP)}


def input_facts(raw, d):
    """Hashes of the points file as read and with Windows or Unix line endings (copies may convert them)."""
    unix = raw.replace(b"\r\n", b"\n")
    return {"file": "sizes_points.csv", "sha256": hashlib.sha256(raw).hexdigest(),
            "sha256_lf": hashlib.sha256(unix).hexdigest(),
            "sha256_crlf": hashlib.sha256(unix.replace(b"\n", b"\r\n")).hexdigest(),
            "n_rows": int(len(d)), "models": models_in(d), "sizes": [int(s) for s in sorted(d["size"].unique())],
            "n_seeds": int(d["seed"].nunique())}


def relation_facts(results, inp, d):
    """Confirmatory block of relation.json, whether it was computed from this input, and a check of the means."""
    p = Path(results) / "relation.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    worst, n = 0.0, 0
    for e in j.get("summary_by_size", []):
        if e.get("kind") == "model" and e.get("variable") in TOLERANCES.values() and e.get("mean") is not None:
            s = d[(d["model"] == e["name"]) & (d["size"] == e["size"])][e["variable"]]
            worst = max(worst, abs(float(s.mean()) - float(e["mean"])))
            n += 1
    their = j.get("settings", {}).get("input_sha256")
    return {"input_sha256_in_relation_json": their,
            "same_input": their in (inp["sha256"], inp["sha256_lf"], inp["sha256_crlf"]),
            "same_bytes_as_read": their == inp["sha256"],
            "means_compared": n, "max_abs_diff_of_mean_success": worst,
            "confirmatory": j.get("confirmatory")}


def write(results, out):
    """Draw the four figures and write fig_facts.json; return the facts."""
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


def main(argv=None):
    """Command line entry."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "paper"))
    a = ap.parse_args(argv)
    facts = write(a.results, a.out)
    print(f"wrote 4 figures (PDF + PNG) and fig_facts.json to {a.out} from {facts['input']['n_rows']} points")
    for stem, gaps in EDGE_GAPS_PT.items():
        print(f"{stem}: gap to the canvas edge (pt) " + ", ".join(f"{k} {v:.1f}" for k, v in gaps.items()))


if __name__ == "__main__":
    main()
