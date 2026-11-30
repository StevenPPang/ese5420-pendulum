"""Write paper/numbers.tex and paper/fig_prelim.pdf from the results files of one comparison run.

Run:  python make_paper_numbers.py [--results results] [--paper paper] [--mse-style sig|decimals]
Every macro value comes from <results>/compare.json and results/check_gym.json; nothing is typed by hand.
MSE format: --mse-style sig (default) gives every MSE value and every MSE difference 4 significant figures of its
own value; a standard error gets the same number of decimal places as its mean, so "mean +/- SE" lines up.
--mse-style decimals gives the earlier reading, 4 decimal places for all of them. The other reading is written as a
comment at the end of numbers.tex wherever the two differ.

Input:  <results>/compare.json (written by run_compare.py) and results/check_gym.json (written by check_gym.py;
        without it the two simulator macros stay undefined).
Output: <paper>/numbers.tex (one \\newcommand per macro of the numbers interface) and <paper>/fig_prelim.pdf;
        one line on the terminal that names both files. run_compare.py calls write() at the end of its run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed; must run before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent

# ---- The numbers interface: macro names ----
# Method key in compare.json -> the suffix of its macros (\mseRidgeOne, \succRF, ...).
KEYS = {"ridge_degree1": "RidgeOne", "ridge_cv": "RidgeCV", "rf": "RF", "mlp": "MLP"}
LABELS = {"ridge_degree1": "Ridge, degree 1", "ridge_cv": "Ridge, CV-chosen", "rf": "Random forest",
          "mlp": "MLP, two hidden layers"}
# One color per method (the blue, green and dark red of the lecture slides, plus orange).
STYLE = {"ridge_degree1": "#D9822B", "ridge_cv": "#9B0D14", "rf": "#1B7A3E", "mlp": "#2E6DB4"}
PER_METHOD = ("mse", "mseSE", "mseLo", "mseHi", "succ", "succSE", "succLo", "succHi", "cv", "cvmse")
DIFF = ("dmse", "dmseLo", "dmseHi", "dsucc", "dsuccLo", "dsuccHi")  # method minus CV-chosen ridge
DIFF_KEYS = ("RF", "MLP", "RidgeOne")
OTHER = ("succUB", "nTrainTraj", "nSeeds", "nTestTraj", "nTestStarts", "nPairs", "nTestPairs", "masterSeed",
         "gainExpertTheta", "gainExpertOmega", "gainRidgeOne", "gainRidgeCV", "clipPct", "clipLo", "clipHi",
         "acceptPct", "simStepErr", "simRunErr", "runtimeMin")
MSE_STYLES = ("sig", "decimals")
SIG = 4  # significant figures of an MSE value in the 'sig' style

# ---- Figure style ----
_AXIS_GRAY = "#555555"
_SLIDE_RC = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
             "axes.edgecolor": _AXIS_GRAY, "axes.linewidth": 1.0, "axes.labelcolor": "#333333",
             "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
             "xtick.color": _AXIS_GRAY, "ytick.color": _AXIS_GRAY, "xtick.direction": "out",
             "ytick.direction": "out", "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 0,
             "xtick.minor.width": 0}
# Where each name goes: anchor ("point" or the right end of the MSE bar), offset in points, alignment.
_LABEL_PLACE = {"ridge_degree1": ("point", (0, 22), "center"), "ridge_cv": ("point", (-7, 9), "right"),
                "rf": ("bar", (8, 0), "left"), "mlp": ("bar", (8, 0), "left")}


def interface_macros() -> list[str]:
    """Every macro name of the numbers interface, in order."""
    names = [prefix + key for key in KEYS.values() for prefix in PER_METHOD]
    names += [prefix + key for key in DIFF_KEYS for prefix in DIFF]
    return names + list(OTHER)


# ---- Number formats ----
def fixed(x: float, d: int) -> str:
    """x with d decimals; never '-0.0'."""
    text = f"{x:.{d}f}"
    return text.lstrip("-") if float(text) == 0 else text


def sig_decimals(x: float, n: int = SIG) -> int:
    """Decimals that give x n significant figures (at least 0)."""
    if x == 0 or not math.isfinite(x):
        return n
    decimals = max(0, n - 1 - math.floor(math.log10(abs(x))))
    # Rounding can carry into the next power of ten (0.099996 -> 0.10000): one decimal fewer keeps n figures.
    if decimals > 0 and abs(float(f"{x:.{decimals}f}")) >= 10.0 ** (n - decimals):
        decimals -= 1
    return decimals


def mse_decimals(x: float, style: str) -> int:
    """Decimals for an MSE value: 4 significant figures ('sig') or 4 places ('decimals')."""
    return 4 if style == "decimals" else sig_decimals(x)


def mse_text(x: float, style: str) -> str:
    """An MSE value or MSE difference in the chosen style, rounded on its own value."""
    return fixed(x, mse_decimals(x, style))


def sci(x: float) -> str:
    """Two significant figures in plain e-notation, e.g. 1.2e-8."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def setting_text(method: str, s: dict[str, Any]) -> str:
    """One chosen setting as paper text.

    Args:
        method: Method key of compare.json ("ridge_degree1", "ridge_cv", "rf" or "mlp").
        s: The setting chosen by cross-validation for one seed, as stored in compare.json.
    """
    if method.startswith("ridge"):
        return f"degree {s['degree']}, $\\alpha={s['alpha']:g}$"
    if method == "rf":
        depth = "no depth limit" if s["max_depth"] is None else f"max depth {s['max_depth']}"
        return f"{depth}, min leaf size {s['min_samples_leaf']}"
    return f"two layers of {s['width']}, $\\alpha={s['alpha']:g}$, learning rate {s['learning_rate_init']:g}"


def cv_text(method: str, settings: list[dict[str, Any]]) -> str:
    """Most frequent chosen setting with its count over seeds, and the others if seeds differ."""
    counts = Counter(setting_text(method, s) for s in settings).most_common()
    n_seeds = len(settings)
    top_text, top_count = counts[0]
    if top_count == n_seeds:
        return f"{top_text} ({top_count} of {n_seeds} seeds)"
    others = "; ".join(f"{text} ({count})" for text, count in counts[1:])
    return f"{top_text} ({top_count} of {n_seeds} seeds; others: {others})"


# ---- Macro values ----
def _add_method_macros(macros: dict[str, str], summary: dict[str, Any], mse_style: str) -> None:
    """Add the PER_METHOD macros of every method that is in `summary` (mean, SE, interval, chosen setting)."""
    for method, key in KEYS.items():
        if method not in summary:
            continue
        stats = summary[method]
        macros["mse" + key] = mse_text(stats["test_mse_mean"], mse_style)
        # Standard error: same decimal places as its mean, so the two line up in "mean +/- SE".
        macros["mseSE" + key] = fixed(stats["test_mse_se_over_seeds"], mse_decimals(stats["test_mse_mean"], mse_style))
        macros["mseLo" + key], macros["mseHi" + key] = (mse_text(x, mse_style) for x in stats["test_mse_boot95"])
        macros["succ" + key] = fixed(100 * stats["success_mean"], 1)
        macros["succSE" + key] = fixed(100 * stats["success_se_over_seeds"], 1)
        macros["succLo" + key], macros["succHi" + key] = (fixed(100 * x, 1) for x in stats["success_boot95"])
        macros["cv" + key] = cv_text(method, stats["settings_chosen"])
        macros["cvmse" + key] = mse_text(stats["cv_mse_chosen_mean"], mse_style)


def _add_difference_macros(macros: dict[str, str], differences: dict[str, Any], mse_style: str) -> None:
    """Add the DIFF macros (method minus CV-chosen ridge, paired over seeds) of every method in `differences`."""
    for method, key in KEYS.items():
        if key not in DIFF_KEYS or method not in differences:
            continue
        paired = differences[method]
        macros["dmse" + key] = mse_text(paired["test_mse_diff_mean"], mse_style)
        macros["dmseLo" + key], macros["dmseHi" + key] = (mse_text(x, mse_style)
                                                          for x in paired["test_mse_paired_boot95"])
        macros["dsucc" + key] = fixed(100 * paired["success_diff_mean"], 1)
        macros["dsuccLo" + key], macros["dsuccHi" + key] = (fixed(100 * x, 1)
                                                            for x in paired["success_paired_boot95"])


def _add_run_macros(macros: dict[str, str], res: dict[str, Any], gym: dict[str, Any] | None) -> None:
    """Add the OTHER macros: design sizes, gains, clipping, expert acceptance, simulator check and run time."""
    summary, settings = res["summary"], res["settings"]
    n_starts = settings["n_test_starts"]
    # Upper 95% bound of a success rate when all n_starts test starts failed, in percent.
    macros["succUB"] = fixed(100 * (1 - 0.05 ** (1 / n_starts)), 1)
    macros["nTrainTraj"] = f"{settings['n_train_traj']:,}"
    macros["nSeeds"] = f"{settings['n_seeds']:,}"
    macros["nTestTraj"] = f"{settings['n_test_traj']:,}"
    macros["nTestStarts"] = f"{n_starts:,}"
    macros["nPairs"] = f"{settings['n_train_pairs']:,}"
    macros["nTestPairs"] = f"{settings['n_test_pairs']:,}"
    macros["masterSeed"] = str(settings["master_seed"])
    macros["gainExpertTheta"] = fixed(res["expert_gain"]["theta"], 2)
    macros["gainExpertOmega"] = fixed(res["expert_gain"]["omega"], 2)
    for method in ("ridge_degree1", "ridge_cv"):
        if method in summary:
            macros["gain" + KEYS[method]] = fixed(summary[method]["gain_theta_mean"], 2)
    diagnostics = res["diagnostics"]
    macros["clipPct"] = fixed(100 * diagnostics["frac_train_clipped_mean"], 1)
    macros["clipLo"], macros["clipHi"] = (fixed(100 * x, 1) for x in diagnostics["frac_train_clipped_range"])
    acceptance = res["expert_acceptance"]
    macros["acceptPct"] = fixed(100 * acceptance["train_accepted"] / acceptance["train_draws"], 1)
    if gym is not None:
        macros["simStepErr"] = sci(gym["gym_one_step_max_abs_diff"])
        macros["simRunErr"] = sci(gym["gym_outcome_agreement"]["whole_run_max_state_diff_max"])
    macros["runtimeMin"] = fixed(res["runtime_s"] / 60, 1)


def build_macros(res: dict[str, Any], gym: dict[str, Any] | None,
                 mse_style: str = "sig") -> tuple[dict[str, str], list[str]]:
    """Macro name -> value text, plus the list of interface macros that could not be defined.

    Args:
        res: The content of compare.json.
        gym: The content of check_gym.json, or None when that file does not exist.
        mse_style: "sig" or "decimals" (see the header).

    Returns:
        (macros, missing). `macros` holds the values in the order per method, differences, rest of the run;
        `missing` lists the names of interface_macros() that this run cannot define (a method that was not run,
        or no check_gym.json).
    """
    macros: dict[str, str] = {}
    _add_method_macros(macros, res["summary"], mse_style)
    _add_difference_macros(macros, res["differences_vs_ridge_cv"], mse_style)
    _add_run_macros(macros, res, gym)
    missing = [name for name in interface_macros() if name not in macros]
    return macros, missing


# ---- Figure ----
def figure(res: dict[str, Any], path: Path | str) -> None:
    """Test torque MSE (log x) against closed-loop success, one point per method, 95% bootstrap bars.
    Drawn in the style of the course lecture slides: open axes (left and bottom only) ending in arrowheads,
    gray axes and tick labels, no grid, filled markers on thick capped error bars, and each method named
    next to its point instead of in a legend.

    Args:
        res: The content of compare.json.
        path: Where the PDF is written.
    """
    summary = res["summary"]
    with plt.rc_context(_SLIDE_RC):
        fig, ax = plt.subplots(figsize=(4.2, 2.9))
        for method in KEYS:
            if method not in summary:
                continue
            stats = summary[method]
            mse, success_pct = stats["test_mse_mean"], 100 * stats["success_mean"]
            (mse_lo, mse_hi), (success_lo, success_hi) = stats["test_mse_boot95"], stats["success_boot95"]
            color = STYLE[method]
            # Bar lengths are clamped at 0: matplotlib does not accept a negative one.
            ax.errorbar(mse, success_pct, xerr=[[max(0.0, mse - mse_lo)], [max(0.0, mse_hi - mse)]],
                        yerr=[[max(0.0, success_pct - 100 * success_lo)], [max(0.0, 100 * success_hi - success_pct)]],
                        fmt="o", color=color, ms=6, elinewidth=2.0, capsize=5, capthick=2.0, zorder=3)
            anchor, (dx, dy), align = _LABEL_PLACE[method]
            ax.annotate(LABELS[method], (max(mse, mse_hi) if anchor == "bar" else mse, success_pct),
                        xytext=(dx, dy), textcoords="offset points", ha=align, va="center", color=color,
                        fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 2)
        ax.set_ylim(-5, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.set_xlabel("Test torque MSE (N$^2$m$^2$)")
        ax.set_ylabel("Closed-loop success rate (%)")
        # Arrowheads at the ends of the two axes, as on the slides.
        ax.plot(1, 0, ">", color=_AXIS_GRAY, ms=5, transform=ax.transAxes, clip_on=False)
        ax.plot(0, 1, "^", color=_AXIS_GRAY, ms=5, transform=ax.transAxes, clip_on=False)
        fig.tight_layout()
        # No Creator and Producer entries, so the file does not record the matplotlib version.
        fig.savefig(path, metadata={"Creator": None, "Producer": None})
        plt.close(fig)


# ---- Writing ----
def write(results_dir: Path | str, paper_dir: Path | str, check_gym_path: Path | str,
          mse_style: str = "sig") -> list[str]:
    """Write numbers.tex and fig_prelim.pdf; return the list of interface macros left undefined.

    Args:
        results_dir: Folder with compare.json.
        paper_dir: Folder for numbers.tex and fig_prelim.pdf; created if missing.
        check_gym_path: check_gym.json; if the file does not exist, \\simStepErr and \\simRunErr stay undefined.
        mse_style: "sig" or "decimals" (see the header).

    Returns:
        The names of interface_macros() that this run could not define.

    Side effects: writes the two files and prints one line that names them.
    """
    results_dir, paper_dir, check_gym_path = Path(results_dir), Path(paper_dir), Path(check_gym_path)
    raw = (results_dir / "compare.json").read_bytes()
    res = json.loads(raw)
    gym = json.loads(check_gym_path.read_text()) if check_gym_path.exists() else None
    macros, missing = build_macros(res, gym, mse_style)
    other_reading, _ = build_macros(res, gym, "decimals" if mse_style == "sig" else "sig")
    lines = ["% Generated by make_paper_numbers.py; do not edit by hand.",
             f"% Source: {results_dir.name}/compare.json (sha256 {hashlib.sha256(raw).hexdigest()[:16]}), run started "
             f"{res['settings'].get('started', 'unknown')}; MSE style: {mse_style}."]
    if res["settings"].get("quick"):
        lines.append("% QUICK RUN with reduced sizes: checks the chain only; these are not results.")
    for name in interface_macros():
        if name in macros:
            assert not re.search(r"\d", name), name  # a LaTeX macro name cannot hold a digit
            lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    if missing:
        lines.append("% Not defined (quantity not in this run): " + ", ".join(missing))
    differing = [name for name in macros if other_reading.get(name) != macros[name]]
    if differing:
        lines.append("% Other MSE reading, for comparison only: "
                     + "; ".join(f"{name} = {other_reading[name]}" for name in differing))
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(res, paper_dir / "fig_prelim.pdf")
    print(f"wrote {paper_dir / 'numbers.tex'} ({len(macros)} macros) and {paper_dir / 'fig_prelim.pdf'}"
          + (f"; undefined: {', '.join(missing)}" if missing else ""))
    return missing


# ---- Entry point ----
def main() -> None:
    """Parse the command line and write numbers.tex and fig_prelim.pdf."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(HERE / "results"))
    parser.add_argument("--paper", default=str(HERE / "paper"))
    parser.add_argument("--check-gym", default=str(HERE / "results" / "check_gym.json"))
    parser.add_argument("--mse-style", choices=MSE_STYLES, default="sig")
    args = parser.parse_args()
    write(args.results, args.paper, args.check_gym, args.mse_style)


if __name__ == "__main__":
    main()
