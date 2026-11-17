"""Write paper/numbers.tex and paper/fig_prelim.pdf from the results files of one comparison run.

Run:  python make_paper_numbers.py [--results results] [--paper paper] [--mse-style sig|decimals]
Every macro value comes from <results>/compare.json and results/check_gym.json; nothing is typed by hand.
MSE format: --mse-style sig (default) gives every MSE value and every MSE difference 4 significant figures of its
own value; a standard error gets the same number of decimal places as its mean, so "mean +/- SE" lines up.
--mse-style decimals gives the earlier reading, 4 decimal places for all of them. The other reading is written as a
comment at the end of numbers.tex wherever the two differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
KEYS = {"ridge_degree1": "RidgeOne", "ridge_cv": "RidgeCV", "rf": "RF", "mlp": "MLP"}
LABELS = {"ridge_degree1": "Ridge, degree 1", "ridge_cv": "Ridge, CV-chosen", "rf": "Random forest",
          "mlp": "MLP, two hidden layers"}
# One color per method (the blue, green and dark red of the lecture slides, plus orange).
STYLE = {"ridge_degree1": "#D9822B", "ridge_cv": "#9B0D14", "rf": "#1B7A3E", "mlp": "#2E6DB4"}
PER_METHOD = ("mse", "mseSE", "mseLo", "mseHi", "succ", "succSE", "succLo", "succHi", "cv", "cvmse")
DIFF = ("dmse", "dmseLo", "dmseHi", "dsucc", "dsuccLo", "dsuccHi")
DIFF_KEYS = ("RF", "MLP", "RidgeOne")
OTHER = ("succUB", "nTrainTraj", "nSeeds", "nTestTraj", "nTestStarts", "nPairs", "nTestPairs", "masterSeed",
         "gainExpertTheta", "gainExpertOmega", "gainRidgeOne", "gainRidgeCV", "clipPct", "clipLo", "clipHi",
         "acceptPct", "simStepErr", "simRunErr", "runtimeMin")
MSE_STYLES = ("sig", "decimals")
SIG = 4


def interface_macros():
    """Every macro name of the numbers interface, in order."""
    names = [p + k for k in KEYS.values() for p in PER_METHOD]
    names += [p + k for k in DIFF_KEYS for p in DIFF]
    return names + list(OTHER)


def fixed(x, d):
    """x with d decimals; never '-0.0'."""
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def sig_decimals(x, n=SIG):
    """Decimals that give x n significant figures (at least 0)."""
    if x == 0 or not math.isfinite(x):
        return n
    d = max(0, n - 1 - math.floor(math.log10(abs(x))))
    # Rounding can carry into the next power of ten (0.099996 -> 0.10000): one decimal fewer keeps n figures.
    if d > 0 and abs(float(f"{x:.{d}f}")) >= 10.0 ** (n - d):
        d -= 1
    return d


def mse_decimals(x, style):
    """Decimals for an MSE value: 4 significant figures ('sig') or 4 places ('decimals')."""
    return 4 if style == "decimals" else sig_decimals(x)


def mse_text(x, style):
    """An MSE value or MSE difference in the chosen style, rounded on its own value."""
    return fixed(x, mse_decimals(x, style))


def sci(x):
    """Two significant figures in plain e-notation, e.g. 1.2e-8."""
    if x == 0:
        return "0"
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant}e{int(exp)}"


def setting_text(method, s):
    """One chosen setting as paper text."""
    if method.startswith("ridge"):
        return f"degree {s['degree']}, $\\alpha={s['alpha']:g}$"
    if method == "rf":
        depth = "no depth limit" if s["max_depth"] is None else f"max depth {s['max_depth']}"
        return f"{depth}, min leaf size {s['min_samples_leaf']}"
    return f"two layers of {s['width']}, $\\alpha={s['alpha']:g}$, learning rate {s['learning_rate_init']:g}"


def cv_text(method, settings):
    """Most frequent chosen setting with its count over seeds, and the others if seeds differ."""
    counts = Counter(setting_text(method, s) for s in settings).most_common()
    n = len(settings)
    top, k = counts[0]
    if k == n:
        return f"{top} ({k} of {n} seeds)"
    others = "; ".join(f"{t} ({c})" for t, c in counts[1:])
    return f"{top} ({k} of {n} seeds; others: {others})"


def build_macros(res, gym, mse_style="sig"):
    """Macro name -> value text, plus the list of interface macros that could not be defined."""
    S, D, st = res["summary"], res["differences_vs_ridge_cv"], res["settings"]
    M = {}
    for m, K in KEYS.items():
        if m not in S:
            continue
        v = S[m]
        M["mse" + K] = mse_text(v["test_mse_mean"], mse_style)
        # Standard error: same decimal places as its mean, so the two line up in "mean +/- SE".
        M["mseSE" + K] = fixed(v["test_mse_se_over_seeds"], mse_decimals(v["test_mse_mean"], mse_style))
        M["mseLo" + K], M["mseHi" + K] = (mse_text(x, mse_style) for x in v["test_mse_boot95"])
        M["succ" + K] = fixed(100 * v["success_mean"], 1)
        M["succSE" + K] = fixed(100 * v["success_se_over_seeds"], 1)
        M["succLo" + K], M["succHi" + K] = (fixed(100 * x, 1) for x in v["success_boot95"])
        M["cv" + K] = cv_text(m, v["settings_chosen"])
        M["cvmse" + K] = mse_text(v["cv_mse_chosen_mean"], mse_style)
    for m, K in KEYS.items():
        if K not in DIFF_KEYS or m not in D:
            continue
        v = D[m]
        M["dmse" + K] = mse_text(v["test_mse_diff_mean"], mse_style)
        M["dmseLo" + K], M["dmseHi" + K] = (mse_text(x, mse_style) for x in v["test_mse_paired_boot95"])
        M["dsucc" + K] = fixed(100 * v["success_diff_mean"], 1)
        M["dsuccLo" + K], M["dsuccHi" + K] = (fixed(100 * x, 1) for x in v["success_paired_boot95"])
    n_starts = st["n_test_starts"]
    M["succUB"] = fixed(100 * (1 - 0.05 ** (1 / n_starts)), 1)
    M["nTrainTraj"] = f"{st['n_train_traj']:,}"
    M["nSeeds"] = f"{st['n_seeds']:,}"
    M["nTestTraj"] = f"{st['n_test_traj']:,}"
    M["nTestStarts"] = f"{n_starts:,}"
    M["nPairs"] = f"{st['n_train_pairs']:,}"
    M["nTestPairs"] = f"{st['n_test_pairs']:,}"
    M["masterSeed"] = str(st["master_seed"])
    M["gainExpertTheta"] = fixed(res["expert_gain"]["theta"], 2)
    M["gainExpertOmega"] = fixed(res["expert_gain"]["omega"], 2)
    for m in ("ridge_degree1", "ridge_cv"):
        if m in S:
            M["gain" + KEYS[m]] = fixed(S[m]["gain_theta_mean"], 2)
    dg = res["diagnostics"]
    M["clipPct"] = fixed(100 * dg["frac_train_clipped_mean"], 1)
    M["clipLo"], M["clipHi"] = (fixed(100 * x, 1) for x in dg["frac_train_clipped_range"])
    acc = res["expert_acceptance"]
    M["acceptPct"] = fixed(100 * acc["train_accepted"] / acc["train_draws"], 1)
    if gym is not None:
        M["simStepErr"] = sci(gym["gym_one_step_max_abs_diff"])
        M["simRunErr"] = sci(gym["gym_outcome_agreement"]["whole_run_max_state_diff_max"])
    M["runtimeMin"] = fixed(res["runtime_s"] / 60, 1)
    missing = [n for n in interface_macros() if n not in M]
    return M, missing


def figure(res, path):
    """Test torque MSE (log x) against closed-loop success, one point per method, 95% bootstrap bars.
    Drawn in the style of the course lecture slides: open axes (left and bottom only) ending in arrowheads,
    gray axes and tick labels, no grid, filled markers on thick capped error bars, and each method named
    next to its point instead of in a legend."""
    S = res["summary"]
    gray = "#555555"
    rc = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
          "axes.edgecolor": gray, "axes.linewidth": 1.0, "axes.labelcolor": "#333333",
          "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
          "xtick.color": gray, "ytick.color": gray, "xtick.direction": "out", "ytick.direction": "out",
          "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 0, "xtick.minor.width": 0}
    # Where each name goes: anchor ("point" or the right end of the MSE bar), offset in points, alignment.
    place = {"ridge_degree1": ("point", (0, 22), "center"), "ridge_cv": ("point", (-7, 9), "right"),
             "rf": ("bar", (8, 0), "left"), "mlp": ("bar", (8, 0), "left")}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(4.2, 2.9))
        for m in KEYS:
            if m not in S:
                continue
            v = S[m]
            x, y = v["test_mse_mean"], 100 * v["success_mean"]
            (lo, hi), (slo, shi) = v["test_mse_boot95"], v["success_boot95"]
            c = STYLE[m]
            ax.errorbar(x, y, xerr=[[max(0.0, x - lo)], [max(0.0, hi - x)]],
                        yerr=[[max(0.0, y - 100 * slo)], [max(0.0, 100 * shi - y)]],
                        fmt="o", color=c, ms=6, elinewidth=2.0, capsize=5, capthick=2.0, zorder=3)
            anchor, (dx, dy), ha = place[m]
            ax.annotate(LABELS[m], (max(x, hi) if anchor == "bar" else x, y), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center", color=c, fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 2)
        ax.set_ylim(-5, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.set_xlabel("Test torque MSE (N$^2$m$^2$)")
        ax.set_ylabel("Closed-loop success rate (%)")
        # Arrowheads at the ends of the two axes, as on the slides.
        ax.plot(1, 0, ">", color=gray, ms=5, transform=ax.transAxes, clip_on=False)
        ax.plot(0, 1, "^", color=gray, ms=5, transform=ax.transAxes, clip_on=False)
        fig.tight_layout()
        fig.savefig(path, metadata={"Creator": None, "Producer": None})
        plt.close(fig)

def write(results_dir, paper_dir, check_gym_path, mse_style="sig"):
    """Write numbers.tex and fig_prelim.pdf; return the list of interface macros left undefined."""
    results_dir, paper_dir, check_gym_path = Path(results_dir), Path(paper_dir), Path(check_gym_path)
    raw = (results_dir / "compare.json").read_bytes()
    res = json.loads(raw)
    gym = json.loads(check_gym_path.read_text()) if check_gym_path.exists() else None
    M, missing = build_macros(res, gym, mse_style)
    alt, _ = build_macros(res, gym, "decimals" if mse_style == "sig" else "sig")
    lines = ["% Generated by make_paper_numbers.py; do not edit by hand.",
             f"% Source: {results_dir.name}/compare.json (sha256 {hashlib.sha256(raw).hexdigest()[:16]}), run started "
             f"{res['settings'].get('started', 'unknown')}; MSE style: {mse_style}."]
    if res["settings"].get("quick"):
        lines.append("% QUICK RUN with reduced sizes: checks the chain only; these are not results.")
    for name in interface_macros():
        if name in M:
            assert not re.search(r"\d", name), name
            lines.append(f"\\newcommand{{\\{name}}}{{{M[name]}}}")
    if missing:
        lines.append("% Not defined (quantity not in this run): " + ", ".join(missing))
    diff = [n for n in M if alt.get(n) != M[n]]
    if diff:
        lines.append("% Other MSE reading, for comparison only: " + "; ".join(f"{n} = {alt[n]}" for n in diff))
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(res, paper_dir / "fig_prelim.pdf")
    print(f"wrote {paper_dir / 'numbers.tex'} ({len(M)} macros) and {paper_dir / 'fig_prelim.pdf'}"
          + (f"; undefined: {', '.join(missing)}" if missing else ""))
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--paper", default=str(HERE / "paper"))
    ap.add_argument("--check-gym", default=str(HERE / "results" / "check_gym.json"))
    ap.add_argument("--mse-style", choices=MSE_STYLES, default="sig")
    a = ap.parse_args()
    write(a.results, a.paper, a.check_gym, a.mse_style)


if __name__ == "__main__":
    main()
