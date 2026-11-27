"""Rank correlations between closed-loop success and test MSE (and the near-upright rivals) over every fitted
model, with a bootstrap over training sets stratified by size, the predictor comparison D, the confirmatory
statistics K1 to K4, the 2 x 2 counts of linear stability against success, and the per-size summaries.

The unit of every resample is one training set (size, seed) with all its fitted models. I draw one index array of
training sets with replacement per design size, from child 7 of a fresh SeedSequence(master).spawn(9), in the order
10, 20, 40, 80, 160, and reuse it for every model, predictor and statistic, so models stay paired and predictors
are compared on the same resampled sets. Spearman's rho uses average ranks for ties; I rank the resampled points
themselves (duplicates included).

Undefined: success or the predictor is constant over the points of a cell; reported as undefined (None), never 0.
Not estimable: defined on the data but undefined in more than 10% of the resamples; then I give the point value
only, no interval and no reading. Otherwise the interval uses the defined resamples and their share is given.
"""
from __future__ import annotations

import numpy as np

from .data import MASTER_SEED
from .stats import mean_se, zero_success_upper95

RELATION_STREAM = 7
N_STREAMS = 9
DESIGN_SIZES = (10, 20, 40, 80, 160)
SETS_PER_SIZE = 10
MODELS = ("ridge_degree1", "ridge_cv", "ridge_wide", "rf", "mlp")
PROPOSAL_MODELS = ("ridge_degree1", "ridge_cv", "rf", "mlp")
MODEL_SETS = {"four_models_of_proposal": PROPOSAL_MODELS, "all_five_models": MODELS}
REFERENCE = "ridge_cv"
PAIR = ("rf", "mlp")
OUTCOME = "success"
MAIN = "test_mse"
RIVALS = ("near_mse", "gain_error")
EXPLORATORY_PREDICTORS = ("gain_theta", "spec_radius")
BOXES = {"primary": "", "large": "_large", "small": "_small"}
SENSITIVITY_PREDICTORS = tuple(r + BOXES[b] for b in ("large", "small") for r in RIVALS)
PREDICTORS = (MAIN, *RIVALS, *EXPLORATORY_PREDICTORS, *SENSITIVITY_PREDICTORS)
SUMMARY_VARS = ("test_mse", "success", "success_tol005", "success_tol020", "success_tol050")
SUCCESS_VARS = SUMMARY_VARS[1:]
EXCLUDED_SIZE = 40
N_STARTS = 500
LEVEL = 0.95
MAX_UNDEFINED = 0.10
CONFIRM_SET = "four_models_of_proposal"
CONFIRM_MODEL = "rf"
CONFIRM_SIZES = (10, 20, 80, 160)
LEVELS = {"a": "a_overall", "b": "b_overall_without_size40", "c": "c_within_model_sizes_pooled",
          "d": "d_within_model_by_size", "dmean": "d_mean_over_sizes"}
SIZE_TEXT = {"a": "all", "b": "all_except_40", "c": "pooled", "dmean": "mean"}
TABLE_FIELDS = ["level", "model", "size", "predictor", "n_points", "rho", "lo", "hi", "share_undefined",
                "label", "statistic", "description", "sizes_used", "reading"]
SUMMARY_FIELDS = ["size", "kind", "name", "variable", "n_sets", "mean", "se", "lo", "hi", "min", "max",
                  "upper95_if_all_zero"]
UNDEFINED = "undefined"
NOT_ESTIMABLE = "not estimable"
K_TEXT = {
    "K1": "rank correlation of test MSE with success over all sizes except 40, four models of the proposal "
          "(level b)",
    "K2": "the forest's mean over sizes 10, 20, 80, 160 of its per-size rank correlation of test MSE with success "
          "(level d), over the sizes where that correlation is defined and estimable",
    "K3": "D = rho(test_mse, success) - rho({rival}, success) over all sizes except 40, four models of the "
          "proposal (level b); D > 0: {rival} orders success better",
    "K4": "D = rho(test_mse, success) - rho({rival}, success) at the forest's mean of level d over sizes 10, 20, "
          "80, 160, over the sizes where both correlations are defined and estimable; D > 0: {rival} orders "
          "success better",
}


def average_ranks(x):
    """Ranks 1..n along the last axis; tied values share the mean of their positions (scipy's 'average')."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, axis=-1, kind="stable")
    xs = np.take_along_axis(x, order, axis=-1)
    n = x.shape[-1]
    pos = np.broadcast_to(np.arange(n), x.shape)
    new = np.ones(x.shape, dtype=bool)
    new[..., 1:] = xs[..., 1:] != xs[..., :-1]          # True where a tie group starts
    first = np.maximum.accumulate(np.where(new, pos, 0), axis=-1)
    ends = np.ones(x.shape, dtype=bool)
    ends[..., :-1] = new[..., 1:]                        # True where a tie group ends
    last = np.flip(np.minimum.accumulate(np.flip(np.where(ends, pos, n), axis=-1), axis=-1), axis=-1)
    ranks = np.empty(x.shape)
    np.put_along_axis(ranks, order, (first + last) / 2 + 1, axis=-1)
    return ranks


def is_constant(x):
    """True for every row (last axis) whose values are all exactly equal."""
    x = np.asarray(x)
    return np.all(x == x[..., :1], axis=-1)


def rank_corr(rx, ry, undefined):
    """Pearson correlation of rank rows (= Spearman's rho); NaN where `undefined` is True."""
    dx = rx - rx.mean(axis=-1, keepdims=True)
    dy = ry - ry.mean(axis=-1, keepdims=True)
    num = (dx * dy).sum(axis=-1)
    den = np.sqrt((dx * dx).sum(axis=-1) * (dy * dy).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.clip(num / den, -1.0, 1.0)
    return np.where(undefined, np.nan, rho)


def spearman(x, y):
    """Spearman's rho of one sample with average ranks; None when x or y is constant (undefined, never 0)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if is_constant(x) or is_constant(y):
        return None
    return float(rank_corr(average_ranks(x), average_ranks(y), False))


def make_grid(points, columns):
    """Arrange the points as values[column][size] = array (n_models, n_seeds), sizes and seeds ascending and models in
    MODELS order, so the row order of the input cannot change any result. Every training set needs every model."""
    missing = [c for c in ("size", "seed", "model", *columns) if c not in points.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    present = set(points["model"])
    unknown = sorted(present - set(MODELS))
    if unknown:
        raise ValueError(f"unknown models: {unknown}")
    if points.duplicated(["size", "seed", "model"]).any():
        raise ValueError("a (size, seed, model) appears twice")
    models = [m for m in MODELS if m in present]
    sizes = sorted(int(s) for s in points["size"].unique())
    other = [s for s in sizes if s not in DESIGN_SIZES]
    if other:
        raise ValueError(f"sizes outside the design {DESIGN_SIZES}: {other}")
    grid = {"sizes": sizes, "models": models, "seeds": {}, "values": {c: {} for c in columns}}
    for s in sizes:
        sub = points[points["size"] == s]
        seeds = sorted(int(k) for k in sub["seed"].unique())
        if len(sub) != len(seeds) * len(models):
            raise ValueError(f"size {s}: every training set needs one row for each of {models}")
        grid["seeds"][s] = seeds
        for c in columns:
            a = sub.pivot(index="model", columns="seed", values=c).loc[models, seeds].to_numpy(dtype=float)
            if not np.all(np.isfinite(a)):
                raise ValueError(f"missing or non-finite values in {c} at size {s}")
            grid["values"][c][s] = a
    return grid


def draw_indices(grid, n_boot, master=MASTER_SEED):
    """One (n_boot, n_seeds) index array per size from child 7 of a fresh spawn(9), drawn once each in the order
    10, 20, 40, 80, 160. A design size absent from the input still takes its draw (with 10 sets), so the arrays of
    the other sizes do not depend on which sizes are present."""
    rng = np.random.default_rng(np.random.SeedSequence(master).spawn(N_STREAMS)[RELATION_STREAM])
    idx = {}
    for s in DESIGN_SIZES:
        n = len(grid["seeds"][s]) if s in grid["seeds"] else SETS_PER_SIZE
        a = rng.integers(0, n, size=(n_boot, n))
        if s in grid["seeds"]:
            idx[s] = a
    return idx


def gather(grid, idx, column, cell):
    """Values of one column over a cell [(size, model index), ...]: on the data and in every resample."""
    orig = [grid["values"][column][s][i] for s, i in cell]
    boot = [grid["values"][column][s][i][idx[s]] for s, i in cell]
    return np.concatenate(orig), np.concatenate(boot, axis=1)


def cell_rhos(grid, idx, cell, predictors, n_boot):
    """(n_points, {predictor: (rho on the data or None, rho in every resample with NaN where undefined)})."""
    if not cell:
        return 0, {p: (None, np.full(n_boot, np.nan)) for p in predictors}
    y, yb = gather(grid, idx, OUTCOME, cell)
    ry, ryb, cy, cyb = average_ranks(y), average_ranks(yb), is_constant(y), is_constant(yb)
    out = {}
    for p in predictors:
        x, xb = gather(grid, idx, p, cell)
        rho = float(rank_corr(average_ranks(x), ry, cy | is_constant(x)))
        out[p] = (None if np.isnan(rho) else rho, rank_corr(average_ranks(xb), ryb, cyb | is_constant(xb)))
    return len(y), out


def _record(value, draws, n_points, key, label):
    """One statistic: point value, and an interval only when it is defined and at most 10% of resamples are not."""
    draws = np.asarray(draws, dtype=float)
    bad = np.isnan(draws)
    n_bad = int(bad.sum())
    defined = value is not None
    estimable = defined and n_bad <= MAX_UNDEFINED * draws.size
    lo = hi = None
    if estimable:
        lo, hi = (float(v) for v in np.quantile(draws[~bad], [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2]))
    status = "estimable" if estimable else (NOT_ESTIMABLE if defined else UNDEFINED)
    return {"label": label, "n_points": int(n_points), "defined": defined, "estimable": estimable, "status": status,
            key: value, "lo": lo, "hi": hi, "share_undefined": n_bad / draws.size,
            "n_resamples_defined": int(draws.size - n_bad)}


def _reading(rec):
    """Reading of a D record: a winner only when the 95% interval excludes 0."""
    if not rec["defined"]:
        return UNDEFINED
    if not rec["estimable"]:
        return NOT_ESTIMABLE
    if rec["lo"] > 0:
        return "rival better"
    if rec["hi"] < 0:
        return "test MSE better"
    return "tie"


def interval_text(rec):
    if not rec["defined"]:
        return UNDEFINED
    if not rec["estimable"]:
        return NOT_ESTIMABLE
    return f"{rec['lo']:+.3f} to {rec['hi']:+.3f}"


def mean_over_sizes(per, candidates, n_boot, key, label):
    """Mean of per-size values over the candidate sizes that are usable on the data (per[s] = (value, draws,
    n_points, usable)). The point value and every resample average exactly these sizes; a resample where one of
    them is undefined is undefined for the mean. Returns (record, draws)."""
    cand = [s for s in candidates if s in per]
    used = [s for s in cand if per[s][3]]
    if used:
        value = float(np.mean([per[s][0] for s in used]))
        draws = np.mean(np.stack([per[s][1] for s in used]), axis=0)
    else:
        value, draws = None, np.full(n_boot, np.nan)
    rec = _record(value, draws, sum(per[s][2] for s in used), key, label)
    rec.update({"sizes_candidate": cand, "sizes_used": used, "n_sizes_used": len(used)})
    return rec, draws


def _box(p):
    return next((b for b, suf in BOXES.items() if suf and p.endswith(suf)), "primary")


def _base(p):
    suf = BOXES[_box(p)]
    return p[: -len(suf)] if suf else p


def _label(kind, p, level, group):
    """'sensitivity' for the large and small boxes, 'exploratory' otherwise; the two records that are K1 and K3
    again in the general blocks say so."""
    if level == "b" and group == CONFIRM_SET:
        if kind == "rho" and p == MAIN:
            return "confirmatory (same as K1)"
        if kind == "D" and p in RIVALS:
            return "confirmatory (same as K3)"
    return "sensitivity" if _box(p) != "primary" else "exploratory"


def _k_entry(name, rec, key, predictor, rival, group, level, models, sizes):
    e = {"name": name, "description": K_TEXT[name].format(rival=rival), "statistic": key, "predictor": predictor,
         "rival": rival, "group": group, "level": level, "models": list(models), "sizes": list(sizes)}
    e.update({k: v for k, v in rec.items() if k not in ("label", "reading")})
    e.update({"label": "confirmatory", "value": rec[key], "interval": interval_text(rec)})
    if key == "D":
        e["reading"] = _reading(rec)
    return e


def two_by_two(grid):
    """Descriptive counts of lin_stable (primary box) against success >= 50%, overall and per model."""
    def count(stable, good):
        return {"stable_success_ge_50pct": int(np.sum(stable & good)),
                "stable_success_lt_50pct": int(np.sum(stable & ~good)),
                "unstable_success_ge_50pct": int(np.sum(~stable & good)),
                "unstable_success_lt_50pct": int(np.sum(~stable & ~good)), "n_points": int(stable.size)}

    per = {}
    for i, m in enumerate(grid["models"]):
        st = np.concatenate([grid["values"]["lin_stable"][s][i] for s in grid["sizes"]]) == 1
        ok = np.concatenate([grid["values"][OUTCOME][s][i] for s in grid["sizes"]]) >= 0.5
        per[m] = (st, ok)
    overall = count(np.concatenate([v[0] for v in per.values()]), np.concatenate([v[1] for v in per.values()]))
    return {"overall": overall, "per_model": {m: count(*v) for m, v in per.items()}}


def _describe(size, kind, name, variable, x, idx, bound):
    """Mean, SE over training sets, 95% percentile interval of the mean from the shared indices, range."""
    mean, se = mean_se(x) if len(x) > 1 else (float(np.mean(x)), None)
    lo, hi = np.quantile(x[idx].mean(axis=1), [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
    return {"size": size, "kind": kind, "name": name, "variable": variable, "n_sets": int(len(x)), "mean": mean,
            "se": se, "lo": float(lo), "hi": float(hi), "min": float(x.min()), "max": float(x.max()),
            "upper95_if_all_zero": bound}


def summarize(grid, idx, variables, n_starts=N_STARTS):
    """Per size and model; then paired differences (model minus ridge_cv for every other model, forest minus MLP)
    resampled with the same training sets for both models. The zero-success bound 1 - 0.05^(1/n_starts) is the
    exact one-sided 95% bound for one model's rate on n_starts starts; I give it only when every training set of
    that size has zero successes, and never pool the repeated rollouts of several training sets."""
    models = grid["models"]
    contrasts = [(m, REFERENCE) for m in models if m != REFERENCE] if REFERENCE in models else []
    if all(m in models for m in PAIR):
        contrasts.append(PAIR)
    rows = []
    for s in grid["sizes"]:
        for i, m in enumerate(models):
            for v in variables:
                x = grid["values"][v][s][i]
                bound = zero_success_upper95(n_starts) if v in SUCCESS_VARS and x.max() == 0 else None
                rows.append(_describe(s, "model", m, v, x, idx[s], bound))
        for a, b in contrasts:
            ia, ib = models.index(a), models.index(b)
            for v in variables:
                x = grid["values"][v][s][ia] - grid["values"][v][s][ib]
                rows.append(_describe(s, "paired_difference", f"{a} - {b}", v, x, idx[s], None))
    return rows


def analyze(points, n_boot=10_000, predictors=PREDICTORS, n_starts=N_STARTS, master=MASTER_SEED, keep_draws=False):
    """Every statistic of the design's section 6 from a points table (one row per fitted model). The first predictor
    is compared by D with every later one except the exploratory gain_theta and spec_radius. With keep_draws the
    resampled values are returned under 'draws' (not written to files)."""
    predictors = tuple(predictors)
    main = predictors[0]
    compared = tuple(p for p in predictors[1:] if _base(p) not in EXPLORATORY_PREDICTORS)
    variables = [v for v in SUMMARY_VARS if v in points.columns]
    grid = make_grid(points, list(dict.fromkeys([OUTCOME, *predictors, *variables, "lin_stable"])))
    idx = draw_indices(grid, n_boot, master)
    sizes, models = grid["sizes"], grid["models"]
    groups = {g: ms for g, ms in MODEL_SETS.items() if all(m in models for m in ms)}
    cells = {}
    for g, ms in groups.items():
        ii = [models.index(m) for m in ms]
        cells[("a", g, None)] = [(s, i) for s in sizes for i in ii]
        cells[("b", g, None)] = [(s, i) for s in sizes if s != EXCLUDED_SIZE for i in ii]
    for i, m in enumerate(models):
        cells[("c", m, None)] = [(s, i) for s in sizes]
        for s in sizes:
            cells[("d", m, s)] = [(s, i)]
    rho = {k: cell_rhos(grid, idx, c, predictors, n_boot) for k, c in cells.items()}
    store = {} if keep_draws else None

    def keep(k, d):
        if store is not None:
            store[k] = d

    corr, per_rho = {}, {}
    for p in predictors:
        lv = {LEVELS[k]: {} for k in ("a", "b", "c", "d", "dmean")}
        per_rho[p] = {}
        for k, g, s in cells:
            n, r = rho[(k, g, s)]
            v, d = r[p]
            keep(("rho", p, k, g, s), d)
            rec = _record(v, d, n, "rho", _label("rho", p, k, g))
            if k == "d":
                lv[LEVELS["d"]].setdefault(g, {})[str(s)] = rec
                per_rho[p].setdefault(g, {})[s] = (v, d, n, rec["estimable"])
            else:
                lv[LEVELS[k]][g] = rec
        for m in models:
            rec, d = mean_over_sizes(per_rho[p][m], sizes, n_boot, "rho", _label("rho", p, "dmean", m))
            keep(("rho", p, "dmean", m, None), d)
            lv[LEVELS["dmean"]][m] = rec
        corr[p] = lv

    comp, per_d = {}, {}
    for q in compared:
        lv = {LEVELS[k]: {} for k in ("a", "b", "c", "dmean")}
        per_d[q] = {}
        for k, g, s in cells:
            n, r = rho[(k, g, s)]
            (v1, d1), (v2, d2) = r[main], r[q]
            v = None if v1 is None or v2 is None else v1 - v2
            if k == "d":
                ok = (corr[main][LEVELS["d"]][g][str(s)]["estimable"]
                      and corr[q][LEVELS["d"]][g][str(s)]["estimable"])
                per_d[q].setdefault(g, {})[s] = (v, d1 - d2, n, ok)
                continue
            keep(("D", q, k, g, s), d1 - d2)
            rec = _record(v, d1 - d2, n, "D", _label("D", q, k, g))
            rec["reading"] = _reading(rec)
            lv[LEVELS[k]][g] = rec
        for m in models:
            rec, d = mean_over_sizes(per_d[q][m], sizes, n_boot, "D", _label("D", q, "dmean", m))
            rec["reading"] = _reading(rec)
            keep(("D", q, "dmean", m, None), d)
            lv[LEVELS["dmean"]][m] = rec
        comp[q] = lv

    def missing(key):
        r = _record(None, np.full(n_boot, np.nan), 0, key, "confirmatory")
        r["note"] = "not computable from this input (a model, size or predictor is missing)"
        return r

    b_sizes = [s for s in sizes if s != EXCLUDED_SIZE]
    pm, rf = list(MODEL_SETS[CONFIRM_SET]), CONFIRM_MODEL
    k1 = corr[main][LEVELS["b"]].get(CONFIRM_SET) or missing("rho")
    k2, d2 = mean_over_sizes(per_rho[main].get(rf, {}), CONFIRM_SIZES, n_boot, "rho", "confirmatory")
    keep(("K", "K2", main), d2)
    conf = {"K1": [_k_entry("K1", k1, "rho", main, None, CONFIRM_SET, LEVELS["b"], pm, b_sizes)],
            "K2": [_k_entry("K2", k2, "rho", main, None, rf, LEVELS["dmean"], [rf], k2["sizes_used"])],
            "K3": [], "K4": []}
    for q in RIVALS:
        k3 = comp[q][LEVELS["b"]].get(CONFIRM_SET) if q in comp else None
        conf["K3"].append(_k_entry("K3", k3 or missing("D"), "D", main, q, CONFIRM_SET, LEVELS["b"], pm, b_sizes))
        k4, d4 = mean_over_sizes(per_d.get(q, {}).get(rf, {}), CONFIRM_SIZES, n_boot, "D", "confirmatory")
        keep(("K", "K4", q), d4)
        conf["K4"].append(_k_entry("K4", k4, "D", main, q, rf, LEVELS["dmean"], [rf], k4["sizes_used"]))

    results = {
        "settings": {
            "unit": "one training set (size, seed) with all its fitted models",
            "outcome": "success: closed-loop success rate at angle tolerance 0.1 rad (fraction)",
            "predictors": list(predictors), "compared_by_D": list(compared),
            "probe_box_of_predictor": {p: _box(p) for p in predictors[1:]},
            "labels": {"confirmatory": "K1 to K4, named in the design before the new sizes were run; the paper's "
                                        "answers are worded from these",
                       "exploratory": "every other statistic of the primary box (levels a and c, anything with "
                                      "size 40 or ridge_wide, gain_theta and spec_radius as predictors)",
                       "sensitivity": "near_mse and gain_error on the large and small probe boxes"},
            "confirmatory_note": "no correction for the six confirmatory intervals; intervals reflect training-set "
                                 "variation with the 100 test trajectories and 500 test starts fixed",
            "sign": "a negative rho means a lower predictor goes with a higher success rate",
            "D": f"D = rho({main}, success) - rho(rival, success) on the same resamples; D > 0: the rival orders "
                 "success better; a reading other than a tie needs the 95% interval of D to exclude 0",
            "model_sets": {g: list(ms) for g, ms in groups.items()},
            "levels": {LEVELS["a"]: "all points, once per model set",
                       LEVELS["b"]: f"all points except size {EXCLUDED_SIZE}, once per model set",
                       LEVELS["c"]: "within each model, sizes pooled (mixes the seed effect with the effect of "
                                    "more data)",
                       LEVELS["d"]: "within each model, size by size",
                       LEVELS["dmean"]: "mean of the per-size values over the sizes where they are defined and "
                                        "estimable on the data (for D: both correlations); the same sizes in the "
                                        "point value and in every resample"},
            "undefined_rule": "undefined (null) when success or the predictor is constant over the points of a "
                              "cell, never 0",
            "not_estimable_rule": f"defined on the data but undefined in more than {MAX_UNDEFINED:.0%} of the "
                                  "resamples: point value only, no interval, no reading; otherwise the interval "
                                  "uses the defined resamples and share_undefined is given",
            "rank_method": "Spearman = Pearson correlation of average ranks, ties averaged, ranks computed on the "
                           "resampled points themselves",
            "bootstrap": {"n_resamples": n_boot,
                          "stream": f"child {RELATION_STREAM} of a fresh SeedSequence({master}).spawn({N_STREAMS})",
                          "scheme": "per size, the training sets drawn with replacement within that size; one index "
                                    f"array per size, drawn in the order {list(DESIGN_SIZES)}, shared by every "
                                    "model, predictor and statistic",
                          "interval": "approximate 95% percentile interval"},
            "sizes": sizes, "models": models, "training_sets_per_size": {str(s): len(grid["seeds"][s]) for s in sizes},
            "n_points": int(sum(len(grid["seeds"][s]) for s in sizes) * len(models)),
            "n_test_starts_for_zero_bound": n_starts, "reference_model": REFERENCE,
        },
        "confirmatory": conf,
        "correlations": corr,
        "comparisons_D": comp,
        "two_by_two_lin_stable_vs_success_ge_50pct": two_by_two(grid),
        "summary_by_size": summarize(grid, idx, variables, n_starts),
    }
    results["headline"] = headline(results)
    if keep_draws:
        results["draws"] = store
        results["indices"] = idx
    return results


def _fmt(rec, key):
    if not rec["defined"]:
        return "undefined (success or predictor constant over the points)"
    if not rec["estimable"]:
        return (f"{rec[key]:+.3f}, not estimable (undefined in {rec['share_undefined']:.1%} of resamples; no "
                "interval, no conclusion)")
    return (f"{rec[key]:+.3f} (approximate 95% percentile interval {rec['lo']:+.3f} to {rec['hi']:+.3f}; "
            f"undefined in {rec['share_undefined']:.1%} of resamples)")


def _k_line(e):
    sizes = ", ".join(map(str, e["sizes"])) or "none"
    line = (f"{e['name']} [confirmatory] {e['description']}. Models {', '.join(e['models'])}; sizes {sizes}; "
            f"{e['n_points']} points: {e['statistic']} = {_fmt(e, e['statistic'])}")
    return line + (f" -> {e['reading']}" if e["statistic"] == "D" else "")


def headline(results):
    """K1 to K4 first, then the exploratory lines: level (a), the forest size by size and its mean, D at (a)."""
    st = results["settings"]
    main = st["predictors"][0]
    lines = [_k_line(e) for entries in results["confirmatory"].values() for e in entries]
    c = results["correlations"][main]
    for g, rec in c[LEVELS["a"]].items():
        lines.append(f"[exploratory] level (a), {g}, {rec['n_points']} points: rho({main}, success) = "
                     f"{_fmt(rec, 'rho')}")
    if "rf" in st["models"]:
        for s, rec in c[LEVELS["d"]]["rf"].items():
            lines.append(f"[exploratory] forest (d), size {s}, {rec['n_points']} points: rho({main}, success) = "
                         f"{_fmt(rec, 'rho')}")
        m = c[LEVELS["dmean"]]["rf"]
        lines.append(f"[exploratory] forest (d), mean over sizes {m['sizes_used']} (defined and estimable, of "
                     f"{m['sizes_candidate']}): rho = {_fmt(m, 'rho')}")
    for q, lv in results["comparisons_D"].items():
        if _box(q) == "primary":
            for g, r in lv[LEVELS["a"]].items():
                lines.append(f"[exploratory] level (a), {g}: D = rho({main}) - rho({q}) = {_fmt(r, 'D')} -> "
                             f"{r['reading']}")
    return lines


def _row(level, model, size, name, rec, key, statistic="", description="", sizes_used=None):
    def end(v):
        return v if v is not None else (UNDEFINED if not rec["defined"] else NOT_ESTIMABLE)
    used = rec.get("sizes_used") if sizes_used is None else sizes_used
    return {"level": level, "model": model, "size": size, "predictor": name, "n_points": rec["n_points"],
            "rho": rec[key] if rec["defined"] else UNDEFINED, "lo": end(rec["lo"]), "hi": end(rec["hi"]),
            "share_undefined": rec["share_undefined"], "label": rec["label"], "statistic": statistic,
            "description": description, "sizes_used": ";".join(map(str, used or [])),
            "reading": rec.get("reading", "")}


def flat_table(results):
    """relation_table.csv rows: K1 to K4 first, then every correlation, then every D (predictor 'D: test_mse vs
    <rival>', the D value in column rho). lo and hi read 'not estimable' or 'undefined' where there is no interval."""
    main = results["settings"]["predictors"][0]
    rows = []
    for entries in results["confirmatory"].values():
        for e in entries:
            name = main if e["statistic"] == "rho" else f"D: {main} vs {e['rival']}"
            size = SIZE_TEXT["b"] if e["level"] == LEVELS["b"] else SIZE_TEXT["dmean"]
            rows.append(_row(e["level"], e["group"], size, name, e, e["statistic"], e["name"], e["description"],
                             e["sizes"]))
    for block, key in ((results["correlations"], "rho"), (results["comparisons_D"], "D")):
        for p, lv in block.items():
            name = p if key == "rho" else f"D: {main} vs {p}"
            for k in ("a", "b", "c"):
                for g, rec in lv[LEVELS[k]].items():
                    rows.append(_row(LEVELS[k], g, SIZE_TEXT[k], name, rec, key))
            for m, per in lv.get(LEVELS["d"], {}).items():
                for s, rec in per.items():
                    rows.append(_row(LEVELS["d"], m, s, name, rec, key))
            for m, rec in lv[LEVELS["dmean"]].items():
                rows.append(_row(LEVELS["dmean"], m, SIZE_TEXT["dmean"], name, rec, key))
    return rows
