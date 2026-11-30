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

Inputs: a points table (pandas DataFrame, one row per fitted model: size, seed, model, success, the predictors).
Outputs: analyze() returns one nested dict (written by analyze_relation.py as relation.json) and flat_table()
its rows for relation_table.csv; nothing is written here. The module is imported, not run:
    from pendulum_il.relation import analyze, flat_table

Words used below. Level: which points one statistic pools (a: all; b: all except size 40; c: one model, sizes
pooled; d: one model at one size; dmean: the mean of d over sizes). Group: a model set at levels a and b, one
model at levels c, d and dmean. Cell: the list of (size, model index) pairs whose points one statistic uses.
Record: the dict of one statistic (value, interval, number of points, share of undefined resamples).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .data import MASTER_SEED
from .stats import mean_se, zero_success_upper95

if TYPE_CHECKING:  # pandas is needed for the type hints only
    import pandas as pd

Grid = dict[str, Any]                       # see make_grid
Cell = list[tuple[int, int]]                # [(size, model index), ...]
CellKey = tuple[str, str, int | None]       # (level key, group, size or None)
Record = dict[str, Any]                     # one statistic, see _record
Indices = dict[int, np.ndarray]             # per size, resampled set indices of shape (n_boot, n_seeds)

# ---- Design constants ----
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
BOXES = {"primary": "", "large": "_large", "small": "_small"}   # probe box -> suffix of its predictor columns
SENSITIVITY_PREDICTORS = tuple(r + BOXES[b] for b in ("large", "small") for r in RIVALS)
PREDICTORS = (MAIN, *RIVALS, *EXPLORATORY_PREDICTORS, *SENSITIVITY_PREDICTORS)
SUMMARY_VARS = ("test_mse", "success", "success_tol005", "success_tol020", "success_tol050")
SUCCESS_VARS = SUMMARY_VARS[1:]
EXCLUDED_SIZE = 40
N_STARTS = 500
LEVEL = 0.95                # coverage of every percentile interval
MAX_UNDEFINED = 0.10        # largest share of undefined resamples at which I still give an interval
CONFIRM_SET = "four_models_of_proposal"
CONFIRM_MODEL = "rf"
CONFIRM_SIZES = (10, 20, 80, 160)

# ---- Names used in the output files ----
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

# Positions in the per-size tuples that mean_over_sizes reads: (value, draws, n_points, usable).
_VALUE, _DRAWS, _N_POINTS, _USABLE = range(4)


# ---- Rank correlation ----
def average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n along the last axis; tied values share the mean of their positions (scipy's 'average').

    Args:
        x: Values, shape (..., n).

    Returns:
        The ranks, same shape, as floats.
    """
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, axis=-1, kind="stable")
    sorted_values = np.take_along_axis(x, order, axis=-1)
    n = x.shape[-1]
    position = np.broadcast_to(np.arange(n), x.shape)
    starts_group = np.ones(x.shape, dtype=bool)
    starts_group[..., 1:] = sorted_values[..., 1:] != sorted_values[..., :-1]   # True where a tie group starts
    first = np.maximum.accumulate(np.where(starts_group, position, 0), axis=-1)
    ends_group = np.ones(x.shape, dtype=bool)
    ends_group[..., :-1] = starts_group[..., 1:]                                # True where a tie group ends
    last = np.flip(np.minimum.accumulate(np.flip(np.where(ends_group, position, n), axis=-1), axis=-1), axis=-1)
    ranks = np.empty(x.shape)
    # every member of a tie group gets the mean of the group's first and last sorted position (0-based), plus 1
    np.put_along_axis(ranks, order, (first + last) / 2 + 1, axis=-1)
    return ranks


def is_constant(x: np.ndarray) -> np.ndarray:
    """True for every row (last axis) whose values are all exactly equal."""
    x = np.asarray(x)
    return np.all(x == x[..., :1], axis=-1)


def rank_corr(rx: np.ndarray, ry: np.ndarray, undefined: np.ndarray | bool) -> np.ndarray:
    """Pearson correlation of rank rows (= Spearman's rho); NaN where `undefined` is True.

    Args:
        rx: Ranks of the predictor, shape (..., n).
        ry: Ranks of the outcome, same shape.
        undefined: Boolean of shape (...), True where either variable is constant.

    Returns:
        rho of shape (...), clipped to [-1, 1].
    """
    dx = rx - rx.mean(axis=-1, keepdims=True)
    dy = ry - ry.mean(axis=-1, keepdims=True)
    numerator = (dx * dy).sum(axis=-1)
    denominator = np.sqrt((dx * dx).sum(axis=-1) * (dy * dy).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.clip(numerator / denominator, -1.0, 1.0)
    return np.where(undefined, np.nan, rho)


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Spearman's rho of one sample with average ranks; None when x or y is constant (undefined, never 0)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if is_constant(x) or is_constant(y):
        return None
    return float(rank_corr(average_ranks(x), average_ranks(y), False))


# ---- Points as arrays, and the shared resampling indices ----
def make_grid(points: pd.DataFrame, columns: Sequence[str]) -> Grid:
    """Arrange the points as values[column][size] = array (n_models, n_seeds).

    Sizes and seeds are ascending and models in MODELS order, so the row order of the input cannot change any
    result. Every training set needs every model.

    Args:
        points: One row per fitted model, with the columns size, seed, model and those named in `columns`.
        columns: The value columns to arrange.

    Returns:
        A dict with "sizes" (ascending), "models" (in MODELS order), "seeds" (per size, ascending) and
        "values" (per column and size, an array of shape (n_models, n_seeds)).

    Raises:
        ValueError: A column is missing, a model is unknown, a (size, seed, model) appears twice, a size lies
            outside the design, a training set lacks a model, or a value is missing or not finite.
    """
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
    outside_design = [s for s in sizes if s not in DESIGN_SIZES]
    if outside_design:
        raise ValueError(f"sizes outside the design {DESIGN_SIZES}: {outside_design}")
    grid = {"sizes": sizes, "models": models, "seeds": {}, "values": {c: {} for c in columns}}
    for size in sizes:
        rows_of_size = points[points["size"] == size]
        seeds = sorted(int(k) for k in rows_of_size["seed"].unique())
        if len(rows_of_size) != len(seeds) * len(models):
            raise ValueError(f"size {size}: every training set needs one row for each of {models}")
        grid["seeds"][size] = seeds
        for column in columns:
            values = (rows_of_size.pivot(index="model", columns="seed", values=column)
                      .loc[models, seeds].to_numpy(dtype=float))                      # (n_models, n_seeds)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"missing or non-finite values in {column} at size {size}")
            grid["values"][column][size] = values
    return grid


def draw_indices(grid: Grid, n_boot: int, master: int = MASTER_SEED) -> Indices:
    """One (n_boot, n_seeds) index array per size from child 7 of a fresh spawn(9).

    The arrays are drawn once each in the order 10, 20, 40, 80, 160. A design size absent from the input still
    takes its draw (with 10 sets), so the arrays of the other sizes do not depend on which sizes are present.

    Args:
        grid: The grid of make_grid (only its seeds per size are read).
        n_boot: Number of resamples.
        master: The master seed.

    Returns:
        Per size present in the grid, the resampled training-set indices, shape (n_boot, n_seeds).
    """
    rng = np.random.default_rng(np.random.SeedSequence(master).spawn(N_STREAMS)[RELATION_STREAM])
    idx = {}
    for size in DESIGN_SIZES:
        n_sets = len(grid["seeds"][size]) if size in grid["seeds"] else SETS_PER_SIZE
        drawn = rng.integers(0, n_sets, size=(n_boot, n_sets))
        if size in grid["seeds"]:
            idx[size] = drawn
    return idx


def gather(grid: Grid, idx: Indices, column: str, cell: Cell) -> tuple[np.ndarray, np.ndarray]:
    """Values of one column over a cell [(size, model index), ...]: on the data and in every resample.

    Returns:
        The data values, shape (n_points,), and the resampled values, shape (n_boot, n_points).
    """
    on_data = [grid["values"][column][size][model] for size, model in cell]
    resampled = [grid["values"][column][size][model][idx[size]] for size, model in cell]
    return np.concatenate(on_data), np.concatenate(resampled, axis=1)


def cell_rhos(grid: Grid, idx: Indices, cell: Cell, predictors: Sequence[str],
              n_boot: int) -> tuple[int, dict[str, tuple[float | None, np.ndarray]]]:
    """Rank correlation of every predictor with success over one cell.

    Returns:
        (n_points, {predictor: (rho on the data or None, rho in every resample with NaN where undefined)}).
    """
    if not cell:
        return 0, {p: (None, np.full(n_boot, np.nan)) for p in predictors}
    outcome, outcome_boot = gather(grid, idx, OUTCOME, cell)
    outcome_ranks, outcome_boot_ranks = average_ranks(outcome), average_ranks(outcome_boot)
    outcome_constant, outcome_boot_constant = is_constant(outcome), is_constant(outcome_boot)
    rhos = {}
    for predictor in predictors:
        x, x_boot = gather(grid, idx, predictor, cell)
        rho = float(rank_corr(average_ranks(x), outcome_ranks, outcome_constant | is_constant(x)))
        rhos[predictor] = (None if np.isnan(rho) else rho,
                           rank_corr(average_ranks(x_boot), outcome_boot_ranks,
                                     outcome_boot_constant | is_constant(x_boot)))
    return len(outcome), rhos


# ---- One statistic as a record ----
def _record(value: float | None, draws: np.ndarray, n_points: int, key: str, label: str) -> Record:
    """One statistic: point value, and an interval only when it is defined and at most 10% of resamples are not.

    Args:
        value: The statistic on the data, or None if undefined there.
        draws: The statistic in every resample, NaN where undefined, shape (n_boot,).
        n_points: Number of points behind the statistic.
        key: Name under which the value is stored: "rho" or "D".
        label: "confirmatory", "exploratory" or "sensitivity" (see _label).
    """
    draws = np.asarray(draws, dtype=float)
    is_undefined = np.isnan(draws)
    n_undefined = int(is_undefined.sum())
    defined = value is not None
    estimable = defined and n_undefined <= MAX_UNDEFINED * draws.size
    lo = hi = None
    if estimable:
        lo, hi = (float(q) for q in np.quantile(draws[~is_undefined], [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2]))
    status = "estimable" if estimable else (NOT_ESTIMABLE if defined else UNDEFINED)
    return {"label": label, "n_points": int(n_points), "defined": defined, "estimable": estimable, "status": status,
            key: value, "lo": lo, "hi": hi, "share_undefined": n_undefined / draws.size,
            "n_resamples_defined": int(draws.size - n_undefined)}


def _reading(rec: Record) -> str:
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


def interval_text(rec: Record) -> str:
    """The interval of a record as text ('-0.863 to -0.815'), or why there is none."""
    if not rec["defined"]:
        return UNDEFINED
    if not rec["estimable"]:
        return NOT_ESTIMABLE
    return f"{rec['lo']:+.3f} to {rec['hi']:+.3f}"


def mean_over_sizes(per: dict[int, tuple], candidates: Sequence[int], n_boot: int, key: str,
                    label: str) -> tuple[Record, np.ndarray]:
    """Mean of per-size values over the candidate sizes that are usable on the data.

    The point value and every resample average exactly these sizes; a resample where one of them is undefined is
    undefined for the mean.

    Args:
        per: per[s] = (value, draws, n_points, usable) for size s.
        candidates: The sizes that may enter the mean.
        n_boot: Number of resamples (the length of the NaN draws when no size is usable).
        key: "rho" or "D".
        label: Label of the record.

    Returns:
        (record, draws). The record also lists "sizes_candidate", "sizes_used" and "n_sizes_used".
    """
    candidate_sizes = [s for s in candidates if s in per]
    used = [s for s in candidate_sizes if per[s][_USABLE]]
    if used:
        value = float(np.mean([per[s][_VALUE] for s in used]))
        draws = np.mean(np.stack([per[s][_DRAWS] for s in used]), axis=0)
    else:
        value, draws = None, np.full(n_boot, np.nan)
    rec = _record(value, draws, sum(per[s][_N_POINTS] for s in used), key, label)
    rec.update({"sizes_candidate": candidate_sizes, "sizes_used": used, "n_sizes_used": len(used)})
    return rec, draws


# ---- Predictor names and labels ----
def _probe_box(predictor: str) -> str:
    """The probe box a predictor column belongs to, read from its suffix ('primary' when it has none)."""
    return next((box for box, suffix in BOXES.items() if suffix and predictor.endswith(suffix)), "primary")


def _base_predictor(predictor: str) -> str:
    """The predictor name without its probe-box suffix."""
    suffix = BOXES[_probe_box(predictor)]
    return predictor[: -len(suffix)] if suffix else predictor


def _label(kind: str, predictor: str, level: str, group: str) -> str:
    """'sensitivity' for the large and small boxes, 'exploratory' otherwise; the two records that are K1 and K3
    again in the general blocks say so.

    Args:
        kind: "rho" or "D".
        predictor: The predictor (for "D": the rival).
        level: Level key ("a", "b", "c", "d" or "dmean").
        group: Model set or model of the record.
    """
    if level == "b" and group == CONFIRM_SET:
        if kind == "rho" and predictor == MAIN:
            return "confirmatory (same as K1)"
        if kind == "D" and predictor in RIVALS:
            return "confirmatory (same as K3)"
    return "sensitivity" if _probe_box(predictor) != "primary" else "exploratory"


# ---- Descriptive counts and per-size summaries ----
def _stability_counts(stable: np.ndarray, good: np.ndarray) -> dict[str, int]:
    """The four counts of (linearly stable or not) x (success >= 50% or not) over boolean arrays of points."""
    return {"stable_success_ge_50pct": int(np.sum(stable & good)),
            "stable_success_lt_50pct": int(np.sum(stable & ~good)),
            "unstable_success_ge_50pct": int(np.sum(~stable & good)),
            "unstable_success_lt_50pct": int(np.sum(~stable & ~good)), "n_points": int(stable.size)}


def two_by_two(grid: Grid) -> dict[str, Any]:
    """Descriptive counts of lin_stable (primary box) against success >= 50%, overall and per model."""
    per_model = {}
    for i, model in enumerate(grid["models"]):
        stable = np.concatenate([grid["values"]["lin_stable"][size][i] for size in grid["sizes"]]) == 1
        good = np.concatenate([grid["values"][OUTCOME][size][i] for size in grid["sizes"]]) >= 0.5
        per_model[model] = (stable, good)
    overall = _stability_counts(np.concatenate([flags[0] for flags in per_model.values()]),
                                np.concatenate([flags[1] for flags in per_model.values()]))
    return {"overall": overall, "per_model": {model: _stability_counts(*flags) for model, flags in per_model.items()}}


def _describe(size: int, kind: str, name: str, variable: str, x: np.ndarray, idx: np.ndarray,
              bound: float | None) -> dict[str, Any]:
    """Mean, SE over training sets, 95% percentile interval of the mean from the shared indices, range.

    Args:
        size: Training size of the row.
        kind: "model" or "paired_difference".
        name: Model name, or "a - b" for a paired difference.
        variable: The summarized column.
        x: One value per training set, shape (n_sets,).
        idx: The shared resampling indices of this size, shape (n_boot, n_sets).
        bound: The zero-success bound to report, or None.
    """
    mean, se = mean_se(x) if len(x) > 1 else (float(np.mean(x)), None)
    lo, hi = np.quantile(x[idx].mean(axis=1), [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
    return {"size": size, "kind": kind, "name": name, "variable": variable, "n_sets": int(len(x)), "mean": mean,
            "se": se, "lo": float(lo), "hi": float(hi), "min": float(x.min()), "max": float(x.max()),
            "upper95_if_all_zero": bound}


def summarize(grid: Grid, idx: Indices, variables: Sequence[str], n_starts: int = N_STARTS) -> list[dict[str, Any]]:
    """Per size and model; then paired differences (model minus ridge_cv for every other model, forest minus MLP)
    resampled with the same training sets for both models.

    The zero-success bound 1 - 0.05^(1/n_starts) is the exact one-sided 95% bound for one model's rate on n_starts
    starts; I give it only when every training set of that size has zero successes, and never pool the repeated
    rollouts of several training sets.

    Returns:
        The rows of summary_by_size.csv (fields SUMMARY_FIELDS): per size, first every model and variable, then
        every paired difference and variable.
    """
    models = grid["models"]
    contrasts = [(m, REFERENCE) for m in models if m != REFERENCE] if REFERENCE in models else []
    if all(m in models for m in PAIR):
        contrasts.append(PAIR)
    rows = []
    for size in grid["sizes"]:
        for i, model in enumerate(models):
            for variable in variables:
                x = grid["values"][variable][size][i]
                bound = zero_success_upper95(n_starts) if variable in SUCCESS_VARS and x.max() == 0 else None
                rows.append(_describe(size, "model", model, variable, x, idx[size], bound))
        for first, second in contrasts:
            i_first, i_second = models.index(first), models.index(second)
            for variable in variables:
                x = grid["values"][variable][size][i_first] - grid["values"][variable][size][i_second]
                rows.append(_describe(size, "paired_difference", f"{first} - {second}", variable, x, idx[size], None))
    return rows


# ---- The analysis ----
@dataclass
class _Resamples:
    """What every step of analyze() shares: the design found in the input and the correlations of every cell."""
    sizes: list[int]
    models: list[str]
    seeds: dict[int, list[int]]
    groups: dict[str, tuple[str, ...]]      # the model sets all of whose models are present
    cells: dict[CellKey, Cell]
    rho: dict[CellKey, tuple[int, dict[str, tuple[float | None, np.ndarray]]]]   # cell_rhos of every cell
    n_boot: int
    kept_draws: dict[tuple, np.ndarray] | None   # filled only with keep_draws

    def keep(self, key: tuple, draws: np.ndarray) -> None:
        """Remember the resampled values of one statistic, if the caller asked for them."""
        if self.kept_draws is not None:
            self.kept_draws[key] = draws


def _make_cells(sizes: list[int], models: list[str], groups: dict[str, tuple[str, ...]]) -> dict[CellKey, Cell]:
    """Every cell of the design, keyed (level key, group, size or None), in the order the output files use."""
    cells = {}
    for group, group_models in groups.items():
        model_indices = [models.index(m) for m in group_models]
        cells[("a", group, None)] = [(s, i) for s in sizes for i in model_indices]
        cells[("b", group, None)] = [(s, i) for s in sizes if s != EXCLUDED_SIZE for i in model_indices]
    for i, model in enumerate(models):
        cells[("c", model, None)] = [(s, i) for s in sizes]
        for s in sizes:
            cells[("d", model, s)] = [(s, i)]
    return cells


def _correlation_levels(res: _Resamples, predictor: str) -> tuple[dict[str, dict], dict[str, dict[int, tuple]]]:
    """Every rank correlation of one predictor with success.

    Returns:
        The records by level name and group (level d also by size, as text), and per model and size the tuple
        (value, draws, n_points, estimable) that mean_over_sizes reads.
    """
    by_level = {LEVELS[k]: {} for k in ("a", "b", "c", "d", "dmean")}
    per_size = {}
    for level, group, size in res.cells:
        n_points, rhos = res.rho[(level, group, size)]
        value, draws = rhos[predictor]
        res.keep(("rho", predictor, level, group, size), draws)
        rec = _record(value, draws, n_points, "rho", _label("rho", predictor, level, group))
        if level == "d":
            by_level[LEVELS["d"]].setdefault(group, {})[str(size)] = rec
            per_size.setdefault(group, {})[size] = (value, draws, n_points, rec["estimable"])
        else:
            by_level[LEVELS[level]][group] = rec
    for model in res.models:
        rec, draws = mean_over_sizes(per_size[model], res.sizes, res.n_boot, "rho",
                                     _label("rho", predictor, "dmean", model))
        res.keep(("rho", predictor, "dmean", model, None), draws)
        by_level[LEVELS["dmean"]][model] = rec
    return by_level, per_size


def _comparison_levels(res: _Resamples, corr: dict[str, dict], main: str,
                       rival: str) -> tuple[dict[str, dict], dict[str, dict[int, tuple]]]:
    """Every predictor comparison D = rho(main, success) - rho(rival, success), on the same resamples.

    At level d a size is usable for the mean over sizes only when both correlations are estimable there.

    Returns:
        The D records by level name and group (levels a, b, c and the mean of d), and per model and size the
        tuple (value, draws, n_points, usable) that mean_over_sizes reads.
    """
    by_level = {LEVELS[k]: {} for k in ("a", "b", "c", "dmean")}
    per_size = {}
    for level, group, size in res.cells:
        n_points, rhos = res.rho[(level, group, size)]
        (main_value, main_draws), (rival_value, rival_draws) = rhos[main], rhos[rival]
        value = None if main_value is None or rival_value is None else main_value - rival_value
        if level == "d":
            usable = (corr[main][LEVELS["d"]][group][str(size)]["estimable"]
                      and corr[rival][LEVELS["d"]][group][str(size)]["estimable"])
            per_size.setdefault(group, {})[size] = (value, main_draws - rival_draws, n_points, usable)
            continue
        res.keep(("D", rival, level, group, size), main_draws - rival_draws)
        rec = _record(value, main_draws - rival_draws, n_points, "D", _label("D", rival, level, group))
        rec["reading"] = _reading(rec)
        by_level[LEVELS[level]][group] = rec
    for model in res.models:
        rec, draws = mean_over_sizes(per_size[model], res.sizes, res.n_boot, "D", _label("D", rival, "dmean", model))
        rec["reading"] = _reading(rec)
        res.keep(("D", rival, "dmean", model, None), draws)
        by_level[LEVELS["dmean"]][model] = rec
    return by_level, per_size


def _missing_record(key: str, n_boot: int) -> Record:
    """Placeholder for a confirmatory statistic that the input cannot give."""
    rec = _record(None, np.full(n_boot, np.nan), 0, key, "confirmatory")
    rec["note"] = "not computable from this input (a model, size or predictor is missing)"
    return rec


def _k_entry(name: str, rec: Record, key: str, predictor: str, rival: str | None, group: str, level: str,
             models: Sequence[str], sizes: Sequence[int]) -> dict[str, Any]:
    """One confirmatory entry (K1 to K4): the record plus what it is a statistic of.

    Args:
        name: "K1", "K2", "K3" or "K4".
        rec: The record of the statistic.
        key: "rho" or "D".
        predictor: The main predictor.
        rival: The rival predictor of a D, or None.
        group: Model set or model.
        level: Level name (a value of LEVELS).
        models: The models whose points enter.
        sizes: The sizes whose points enter.
    """
    entry = {"name": name, "description": K_TEXT[name].format(rival=rival), "statistic": key,
             "predictor": predictor, "rival": rival, "group": group, "level": level, "models": list(models),
             "sizes": list(sizes)}
    entry.update({k: v for k, v in rec.items() if k not in ("label", "reading")})
    entry.update({"label": "confirmatory", "value": rec[key], "interval": interval_text(rec)})
    if key == "D":
        entry["reading"] = _reading(rec)
    return entry


def _confirmatory(res: _Resamples, corr: dict[str, dict], comp: dict[str, dict], per_rho: dict[str, dict],
                  per_d: dict[str, dict], main: str) -> dict[str, list[dict[str, Any]]]:
    """The six confirmatory statistics of the design: K1, K2 and, for each of the two rivals, K3 and K4.

    Args:
        res: The shared design and correlations.
        corr: Correlation records per predictor (from _correlation_levels).
        comp: D records per rival (from _comparison_levels).
        per_rho: Per predictor, model and size, the level-d correlation tuples.
        per_d: Per rival, model and size, the level-d D tuples.
        main: The main predictor.
    """
    sizes_without_excluded = [s for s in res.sizes if s != EXCLUDED_SIZE]
    proposal_models, forest = list(MODEL_SETS[CONFIRM_SET]), CONFIRM_MODEL
    k1 = corr[main][LEVELS["b"]].get(CONFIRM_SET) or _missing_record("rho", res.n_boot)
    k2, k2_draws = mean_over_sizes(per_rho[main].get(forest, {}), CONFIRM_SIZES, res.n_boot, "rho", "confirmatory")
    res.keep(("K", "K2", main), k2_draws)
    conf = {"K1": [_k_entry("K1", k1, "rho", main, None, CONFIRM_SET, LEVELS["b"], proposal_models,
                            sizes_without_excluded)],
            "K2": [_k_entry("K2", k2, "rho", main, None, forest, LEVELS["dmean"], [forest], k2["sizes_used"])],
            "K3": [], "K4": []}
    for rival in RIVALS:
        k3 = comp[rival][LEVELS["b"]].get(CONFIRM_SET) if rival in comp else None
        conf["K3"].append(_k_entry("K3", k3 or _missing_record("D", res.n_boot), "D", main, rival, CONFIRM_SET,
                                   LEVELS["b"], proposal_models, sizes_without_excluded))
        k4, k4_draws = mean_over_sizes(per_d.get(rival, {}).get(forest, {}), CONFIRM_SIZES, res.n_boot, "D",
                                       "confirmatory")
        res.keep(("K", "K4", rival), k4_draws)
        conf["K4"].append(_k_entry("K4", k4, "D", main, rival, forest, LEVELS["dmean"], [forest], k4["sizes_used"]))
    return conf


def _settings(res: _Resamples, predictors: tuple[str, ...], compared: tuple[str, ...], n_starts: int,
              master: int) -> dict[str, Any]:
    """The 'settings' block of the results: what was computed, in words, for the reader of relation.json."""
    main = predictors[0]
    return {
        "unit": "one training set (size, seed) with all its fitted models",
        "outcome": "success: closed-loop success rate at angle tolerance 0.1 rad (fraction)",
        "predictors": list(predictors), "compared_by_D": list(compared),
        "probe_box_of_predictor": {p: _probe_box(p) for p in predictors[1:]},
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
        "model_sets": {g: list(ms) for g, ms in res.groups.items()},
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
        "bootstrap": {"n_resamples": res.n_boot,
                      "stream": f"child {RELATION_STREAM} of a fresh SeedSequence({master}).spawn({N_STREAMS})",
                      "scheme": "per size, the training sets drawn with replacement within that size; one index "
                                f"array per size, drawn in the order {list(DESIGN_SIZES)}, shared by every "
                                "model, predictor and statistic",
                      "interval": "approximate 95% percentile interval"},
        "sizes": res.sizes, "models": res.models,
        "training_sets_per_size": {str(s): len(res.seeds[s]) for s in res.sizes},
        "n_points": int(sum(len(res.seeds[s]) for s in res.sizes) * len(res.models)),
        "n_test_starts_for_zero_bound": n_starts, "reference_model": REFERENCE,
    }


def analyze(points: pd.DataFrame, n_boot: int = 10_000, predictors: Sequence[str] = PREDICTORS,
            n_starts: int = N_STARTS, master: int = MASTER_SEED, keep_draws: bool = False) -> dict[str, Any]:
    """Every statistic of the design's section 6 from a points table (one row per fitted model).

    The first predictor is compared by D with every later one except the exploratory gain_theta and spec_radius.

    Args:
        points: One row per fitted model: size, seed, model, success, lin_stable and the predictor columns.
        n_boot: Number of bootstrap resamples.
        predictors: The predictor columns; the first is the main one.
        n_starts: Closed-loop test starts per model (for the zero-success bound).
        master: The master seed of the bootstrap stream.
        keep_draws: With keep_draws the resampled values are returned under 'draws' and the index arrays under
            'indices' (not written to files).

    Returns:
        A dict with "settings", "confirmatory" (K1 to K4), "correlations", "comparisons_D",
        "two_by_two_lin_stable_vs_success_ge_50pct", "summary_by_size" and "headline" (the log lines).
    """
    predictors = tuple(predictors)
    main = predictors[0]
    compared = tuple(p for p in predictors[1:] if _base_predictor(p) not in EXPLORATORY_PREDICTORS)
    variables = [v for v in SUMMARY_VARS if v in points.columns]
    grid = make_grid(points, list(dict.fromkeys([OUTCOME, *predictors, *variables, "lin_stable"])))
    idx = draw_indices(grid, n_boot, master)
    sizes, models = grid["sizes"], grid["models"]
    groups = {g: ms for g, ms in MODEL_SETS.items() if all(m in models for m in ms)}
    cells = _make_cells(sizes, models, groups)
    rho = {key: cell_rhos(grid, idx, cell, predictors, n_boot) for key, cell in cells.items()}
    res = _Resamples(sizes=sizes, models=models, seeds=grid["seeds"], groups=groups, cells=cells, rho=rho,
                     n_boot=n_boot, kept_draws={} if keep_draws else None)

    corr, per_rho = {}, {}
    for predictor in predictors:
        corr[predictor], per_rho[predictor] = _correlation_levels(res, predictor)
    comp, per_d = {}, {}
    for rival in compared:
        comp[rival], per_d[rival] = _comparison_levels(res, corr, main, rival)
    conf = _confirmatory(res, corr, comp, per_rho, per_d, main)

    results = {
        "settings": _settings(res, predictors, compared, n_starts, master),
        "confirmatory": conf,
        "correlations": corr,
        "comparisons_D": comp,
        "two_by_two_lin_stable_vs_success_ge_50pct": two_by_two(grid),
        "summary_by_size": summarize(grid, idx, variables, n_starts),
    }
    results["headline"] = headline(results)
    if keep_draws:
        results["draws"] = res.kept_draws
        results["indices"] = idx
    return results


# ---- Log lines ----
def _fmt(rec: Record, key: str) -> str:
    """A record as the text after '=' in a log line: value, interval and share of undefined resamples."""
    if not rec["defined"]:
        return "undefined (success or predictor constant over the points)"
    if not rec["estimable"]:
        return (f"{rec[key]:+.3f}, not estimable (undefined in {rec['share_undefined']:.1%} of resamples; no "
                "interval, no conclusion)")
    return (f"{rec[key]:+.3f} (approximate 95% percentile interval {rec['lo']:+.3f} to {rec['hi']:+.3f}; "
            f"undefined in {rec['share_undefined']:.1%} of resamples)")


def _k_line(entry: dict[str, Any]) -> str:
    """The log line of one confirmatory entry."""
    sizes = ", ".join(map(str, entry["sizes"])) or "none"
    line = (f"{entry['name']} [confirmatory] {entry['description']}. Models {', '.join(entry['models'])}; "
            f"sizes {sizes}; {entry['n_points']} points: {entry['statistic']} = {_fmt(entry, entry['statistic'])}")
    return line + (f" -> {entry['reading']}" if entry["statistic"] == "D" else "")


def headline(results: dict[str, Any]) -> list[str]:
    """K1 to K4 first, then the exploratory lines: level (a), the forest size by size and its mean, D at (a)."""
    settings = results["settings"]
    main = settings["predictors"][0]
    lines = [_k_line(entry) for entries in results["confirmatory"].values() for entry in entries]
    main_corr = results["correlations"][main]
    for group, rec in main_corr[LEVELS["a"]].items():
        lines.append(f"[exploratory] level (a), {group}, {rec['n_points']} points: rho({main}, success) = "
                     f"{_fmt(rec, 'rho')}")
    if "rf" in settings["models"]:
        for size, rec in main_corr[LEVELS["d"]]["rf"].items():
            lines.append(f"[exploratory] forest (d), size {size}, {rec['n_points']} points: rho({main}, success) = "
                         f"{_fmt(rec, 'rho')}")
        forest_mean = main_corr[LEVELS["dmean"]]["rf"]
        lines.append(f"[exploratory] forest (d), mean over sizes {forest_mean['sizes_used']} (defined and "
                     f"estimable, of {forest_mean['sizes_candidate']}): rho = {_fmt(forest_mean, 'rho')}")
    for rival, by_level in results["comparisons_D"].items():
        if _probe_box(rival) == "primary":
            for group, rec in by_level[LEVELS["a"]].items():
                lines.append(f"[exploratory] level (a), {group}: D = rho({main}) - rho({rival}) = "
                             f"{_fmt(rec, 'D')} -> {rec['reading']}")
    return lines


# ---- Flat table ----
def _interval_end(value: float | None, rec: Record) -> float | str:
    """An interval end for the table: the number, or the reason why there is none."""
    return value if value is not None else (UNDEFINED if not rec["defined"] else NOT_ESTIMABLE)


def _row(level: str, model: str, size: Any, name: str, rec: Record, key: str, statistic: str = "",
         description: str = "", sizes_used: Sequence[int] | None = None) -> dict[str, Any]:
    """One row of relation_table.csv (fields TABLE_FIELDS) from a record.

    Args:
        level: Level name (a value of LEVELS).
        model: Model set or model.
        size: The size, or the text of SIZE_TEXT for a pooled level.
        name: Predictor name, or 'D: test_mse vs <rival>'.
        rec: The record.
        key: "rho" or "D"; its value goes to the column rho.
        statistic: "K1" to "K4" for a confirmatory row, else empty.
        description: The text of the confirmatory statistic, else empty.
        sizes_used: The sizes behind the value; by default those the record lists.
    """
    used = rec.get("sizes_used") if sizes_used is None else sizes_used
    return {"level": level, "model": model, "size": size, "predictor": name, "n_points": rec["n_points"],
            "rho": rec[key] if rec["defined"] else UNDEFINED, "lo": _interval_end(rec["lo"], rec),
            "hi": _interval_end(rec["hi"], rec), "share_undefined": rec["share_undefined"], "label": rec["label"],
            "statistic": statistic, "description": description, "sizes_used": ";".join(map(str, used or [])),
            "reading": rec.get("reading", "")}


def flat_table(results: dict[str, Any]) -> list[dict[str, Any]]:
    """relation_table.csv rows: K1 to K4 first, then every correlation, then every D (predictor 'D: test_mse vs
    <rival>', the D value in column rho). lo and hi read 'not estimable' or 'undefined' where there is no interval."""
    main = results["settings"]["predictors"][0]
    rows = []
    for entries in results["confirmatory"].values():
        for entry in entries:
            name = main if entry["statistic"] == "rho" else f"D: {main} vs {entry['rival']}"
            size = SIZE_TEXT["b"] if entry["level"] == LEVELS["b"] else SIZE_TEXT["dmean"]
            rows.append(_row(entry["level"], entry["group"], size, name, entry, entry["statistic"], entry["name"],
                             entry["description"], entry["sizes"]))
    for block, key in ((results["correlations"], "rho"), (results["comparisons_D"], "D")):
        for predictor, by_level in block.items():
            name = predictor if key == "rho" else f"D: {main} vs {predictor}"
            for level in ("a", "b", "c"):
                for group, rec in by_level[LEVELS[level]].items():
                    rows.append(_row(LEVELS[level], group, SIZE_TEXT[level], name, rec, key))
            for model, per_size in by_level.get(LEVELS["d"], {}).items():
                for size, rec in per_size.items():
                    rows.append(_row(LEVELS["d"], model, size, name, rec, key))
            for model, rec in by_level[LEVELS["dmean"]].items():
                rows.append(_row(LEVELS["dmean"], model, SIZE_TEXT["dmean"], name, rec, key))
    return rows
