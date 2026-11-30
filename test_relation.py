"""Tests of the relation analysis on data generated here (values are made up; only the structure is realistic),
plus one check against the committed size-40 per-seed values. Lines starting with RESULT are the numbers I quote.

What the file covers, in the order of its sections: reading the points file, average ranks and Spearman's rho
against scipy; the layout of random stream 7; (a) a monotone relation and independent columns; (b) ties; (c)
constant success; (d) the size effect; (e) the predictor comparison D on shared resamples; (f) the committed
size-40 values; (g) row order, repeatability and the contents of the output files; (h) the 10% rule; (i) the mean
over sizes; (j), (k) what the confirmatory statistics K1 to K4 must not use.

Needs: pendulum_il/ and analyze_relation.py next to this file, numpy, pandas and scipy. Check (f) also reads
results/compare_per_seed.csv and is skipped when that file is absent. The tests write only under pytest's tmp_path.

Run:  python -m pytest -q test_relation.py          (add -s to see the RESULT lines)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from pendulum_il.data import MASTER_SEED
from pendulum_il.relation import (LEVELS, MODELS, TABLE_FIELDS, analyze, average_ranks, draw_indices, flat_table,
                                  gather, make_grid, spearman)

HERE = Path(__file__).parent
COMMITTED = HERE / "results" / "compare_per_seed.csv"
SIZES = (10, 20, 40, 80, 160)            # training sizes of the design (trajectories per training set)
BOX_COLUMNS = ("near_mse", "gain_theta", "gain_omega", "offset", "plane_rms", "gain_error", "spec_radius",
               "lin_stable")
# the columns of sizes_points.csv in the order of the interface; the BOX_COLUMNS come once without a suffix (primary
# box) and once each with the suffixes _large and _small
COLUMNS = (["size", "seed", "model", "setting", "n_train_pairs", "frac_train_clipped", "cv_mse", "test_mse", "success",
            "success_tol005", "success_tol020", "success_tol050", *BOX_COLUMNS]
           + [f"{c}_{box}" for box in ("large", "small") for c in BOX_COLUMNS]
           + ["n_not_converged", "n_ill_conditioned", "seconds"])
# level of the generated test MSE of each model at size 40 (make_points scales it by (40 / size) ** 0.5)
LEVEL_MSE = {"ridge_degree1": 0.14, "ridge_cv": 0.047, "ridge_wide": 0.02, "rf": 0.0125, "mlp": 0.0004}
K_GEN = (-10.5, -2.1)                    # expert gains of the generated data only
# JSON keys of the five levels of the analysis: (a) overall, (b) overall without size 40, (c) within a model with the
# sizes pooled, (d) within a model at one size, and the mean of (d) over sizes
A, B, C, D, DM = (LEVELS[k] for k in ("a", "b", "c", "d", "dmean"))
ALL5, FOUR = "all_five_models", "four_models_of_proposal"       # the two model sets of levels (a) and (b)


# ---- Generated data ----

def make_points(seed: int = 0, sizes: tuple[int, ...] = SIZES, n_seeds: int = 10,
                models: tuple[str, ...] = MODELS) -> pd.DataFrame:
    """A points table with the interface columns: the two eight-setting ridge models never succeed, the MLP mostly
    does, the forest succeeds more often when its MSE is lower; success rates are counts out of 500 starts.
    plane_rms and gain_error are computed from the other columns, so they take no random numbers.

    Args:
        seed: seed of the generator that draws every value of the table.
        sizes: training sizes to include.
        n_seeds: number of training sets per size; their `seed` column runs from 0 to n_seeds - 1.
        models: names of the models to include (keys of LEVEL_MSE).

    Returns:
        One row per (size, training set, model), in that loop order, with the columns COLUMNS.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for size in sizes:
        for set_seed in range(n_seeds):
            for model in models:
                mse_factor = float(np.exp(0.3 * rng.standard_normal()))
                mse = LEVEL_MSE[model] * (40 / size) ** 0.5 * mse_factor
                # NOTE: the whole dict is built for every model, so the forest's normal draw is taken on every row
                p_success = {"ridge_degree1": 0.0, "ridge_cv": 0.0, "ridge_wide": 0.05, "mlp": 0.95,
                             "rf": float(np.clip(1.5 - mse_factor + 0.3 * rng.standard_normal(), 0, 1))}[model]
                rate = lambda prob: float(rng.binomial(500, min(max(prob, 0.0), 1.0)) / 500)  # noqa: E731
                row = {"size": size, "seed": set_seed, "model": model, "setting": "degree=5, alpha=0.01",
                       "n_train_pairs": 200 * size, "frac_train_clipped": 0.09, "cv_mse": mse * 1.05, "test_mse": mse,
                       "success": rate(p_success), "success_tol005": rate(p_success * 0.8),
                       "success_tol020": rate(p_success * 1.05), "success_tol050": rate(p_success * 1.1),
                       "n_not_converged": 0, "n_ill_conditioned": 0, "seconds": 1.5}
                for suffix in ("", "_large", "_small"):
                    spec_radius = (1.02 if model.startswith("ridge") else 0.97) + 0.03 * float(rng.standard_normal())
                    near_mse = mse * 0.3 * float(np.exp(0.5 * rng.standard_normal()))
                    gain_theta = -10.0 + float(rng.standard_normal())
                    gain_omega = -2.0 + 0.1 * float(rng.standard_normal())
                    offset = 0.01 * float(rng.standard_normal())
                    gain_error = float(np.hypot((gain_theta - K_GEN[0]) / K_GEN[0],
                                                (gain_omega - K_GEN[1]) / K_GEN[1]))
                    row.update({f"near_mse{suffix}": near_mse, f"gain_theta{suffix}": gain_theta,
                                f"gain_omega{suffix}": gain_omega, f"offset{suffix}": offset,
                                f"plane_rms{suffix}": 0.5 * near_mse ** 0.5, f"gain_error{suffix}": gain_error,
                                f"spec_radius{suffix}": spec_radius, f"lin_stable{suffix}": int(spec_radius < 1)})
                rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def write_points(df: pd.DataFrame, path: Path) -> None:
    """Write a points table as sizes_points.csv does: interface column order, floats with repr precision.

    Creates the parent folder of `path` if it does not exist.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(df.columns)
        for row in df.itertuples(index=False):
            writer.writerow([repr(float(value)) if isinstance(value, (float, np.floating)) else value
                             for value in row])


def forest_with_few_successes(seed: int, counts: dict[int, int]) -> pd.DataFrame:
    """Generated points where the forest at each size in `counts` has exactly that many nonzero success rates.

    Args:
        seed: seed passed to make_points.
        counts: {size: number of training sets (the first ones by seed) whose forest success rate is nonzero}.
    """
    df = make_points(seed=seed)
    is_forest = df["model"] == "rf"
    for size, n_nonzero in counts.items():
        at_size = is_forest & (df["size"] == size)
        df.loc[at_size, "success"] = 0.0
        nonzero = at_size & (df["seed"] < n_nonzero)
        df.loc[nonzero, "success"] = 0.4 + 0.02 * df.loc[nonzero, "seed"]
    return df


# ---- Reading, ranks and Spearman against scipy ----

def test_read_points_returns_the_written_values_exactly(tmp_path: Path) -> None:
    """read_points gives back the interface columns and, bit for bit, the floats written with repr precision, so
    the analysis works on exactly the values the size run wrote."""
    from analyze_relation import read_points
    df = make_points(seed=9)
    write_points(df, tmp_path / "sizes_points.csv")
    read_back = read_points(tmp_path / "sizes_points.csv")
    assert list(read_back.columns) == COLUMNS
    for column in ("test_mse", "success", "near_mse", "gain_error", "plane_rms", "spec_radius", "gain_error_small"):
        assert np.array_equal(read_back[column].to_numpy(), df[column].to_numpy())
    assert read_back["size"].tolist() == df["size"].tolist() and read_back["setting"].tolist() == df["setting"].tolist()


def test_average_ranks_match_scipy_with_ties() -> None:
    """My average_ranks equals scipy's rankdata(method="average") on rows with many ties, and gives the ranks I
    worked out by hand on one short vector."""
    rng = np.random.default_rng(1)
    x = rng.integers(0, 6, size=(200, 37)).astype(float)       # many ties per row
    assert np.array_equal(average_ranks(x), sps.rankdata(x, axis=1, method="average"))
    short_vector = np.array([0.0, 0.0, 0.0, 0.5, 0.2, 0.2, 1.0])
    assert average_ranks(short_vector).tolist() == [2.0, 2.0, 2.0, 6.0, 4.5, 4.5, 7.0]


def test_spearman_matches_scipy() -> None:
    """spearman agrees with scipy.stats.spearmanr to 1e-12 on 50 samples with ties in x and many exact zeros in y,
    and returns None, not 0, when y is constant."""
    rng = np.random.default_rng(2)
    for _ in range(50):
        x = rng.integers(0, 8, 40).astype(float)
        y = np.where(rng.random(40) < 0.5, 0.0, rng.random(40))
        assert abs(spearman(x, y) - sps.spearmanr(x, y).statistic) < 1e-12
    assert spearman([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) is None


# ---- Stream 7 ----

def test_stream7_layout_fresh_spawn9_child7_sizes_in_design_order() -> None:
    """The resampling indices are the draws of child 7 of a fresh SeedSequence(MASTER_SEED).spawn(9), one
    (n_boot, 10) array per size in the design order, whichever sizes the input holds. This fixes the layout of the
    stream that every interval of the analysis comes from."""
    idx = draw_indices(make_grid(make_points(seed=23), ["success"]), 300)
    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(9)[7])
    for size in SIZES:
        assert np.array_equal(idx[size], rng.integers(0, 10, size=(300, 10)))   # (n_boot, n_seeds)
    # spawn(8)[7] is the same child (spawn key (7,)), so with all five sizes present the arrays are unchanged
    rng_spawn8 = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(8)[7])
    assert all(np.array_equal(idx[size], rng_spawn8.integers(0, 10, size=(300, 10))) for size in SIZES)
    # with size 40 alone, its array is still the third draw of the stream
    only40 = draw_indices(make_grid(make_points(seed=23, sizes=(40,)), ["success"]), 300)
    assert list(only40) == [40] and np.array_equal(only40[40], idx[40])


# ---- (a) Monotone relation and independent columns ----

def test_a_monotone_gives_minus_one_and_tight_interval() -> None:
    """When success is strictly decreasing in test MSE, level (a) gives rho = -1 in both model sets, the interval
    stays at -1 and no resample is undefined."""
    df = make_points(seed=10)
    df["success"] = 1.0 / (1.0 + 100.0 * df["test_mse"])          # strictly decreasing in test_mse
    level_a = analyze(df, n_boot=2000, predictors=("test_mse",))["correlations"]["test_mse"][A]
    rec = level_a[ALL5]
    print(f"RESULT (a) monotone: rho {rec['rho']!r}, interval {rec['lo']!r} to {rec['hi']!r}, "
          f"share undefined {rec['share_undefined']}")
    assert rec["n_points"] == 250 and level_a[FOUR]["n_points"] == 200
    for set_rec in level_a.values():
        assert abs(set_rec["rho"] + 1) < 1e-12 and set_rec["lo"] >= -1 - 1e-12 and set_rec["hi"] <= -1 + 1e-9
        assert set_rec["share_undefined"] == 0 and set_rec["estimable"]


def independent_columns_hits(n_sets: int = 200) -> int:
    """Count how often the level-(a) 95% interval contains 0 when test MSE and success are unrelated.

    Each generated data set has the layout of the real run (all five models, 250 points) with test MSE and success
    drawn independently of each other; the interval uses 1000 resamples. The seeds are fixed, so the count is the
    same on every run. make_draft_numbers.py calls this function for the numbers the draft quotes.

    Args:
        n_sets: number of generated data sets.

    Returns:
        The number of data sets whose interval contains 0.
    """
    hits = 0
    for i_set in range(n_sets):
        df = make_points(seed=1000 + i_set)
        rng = np.random.default_rng(5000 + i_set)
        df["test_mse"] = rng.lognormal(-4, 1, len(df))
        df["success"] = rng.integers(0, 501, len(df)) / 500
        rec = analyze(df, n_boot=1000, predictors=("test_mse",))["correlations"]["test_mse"][A][ALL5]
        hits += rec["lo"] <= 0 <= rec["hi"]
    return int(hits)


def test_a_independent_columns_interval_contains_zero_in_most_sets() -> None:
    """With test MSE and success drawn independently of each other, the level-(a) 95% interval contains 0 in 90% to
    99% of 200 generated data sets, that is, about as often as a 95% interval should."""
    n_sets = 200
    hits = independent_columns_hits(n_sets)
    share = hits / n_sets
    print(f"RESULT (a) independent columns: level-(a) 95% interval (all five models, 250 points) contains 0 in "
          f"{hits} of {n_sets} data sets ({share:.3f}); 1000 resamples each")
    assert 0.90 <= share <= 0.99


# ---- (b) Ties ranked by average ranks ----

def test_b_ties_use_average_ranks_also_inside_resamples() -> None:
    """rho on the data and in the resamples equals scipy's Spearman with average ranks; x is the test MSE and y the
    success of the 250 points, xb and yb the same in every resample. The ridge models give many exact zeros of
    success, and breaking those ties another way would change rho."""
    df = make_points(seed=11)
    res = analyze(df, n_boot=500, predictors=("test_mse",), keep_draws=True)
    grid = make_grid(df, ["success", "test_mse"])
    cell = [(size, i) for size in grid["sizes"] for i in range(len(grid["models"]))]
    y, yb = gather(grid, res["indices"], "success", cell)          # (n_points,), (n_boot, n_points)
    x, xb = gather(grid, res["indices"], "test_mse", cell)
    assert np.mean(y == 0) >= 0.4                                    # ridge models: many exact zeros
    rec = res["correlations"]["test_mse"][A][ALL5]
    assert abs(rec["rho"] - sps.spearmanr(x, y).statistic) < 1e-12
    ordinal = np.corrcoef(sps.rankdata(x, method="ordinal"), sps.rankdata(y, method="ordinal"))[0, 1]
    assert abs(ordinal - rec["rho"]) > 1e-3                          # breaking ties another way changes rho
    draws = res["draws"][("rho", "test_mse", "a", ALL5, None)]      # (n_boot,)
    for j in range(0, 500, 50):                                      # resampled points ranked with duplicates
        assert abs(draws[j] - sps.spearmanr(xb[j], yb[j]).statistic) < 1e-12


# ---- (c) Constant success is undefined, not 0 ----

def test_c_constant_success_is_undefined_where_alone() -> None:
    """ridge_cv never succeeds in the generated data, so every statistic of ridge_cv alone (levels (c) and (d), the
    mean over sizes, D) is reported as undefined, never as 0, in the result and in the flat table. The overall
    levels, where other models vary, stay defined."""
    df = make_points(seed=12)
    assert (df.loc[df["model"] == "ridge_cv", "success"] == 0).all()
    res = analyze(df, n_boot=500)
    for predictor, levels in res["correlations"].items():
        recs = [levels[C]["ridge_cv"], levels[DM]["ridge_cv"], *levels[D]["ridge_cv"].values()]
        for rec in recs:
            assert rec["defined"] is False and rec["rho"] is None and rec["lo"] is None
            assert rec["share_undefined"] == 1.0 and rec["status"] == "undefined"
        assert levels[DM]["ridge_cv"]["n_sizes_used"] == 0
        assert all(overall["defined"] for overall in [*levels[A].values(), *levels[B].values()])
    for levels in res["comparisons_D"].values():
        assert levels[C]["ridge_cv"]["D"] is None and levels[DM]["ridge_cv"]["reading"] == "undefined"
    x = df["test_mse"].to_numpy()
    y = df["success"].to_numpy()
    assert abs(res["correlations"]["test_mse"][A][ALL5]["rho"] - sps.spearmanr(x, y).statistic) < 1e-12
    table = [row for row in flat_table(res) if row["model"] == "ridge_cv"]
    assert table and all(row["rho"] == "undefined" for row in table)


def test_c_resample_made_constant_is_counted_not_zero() -> None:
    """A resample that draws none of the three training sets with nonzero success is constant: it is counted as
    undefined (share about 0.7^10) and left out of the interval, not entered as rho = 0."""
    df = forest_with_few_successes(13, {40: 3})                     # three non-zero training sets of ten
    res = analyze(df, n_boot=4000, predictors=("test_mse",), keep_draws=True)
    rec = res["correlations"]["test_mse"][D]["rf"]["40"]
    draws = res["draws"][("rho", "test_mse", "d", "rf", 40)]        # (n_boot,), NaN where undefined
    assert rec["defined"] and rec["estimable"] and abs(rec["share_undefined"] - 0.7 ** 10) < 0.01
    defined_draws = draws[~np.isnan(draws)]
    assert 0 < np.isnan(draws).sum() and rec["n_resamples_defined"] == defined_draws.size
    assert [rec["lo"], rec["hi"]] == np.quantile(defined_draws, [0.025, 0.975]).tolist()


# ---- (d) Size effect: strong at (c), none at (d) ----

def size_effect_points(seed: int = 14) -> pd.DataFrame:
    """Forest points where MSE falls and success rises with size, but the two are independent within a size."""
    df = make_points(seed=seed)
    rng = np.random.default_rng(seed + 100)
    for step, size in enumerate(SIZES):
        mask = (df["model"] == "rf") & (df["size"] == size)
        n_rows = int(mask.sum())
        df.loc[mask, "test_mse"] = 0.02 / 2 ** step * np.exp(0.1 * rng.standard_normal(n_rows))
        df.loc[mask, "success"] = (np.round(np.clip(0.1 + 0.2 * step + 0.03 * rng.standard_normal(n_rows), 0, 1) * 500)
                                   / 500)
    return df


def test_d_size_effect_shows_at_c_but_not_at_d() -> None:
    """A relation that exists only because both columns move with size shows at level (c), where the sizes are
    pooled (rho below -0.8), and not in the mean of level (d), which looks within each size (interval contains 0)."""
    res = analyze(size_effect_points(), n_boot=2000, predictors=("test_mse",))
    levels = res["correlations"]["test_mse"]
    pooled, mean_d = levels[C]["rf"], levels[DM]["rf"]
    rho_by_size = {size: round(rec["rho"], 3) for size, rec in levels[D]["rf"].items()}
    print(f"RESULT (d) size effect: level (c) forest rho {pooled['rho']:+.3f} "
          f"({pooled['lo']:+.3f} to {pooled['hi']:+.3f}); "
          f"level (d) per size {rho_by_size}; mean over {mean_d['n_sizes_used']} sizes {mean_d['rho']:+.3f} "
          f"({mean_d['lo']:+.3f} to {mean_d['hi']:+.3f})")
    assert pooled["rho"] < -0.8 and pooled["hi"] < 0
    assert abs(mean_d["rho"]) < 0.3 and mean_d["lo"] <= 0 <= mean_d["hi"] and mean_d["n_sizes_used"] == 5


# ---- (e) D uses the same resamples for both predictors ----

def test_e_D_of_a_predictor_with_itself_is_zero_in_every_resample() -> None:
    """D = rho(test_mse, success) - rho(rival, success) is computed on the same resampled training sets for both
    predictors: against a copy of test_mse it is exactly 0 in every resample, and against near_mse its draws are
    the difference of the two predictors' rho draws (up to rounding for the mean over sizes)."""
    df = make_points(seed=15)
    df["mse_copy"] = df["test_mse"]
    res = analyze(df, n_boot=1000, predictors=("test_mse", "mse_copy", "near_mse"), keep_draws=True)
    all_draws = res["draws"]
    n_checked = n_mean = 0
    for key, draws in all_draws.items():
        if len(key) != 5:                                            # the K2 and K4 draws
            continue
        kind, name, level, model, size = key
        if kind == "D" and name == "mse_copy":
            base = all_draws[("rho", "test_mse", level, model, size)]
            assert np.array_equal(np.isnan(draws), np.isnan(base))
            assert np.all(draws[~np.isnan(draws)] == 0.0)
            n_checked += 1
        if kind == "D" and name == "near_mse":
            rho_difference = (all_draws[("rho", "test_mse", level, model, size)]
                              - all_draws[("rho", "near_mse", level, model, size)])
            if level != "dmean":
                assert np.array_equal(draws, rho_difference, equal_nan=True)
            elif (res["comparisons_D"]["near_mse"][DM][model]["sizes_used"]
                  == res["correlations"]["test_mse"][DM][model]["sizes_used"]
                  == res["correlations"]["near_mse"][DM][model]["sizes_used"]):
                # same sizes: mean of differences against difference of means, equal up to rounding
                assert np.allclose(draws, rho_difference, rtol=0, atol=1e-12, equal_nan=True)
                n_mean += 1
    assert n_checked == 2 * 2 + 5 + 5 and n_mean >= 3
    rec = res["comparisons_D"]["mse_copy"][A][ALL5]
    assert rec["D"] == 0.0 and rec["lo"] == 0.0 and rec["hi"] == 0.0 and rec["reading"] == "tie"


def test_e_paired_differences_use_the_shared_indices() -> None:
    """The interval of a paired difference (forest minus MLP) is the percentile interval of the mean difference
    over the shared index arrays, so both models are resampled with the same training sets. The same loop checks
    the exact zero-success bound 1 - 0.05^(1/500) of ridge_cv."""
    df = make_points(seed=16)
    res = analyze(df, n_boot=1000, predictors=("test_mse",), keep_draws=True)
    idx = draw_indices(make_grid(df, ["success"]), 1000)
    for size in SIZES:
        assert np.array_equal(idx[size], res["indices"][size])
        at_size = df[df["size"] == size].set_index(["model", "seed"]).sort_index()
        differences = (at_size.loc["rf", "success"] - at_size.loc["mlp", "success"]).to_numpy()   # (n_seeds,)
        row = next(summary for summary in res["summary_by_size"]
                   if summary["size"] == size and summary["name"] == "rf - mlp" and summary["variable"] == "success")
        assert [row["lo"], row["hi"]] == np.quantile(differences[idx[size]].mean(axis=1), [0.025, 0.975]).tolist()
        zero_row = next(summary for summary in res["summary_by_size"]
                        if summary["size"] == size and summary["name"] == "ridge_cv"
                        and summary["variable"] == "success")
        assert zero_row["upper95_if_all_zero"] == 1 - 0.05 ** (1 / 500)


# ---- (f) Committed size-40 values, forest minus ridge_cv ----

def test_f_paired_differences_reproduce_committed_size40() -> None:
    """On the committed size-40 per-seed values, my mean difference forest minus ridge_cv equals the committed one
    exactly, and my interval (stream 7) ends within a tenth of the committed interval's width of the committed
    ends (stream 4). `mine` holds my summary rows and `old` the (mean, lower end, upper end) of the committed run,
    redrawn here from stream 4; the redrawn values first have to match the committed log to its printed digits."""
    if not COMMITTED.exists():
        pytest.skip("committed per-seed table not present")
    from pendulum_il.compare import paired_bootstrap_joint
    from pendulum_il.stats import bootstrap_ci
    with open(COMMITTED, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    methods = ("ridge_degree1", "ridge_cv", "rf", "mlp")
    df = make_points(seed=17, sizes=(40,), models=methods)
    for committed_row in rows:
        for model in methods:
            at_cell = (df["seed"] == int(committed_row["seed"])) & (df["model"] == model)
            df.loc[at_cell, "test_mse"] = float(committed_row[f"{model}_test_mse"])
            df.loc[at_cell, "success"] = float(committed_row[f"{model}_success"])
    res = analyze(df, n_boot=10_000, predictors=("test_mse",))
    mine = {summary["variable"]: summary for summary in res["summary_by_size"] if summary["name"] == "rf - ridge_cv"}
    # the committed run, redrawn in its own order from stream 4 (eight single-model intervals, then the two joints)
    stream4_rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(5)[4])
    values = {(method, variable): [float(row[f"{method}_{variable}"]) for row in rows]
              for method in methods for variable in ("test_mse", "success")}
    for model in methods:
        bootstrap_ci(values[(model, "test_mse")], stream4_rng)
        bootstrap_ci(values[(model, "success")], stream4_rng)
    others = [method for method in methods if method != "ridge_cv"]
    old = {variable: paired_bootstrap_joint(values[("ridge_cv", variable)],
                                            {method: values[(method, variable)] for method in others},
                                            stream4_rng)["rf"]
           for variable in ("test_mse", "success")}
    # committed log: "rf minus ridge_cv: MSE -0.0340 (paired 95% boot -0.0371 to -0.0305),
    #                 success +0.434 (+0.208 to +0.650)"
    assert [f"{x:+.4f}" for x in old["test_mse"]] == ["-0.0340", "-0.0371", "-0.0305"]
    assert [f"{x:+.3f}" for x in old["success"]] == ["+0.434", "+0.208", "+0.650"]
    for v in ("test_mse", "success"):
        assert mine[v]["mean"] == old[v][0]                       # exact, same floating-point operations
        print(f"RESULT (f) rf - ridge_cv {v}: mean {mine[v]['mean']!r} (committed {old[v][0]!r}); interval stream 7 "
              f"{mine[v]['lo']:.6f} to {mine[v]['hi']:.6f}, committed stream 4 {old[v][1]:.6f} to {old[v][2]:.6f}; "
              f"ends differ by {mine[v]['lo'] - old[v][1]:+.6f} and {mine[v]['hi'] - old[v][2]:+.6f}")
        width = old[v][2] - old[v][1]
        assert abs(mine[v]["lo"] - old[v][1]) < 0.1 * width and abs(mine[v]["hi"] - old[v][2]) < 0.1 * width


# ---- (g) Row order, determinism, file names ----

def _files(folder: Path) -> dict[str, bytes]:
    """The bytes of the four files that analyze_relation.run writes into `folder`, by file name."""
    return {name: (folder / name).read_bytes() for name in
            ("relation.json", "relation_table.csv", "summary_by_size.csv", "relation_log.txt")}


def test_g_row_order_and_repeat_give_identical_outputs(tmp_path: Path) -> None:
    """A second run on the same input writes byte-identical files, and shuffling the rows of the input changes
    nothing but the stored hash of the input file. So no result depends on the row order of sizes_points.csv."""
    from analyze_relation import run
    df = make_points(seed=18)
    shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
    res_ordered = analyze(df, n_boot=500)
    res_shuffled = analyze(shuffled, n_boot=500)
    assert json.dumps(res_ordered) == json.dumps(res_shuffled)
    for name, frame in (("one", df), ("two", df), ("shuffled", shuffled)):
        write_points(frame, tmp_path / name / "results" / "sizes_points.csv")
        run(tmp_path / name / "results", 500, "python analyze_relation.py", "2026-01-01T00:00:00-05:00")
    one, two, shuffled_files = (_files(tmp_path / run_name / "results") for run_name in ("one", "two", "shuffled"))
    assert one == two                                                # repeat: byte-identical
    sha = json.loads(one["relation.json"])["settings"]["input_sha256"]
    sha_shuffled = json.loads(shuffled_files["relation.json"])["settings"]["input_sha256"]
    assert sha != sha_shuffled
    for file_name in one:                                            # shuffled rows: only the input hash differs
        assert one[file_name] == shuffled_files[file_name].replace(sha_shuffled.encode(), sha.encode())


def test_outputs_carry_every_statistic_by_name(tmp_path: Path) -> None:
    """relation.json holds every predictor, level, model set and D comparison by name and in the expected order,
    with the right label (sensitivity for the large and small boxes, exploratory otherwise); the table file starts
    with TABLE_FIELDS and the summary has the five paired differences."""
    from analyze_relation import run
    write_points(make_points(seed=19), tmp_path / "sizes_points.csv")
    run(tmp_path, 300, "python analyze_relation.py", "2026-01-01T00:00:00-05:00")
    res = json.loads((tmp_path / "relation.json").read_text(encoding="utf-8"))
    predictors = ("test_mse", "near_mse", "gain_error", "gain_theta", "spec_radius", "near_mse_large",
                  "gain_error_large", "near_mse_small", "gain_error_small")
    assert tuple(res["correlations"]) == predictors
    for predictor in predictors:
        levels = res["correlations"][predictor]
        assert set(levels) == {A, B, C, D, DM} and set(levels[D]["rf"]) == {str(size) for size in SIZES}
        assert set(levels[A]) == set(levels[B]) == {FOUR, ALL5}
        expected_label = "sensitivity" if predictor.endswith(("_large", "_small")) else "exploratory"
        assert levels[A][ALL5]["label"] == levels[C]["rf"]["label"] == levels[DM]["rf"]["label"] == expected_label
    assert tuple(res["comparisons_D"]) == ("near_mse", "gain_error", "near_mse_large", "gain_error_large",
                                           "near_mse_small", "gain_error_small")
    for rival, levels in res["comparisons_D"].items():
        assert set(levels) == {A, B, C, DM}
    assert res["two_by_two_lin_stable_vs_success_ge_50pct"]["overall"]["n_points"] == 250
    assert len(res["settings"]["input_sha256"]) == 64 and len(res["headline"]) == 6 + 2 + 5 + 1 + 2 * 2
    with open(tmp_path / "relation_table.csv", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == TABLE_FIELDS
    names = {row["name"] for row in res["summary_by_size"]}
    assert {"rf - ridge_cv", "mlp - ridge_cv", "ridge_wide - ridge_cv", "ridge_degree1 - ridge_cv",
            "rf - mlp"} <= names


def test_confirmatory_block_comes_first_in_json_table_and_log(tmp_path: Path) -> None:
    """The confirmatory statistics K1 to K4 come first in relation.json, in the table and in the log, carry the
    eight fields listed below, and use neither size 40 nor ridge_wide. In the names k3n, k3g, k4n and k4g, n and g
    stand for the rivals near_mse and gain_error of K3 and K4."""
    from analyze_relation import run
    write_points(make_points(seed=19), tmp_path / "sizes_points.csv")
    run(tmp_path, 300, "python analyze_relation.py", "2026-01-01T00:00:00-05:00")
    res = json.loads((tmp_path / "relation.json").read_text(encoding="utf-8"))
    conf = res["confirmatory"]
    assert list(res)[:2] == ["settings", "confirmatory"]
    assert list(conf) == ["K1", "K2", "K3", "K4"] and [len(group) for group in conf.values()] == [1, 1, 2, 2]
    entries = [entry for group in conf.values() for entry in group]
    for entry in entries:
        for field in ("name", "description", "models", "sizes", "n_points", "value", "interval", "share_undefined"):
            assert field in entry
        assert entry["label"] == "confirmatory" and 40 not in entry["sizes"] and "ridge_wide" not in entry["models"]
    k1, k2, (k3n, k3g), (k4n, k4g) = conf["K1"][0], conf["K2"][0], conf["K3"], conf["K4"]
    assert k1["n_points"] == 160 and k3n["n_points"] == k3g["n_points"] == 160
    assert k1["value"] == res["correlations"]["test_mse"][B][FOUR]["rho"]
    assert (k3n["rival"], k3g["rival"], k4n["rival"], k4g["rival"]) == ("near_mse", "gain_error") * 2
    assert k2["models"] == ["rf"] and set(k2["sizes"]) <= {10, 20, 80, 160}
    for entry in (k3n, k3g, k4n, k4g):
        assert entry["reading"] in ("rival better", "test MSE better", "tie", "not estimable", "undefined")
    with open(tmp_path / "relation_table.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["statistic"] for row in rows[:6]] == ["K1", "K2", "K3", "K3", "K4", "K4"]
    assert all(row["label"] == "confirmatory" for row in rows[:6]) and all(row["statistic"] == "" for row in rows[6:])
    assert {row["label"] for row in rows[6:]} == {"exploratory", "sensitivity", "confirmatory (same as K1)",
                                                  "confirmatory (same as K3)"}
    log = (tmp_path / "relation_log.txt").read_text(encoding="utf-8").splitlines()
    head = log[log.index(next(line for line in log if line.startswith("headline"))) + 1:]
    assert [line.split()[0] for line in head[:6]] == ["K1", "K2", "K3", "K3", "K4", "K4"]
    assert all(line.lstrip().startswith("[exploratory]") for line in head[6:])


# ---- (h) The 10% rule ----

def test_h_one_success_in_ten_is_not_estimable_three_is_estimable() -> None:
    """A correlation that is undefined in more than 10% of the resamples gets its point value but no interval: with
    one nonzero success in ten training sets the share is about 0.9^10 = 0.349 (not estimable), with three about
    0.7^10 = 0.028 (estimable). The means over sizes then leave out the size that is not estimable."""
    df = forest_with_few_successes(20, {10: 1, 20: 3})
    res = analyze(df, n_boot=10_000, predictors=("test_mse", "near_mse", "gain_error"))
    by_size = res["correlations"]["test_mse"][D]["rf"]
    one, three = by_size["10"], by_size["20"]
    print(f"RESULT (h) one nonzero success in ten: rho {one['rho']:+.3f}, status {one['status']}, share undefined "
          f"{one['share_undefined']:.4f} (0.9^10 = {0.9 ** 10:.4f}); three nonzero: rho {three['rho']:+.3f}, "
          f"status {three['status']}, share undefined {three['share_undefined']:.4f} (0.7^10 = {0.7 ** 10:.4f}), "
          f"interval {three['lo']:+.3f} to {three['hi']:+.3f}")
    assert one["defined"] and not one["estimable"] and one["status"] == "not estimable"
    assert one["lo"] is None and one["hi"] is None and abs(one["share_undefined"] - 0.349) < 0.01
    assert three["estimable"] and three["lo"] is not None and abs(three["share_undefined"] - 0.7 ** 10) < 0.005
    row = next(table_row for table_row in flat_table(res)
               if table_row["level"] == D and table_row["model"] == "rf" and table_row["size"] == "10"
               and table_row["predictor"] == "test_mse")
    assert row["lo"] == row["hi"] == "not estimable" and row["rho"] == one["rho"]
    assert res["confirmatory"]["K2"][0]["sizes_used"] == [20, 80, 160]
    assert res["correlations"]["test_mse"][DM]["rf"]["sizes_used"] == [20, 40, 80, 160]


# ---- (i) The mean over sizes: same sizes everywhere ----

def test_i_mean_over_sizes_averages_the_same_sizes_in_value_and_resamples() -> None:
    """The mean over sizes (the exploratory mean of level (d), K2 and K4) averages exactly the usable sizes, the
    same ones in the point value and in every resample, and a resample is undefined for the mean when one of these
    sizes is undefined in it. Otherwise the value and its interval would describe different sets of sizes."""
    df = forest_with_few_successes(21, {10: 1, 20: 3})
    res = analyze(df, n_boot=4000, predictors=("test_mse", "near_mse", "gain_error"), keep_draws=True)
    all_draws, levels = res["draws"], res["correlations"]["test_mse"]
    for name, used, rec, draws in (
            ("exploratory mean", [20, 40, 80, 160], levels[DM]["rf"],
             all_draws[("rho", "test_mse", "dmean", "rf", None)]),
            ("K2", [20, 80, 160], res["confirmatory"]["K2"][0], all_draws[("K", "K2", "test_mse")])):
        assert rec["sizes_used"] == used
        per_size = np.stack([all_draws[("rho", "test_mse", "d", "rf", size)] for size in used])   # (n_used, n_boot)
        assert rec["rho"] == float(np.mean([levels[D]["rf"][str(size)]["rho"] for size in used]))
        assert np.array_equal(draws, np.mean(per_size, axis=0), equal_nan=True)
        union = np.isnan(per_size).any(axis=0)                       # size 20 undefined in about 2.8%
        assert np.array_equal(np.isnan(draws), union) and union.sum() > 0
        assert rec["share_undefined"] == union.sum() / union.size
        print(f"RESULT (i) {name}: sizes {used}, rho {rec['rho']:+.4f}, share undefined {rec['share_undefined']:.4f}"
              f" (= resamples where one of these sizes is undefined)")
    for rival in ("near_mse", "gain_error"):
        k4 = next(entry for entry in res["confirmatory"]["K4"] if entry["rival"] == rival)
        both = [size for size in (10, 20, 80, 160) if levels[D]["rf"][str(size)]["estimable"]
                and res["correlations"][rival][D]["rf"][str(size)]["estimable"]]
        assert k4["sizes_used"] == both and 10 not in both
        differences = np.stack([all_draws[("rho", "test_mse", "d", "rf", size)]
                                - all_draws[("rho", rival, "d", "rf", size)] for size in both])
        assert np.array_equal(all_draws[("K", "K4", rival)], np.mean(differences, axis=0), equal_nan=True)
        assert k4["D"] == float(np.mean([levels[D]["rf"][str(size)]["rho"]
                                          - res["correlations"][rival][D]["rf"][str(size)]["rho"]
                                          for size in both]))


# ---- (j), (k) What K1 to K4 must not use ----

def _scramble(df: pd.DataFrame, mask: pd.Series, seed: int) -> pd.DataFrame:
    """A copy of `df` in which test_mse, success and four of the rival columns are replaced by random values in
    the rows where `mask` is True."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    n_rows = int(mask.sum())
    df.loc[mask, "test_mse"] = rng.lognormal(-4, 1, n_rows)
    df.loc[mask, "success"] = rng.integers(0, 501, n_rows) / 500
    for column in ("near_mse", "gain_error", "near_mse_large", "gain_error_small"):
        df.loc[mask, column] = rng.lognormal(-3, 1, n_rows)
    return df


def test_j_confirmatory_statistics_use_no_size40_row() -> None:
    """Replacing every size-40 row by random values leaves the confirmatory block unchanged to the last digit,
    while level (a), which uses size 40, changes: K1 to K4 use no size-40 row."""
    df = make_points(seed=22)
    before = analyze(df, n_boot=2000)
    after = analyze(_scramble(df, df["size"] == 40, 7), n_boot=2000)
    assert json.dumps(before["confirmatory"]) == json.dumps(after["confirmatory"])
    a_before, a_after = (res["correlations"]["test_mse"][A] for res in (before, after))
    print(f"RESULT (j) size-40 rows changed: K1 {before['confirmatory']['K1'][0]['value']:+.4f} -> "
          f"{after['confirmatory']['K1'][0]['value']:+.4f}; level (a) four models {a_before[FOUR]['rho']:+.4f} -> "
          f"{a_after[FOUR]['rho']:+.4f}, all five {a_before[ALL5]['rho']:+.4f} -> {a_after[ALL5]['rho']:+.4f}")
    assert a_before[FOUR]["rho"] != a_after[FOUR]["rho"] and a_before[ALL5]["rho"] != a_after[ALL5]["rho"]


def test_k_K1_and_K3_use_no_ridge_wide_row() -> None:
    """Replacing every ridge_wide row by random values leaves the confirmatory block and the four-model record of
    level (a) unchanged, while the five-model record changes: K1 to K4 use the four models of the proposal only."""
    df = make_points(seed=24)
    before = analyze(df, n_boot=2000)
    after = analyze(_scramble(df, df["model"] == "ridge_wide", 8), n_boot=2000)
    assert json.dumps(before["confirmatory"]) == json.dumps(after["confirmatory"])
    a_before, a_after = (res["correlations"]["test_mse"][A] for res in (before, after))
    assert a_before[FOUR] == a_after[FOUR] and a_before[ALL5]["rho"] != a_after[ALL5]["rho"]
    print(f"RESULT (k) ridge_wide rows changed: K1 {before['confirmatory']['K1'][0]['value']:+.4f} unchanged, "
          f"K3 near_mse {before['confirmatory']['K3'][0]['value']:+.4f} unchanged; level (a) all five "
          f"{a_before[ALL5]['rho']:+.4f} -> {a_after[ALL5]['rho']:+.4f}")
