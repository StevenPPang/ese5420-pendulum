"""Tests of the relation analysis on data generated here (values are made up; only the structure is realistic),
plus one check against the committed size-40 per-seed values. Lines starting with RESULT are the numbers I quote."""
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
SIZES = (10, 20, 40, 80, 160)
BOX_COLUMNS = ("near_mse", "gain_theta", "gain_omega", "offset", "plane_rms", "gain_error", "spec_radius",
               "lin_stable")
COLUMNS = (["size", "seed", "model", "setting", "n_train_pairs", "frac_train_clipped", "cv_mse", "test_mse", "success",
            "success_tol005", "success_tol020", "success_tol050", *BOX_COLUMNS]
           + [f"{c}_{box}" for box in ("large", "small") for c in BOX_COLUMNS]
           + ["n_not_converged", "n_ill_conditioned", "seconds"])
LEVEL_MSE = {"ridge_degree1": 0.14, "ridge_cv": 0.047, "ridge_wide": 0.02, "rf": 0.0125, "mlp": 0.0004}
K_GEN = (-10.5, -2.1)                    # expert gains of the generated data only
A, B, C, D, DM = (LEVELS[k] for k in ("a", "b", "c", "d", "dmean"))
ALL5, FOUR = "all_five_models", "four_models_of_proposal"


def make_points(seed=0, sizes=SIZES, n_seeds=10, models=MODELS):
    """A points table with the interface columns: the two eight-setting ridge models never succeed, the MLP mostly
    does, the forest succeeds more often when its MSE is lower; success rates are counts out of 500 starts.
    plane_rms and gain_error are computed from the other columns, so they take no random numbers."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in sizes:
        for k in range(n_seeds):
            for m in models:
                rel = float(np.exp(0.3 * rng.standard_normal()))
                mse = LEVEL_MSE[m] * (40 / s) ** 0.5 * rel
                p = {"ridge_degree1": 0.0, "ridge_cv": 0.0, "ridge_wide": 0.05, "mlp": 0.95,
                     "rf": float(np.clip(1.5 - rel + 0.3 * rng.standard_normal(), 0, 1))}[m]
                rate = lambda q: float(rng.binomial(500, min(max(q, 0.0), 1.0)) / 500)  # noqa: E731
                row = {"size": s, "seed": k, "model": m, "setting": "degree=5, alpha=0.01", "n_train_pairs": 200 * s,
                       "frac_train_clipped": 0.09, "cv_mse": mse * 1.05, "test_mse": mse, "success": rate(p),
                       "success_tol005": rate(p * 0.8), "success_tol020": rate(p * 1.05),
                       "success_tol050": rate(p * 1.1), "n_not_converged": 0, "n_ill_conditioned": 0,
                       "seconds": 1.5}
                for suffix in ("", "_large", "_small"):
                    sr = (1.02 if m.startswith("ridge") else 0.97) + 0.03 * float(rng.standard_normal())
                    near = mse * 0.3 * float(np.exp(0.5 * rng.standard_normal()))
                    gt = -10.0 + float(rng.standard_normal())
                    go = -2.0 + 0.1 * float(rng.standard_normal())
                    off = 0.01 * float(rng.standard_normal())
                    ge = float(np.hypot((gt - K_GEN[0]) / K_GEN[0], (go - K_GEN[1]) / K_GEN[1]))
                    row.update({f"near_mse{suffix}": near, f"gain_theta{suffix}": gt, f"gain_omega{suffix}": go,
                                f"offset{suffix}": off, f"plane_rms{suffix}": 0.5 * near ** 0.5,
                                f"gain_error{suffix}": ge, f"spec_radius{suffix}": sr,
                                f"lin_stable{suffix}": int(sr < 1)})
                rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def write_points(df, path):
    """Write a points table as sizes_points.csv does: interface column order, floats with repr precision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(df.columns)
        for row in df.itertuples(index=False):
            w.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in row])


def forest_with_few_successes(seed, counts):
    """Generated points where the forest at each size in `counts` has exactly that many nonzero success rates."""
    df = make_points(seed=seed)
    rf = df["model"] == "rf"
    for s, k in counts.items():
        at = rf & (df["size"] == s)
        df.loc[at, "success"] = 0.0
        nz = at & (df["seed"] < k)
        df.loc[nz, "success"] = 0.4 + 0.02 * df.loc[nz, "seed"]
    return df


# ---------------------------------------------------------------- reading, ranks and Spearman against scipy

def test_read_points_returns_the_written_values_exactly(tmp_path):
    from analyze_relation import read_points
    df = make_points(seed=9)
    write_points(df, tmp_path / "sizes_points.csv")
    back = read_points(tmp_path / "sizes_points.csv")
    assert list(back.columns) == COLUMNS
    for c in ("test_mse", "success", "near_mse", "gain_error", "plane_rms", "spec_radius", "gain_error_small"):
        assert np.array_equal(back[c].to_numpy(), df[c].to_numpy())
    assert back["size"].tolist() == df["size"].tolist() and back["setting"].tolist() == df["setting"].tolist()


def test_average_ranks_match_scipy_with_ties():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 6, size=(200, 37)).astype(float)       # many ties per row
    assert np.array_equal(average_ranks(x), sps.rankdata(x, axis=1, method="average"))
    v = np.array([0.0, 0.0, 0.0, 0.5, 0.2, 0.2, 1.0])
    assert average_ranks(v).tolist() == [2.0, 2.0, 2.0, 6.0, 4.5, 4.5, 7.0]


def test_spearman_matches_scipy():
    rng = np.random.default_rng(2)
    for _ in range(50):
        x = rng.integers(0, 8, 40).astype(float)
        y = np.where(rng.random(40) < 0.5, 0.0, rng.random(40))
        assert abs(spearman(x, y) - sps.spearmanr(x, y).statistic) < 1e-12
    assert spearman([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) is None


# ---------------------------------------------------------------- stream 7

def test_stream7_layout_fresh_spawn9_child7_sizes_in_design_order():
    idx = draw_indices(make_grid(make_points(seed=23), ["success"]), 300)
    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(9)[7])
    for s in SIZES:
        assert np.array_equal(idx[s], rng.integers(0, 10, size=(300, 10)))
    # spawn(8)[7] is the same child (spawn key (7,)), so with all five sizes present the arrays are unchanged
    old = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(8)[7])
    assert all(np.array_equal(idx[s], old.integers(0, 10, size=(300, 10))) for s in SIZES)
    # with size 40 alone, its array is still the third draw of the stream
    only40 = draw_indices(make_grid(make_points(seed=23, sizes=(40,)), ["success"]), 300)
    assert list(only40) == [40] and np.array_equal(only40[40], idx[40])


# ---------------------------------------------------------------- (a) monotone relation and independent columns

def test_a_monotone_gives_minus_one_and_tight_interval():
    df = make_points(seed=10)
    df["success"] = 1.0 / (1.0 + 100.0 * df["test_mse"])          # strictly decreasing in test_mse
    lv = analyze(df, n_boot=2000, predictors=("test_mse",))["correlations"]["test_mse"][A]
    rec = lv[ALL5]
    print(f"RESULT (a) monotone: rho {rec['rho']!r}, interval {rec['lo']!r} to {rec['hi']!r}, "
          f"share undefined {rec['share_undefined']}")
    assert rec["n_points"] == 250 and lv[FOUR]["n_points"] == 200
    for r in lv.values():
        assert abs(r["rho"] + 1) < 1e-12 and r["lo"] >= -1 - 1e-12 and r["hi"] <= -1 + 1e-9
        assert r["share_undefined"] == 0 and r["estimable"]


def test_a_independent_columns_interval_contains_zero_in_most_sets():
    n_sets, hits = 200, 0
    for k in range(n_sets):
        df = make_points(seed=1000 + k)
        rng = np.random.default_rng(5000 + k)
        df["test_mse"] = rng.lognormal(-4, 1, len(df))
        df["success"] = rng.integers(0, 501, len(df)) / 500
        rec = analyze(df, n_boot=1000, predictors=("test_mse",))["correlations"]["test_mse"][A][ALL5]
        hits += rec["lo"] <= 0 <= rec["hi"]
    share = hits / n_sets
    print(f"RESULT (a) independent columns: level-(a) 95% interval (all five models, 250 points) contains 0 in "
          f"{hits} of {n_sets} data sets ({share:.3f}); 1000 resamples each")
    assert 0.90 <= share <= 0.99


# ---------------------------------------------------------------- (b) ties ranked by average ranks

def test_b_ties_use_average_ranks_also_inside_resamples():
    df = make_points(seed=11)
    res = analyze(df, n_boot=500, predictors=("test_mse",), keep_draws=True)
    grid = make_grid(df, ["success", "test_mse"])
    cell = [(s, i) for s in grid["sizes"] for i in range(len(grid["models"]))]
    y, yb = gather(grid, res["indices"], "success", cell)
    x, xb = gather(grid, res["indices"], "test_mse", cell)
    assert np.mean(y == 0) >= 0.4                                    # ridge models: many exact zeros
    rec = res["correlations"]["test_mse"][A][ALL5]
    assert abs(rec["rho"] - sps.spearmanr(x, y).statistic) < 1e-12
    ordinal = np.corrcoef(sps.rankdata(x, method="ordinal"), sps.rankdata(y, method="ordinal"))[0, 1]
    assert abs(ordinal - rec["rho"]) > 1e-3                          # breaking ties another way changes rho
    draws = res["draws"][("rho", "test_mse", "a", ALL5, None)]
    for j in range(0, 500, 50):                                      # resampled points ranked with duplicates
        assert abs(draws[j] - sps.spearmanr(xb[j], yb[j]).statistic) < 1e-12


# ---------------------------------------------------------------- (c) constant success is undefined, not 0

def test_c_constant_success_is_undefined_where_alone():
    df = make_points(seed=12)
    assert (df.loc[df["model"] == "ridge_cv", "success"] == 0).all()
    res = analyze(df, n_boot=500)
    for p, lv in res["correlations"].items():
        recs = [lv[C]["ridge_cv"], lv[DM]["ridge_cv"], *lv[D]["ridge_cv"].values()]
        for rec in recs:
            assert rec["defined"] is False and rec["rho"] is None and rec["lo"] is None
            assert rec["share_undefined"] == 1.0 and rec["status"] == "undefined"
        assert lv[DM]["ridge_cv"]["n_sizes_used"] == 0
        assert all(r["defined"] for r in [*lv[A].values(), *lv[B].values()])
    for lv in res["comparisons_D"].values():
        assert lv[C]["ridge_cv"]["D"] is None and lv[DM]["ridge_cv"]["reading"] == "undefined"
    x = df["test_mse"].to_numpy()
    y = df["success"].to_numpy()
    assert abs(res["correlations"]["test_mse"][A][ALL5]["rho"] - sps.spearmanr(x, y).statistic) < 1e-12
    table = [r for r in flat_table(res) if r["model"] == "ridge_cv"]
    assert table and all(r["rho"] == "undefined" for r in table)


def test_c_resample_made_constant_is_counted_not_zero():
    df = forest_with_few_successes(13, {40: 3})                     # three non-zero training sets of ten
    res = analyze(df, n_boot=4000, predictors=("test_mse",), keep_draws=True)
    rec = res["correlations"]["test_mse"][D]["rf"]["40"]
    draws = res["draws"][("rho", "test_mse", "d", "rf", 40)]
    assert rec["defined"] and rec["estimable"] and abs(rec["share_undefined"] - 0.7 ** 10) < 0.01
    ok = draws[~np.isnan(draws)]
    assert 0 < np.isnan(draws).sum() and rec["n_resamples_defined"] == ok.size
    assert [rec["lo"], rec["hi"]] == np.quantile(ok, [0.025, 0.975]).tolist()


# ---------------------------------------------------------------- (d) size effect: strong at (c), none at (d)

def size_effect_points(seed=14):
    """Forest points where MSE falls and success rises with size, but the two are independent within a size."""
    df = make_points(seed=seed)
    rng = np.random.default_rng(seed + 100)
    for j, s in enumerate(SIZES):
        mask = (df["model"] == "rf") & (df["size"] == s)
        n = int(mask.sum())
        df.loc[mask, "test_mse"] = 0.02 / 2 ** j * np.exp(0.1 * rng.standard_normal(n))
        df.loc[mask, "success"] = np.round(np.clip(0.1 + 0.2 * j + 0.03 * rng.standard_normal(n), 0, 1) * 500) / 500
    return df


def test_d_size_effect_shows_at_c_but_not_at_d():
    res = analyze(size_effect_points(), n_boot=2000, predictors=("test_mse",))
    lv = res["correlations"]["test_mse"]
    c, dm = lv[C]["rf"], lv[DM]["rf"]
    per = {s: round(r["rho"], 3) for s, r in lv[D]["rf"].items()}
    print(f"RESULT (d) size effect: level (c) forest rho {c['rho']:+.3f} ({c['lo']:+.3f} to {c['hi']:+.3f}); "
          f"level (d) per size {per}; mean over {dm['n_sizes_used']} sizes {dm['rho']:+.3f} "
          f"({dm['lo']:+.3f} to {dm['hi']:+.3f})")
    assert c["rho"] < -0.8 and c["hi"] < 0
    assert abs(dm["rho"]) < 0.3 and dm["lo"] <= 0 <= dm["hi"] and dm["n_sizes_used"] == 5


# ---------------------------------------------------------------- (e) D uses the same resamples for both predictors

def test_e_D_of_a_predictor_with_itself_is_zero_in_every_resample():
    df = make_points(seed=15)
    df["mse_copy"] = df["test_mse"]
    res = analyze(df, n_boot=1000, predictors=("test_mse", "mse_copy", "near_mse"), keep_draws=True)
    dr = res["draws"]
    n_checked = n_mean = 0
    for key, d in dr.items():
        if len(key) != 5:                                            # the K2 and K4 draws
            continue
        kind, name, level, m, s = key
        if kind == "D" and name == "mse_copy":
            base = dr[("rho", "test_mse", level, m, s)]
            assert np.array_equal(np.isnan(d), np.isnan(base))
            assert np.all(d[~np.isnan(d)] == 0.0)
            n_checked += 1
        if kind == "D" and name == "near_mse":
            ref = dr[("rho", "test_mse", level, m, s)] - dr[("rho", "near_mse", level, m, s)]
            if level != "dmean":
                assert np.array_equal(d, ref, equal_nan=True)
            elif (res["comparisons_D"]["near_mse"][DM][m]["sizes_used"]
                  == res["correlations"]["test_mse"][DM][m]["sizes_used"]
                  == res["correlations"]["near_mse"][DM][m]["sizes_used"]):
                # same sizes: mean of differences against difference of means, equal up to rounding
                assert np.allclose(d, ref, rtol=0, atol=1e-12, equal_nan=True)
                n_mean += 1
    assert n_checked == 2 * 2 + 5 + 5 and n_mean >= 3
    rec = res["comparisons_D"]["mse_copy"][A][ALL5]
    assert rec["D"] == 0.0 and rec["lo"] == 0.0 and rec["hi"] == 0.0 and rec["reading"] == "tie"


def test_e_paired_differences_use_the_shared_indices():
    df = make_points(seed=16)
    res = analyze(df, n_boot=1000, predictors=("test_mse",), keep_draws=True)
    idx = draw_indices(make_grid(df, ["success"]), 1000)
    for s in SIZES:
        assert np.array_equal(idx[s], res["indices"][s])
        sub = df[df["size"] == s].set_index(["model", "seed"]).sort_index()
        dif = (sub.loc["rf", "success"] - sub.loc["mlp", "success"]).to_numpy()
        row = next(r for r in res["summary_by_size"] if r["size"] == s and r["name"] == "rf - mlp"
                   and r["variable"] == "success")
        assert [row["lo"], row["hi"]] == np.quantile(dif[idx[s]].mean(axis=1), [0.025, 0.975]).tolist()
        z = next(r for r in res["summary_by_size"] if r["size"] == s and r["name"] == "ridge_cv"
                 and r["variable"] == "success")
        assert z["upper95_if_all_zero"] == 1 - 0.05 ** (1 / 500)


# ---------------------------------------------------------------- (f) committed size-40 values, forest minus ridge_cv

def test_f_paired_differences_reproduce_committed_size40():
    if not COMMITTED.exists():
        pytest.skip("committed per-seed table not present")
    from pendulum_il.compare import paired_bootstrap_joint
    from pendulum_il.stats import bootstrap_ci
    with open(COMMITTED, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    methods = ("ridge_degree1", "ridge_cv", "rf", "mlp")
    df = make_points(seed=17, sizes=(40,), models=methods)
    for r in rows:
        for m in methods:
            at = (df["seed"] == int(r["seed"])) & (df["model"] == m)
            df.loc[at, "test_mse"] = float(r[f"{m}_test_mse"])
            df.loc[at, "success"] = float(r[f"{m}_success"])
    res = analyze(df, n_boot=10_000, predictors=("test_mse",))
    mine = {r["variable"]: r for r in res["summary_by_size"] if r["name"] == "rf - ridge_cv"}
    # the committed run, redrawn in its own order from stream 4 (eight single-model intervals, then the two joints)
    boot = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(5)[4])
    val = {(m, v): [float(r[f"{m}_{v}"]) for r in rows] for m in methods for v in ("test_mse", "success")}
    for m in methods:
        bootstrap_ci(val[(m, "test_mse")], boot)
        bootstrap_ci(val[(m, "success")], boot)
    others = [m for m in methods if m != "ridge_cv"]
    old = {v: paired_bootstrap_joint(val[("ridge_cv", v)], {m: val[(m, v)] for m in others}, boot)["rf"]
           for v in ("test_mse", "success")}
    # committed log: "rf minus ridge_cv: MSE -0.0340 (paired 95% boot -0.0371 to -0.0305), success +0.434 (+0.208 to +0.650)"
    assert [f"{x:+.4f}" for x in old["test_mse"]] == ["-0.0340", "-0.0371", "-0.0305"]
    assert [f"{x:+.3f}" for x in old["success"]] == ["+0.434", "+0.208", "+0.650"]
    for v in ("test_mse", "success"):
        assert mine[v]["mean"] == old[v][0]                       # exact, same floating-point operations
        print(f"RESULT (f) rf - ridge_cv {v}: mean {mine[v]['mean']!r} (committed {old[v][0]!r}); interval stream 7 "
              f"{mine[v]['lo']:.6f} to {mine[v]['hi']:.6f}, committed stream 4 {old[v][1]:.6f} to {old[v][2]:.6f}; "
              f"ends differ by {mine[v]['lo'] - old[v][1]:+.6f} and {mine[v]['hi'] - old[v][2]:+.6f}")
        width = old[v][2] - old[v][1]
        assert abs(mine[v]["lo"] - old[v][1]) < 0.1 * width and abs(mine[v]["hi"] - old[v][2]) < 0.1 * width


# ---------------------------------------------------------------- (g) row order, determinism, file names

def _files(folder):
    return {n: (folder / n).read_bytes() for n in
            ("relation.json", "relation_table.csv", "summary_by_size.csv", "relation_log.txt")}


def test_g_row_order_and_repeat_give_identical_outputs(tmp_path):
    from analyze_relation import run
    df = make_points(seed=18)
    shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
    r1 = analyze(df, n_boot=500)
    r2 = analyze(shuffled, n_boot=500)
    assert json.dumps(r1) == json.dumps(r2)
    for name, frame in (("one", df), ("two", df), ("shuffled", shuffled)):
        write_points(frame, tmp_path / name / "results" / "sizes_points.csv")
        run(tmp_path / name / "results", 500, "python analyze_relation.py", "2026-01-01T00:00:00-05:00")
    one, two, sh = (_files(tmp_path / n / "results") for n in ("one", "two", "shuffled"))
    assert one == two                                                # repeat: byte-identical
    sha = json.loads(one["relation.json"])["settings"]["input_sha256"]
    sha_sh = json.loads(sh["relation.json"])["settings"]["input_sha256"]
    assert sha != sha_sh
    for n in one:                                                    # shuffled rows: only the input hash differs
        assert one[n] == sh[n].replace(sha_sh.encode(), sha.encode())


def test_outputs_carry_every_statistic_by_name(tmp_path):
    from analyze_relation import run
    write_points(make_points(seed=19), tmp_path / "sizes_points.csv")
    run(tmp_path, 300, "python analyze_relation.py", "2026-01-01T00:00:00-05:00")
    res = json.loads((tmp_path / "relation.json").read_text(encoding="utf-8"))
    preds = ("test_mse", "near_mse", "gain_error", "gain_theta", "spec_radius", "near_mse_large",
             "gain_error_large", "near_mse_small", "gain_error_small")
    assert tuple(res["correlations"]) == preds
    for p in preds:
        lv = res["correlations"][p]
        assert set(lv) == {A, B, C, D, DM} and set(lv[D]["rf"]) == {str(s) for s in SIZES}
        assert set(lv[A]) == set(lv[B]) == {FOUR, ALL5}
        want = "sensitivity" if p.endswith(("_large", "_small")) else "exploratory"
        assert lv[A][ALL5]["label"] == lv[C]["rf"]["label"] == lv[DM]["rf"]["label"] == want
    assert tuple(res["comparisons_D"]) == ("near_mse", "gain_error", "near_mse_large", "gain_error_large",
                                           "near_mse_small", "gain_error_small")
    for q, lv in res["comparisons_D"].items():
        assert set(lv) == {A, B, C, DM}
    assert res["two_by_two_lin_stable_vs_success_ge_50pct"]["overall"]["n_points"] == 250
    assert len(res["settings"]["input_sha256"]) == 64 and len(res["headline"]) == 6 + 2 + 5 + 1 + 2 * 2
    with open(tmp_path / "relation_table.csv", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == TABLE_FIELDS
    names = {r["name"] for r in res["summary_by_size"]}
    assert {"rf - ridge_cv", "mlp - ridge_cv", "ridge_wide - ridge_cv", "ridge_degree1 - ridge_cv", "rf - mlp"} <= names


def test_confirmatory_block_comes_first_in_json_table_and_log(tmp_path):
    from analyze_relation import run
    write_points(make_points(seed=19), tmp_path / "sizes_points.csv")
    run(tmp_path, 300, "python analyze_relation.py", "2026-01-01T00:00:00-05:00")
    res = json.loads((tmp_path / "relation.json").read_text(encoding="utf-8"))
    conf = res["confirmatory"]
    assert list(res)[:2] == ["settings", "confirmatory"]
    assert list(conf) == ["K1", "K2", "K3", "K4"] and [len(v) for v in conf.values()] == [1, 1, 2, 2]
    entries = [e for v in conf.values() for e in v]
    for e in entries:
        for k in ("name", "description", "models", "sizes", "n_points", "value", "interval", "share_undefined"):
            assert k in e
        assert e["label"] == "confirmatory" and 40 not in e["sizes"] and "ridge_wide" not in e["models"]
    k1, k2, (k3n, k3g), (k4n, k4g) = conf["K1"][0], conf["K2"][0], conf["K3"], conf["K4"]
    assert k1["n_points"] == 160 and k3n["n_points"] == k3g["n_points"] == 160
    assert k1["value"] == res["correlations"]["test_mse"][B][FOUR]["rho"]
    assert (k3n["rival"], k3g["rival"], k4n["rival"], k4g["rival"]) == ("near_mse", "gain_error") * 2
    assert k2["models"] == ["rf"] and set(k2["sizes"]) <= {10, 20, 80, 160}
    for e in (k3n, k3g, k4n, k4g):
        assert e["reading"] in ("rival better", "test MSE better", "tie", "not estimable", "undefined")
    with open(tmp_path / "relation_table.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["statistic"] for r in rows[:6]] == ["K1", "K2", "K3", "K3", "K4", "K4"]
    assert all(r["label"] == "confirmatory" for r in rows[:6]) and all(r["statistic"] == "" for r in rows[6:])
    assert {r["label"] for r in rows[6:]} == {"exploratory", "sensitivity", "confirmatory (same as K1)",
                                             "confirmatory (same as K3)"}
    log = (tmp_path / "relation_log.txt").read_text(encoding="utf-8").splitlines()
    head = log[log.index(next(l for l in log if l.startswith("headline"))) + 1:]
    assert [l.split()[0] for l in head[:6]] == ["K1", "K2", "K3", "K3", "K4", "K4"]
    assert all(l.lstrip().startswith("[exploratory]") for l in head[6:])


# ---------------------------------------------------------------- (h) the 10% rule

def test_h_one_success_in_ten_is_not_estimable_three_is_estimable():
    df = forest_with_few_successes(20, {10: 1, 20: 3})
    res = analyze(df, n_boot=10_000, predictors=("test_mse", "near_mse", "gain_error"))
    per = res["correlations"]["test_mse"][D]["rf"]
    one, three = per["10"], per["20"]
    print(f"RESULT (h) one nonzero success in ten: rho {one['rho']:+.3f}, status {one['status']}, share undefined "
          f"{one['share_undefined']:.4f} (0.9^10 = {0.9 ** 10:.4f}); three nonzero: rho {three['rho']:+.3f}, "
          f"status {three['status']}, share undefined {three['share_undefined']:.4f} (0.7^10 = {0.7 ** 10:.4f}), "
          f"interval {three['lo']:+.3f} to {three['hi']:+.3f}")
    assert one["defined"] and not one["estimable"] and one["status"] == "not estimable"
    assert one["lo"] is None and one["hi"] is None and abs(one["share_undefined"] - 0.349) < 0.01
    assert three["estimable"] and three["lo"] is not None and abs(three["share_undefined"] - 0.7 ** 10) < 0.005
    row = next(r for r in flat_table(res) if r["level"] == D and r["model"] == "rf" and r["size"] == "10"
               and r["predictor"] == "test_mse")
    assert row["lo"] == row["hi"] == "not estimable" and row["rho"] == one["rho"]
    assert res["confirmatory"]["K2"][0]["sizes_used"] == [20, 80, 160]
    assert res["correlations"]["test_mse"][DM]["rf"]["sizes_used"] == [20, 40, 80, 160]


# ---------------------------------------------------------------- (i) the mean over sizes: same sizes everywhere

def test_i_mean_over_sizes_averages_the_same_sizes_in_value_and_resamples():
    df = forest_with_few_successes(21, {10: 1, 20: 3})
    res = analyze(df, n_boot=4000, predictors=("test_mse", "near_mse", "gain_error"), keep_draws=True)
    dr, lv = res["draws"], res["correlations"]["test_mse"]
    for name, used, rec, draws in (
            ("exploratory mean", [20, 40, 80, 160], lv[DM]["rf"], dr[("rho", "test_mse", "dmean", "rf", None)]),
            ("K2", [20, 80, 160], res["confirmatory"]["K2"][0], dr[("K", "K2", "test_mse")])):
        assert rec["sizes_used"] == used
        per = np.stack([dr[("rho", "test_mse", "d", "rf", s)] for s in used])
        assert rec["rho"] == float(np.mean([lv[D]["rf"][str(s)]["rho"] for s in used]))
        assert np.array_equal(draws, np.mean(per, axis=0), equal_nan=True)
        union = np.isnan(per).any(axis=0)                            # size 20 undefined in about 2.8%
        assert np.array_equal(np.isnan(draws), union) and union.sum() > 0
        assert rec["share_undefined"] == union.sum() / union.size
        print(f"RESULT (i) {name}: sizes {used}, rho {rec['rho']:+.4f}, share undefined {rec['share_undefined']:.4f}"
              f" (= resamples where one of these sizes is undefined)")
    for q in ("near_mse", "gain_error"):
        k4 = next(e for e in res["confirmatory"]["K4"] if e["rival"] == q)
        both = [s for s in (10, 20, 80, 160) if lv[D]["rf"][str(s)]["estimable"]
                and res["correlations"][q][D]["rf"][str(s)]["estimable"]]
        assert k4["sizes_used"] == both and 10 not in both
        dif = np.stack([dr[("rho", "test_mse", "d", "rf", s)] - dr[("rho", q, "d", "rf", s)] for s in both])
        assert np.array_equal(dr[("K", "K4", q)], np.mean(dif, axis=0), equal_nan=True)
        assert k4["D"] == float(np.mean([lv[D]["rf"][str(s)]["rho"] - res["correlations"][q][D]["rf"][str(s)]["rho"]
                                          for s in both]))


# ---------------------------------------------------------------- (j), (k) what K1 to K4 must not use

def _scramble(df, mask, seed):
    df = df.copy()
    rng = np.random.default_rng(seed)
    n = int(mask.sum())
    df.loc[mask, "test_mse"] = rng.lognormal(-4, 1, n)
    df.loc[mask, "success"] = rng.integers(0, 501, n) / 500
    for c in ("near_mse", "gain_error", "near_mse_large", "gain_error_small"):
        df.loc[mask, c] = rng.lognormal(-3, 1, n)
    return df


def test_j_confirmatory_statistics_use_no_size40_row():
    df = make_points(seed=22)
    r1 = analyze(df, n_boot=2000)
    r2 = analyze(_scramble(df, df["size"] == 40, 7), n_boot=2000)
    assert json.dumps(r1["confirmatory"]) == json.dumps(r2["confirmatory"])
    a1, a2 = (r["correlations"]["test_mse"][A] for r in (r1, r2))
    print(f"RESULT (j) size-40 rows changed: K1 {r1['confirmatory']['K1'][0]['value']:+.4f} -> "
          f"{r2['confirmatory']['K1'][0]['value']:+.4f}; level (a) four models {a1[FOUR]['rho']:+.4f} -> "
          f"{a2[FOUR]['rho']:+.4f}, all five {a1[ALL5]['rho']:+.4f} -> {a2[ALL5]['rho']:+.4f}")
    assert a1[FOUR]["rho"] != a2[FOUR]["rho"] and a1[ALL5]["rho"] != a2[ALL5]["rho"]


def test_k_K1_and_K3_use_no_ridge_wide_row():
    df = make_points(seed=24)
    r1 = analyze(df, n_boot=2000)
    r2 = analyze(_scramble(df, df["model"] == "ridge_wide", 8), n_boot=2000)
    assert json.dumps(r1["confirmatory"]) == json.dumps(r2["confirmatory"])
    a1, a2 = (r["correlations"]["test_mse"][A] for r in (r1, r2))
    assert a1[FOUR] == a2[FOUR] and a1[ALL5]["rho"] != a2[ALL5]["rho"]
    print(f"RESULT (k) ridge_wide rows changed: K1 {r1['confirmatory']['K1'][0]['value']:+.4f} unchanged, "
          f"K3 near_mse {r1['confirmatory']['K3'][0]['value']:+.4f} unchanged; level (a) all five "
          f"{a1[ALL5]['rho']:+.4f} -> {a2[ALL5]['rho']:+.4f}")
