"""Tests for the comparison: seed streams, same folds as ridge, leakage guards, clipping, batched closed loop,
reproduction of the committed ridge numbers, and the paper numbers interface.  Run:  python -m pytest -q
"""
import copy
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler

import make_paper_numbers as mpn
import run_compare as rc
from pendulum_il.baseline import GRID, cross_validate, make_model, trajectory_folds
from pendulum_il.compare import (MLP_GRID, RF_GRID, grouped_cv, make_mlp, make_rf, model_seed_children,
                                 paired_bootstrap_joint, random_states)
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts, streams
from pendulum_il.sim import T_STEPS, U_MAX

HERE = Path(__file__).parent
TINY = {"n_seeds": 2, "n_train_traj": 5, "n_test_traj": 4, "n_test_starts": 20}
noop = lambda *a: None  # noqa: E731


class Const(BaseEstimator, RegressorMixin):
    """Predicts a constant; records the sizes of its predict calls."""
    def __init__(self, value=10.0):
        self.value = value

    def fit(self, X, y):
        self.sizes_ = []
        return self

    def predict(self, X):
        self.sizes_ = getattr(self, "sizes_", []) + [len(X)]
        return np.full(len(X), self.value)


class Spy(BaseEstimator, RegressorMixin):
    """Records which rows (by the index stored in column 0) it is fit on and asked to predict."""
    log = []

    def fit(self, X, y):
        Spy.log.append(("fit", X[:, 0].copy()))
        return self

    def predict(self, X):
        Spy.log.append(("predict", X[:, 0].copy()))
        return np.zeros(len(X))


def small_data(n=6, seed=3):
    x0, _, _ = expert_starts(np.random.default_rng(seed), n, batch=200)
    return expert_dataset(x0)


def close(a, b):
    if a is None or b is None:
        return a is b
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=0)


# ---- seeds
def test_new_model_stream_leaves_existing_streams_unchanged():
    ref = np.random.SeedSequence(MASTER_SEED).spawn(6)
    old = streams()
    for a, b in zip((old["check"], old["test_traj"], old["test_starts"], old["train"]), ref[:4]):
        assert np.array_equal(a.generate_state(4), b.generate_state(4))
    boot = np.random.SeedSequence(MASTER_SEED).spawn(5)[4]
    assert np.array_equal(boot.generate_state(4), ref[4].generate_state(4))
    used = [s.generate_state(4) for s in ref[:5] + streams()["train"].spawn(10)]
    for c in model_seed_children(10):
        assert not any(np.array_equal(c.generate_state(4), u) for u in used)
    assert random_states(model_seed_children(3)[1]) == random_states(model_seed_children(3)[1])
    assert random_states(model_seed_children(3)[0]) != random_states(model_seed_children(3)[1])


def test_ridge_numbers_reproduce_committed_results():
    committed = json.loads((HERE / "results" / "results.json").read_text())
    res, _ = rc.run(rc.FULL, methods=("ridge_degree1", "ridge_cv"), say=noop)
    assert res["expert_acceptance"] == committed["expert_acceptance"]
    fields = ("degree", "alpha", "cv_mse", "cv_se", "test_mse", "success", "success_binom_se", "gain_theta",
              "gain_omega")
    assert len(res["per_seed"]) == len(committed["per_seed"]) == 10
    for mine, theirs in zip(res["per_seed"], committed["per_seed"]):
        assert mine["n_train_pairs"] == theirs["n_train_pairs"]
        assert close(mine["frac_train_clipped"], theirs["frac_train_clipped"])
        for m in ("ridge_degree1", "ridge_cv"):
            for f in fields:
                assert close(mine[f"{m}_{f}"], theirs[f"{m}_{f}"]), (m, f, mine["seed"])
    for m in ("ridge_degree1", "ridge_cv"):
        for f in ("test_mse_mean", "test_mse_se_over_seeds", "test_mse_boot95", "success_mean",
                  "success_se_over_seeds", "success_boot95", "success_binom_se_single_run",
                  "success_upper95_if_zero_single_run", "gain_theta_mean", "gain_omega_mean"):
            assert close(res["summary"][m][f], committed["summary"][m][f]), (m, f)


# ---- design and pipelines
def test_grids_and_pipelines_match_design():
    assert len(RF_GRID) == len(MLP_GRID) == 8
    assert {(g["max_depth"], g["min_samples_leaf"]) for g in RF_GRID} == {
        (d, m) for d in (4, 8, 16, None) for m in (1, 10)}
    assert {tuple(g.values()) for g in MLP_GRID} == {
        (w, a, lr) for w in (16, 64) for a in (1e-4, 1e-2) for lr in (1e-3, 1e-2)}
    rf = make_rf(8, 10, random_state=5)[-1]
    assert (rf.n_estimators, rf.max_features, rf.bootstrap, rf.random_state) == (200, 1.0, True, 5)
    mlp = make_mlp(64, 1e-2, 1e-3, random_state=7)
    assert isinstance(mlp.steps[0][1], StandardScaler)
    p = mlp[-1]
    assert (p.hidden_layer_sizes, p.activation, p.solver, p.batch_size, p.max_iter, p.early_stopping, p.tol,
            p.random_state) == ((64, 64), "relu", "adam", 200, 300, False, 1e-4, 7)


# ---- folds
def test_rf_mlp_folds_are_the_ridge_folds():
    X, y, g = small_data()
    rng = np.random.default_rng(7)
    fold = trajectory_folds(g, copy.deepcopy(rng))
    ref = cross_validate(X, y, g, rng)
    mine = grouped_cv(make_model, GRID, X, y, fold)
    for a, b in zip(ref, mine):
        assert a["fold_mse"] == b["fold_mse"] and a["cv_mse"] == b["cv_mse"]
    sel_fold, chosen, rows, _ = rc.select(X, y, g, np.random.default_rng(7), model_seed_children(1)[0],
                                          methods=("ridge_degree1", "ridge_cv"))
    assert np.array_equal(sel_fold, fold) and rows["ridge"] == ref


def test_fold_groups_are_whole_trajectories():
    X, y, g = small_data()
    fold, _, _, _ = rc.select(X, y, g, np.random.default_rng(1), model_seed_children(1)[0],
                              methods=("ridge_degree1", "ridge_cv"))
    for t in np.unique(g):
        assert len(np.unique(fold[g == t])) == 1
    assert set(fold) == set(range(5))


# ---- leakage guards
def test_cv_fits_on_training_folds_and_scores_on_validation_fold_only():
    X = np.column_stack([np.arange(1000.0), np.zeros(1000)])
    y = np.zeros(1000)
    g = np.repeat(np.arange(10), 100)
    fold = trajectory_folds(g, np.random.default_rng(0))
    Spy.log.clear()
    grouped_cv(lambda: Spy(), [{}], X, y, fold)
    fits = [v for k, v in Spy.log if k == "fit"]
    preds = [v for k, v in Spy.log if k == "predict"]
    assert len(fits) == len(preds) == 5
    for f in range(5):
        assert np.array_equal(fits[f], X[fold != f, 0]) and np.array_equal(preds[f], X[fold == f, 0])
        assert not np.intersect1d(fits[f], preds[f]).size


def test_mlp_scaler_is_fit_on_the_training_part_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2)) + np.repeat([[0.0, 0.0], [5.0, -5.0]], 200, axis=0)
    y = X[:, 0]
    tr = np.arange(400) < 200
    pipe = make_mlp(16, 1e-4, 1e-2, random_state=0)
    pipe.set_params(mlp__max_iter=5)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X[tr], y[tr])
    assert np.allclose(pipe[0].mean_, X[tr].mean(axis=0)) and not np.allclose(pipe[0].mean_, X.mean(axis=0))


@pytest.fixture(scope="module")
def tiny_runs():
    """Two tiny runs that differ only in their test sets (grids cut to 2 settings to keep the test fast)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rc, "RF_GRID", RF_GRID[:2])
        mp.setattr(rc, "MLP_GRID", MLP_GRID[:2])
        test_a = rc.make_test_sets(TINY)
        rng = np.random.default_rng(99)
        Xb, yb, _ = expert_dataset(expert_starts(rng, TINY["n_test_traj"], batch=500)[0])
        test_b = {"X": Xb, "y": yb, "x0": expert_starts(rng, TINY["n_test_starts"], batch=500)[0],
                  "acceptance": test_a["acceptance"]}
        return rc.run(TINY, test=test_a, say=noop), rc.run(TINY, test=test_b, say=noop)


def test_selection_never_sees_the_test_sets(tiny_runs):
    assert not [p for p in inspect.signature(rc.select).parameters if "test" in p or "x0" in p]
    (a, cv_a), (b, cv_b) = tiny_runs
    assert cv_a == cv_b
    for ra, rb in zip(a["per_seed"], b["per_seed"]):
        for m in rc.METHODS:
            for k in rc.PARAMS[m] + ("cv_mse", "cv_se"):
                assert ra[f"{m}_{k}"] == rb[f"{m}_{k}"]
    assert any(ra["rf_test_mse"] != rb["rf_test_mse"] for ra, rb in zip(a["per_seed"], b["per_seed"]))


def test_predictions_are_clipped_in_cv_and_in_evaluation():
    X, y, g = small_data()
    fold = trajectory_folds(g, np.random.default_rng(0))
    for value in (10.0, -10.0):
        clip = np.sign(value) * U_MAX
        rows = grouped_cv(lambda: Const(value), [{}], X, y, fold)
        assert rows[0]["cv_mse"] == pytest.approx(np.mean([np.mean((clip - y[fold == f]) ** 2) for f in range(5)]))
        mse, _ = rc.evaluate(Const(value).fit(X, y), {"X": X, "y": y, "x0": X[:9]})
        assert mse == pytest.approx(np.mean((clip - y) ** 2))


def test_closed_loop_is_one_batched_predict_per_step():
    X, y, _ = small_data()
    model = Const(0.0).fit(X, y)
    rc.evaluate(model, {"X": X, "y": y, "x0": X[:37]})
    assert model.sizes_ == [len(X)] + [37] * T_STEPS


def test_paired_bootstrap_joint():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=10)
    out = paired_bootstrap_joint(ref, {"same": ref, "shift": ref + 0.25}, rng, b=500)
    assert out["same"] == (0.0, 0.0, 0.0)
    assert out["shift"] == pytest.approx((0.25, 0.25, 0.25))


# ---- paper numbers
def test_numbers_tex_defines_every_interface_macro(tiny_runs, tmp_path):
    (res, cv_rows), _ = tiny_runs
    rc.write_outputs(res, cv_rows, ["tiny"], tmp_path)
    missing = mpn.write(tmp_path, tmp_path / "paper", HERE / "results" / "check_gym.json")
    text = (tmp_path / "paper" / "numbers.tex").read_text()
    names = re.findall(r"\\newcommand\{\\([^}]*)\}", text)
    assert missing == [] and names == mpn.interface_macros() and len(set(names)) == len(names)
    assert not any(re.search(r"\d", n) for n in names)
    assert "MSE style: sig." in text
    assert (tmp_path / "paper" / "fig_prelim.pdf").read_bytes()[:4] == b"%PDF"
    for f in ("compare.json", "compare_per_seed.csv", "compare_cv_table.csv", "compare_log.txt"):
        assert (tmp_path / f).exists()


def sig_figs(s):
    """Number of significant figures in a fixed-point text such as '-0.04617'."""
    return len(s.lstrip("-").replace(".", "").lstrip("0"))


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def test_number_formats():
    # 4 significant figures (default): each value rounded on its own magnitude
    assert mpn.mse_text(0.04651, "sig") == "0.04651"
    assert mpn.mse_text(0.1408, "sig") == "0.1408"
    assert mpn.mse_text(0.00035143, "sig") == "0.0003514"
    assert mpn.mse_text(-0.0461743, "sig") == "-0.04617"
    assert mpn.mse_text(0.099996, "sig") == "0.1000"
    assert mpn.mse_text(-0.0099996, "sig") == "-0.01000"
    assert mpn.mse_text(0.0, "sig") == "0.0000"
    # 4 decimal places (earlier reading)
    assert mpn.mse_text(0.04651, "decimals") == "0.0465"
    assert mpn.mse_text(0.00035143, "decimals") == "0.0004"
    assert mpn.fixed(0.04651, mpn.mse_decimals(0.04651, "decimals")) == "0.0465"
    assert mpn.fixed(-0.00001, 1) == "0.0"
    assert mpn.sci(1.1920929e-08) == "1.2e-8"
    s = [{"degree": 5, "alpha": 0.01}] * 10
    assert mpn.cv_text("ridge_cv", s) == "degree 5, $\\alpha=0.01$ (10 of 10 seeds)"
    s = [{"degree": 5, "alpha": 0.01}] * 6 + [{"degree": 3, "alpha": 10.0}] * 4
    assert mpn.cv_text("ridge_cv", s) == "degree 5, $\\alpha=0.01$ (6 of 10 seeds; others: degree 3, $\\alpha=10$ (4))"


def test_mse_macros_follow_the_style_rules(tiny_runs):
    (res, _), _ = tiny_runs
    M, _ = mpn.build_macros(res, None)
    mse_names = [p + K for K in mpn.KEYS.values() for p in ("mse", "mseLo", "mseHi", "cvmse")]
    mse_names += [p + K for K in mpn.DIFF_KEYS for p in ("dmse", "dmseLo", "dmseHi")]
    for n in mse_names:
        # an exact zero (e.g. a paired bound when both methods chose the same model) prints as 0.0000
        assert sig_figs(M[n]) == 4 or M[n] == "0.0000", (n, M[n])
    for K in mpn.KEYS.values():
        assert decimals(M["mseSE" + K]) == decimals(M["mse" + K]), K
    D, _ = mpn.build_macros(res, None, "decimals")
    for n in mse_names + ["mseSE" + K for K in mpn.KEYS.values()]:
        assert decimals(D[n]) == 4, (n, D[n])
    other = [n for n in M if n not in mse_names and not n.startswith("mseSE")]
    assert all(M[n] == D[n] for n in other)
