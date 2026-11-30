"""Tests for the comparison: seed streams, same folds as ridge, leakage guards, clipping, batched closed loop,
reproduction of the committed ridge numbers, and the paper numbers interface.  Run:  python -m pytest -q

What the 14 tests cover: run_compare.py (select, evaluate, run, write_outputs), pendulum_il.compare (the forest and
MLP pipelines with their grids, grouped CV on given folds, the model seed stream, the joint paired bootstrap) and
make_paper_numbers.py (the macros of numbers.tex and their number formats).

What they need: results/results.json (the committed ridge numbers) and results/check_gym.json next to this file.
They write only into pytest's temporary folder. test_ridge_numbers_reproduce_committed_results runs both ridge
methods on all ten seeds at full size; the fixture tiny_runs runs the whole comparison twice at a tiny size.

Example (this file alone):  python -m pytest -q test_compare.py

Names used throughout: `fold` is the array with the fold index (0 to 4) of every training pair, `f` is the fold
held out, and `groups` is the array with the trajectory index of every training pair.
"""
from __future__ import annotations

import copy
import inspect
import json
import re
import warnings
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
# sizes of the tiny comparison runs of the fixture tiny_runs (a configuration in the format of run_compare.FULL)
TINY = {"n_seeds": 2, "n_train_traj": 5, "n_test_traj": 4, "n_test_starts": 20}
# passed as `say`, so that run_compare.run prints nothing
noop = lambda *a: None  # noqa: E731


# ---- Stand-in models and helpers ----
class Const(BaseEstimator, RegressorMixin):
    """Predicts a constant; records the sizes of its predict calls."""
    def __init__(self, value: float = 10.0) -> None:
        self.value = value

    def fit(self, X: np.ndarray, y: np.ndarray) -> Const:
        self.sizes_ = []
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.sizes_ = getattr(self, "sizes_", []) + [len(X)]
        return np.full(len(X), self.value)


class Spy(BaseEstimator, RegressorMixin):
    """Records which rows (by the index stored in column 0) it is fit on and asked to predict."""
    log = []  # one ("fit" or "predict", column 0 of X) entry per call, shared by all instances

    def fit(self, X: np.ndarray, y: np.ndarray) -> Spy:
        Spy.log.append(("fit", X[:, 0].copy()))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Spy.log.append(("predict", X[:, 0].copy()))
        return np.zeros(len(X))


def small_data(n: int = 6, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A small expert dataset of n trajectories.

    Returns:
        X (n * 200, 2), the states (theta, omega); y (n * 200,), the expert torque; groups (n * 200,), the
        trajectory index of every pair.
    """
    x0, _, _ = expert_starts(np.random.default_rng(seed), n, batch=200)
    return expert_dataset(x0)


def close(a: float | list[float] | None, b: float | list[float] | None) -> bool:
    """True if two values read from results (numbers, lists of numbers or None) agree to a relative 1e-9.

    None agrees only with None.
    """
    if a is None or b is None:
        return a is b
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=0)


# ---- Seeds ----
def test_new_model_stream_leaves_existing_streams_unchanged() -> None:
    """Children 0 to 4 of the master seed are the streams they were before the comparison, the model seeds of
    child 5 collide with none of them or of the training seeds, and the random states of one model seed are
    repeatable and differ between seeds.

    The ridge numbers of the baseline can only reproduce if the new stream leaves the old ones alone.
    """
    master_children = np.random.SeedSequence(MASTER_SEED).spawn(6)
    existing = streams()
    for stream, child in zip((existing["check"], existing["test_traj"], existing["test_starts"], existing["train"]),
                             master_children[:4]):
        assert np.array_equal(stream.generate_state(4), child.generate_state(4))
    bootstrap_stream = np.random.SeedSequence(MASTER_SEED).spawn(5)[4]
    assert np.array_equal(bootstrap_stream.generate_state(4), master_children[4].generate_state(4))
    used_states = [seq.generate_state(4) for seq in master_children[:5] + streams()["train"].spawn(10)]
    for model_child in model_seed_children(10):
        assert not any(np.array_equal(model_child.generate_state(4), used) for used in used_states)
    assert random_states(model_seed_children(3)[1]) == random_states(model_seed_children(3)[1])
    assert random_states(model_seed_children(3)[0]) != random_states(model_seed_children(3)[1])


def test_ridge_numbers_reproduce_committed_results() -> None:
    """The ridge part of the comparison reproduces results/results.json, per seed and in the summary, to a relative
    1e-9. This shows that the comparison draws the data and the folds exactly as run_baseline.py does."""
    committed = json.loads((HERE / "results" / "results.json").read_text())
    res, _ = rc.run(rc.FULL, methods=("ridge_degree1", "ridge_cv"), say=noop)
    assert res["expert_acceptance"] == committed["expert_acceptance"]
    fields = ("degree", "alpha", "cv_mse", "cv_se", "test_mse", "success", "success_binom_se", "gain_theta",
              "gain_omega")
    assert len(res["per_seed"]) == len(committed["per_seed"]) == 10
    for mine, theirs in zip(res["per_seed"], committed["per_seed"]):
        assert mine["n_train_pairs"] == theirs["n_train_pairs"]
        assert close(mine["frac_train_clipped"], theirs["frac_train_clipped"])
        for method in ("ridge_degree1", "ridge_cv"):
            for field in fields:
                assert close(mine[f"{method}_{field}"], theirs[f"{method}_{field}"]), (method, field, mine["seed"])
    for method in ("ridge_degree1", "ridge_cv"):
        for field in ("test_mse_mean", "test_mse_se_over_seeds", "test_mse_boot95", "success_mean",
                      "success_se_over_seeds", "success_boot95", "success_binom_se_single_run",
                      "success_upper95_if_zero_single_run", "gain_theta_mean", "gain_omega_mean"):
            assert close(res["summary"][method][field], committed["summary"][method][field]), (method, field)


# ---- Design and pipelines ----
def test_grids_and_pipelines_match_design() -> None:
    """The forest and MLP grids are the eight preset settings per method, and the pipelines carry the fixed
    hyperparameters of the design (the MLP behind a StandardScaler)."""
    assert len(RF_GRID) == len(MLP_GRID) == 8
    assert {(setting["max_depth"], setting["min_samples_leaf"]) for setting in RF_GRID} == {
        (depth, leaf) for depth in (4, 8, 16, None) for leaf in (1, 10)}
    assert {tuple(setting.values()) for setting in MLP_GRID} == {
        (width, alpha, rate) for width in (16, 64) for alpha in (1e-4, 1e-2) for rate in (1e-3, 1e-2)}
    forest = make_rf(8, 10, random_state=5)[-1]
    assert (forest.n_estimators, forest.max_features, forest.bootstrap, forest.random_state) == (200, 1.0, True, 5)
    mlp = make_mlp(64, 1e-2, 1e-3, random_state=7)
    assert isinstance(mlp.steps[0][1], StandardScaler)
    net = mlp[-1]
    assert (net.hidden_layer_sizes, net.activation, net.solver, net.batch_size, net.max_iter, net.early_stopping,
            net.tol, net.random_state) == ((64, 64), "relu", "adam", 200, 300, False, 1e-4, 7)


# ---- Folds ----
def test_rf_mlp_folds_are_the_ridge_folds() -> None:
    """On the folds drawn from a copy of the generator, grouped_cv with the ridge pipeline gives exactly the fold
    errors of baseline.cross_validate, and select() returns these folds. The forest and the MLP are therefore tuned
    on the folds that ridge is tuned on."""
    X, y, groups = small_data()
    rng = np.random.default_rng(7)
    fold = trajectory_folds(groups, copy.deepcopy(rng))
    ridge_rows = cross_validate(X, y, groups, rng)
    grouped_rows = grouped_cv(make_model, GRID, X, y, fold)
    for ridge_row, grouped_row in zip(ridge_rows, grouped_rows):
        assert ridge_row["fold_mse"] == grouped_row["fold_mse"] and ridge_row["cv_mse"] == grouped_row["cv_mse"]
    selected_fold, chosen, rows, _ = rc.select(X, y, groups, np.random.default_rng(7), model_seed_children(1)[0],
                                               methods=("ridge_degree1", "ridge_cv"))
    assert np.array_equal(selected_fold, fold) and rows["ridge"] == ridge_rows


def test_fold_groups_are_whole_trajectories() -> None:
    """In the folds of select() every trajectory lies in exactly one fold, and all five folds are used."""
    X, y, groups = small_data()
    fold, _, _, _ = rc.select(X, y, groups, np.random.default_rng(1), model_seed_children(1)[0],
                              methods=("ridge_degree1", "ridge_cv"))
    for traj in np.unique(groups):
        assert len(np.unique(fold[groups == traj])) == 1
    assert set(fold) == set(range(5))


# ---- Leakage guards ----
def test_cv_fits_on_training_folds_and_scores_on_validation_fold_only() -> None:
    """For each of the five folds, grouped_cv fits on exactly the rows outside the fold and predicts exactly the
    rows inside it, so no validation row takes part in a fit."""
    X = np.column_stack([np.arange(1000.0), np.zeros(1000)])  # (1000, 2); column 0 is the row index
    y = np.zeros(1000)
    groups = np.repeat(np.arange(10), 100)
    fold = trajectory_folds(groups, np.random.default_rng(0))
    Spy.log.clear()
    grouped_cv(lambda: Spy(), [{}], X, y, fold)
    fits = [row_indices for call, row_indices in Spy.log if call == "fit"]
    preds = [row_indices for call, row_indices in Spy.log if call == "predict"]
    assert len(fits) == len(preds) == 5
    for f in range(5):
        assert np.array_equal(fits[f], X[fold != f, 0]) and np.array_equal(preds[f], X[fold == f, 0])
        assert not np.intersect1d(fits[f], preds[f]).size


def test_mlp_scaler_is_fit_on_the_training_part_only() -> None:
    """The scaler inside the MLP pipeline takes its mean from the rows the pipeline is fit on, not from all rows.

    The two halves of the data have different means, so a scaler that saw all rows would show it.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2)) + np.repeat([[0.0, 0.0], [5.0, -5.0]], 200, axis=0)  # second half is shifted
    y = X[:, 0]
    train = np.arange(400) < 200  # (400,) bool: the first half is the training part
    pipe = make_mlp(16, 1e-4, 1e-2, random_state=0)
    pipe.set_params(mlp__max_iter=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X[train], y[train])
    assert np.allclose(pipe[0].mean_, X[train].mean(axis=0)) and not np.allclose(pipe[0].mean_, X.mean(axis=0))


@pytest.fixture(scope="module")
def tiny_runs() -> tuple[tuple[dict, list[dict]], tuple[dict, list[dict]]]:
    """Two tiny runs that differ only in their test sets (grids cut to 2 settings to keep the test fast).

    Returns:
        ((results, CV rows) of the run on the regular test sets, (results, CV rows) of the run on other test sets).
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rc, "RF_GRID", RF_GRID[:2])
        patch.setattr(rc, "MLP_GRID", MLP_GRID[:2])
        test_a = rc.make_test_sets(TINY)
        rng = np.random.default_rng(99)
        X_b, y_b, _ = expert_dataset(expert_starts(rng, TINY["n_test_traj"], batch=500)[0])
        test_b = {"X": X_b, "y": y_b, "x0": expert_starts(rng, TINY["n_test_starts"], batch=500)[0],
                  "acceptance": test_a["acceptance"]}
        return rc.run(TINY, test=test_a, say=noop), rc.run(TINY, test=test_b, say=noop)


def test_selection_never_sees_the_test_sets(tiny_runs: tuple) -> None:
    """select() has no test argument, and two runs that differ only in their test sets choose the same settings
    with the same CV errors, while the forest's test MSE differs. The chosen settings cannot depend on test data."""
    assert not [name for name in inspect.signature(rc.select).parameters if "test" in name or "x0" in name]
    (res_a, cv_a), (res_b, cv_b) = tiny_runs
    assert cv_a == cv_b
    for seed_a, seed_b in zip(res_a["per_seed"], res_b["per_seed"]):
        for method in rc.METHODS:
            for key in rc.PARAMS[method] + ("cv_mse", "cv_se"):
                assert seed_a[f"{method}_{key}"] == seed_b[f"{method}_{key}"]
    assert any(seed_a["rf_test_mse"] != seed_b["rf_test_mse"]
               for seed_a, seed_b in zip(res_a["per_seed"], res_b["per_seed"]))


# ---- Clipping, the batched closed loop and the paired bootstrap ----
def test_predictions_are_clipped_in_cv_and_in_evaluation() -> None:
    """A model that predicts +10 or -10 is scored as if it predicted +U_MAX or -U_MAX, in the CV error and in the
    test MSE, exactly as the controller would clip it."""
    X, y, groups = small_data()
    fold = trajectory_folds(groups, np.random.default_rng(0))
    for value in (10.0, -10.0):
        clipped = np.sign(value) * U_MAX
        rows = grouped_cv(lambda: Const(value), [{}], X, y, fold)
        assert rows[0]["cv_mse"] == pytest.approx(np.mean([np.mean((clipped - y[fold == f]) ** 2) for f in range(5)]))
        mse, _ = rc.evaluate(Const(value).fit(X, y), {"X": X, "y": y, "x0": X[:9]})
        assert mse == pytest.approx(np.mean((clipped - y) ** 2))


def test_closed_loop_is_one_batched_predict_per_step() -> None:
    """evaluate() calls predict once on the whole test set and then once per time step on all 37 starts together."""
    X, y, _ = small_data()
    model = Const(0.0).fit(X, y)
    rc.evaluate(model, {"X": X, "y": y, "x0": X[:37]})
    assert model.sizes_ == [len(X)] + [37] * T_STEPS


def test_paired_bootstrap_joint() -> None:
    """The paired difference of a method with itself is exactly (0, 0, 0), and a constant shift of 0.25 gives the
    mean 0.25 with both interval ends at 0.25."""
    rng = np.random.default_rng(0)
    reference = rng.normal(size=10)
    intervals = paired_bootstrap_joint(reference, {"same": reference, "shift": reference + 0.25}, rng, b=500)
    assert intervals["same"] == (0.0, 0.0, 0.0)
    assert intervals["shift"] == pytest.approx((0.25, 0.25, 0.25))


# ---- Paper numbers ----
def test_numbers_tex_defines_every_interface_macro(tiny_runs: tuple, tmp_path: Path) -> None:
    """From the files of a tiny run, make_paper_numbers writes numbers.tex with exactly the interface macros, each
    once and without a digit in its name, and the preliminary figure as a PDF."""
    (res, cv_rows), _ = tiny_runs
    rc.write_outputs(res, cv_rows, ["tiny"], tmp_path)
    missing = mpn.write(tmp_path, tmp_path / "paper", HERE / "results" / "check_gym.json")
    text = (tmp_path / "paper" / "numbers.tex").read_text()
    macro_names = re.findall(r"\\newcommand\{\\([^}]*)\}", text)
    assert missing == [] and macro_names == mpn.interface_macros() and len(set(macro_names)) == len(macro_names)
    assert not any(re.search(r"\d", name) for name in macro_names)
    assert "MSE style: sig." in text
    assert (tmp_path / "paper" / "fig_prelim.pdf").read_bytes()[:4] == b"%PDF"
    for filename in ("compare.json", "compare_per_seed.csv", "compare_cv_table.csv", "compare_log.txt"):
        assert (tmp_path / filename).exists()


def sig_figs(s: str) -> int:
    """Number of significant figures in a fixed-point text such as '-0.04617'."""
    return len(s.lstrip("-").replace(".", "").lstrip("0"))


def decimals(s: str) -> int:
    """Number of digits after the decimal point in a fixed-point text (0 if it has no point)."""
    return len(s.split(".")[1]) if "." in s else 0


def test_number_formats() -> None:
    """The text formats of the paper numbers on hand-picked values: MSE with 4 significant figures or 4 decimal
    places, fixed and scientific notation, and the sentence about the CV-chosen settings."""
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
    settings = [{"degree": 5, "alpha": 0.01}] * 10
    assert mpn.cv_text("ridge_cv", settings) == "degree 5, $\\alpha=0.01$ (10 of 10 seeds)"
    settings = [{"degree": 5, "alpha": 0.01}] * 6 + [{"degree": 3, "alpha": 10.0}] * 4
    assert mpn.cv_text("ridge_cv", settings) == (
        "degree 5, $\\alpha=0.01$ (6 of 10 seeds; others: degree 3, $\\alpha=10$ (4))")


def test_mse_macros_follow_the_style_rules(tiny_runs: tuple) -> None:
    """Every MSE macro has 4 significant figures in the default style, and its standard error has as many decimals
    as its mean. In the other style they all have 4 decimal places, and the style changes no other macro."""
    (res, _), _ = tiny_runs
    sig_macros, _ = mpn.build_macros(res, None)
    mse_names = [prefix + key for key in mpn.KEYS.values() for prefix in ("mse", "mseLo", "mseHi", "cvmse")]
    mse_names += [prefix + key for key in mpn.DIFF_KEYS for prefix in ("dmse", "dmseLo", "dmseHi")]
    for name in mse_names:
        # an exact zero (e.g. a paired bound when both methods chose the same model) prints as 0.0000
        assert sig_figs(sig_macros[name]) == 4 or sig_macros[name] == "0.0000", (name, sig_macros[name])
    for key in mpn.KEYS.values():
        assert decimals(sig_macros["mseSE" + key]) == decimals(sig_macros["mse" + key]), key
    decimal_macros, _ = mpn.build_macros(res, None, "decimals")
    for name in mse_names + ["mseSE" + key for key in mpn.KEYS.values()]:
        assert decimals(decimal_macros[name]) == 4, (name, decimal_macros[name])
    other = [name for name in sig_macros if name not in mse_names and not name.startswith("mseSE")]
    assert all(sig_macros[name] == decimal_macros[name] for name in other)
