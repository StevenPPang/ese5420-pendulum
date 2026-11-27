"""Tests of the size run: the committed size-40 models reproduce, seed streams and disjoint training sets, margins
against sim.success(), probe diagnostics on known controllers, leakage guards for the wide ridge grid, a
repeatable quick run, the pilot of the wide grid, and clipping of torques above the limit.

Run:  python -m pytest -q -rxs test_sizes.py
      SIZES_ALL_SEEDS=1 python -m pytest -q -rxs test_sizes.py -k committed     (all ten committed seeds)
"""
import copy
import csv
import inspect
import json
import os
import platform
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import sklearn
from scipy.linalg import LinAlgWarning
from sklearn.preprocessing import PolynomialFeatures

import pilot_ridge_grid as pilot
import run_compare as rc
import run_sizes as rs
from pendulum_il import baseline
from pendulum_il import compare
from pendulum_il import data as data_module
from pendulum_il import sizes as sz
from pendulum_il.compare import MLP_GRID, RF_GRID, model_seed_children, random_states
from pendulum_il.data import MASTER_SEED, expert_dataset, expert_starts, streams
from pendulum_il.sim import K_LQR, U_MAX, expert, rollout, step, success

HERE = Path(__file__).parent
SEEDS = list(range(10)) if os.environ.get("SIZES_ALL_SEEDS") == "1" else [0]
TINY = {"sizes": (5,), "n_sets": 1, "n_test_traj": 4, "n_test_starts": 20, "committed_size": 5, "quick": True}
# the columns of sizes_points.csv as written in INTERFACE.txt (typed here on purpose, not taken from run_sizes)
INTERFACE_COLUMNS = (
    "size seed model setting n_train_pairs frac_train_clipped cv_mse test_mse success success_tol005 "
    "success_tol020 success_tol050 "
    "near_mse gain_theta gain_omega offset plane_rms gain_error spec_radius lin_stable "
    "near_mse_large gain_theta_large gain_omega_large offset_large plane_rms_large gain_error_large "
    "spec_radius_large lin_stable_large "
    "near_mse_small gain_theta_small gain_omega_small offset_small plane_rms_small gain_error_small "
    "spec_radius_small lin_stable_small "
    "n_not_converged n_ill_conditioned seconds").split()
COMPARED = ("cv_mse", "test_mse", "success")


class Linear:
    """u = c + k_theta*theta + k_omega*omega."""
    def __init__(self, k_theta, k_omega, c=0.0):
        self.k_theta, self.k_omega, self.c = k_theta, k_omega, c

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.c + self.k_theta * X[:, 0] + self.k_omega * X[:, 1]


class Expert:
    def predict(self, X):
        return expert(np.asarray(X, dtype=float))


class Sign:
    """Piecewise-constant torque: -1 for theta > 0, +1 otherwise."""
    def predict(self, X):
        return np.where(np.asarray(X)[:, 0] > 0, -1.0, 1.0)


class Constant:
    """A fitted-model stand-in whose raw output is the constant c, whatever it is fit on."""
    def __init__(self, c, **_):
        self.c = c

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.c, dtype=float)


def close(a, b, rtol=1e-9):
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=0.0))


# ---- (a) the committed size-40 models
@pytest.fixture(scope="module")
def full_test():
    return rc.make_test_sets(rc.FULL)


def committed_environment():
    """(python, numpy, sklearn, OS) of the committed run, from its log."""
    text = (HERE / "results" / "compare_log.txt").read_text(encoding="utf-8")
    get = lambda key: re.search(rf"'{key}': '([^']+)'", text).group(1)  # noqa: E731
    return get("python"), get("numpy"), get("sklearn"), re.search(r"platform (\w+)", text).group(1)


def this_environment():
    return platform.python_version(), np.__version__, sklearn.__version__, platform.system()


@pytest.mark.parametrize("seed", SEEDS)
def test_committed_size40_models_reproduce(seed, full_test):
    """Ridge must match everywhere; forest and MLP must match in the committed environment."""
    with open(HERE / "results" / "compare_per_seed.csv", encoding="utf-8") as fh:
        ref = list(csv.DictReader(fh))[seed]
    data_child, model_child = sz.training_children(40)[seed]
    points, _, _, info = rs.run_set(40, seed, data_child, model_child, full_test, sz.W_QUICK)
    assert (info["rf_random_state"], info["mlp_random_state"]) == (int(ref["rf_random_state"]),
                                                                   int(ref["mlp_random_state"]))
    by = {p["model"]: p for p in points}
    assert by["ridge_cv"]["n_train_pairs"] == int(ref["n_train_pairs"])
    assert close(by["ridge_cv"]["frac_train_clipped"], ref["frac_train_clipped"])
    bad, good = [], []
    for m in rc.METHODS:
        want = ", ".join(f"{k}={ref[f'{m}_{k}']}" for k in rc.PARAMS[m])
        checks = {"setting": by[m]["setting"] == want}
        checks.update({c: close(by[m][c], ref[f"{m}_{c}"]) for c in COMPARED})
        for c, ok in checks.items():
            (good if ok else bad).append(f"{m}.{c}")
    print(f"seed {seed}: matching {good}; differing {bad}")
    assert not [b for b in bad if b.startswith("ridge")], bad
    if bad:
        if this_environment() == committed_environment():
            pytest.fail(f"forest/MLP differ in the committed environment: {bad}")
        pytest.xfail(f"environment {this_environment()} is not the committed {committed_environment()}; "
                     f"differing: {bad}; matching: {good}")


def test_size40_equals_run_compare_in_this_environment(full_test):
    """Independent of the platform: the size run and run_compare.run give bit-equal numbers for seed 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # its summary of one seed has no standard error
        res, _ = rc.run(dict(rc.FULL, n_seeds=1), test=full_test, say=lambda *a: None)
    ref = res["per_seed"][0]
    data_child, model_child = sz.training_children(40)[0]
    points, _, _, _ = rs.run_set(40, 0, data_child, model_child, full_test, sz.W_QUICK)
    for p in points:
        m = p["model"]
        if m == "ridge_wide":
            continue
        assert p["setting"] == ", ".join(f"{k}={ref[f'{m}_{k}']}" for k in rc.PARAMS[m])
        for c in COMPARED:
            assert p[c] == ref[f"{m}_{c}"], (m, c)


# ---- (b) seed streams and disjoint training sets
def test_old_streams_unchanged_and_new_streams_distinct():
    ref = np.random.SeedSequence(MASTER_SEED).spawn(9)
    st = lambda s: tuple(s.generate_state(4))  # noqa: E731
    old = streams()
    assert [st(old[k]) for k in ("check", "test_traj", "test_starts", "train")] == [st(s) for s in ref[:4]]
    # every child the project draws through master_child, the bootstrap stream 4 included
    assert [st(sz.master_child(i)) for i in range(9)] == [st(s) for s in ref]
    assert [st(c) for c in model_seed_children(10)] == [st(c) for c in ref[5].spawn(10)]
    d40 = sz.training_children(40)
    assert [st(d) for d, _ in d40] == [st(c) for c in streams()["train"].spawn(10)]
    assert [st(m) for _, m in d40] == [st(c) for c in model_seed_children(10)]
    # the quick run's first sets are the first sets of the full run
    assert [st(d) for d, _ in sz.training_children(10, 2)] == [st(d) for d, _ in sz.training_children(10)[:2]]
    every = [st(s) for s in ref] + [st(c) for size in sz.SIZES for pair in sz.training_children(size) for c in pair]
    every += [st(c) for size in sz.SIZES for c in sz.pilot_children(size)]
    assert len(every) == len(set(every)) == 9 + 50 * 2 + 15
    states = [random_states(m) for size in sz.SIZES for _, m in sz.training_children(size)]
    assert len(set(states)) == 50


def test_stream_layout_of_section_2_and_65_distinct_data_streams():
    """Spawn keys follow the stated layout (built from fresh spawn(9) children, each spawned once), and the 50
    training-set data streams and the 15 pilot streams are 65 distinct streams."""
    ref = np.random.SeedSequence(MASTER_SEED).spawn(9)
    st = lambda s: tuple(s.generate_state(4))  # noqa: E731
    branches = ref[6].spawn(4)          # once: a second spawn() on ref[6] would give children 4..7
    for j, size in enumerate(sz.NEW_SIZES):
        expect = branches[j].spawn(10)
        for i, (d, m) in enumerate(sz.training_children(size)):
            assert d.spawn_key == (6, j, i, 0) and m.spawn_key == (6, j, i, 1)
            kids = expect[i].spawn(2)
            assert d.entropy == m.entropy == MASTER_SEED and (st(d), st(m)) == (st(kids[0]), st(kids[1]))
    for i, (d, m) in enumerate(sz.training_children(40)):
        assert d.spawn_key == (3, i) and m.spawn_key == (5, i)
    assert sz.SIZES == (10, 20, 40, 80, 160) and sz.NEW_SIZES == (10, 20, 80, 160) and sz.PILOT_SETS == 3
    for j, size in enumerate(sz.SIZES):
        assert [c.spawn_key for c in sz.pilot_children(size)] == [(8, j, k) for k in range(3)]
    data = [st(d) for size in sz.SIZES for d, _ in sz.training_children(size)]
    pilot_streams = [st(c) for size in sz.SIZES for c in sz.pilot_children(size)]
    assert len(data) == 50 and len(pilot_streams) == 15 and len(set(data + pilot_streams)) == 65


def test_training_sets_share_no_start():
    starts = []
    for size in sz.SIZES:
        for d, _ in sz.training_children(size):
            starts.append(expert_starts(np.random.default_rng(d), size)[0])
        for c in sz.pilot_children(size):
            starts.append(expert_starts(np.random.default_rng(c), size)[0])
    trains = np.concatenate(starts)
    assert len(trains) == 10 * 310 + 3 * 310
    test_traj = expert_starts(np.random.default_rng(streams()["test_traj"]), 100)[0]
    test_starts = expert_starts(np.random.default_rng(streams()["test_starts"]), 500)[0]
    allx = np.concatenate([trains, test_traj, test_starts])
    assert len(np.unique(allx, axis=0)) == len(allx)


# ---- (c) margins against sim.success()
def test_success_at_01_from_margins_equals_sim_success():
    rng = np.random.default_rng(5)
    x0 = np.column_stack([rng.uniform(-np.pi, np.pi, 400), rng.uniform(-8, 8, 400)])
    seen = set()
    for policy in (expert, Linear(-6.0, -1.0).predict, Linear(-0.9 * K_LQR[0], -0.4 * K_LQR[1]).predict,
                   Linear(0.0, 0.0, 0.05).predict):
        states, _ = rollout(policy, x0)
        mt, mw = sz.margins(states)
        ok = sz.success_at(mt, mw, 0.1)
        assert np.array_equal(ok, success(states))
        seen |= set(ok.tolist())
        rates = [sz.success_at(mt, mw, t).mean() for t in sz.TOLERANCES]
        assert rates == sorted(rates)
    assert seen == {True, False}
    test = rc.make_test_sets({"n_test_traj": 4, "n_test_starts": 60})
    model = Linear(-0.8 * K_LQR[0], -0.8 * K_LQR[1])
    ev = sz.evaluate(model, test)
    mse, p = rc.evaluate(model, test)
    assert ev["test_mse"] == mse and sz.success_at(ev["m_theta"], ev["m_omega"], 0.1).mean() == p


# ---- (d) probe diagnostics on known controllers
def test_linear_map_is_the_jacobian_of_sim_step():
    for k_th, k_w in ((-K_LQR[0], -K_LQR[1]), (-4.0, -1.0), (0.0, 0.0), (-30.0, -5.0)):
        f = lambda x: step(x, k_th * x[0] + k_w * x[1])  # noqa: E731
        e = 1e-7
        J = np.column_stack([(f(np.array(v) * e) - f(-np.array(v) * e)) / (2 * e) for v in ((1.0, 0.0), (0.0, 1.0))])
        assert np.allclose(J, sz.linear_map(k_th, k_w), rtol=1e-6, atol=1e-7)


def test_probe_of_the_expert():
    d = sz.probe_diagnostics(Expert(), "primary")
    assert np.all(np.abs(sz.probe_grid(*sz.PROBE_BOXES["primary"]) @ K_LQR) < U_MAX)  # unsaturated on this box
    assert d["near_mse"] == 0.0
    assert np.allclose([d["gain_theta"], d["gain_omega"]], -K_LQR, rtol=1e-9, atol=1e-12)
    assert abs(d["offset"]) < 1e-12
    assert d["lin_stable"] == 1 and d["spec_radius"] < 1
    assert d["gain_error"] < 1e-9 and d["plane_rms"] < 1e-12


def test_probe_of_a_too_weak_slope():
    weak = Linear(-4.0, -K_LQR[1])          # slope above -5 N m/rad: gravity wins
    d = sz.probe_diagnostics(weak, "primary")
    assert np.isclose(d["gain_theta"], -4.0) and np.isclose(d["gain_omega"], -K_LQR[1])
    assert d["spec_radius"] > 1 and d["lin_stable"] == 0
    A = sz.linear_map(d["gain_theta"], d["gain_omega"])
    x, norms = np.array([0.01, 0.0]), []
    for _ in range(1000):
        x = A @ x
        norms.append(np.linalg.norm(x))
    assert norms[-1] > 1e4 * 0.01 and norms[-1] > norms[499] > norms[99]
    # the same damping with a slope below -5 is stable
    assert sz.spectral_radius(-6.0, -K_LQR[1]) < 1


def test_probe_of_a_constant_offset():
    d = sz.probe_diagnostics(Linear(0.0, 0.0, 0.3), "primary")
    G = sz.probe_grid(*sz.PROBE_BOXES["primary"])
    assert np.isclose(d["offset"], 0.3) and abs(d["gain_theta"]) < 1e-9 and abs(d["gain_omega"]) < 1e-9
    assert np.isclose(d["near_mse"], np.mean((0.3 - expert(G)) ** 2))
    assert d["lin_stable"] == 0 and np.isclose(d["spec_radius"], sz.spectral_radius(0.0, 0.0))


def test_probe_slope_of_a_piecewise_constant_model_is_the_plane_fit():
    d = sz.probe_diagnostics(Sign(), "primary")
    G = sz.probe_grid(*sz.PROBE_BOXES["primary"])
    u = Sign().predict(G)
    th = G[:, 0]
    # on a symmetric grid the plane's theta slope is sum(u*theta)/sum(theta^2)
    assert np.isclose(d["gain_theta"], np.sum(u * th) / np.sum(th ** 2)) and np.isfinite(d["gain_theta"])
    assert set(sz.PROBE_BOXES) == {"primary", "large", "small"} and len(G) == 41 * 41
    assert np.isclose(G[:, 0].max(), 0.05) and np.isclose(G[:, 1].min(), -0.25)


def test_gain_error_is_zero_for_the_expert_and_grows_with_any_deviation():
    K_th, K_w = sz.EXPERT_GAIN
    assert K_th < 0 and K_w < 0 and (K_th, K_w) == (-K_LQR[0], -K_LQR[1])
    assert sz.gain_error(K_th, K_w) == 0.0
    # the formula, one axis at a time
    assert np.isclose(sz.gain_error(0.5 * K_th, K_w), 0.5) and np.isclose(sz.gain_error(K_th, 3.0 * K_w), 2.0)
    # scaled expert slopes, read through the plane fit on the primary box (all of them unsaturated there)
    G = sz.probe_grid(*sz.PROBE_BOXES["primary"])
    err = {}
    for s in (0.5, 0.8, 1.0, 1.25, 1.5):
        assert np.all(np.abs(s * (G @ K_LQR)) < U_MAX)
        err[s] = sz.probe_diagnostics(Linear(s * K_th, s * K_w), "primary")["gain_error"]
        assert np.isclose(err[s], np.sqrt(2) * abs(s - 1), rtol=1e-9, atol=1e-12)
    assert err[1.0] < 1e-9
    assert err[0.8] > 0 and err[1.25] > 0                     # weaker and stronger both count
    assert err[0.5] > err[0.8] and err[1.5] > err[1.25]        # the larger deviation counts more
    # where the spectral radius ranks a stronger slope above the expert, gain_error does not
    assert sz.spectral_radius(3 * K_th, 3 * K_w) < sz.spectral_radius(K_th, K_w)
    assert sz.gain_error(3 * K_th, 3 * K_w) > sz.gain_error(K_th, K_w)


def test_plane_rms_is_zero_for_a_linear_controller_and_positive_for_a_step():
    lin = Linear(-0.6 * K_LQR[0], -0.6 * K_LQR[1], 0.1)
    for box, (tm, wm) in sz.PROBE_BOXES.items():
        assert 0.6 * (tm * K_LQR[0] + wm * K_LQR[1]) + 0.1 < U_MAX     # inside the torque limit on the box
        assert sz.probe_diagnostics(lin, box)["plane_rms"] < 1e-12, box
    step_fn = sz.probe_diagnostics(Sign(), "primary")
    G = sz.probe_grid(*sz.PROBE_BOXES["primary"])
    u = Sign().predict(G)
    design = np.column_stack([np.ones(len(G)), G])
    coef = np.linalg.lstsq(design, u, rcond=None)[0]
    assert np.isclose(step_fn["plane_rms"], np.sqrt(np.mean((u - design @ coef) ** 2)))
    assert step_fn["plane_rms"] > 0.3


def test_share_of_test_pairs_in_the_boxes():
    test = rc.make_test_sets({"n_test_traj": 4, "n_test_starts": 20})
    d = rs.test_set_description(test)
    shares = d["test_pairs_in_box"]
    assert d["n_test_pairs"] == len(test["y"]) == 4 * 200 and d["n_test_starts"] == 20
    assert set(shares) == set(sz.PROBE_BOXES)
    assert 0.0 < shares["small"] < shares["primary"] < shares["large"] < 1.0
    X = test["X"]
    inside = (np.abs(X[:, 0]) <= 0.05) & (np.abs(X[:, 1]) <= 0.25)
    assert shares["primary"] == inside.mean()


def test_warning_counter():
    def noisy():
        warnings.warn("Ill-conditioned matrix (rcond=1e-20)", LinAlgWarning)
        warnings.warn("something else", UserWarning)
        return 7
    with warnings.catch_warnings(record=True) as outer:
        warnings.simplefilter("always")
        out, n = sz.counted(noisy)
    assert (out, n) == (7, 1) and [w.category for w in outer] == [UserWarning]


# ---- (e) leakage guards for ridge_wide
def small_data(n=6, seed=3):
    x0, _, _ = expert_starts(np.random.default_rng(seed), n, batch=200)
    return expert_dataset(x0)


def test_selection_has_no_test_argument():
    assert not [p for p in inspect.signature(sz.select_all).parameters if "test" in p or "x0" in p]
    assert not [p for p in inspect.signature(sz.ridge_rows).parameters if "test" in p or "x0" in p]


class Recorder:
    """Wraps the real ridge pipeline and records what it is fit on and asked to predict."""
    log = []

    def __init__(self, degree, alpha):
        self.degree, self.pipe = degree, baseline.make_pipeline(
            PolynomialFeatures(degree, include_bias=False), baseline.StandardScaler(), baseline.Ridge(alpha=alpha))

    def fit(self, X, y):
        self.pipe.fit(X, y)
        feats = PolynomialFeatures(self.degree, include_bias=False).fit_transform(X)
        Recorder.log.append(("fit", X.copy(), self.pipe[1].mean_.copy(), feats.mean(axis=0)))
        return self

    def predict(self, X):
        Recorder.log.append(("predict", X.copy()))
        return self.pipe.predict(X)


def test_ridge_wide_folds_are_whole_trajectories_and_the_scaler_is_fit_inside(monkeypatch):
    X, y, g = small_data()
    rng = np.random.default_rng(11)
    sel = sz.select_all(X, y, g, copy.deepcopy(rng), model_seed_children(1)[0], sz.W_QUICK[:1], RF_GRID[:1],
                        MLP_GRID[:1])
    fold = sel["fold"]
    for t in np.unique(g):
        assert len(np.unique(fold[g == t])) == 1
    assert set(fold) == set(range(5))
    monkeypatch.setattr(baseline, "make_model", Recorder)
    Recorder.log.clear()
    sz.ridge_rows(X, y, g, copy.deepcopy(rng), [{"degree": 3, "alpha": 1e-2}])
    fits = [e for e in Recorder.log if e[0] == "fit"]
    preds = [e for e in Recorder.log if e[0] == "predict"]
    assert len(fits) == len(preds) == 5
    full_mean = PolynomialFeatures(3, include_bias=False).fit_transform(X).mean(axis=0)
    for f in range(5):
        assert np.array_equal(fits[f][1], X[fold != f]) and np.array_equal(preds[f][1], X[fold == f])
        assert np.allclose(fits[f][2], fits[f][3]) and not np.allclose(fits[f][2], full_mean)


def test_ridge_wide_draws_no_random_numbers_and_changes_no_other_model():
    X, y, g = small_data()
    child = model_seed_children(1)[0]
    rng_a, rng_b = np.random.default_rng(4), np.random.default_rng(4)
    a = sz.select_all(X, y, g, rng_a, child, None, RF_GRID[:2], MLP_GRID[:1])
    b = sz.select_all(X, y, g, rng_b, child, sz.W_QUICK, RF_GRID[:2], MLP_GRID[:1])
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
    ref = np.random.default_rng(4)
    baseline.cross_validate(X, y, g, ref)                 # what run_compare.select consumes
    assert ref.bit_generator.state == rng_a.bit_generator.state
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    for fam in ("ridge", "rf", "mlp"):
        assert strip(a["rows"][fam]) == strip(b["rows"][fam])
    for m in ("ridge_degree1", "ridge_cv", "rf", "mlp"):
        assert strip([a["chosen"][m]]) == strip([b["chosen"][m]])
    assert np.array_equal(a["fold"], b["fold"])
    # the ridge rows equal one cross_validate call on the same generator, fold by fold
    ref_rows = baseline.cross_validate(X, y, g, np.random.default_rng(4))
    assert [r["fold_mse"] for r in ref_rows] == [r["fold_mse"] for r in a["rows"]["ridge"]]


def test_selection_does_not_depend_on_the_test_sets():
    d, m = sz.training_children(5, 1, committed_size=5)[0]
    test_a = rc.make_test_sets(TINY)
    r = np.random.default_rng(99)
    Xb, yb, _ = expert_dataset(expert_starts(r, 4, batch=500)[0])
    test_b = {"X": Xb, "y": yb, "x0": expert_starts(r, 20, batch=500)[0], "acceptance": test_a["acceptance"]}
    pa, ca, _, _ = rs.run_set(5, 0, d, m, test_a, sz.W_QUICK, RF_GRID[:2], MLP_GRID[:1])
    pb, cb, _, _ = rs.run_set(5, 0, d, m, test_b, sz.W_QUICK, RF_GRID[:2], MLP_GRID[:1])
    assert ca == cb
    assert [(p["model"], p["setting"], p["cv_mse"]) for p in pa] == [(p["model"], p["setting"], p["cv_mse"]) for p in pb]
    assert any(x["test_mse"] != z["test_mse"] for x, z in zip(pa, pb))


# ---- (f) the quick run is repeatable and writes the interface
def read_points(path):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def test_quick_run_twice_gives_identical_points(tmp_path):
    with pytest.raises(ValueError):
        rs.check_out(rs.QUICK, HERE / "results")
    for name in ("a", "b"):
        rs.run_and_write(rs.QUICK, tmp_path / name, echo=False)
    head, a = read_points(tmp_path / "a" / "sizes_points.csv")
    head_b, b = read_points(tmp_path / "b" / "sizes_points.csv")
    assert head == head_b == INTERFACE_COLUMNS == rs.COLUMNS
    n = len(rs.QUICK["sizes"]) * rs.QUICK["n_sets"] * len(sz.MODELS)
    assert len(a) == len(b) == n
    keep = [i for i, c in enumerate(head) if c != "seconds"]
    assert [[r[i] for i in keep] for r in a] == [[r[i] for i in keep] for r in b]
    assert (tmp_path / "a" / "sizes_cv_table.csv").read_text() == (tmp_path / "b" / "sizes_cv_table.csv").read_text()
    za, zb = np.load(tmp_path / "a" / "sizes_margins.npz"), np.load(tmp_path / "b" / "sizes_margins.npz")
    for k in ("m_theta", "m_omega"):
        assert za[k].dtype == np.float32 and za[k].shape == (n, rs.QUICK["n_test_starts"])
        assert np.array_equal(za[k], zb[k])
    for f in ("sizes.json", "sizes_log.txt"):
        assert (tmp_path / "a" / f).exists()
    info = json.loads((tmp_path / "a" / "sizes.json").read_text(encoding="utf-8"))
    assert info["n_test_starts"] == rs.QUICK["n_test_starts"]
    assert info["n_test_pairs"] == rs.QUICK["n_test_traj"] * 200
    # the written shares equal shares computed here from the quick test set
    X_test = rc.make_test_sets(rs.QUICK)["X"]
    assert info["test_pairs_in_box"] == {box: sz.share_in_box(X_test, box) for box in sz.PROBE_BOXES}
    col = {c: head.index(c) for c in head}
    n_starts = rs.QUICK["n_test_starts"]
    for r in a:
        v = lambda c: float(r[col[c]])  # noqa: E731
        # each rate is a whole number of starts out of n_starts, and a wider tolerance never succeeds less
        rates = [v(c) for c in ("success_tol005", "success", "success_tol020", "success_tol050")]
        assert all(abs(x * n_starts - round(x * n_starts)) < 1e-9 for x in rates)
        assert rates == sorted(rates)
        for s in rs.BOX_SUFFIX.values():
            # the written gain error, spectral radius and stability flag follow from the written gains
            assert close(v("gain_error" + s), sz.gain_error(v("gain_theta" + s), v("gain_omega" + s)), 1e-12)
            assert close(v("spec_radius" + s), sz.spectral_radius(v("gain_theta" + s), v("gain_omega" + s)), 1e-12)
            assert int(r[col["lin_stable" + s]]) == int(v("spec_radius" + s) < 1.0)


# ---- (g) the pilot of the wide grid
def forbid(*_, **__):
    raise AssertionError("the pilot touched a test set or a test stream")


@pytest.fixture
def pilot_runs(monkeypatch, tmp_path):
    """Both pilot commands at size 10, writing into tmp_path, with every way to a test set blocked and every
    generator the pilot builds recorded."""
    monkeypatch.setattr(pilot, "HERE", tmp_path)
    monkeypatch.setattr(rc, "make_test_sets", forbid)
    monkeypatch.setattr(data_module, "streams", forbid)
    monkeypatch.setattr(sz, "streams", forbid)
    seeds, real_rng = [], np.random.default_rng

    def recording_rng(seed=None, *a, **k):
        seeds.append(seed)
        return real_rng(seed, *a, **k)
    monkeypatch.setattr(np.random, "default_rng", recording_rng)
    runs = {}
    for name, argv in (("candidate", ["--candidate", "--sizes", "10"]), ("default", ["--sizes", "10"])):
        seeds.clear()
        pilot.main(argv)
        runs[name] = list(seeds)
    return tmp_path / "results_pilot_partial", runs


def read_dicts(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_pilot_uses_stream_8_only_and_no_test_set(pilot_runs):
    out, runs = pilot_runs
    want = [c.spawn_key for c in sz.pilot_children(10)]
    assert want == [(8, 0, k) for k in range(sz.PILOT_SETS)]
    for name, seeds in runs.items():
        assert all(isinstance(s, np.random.SeedSequence) and s.entropy == MASTER_SEED for s in seeds), name
        assert [s.spawn_key for s in seeds] == want, name
    assert sorted(p.name for p in out.iterdir()) == ["pilot_ridge_grid.csv", "pilot_ridge_grid_first.csv",
                                                     "pilot_ridge_grid_first_log.txt", "pilot_ridge_grid_log.txt"]
    assert not (out.parent / "results").exists()


def test_pilot_candidate_and_default_differ_only_by_the_extensions(pilot_runs):
    out, _ = pilot_runs
    first, frozen = read_dicts(out / "pilot_ridge_grid_first.csv"), read_dicts(out / "pilot_ridge_grid.csv")
    key = lambda r: (int(r["degree"]), float(r["alpha"]))  # noqa: E731
    cand = {(g["degree"], g["alpha"]) for g in sz.wide_grid()}
    assert [key(r) for r in first] == [(g["degree"], g["alpha"]) for g in sz.wide_grid()]
    assert [key(r) for r in frozen] == [(g["degree"], g["alpha"]) for g in sz.W]
    extra = [key(r) for r in frozen if key(r) not in cand]
    for d, a in extra:
        assert (sz.W_EXTEND["degree"] and d in sz.W_EXTRA_DEGREES) or (sz.W_EXTEND["alpha"] and a == sz.W_EXTRA_ALPHA)
    assert len(frozen) == len(first) + len(extra)
    by_key = {key(r): r for r in frozen}
    for r in first:
        same = by_key[key(r)]
        assert {k: v for k, v in r.items() if k != "best"} == {k: v for k, v in same.items() if k != "best"}
    log_first = (out / "pilot_ridge_grid_first_log.txt").read_text(encoding="utf-8")
    log_frozen = (out / "pilot_ridge_grid_log.txt").read_text(encoding="utf-8")
    assert log_first.startswith("command: python pilot_ridge_grid.py --candidate --sizes 10;")
    assert log_frozen.startswith("command: python pilot_ridge_grid.py --sizes 10;")
    assert f"({len(first)} settings), extensions switched on: {pilot.NO_EXTENSION}" in log_first
    assert f"({len(frozen)} settings), extensions switched on: {sz.W_EXTEND}" in log_frozen


def bowl_table(grid, degree, alpha):
    """A hand-made pilot table for one size whose mean CV MSE is lowest at (degree, alpha); its best row."""
    rows = [{"degree": g["degree"], "alpha": g["alpha"],
             "mean_cv_mse": 0.01 + (g["degree"] - degree) ** 2 + np.log10(g["alpha"] / alpha) ** 2} for g in grid]
    return min(rows, key=lambda r: r["mean_cv_mse"])


def test_pilot_verdict_on_three_hand_made_tables():
    no_ext, both = dict(pilot.NO_EXTENSION), {"degree": True, "alpha": True}
    cand, extended = sz.wide_grid(), sz.wide_grid(True, True)
    # 1. inside the grid: no edge, W stays as it is
    best = {10: bowl_table(cand, 5, 1e-2), 160: bowl_table(cand, 13, 1e-4)}
    edges, extend = pilot.verdict(best, cand)
    assert extend == no_ext and not any(v for e in edges.values() for v in e.values())
    assert pilot.rule_lines(extend, no_ext) == ["rule: no best setting on an edge; W is frozen as it is"]
    # 2. on an edge before the extension: both extensions are asked for, once
    best = {10: bowl_table(cand, 5, 1e-2), 160: bowl_table(cand, 15, 1e-6)}
    assert (best[160]["degree"], best[160]["alpha"]) == (15, 1e-6)
    edges, extend = pilot.verdict(best, cand)
    assert edges[160] == {"highest_degree": True, "smallest_alpha": True} and extend == both
    assert edges[10] == {"highest_degree": False, "smallest_alpha": False}
    assert pilot.rule_lines(extend, no_ext)[0].startswith("rule: extend W once (degree, alpha)")
    lines = pilot.rule_lines(extend, no_ext, candidate=True, frozen=both)
    assert lines[0] == "rule: extend W once (degree, alpha)" and "as the rule asks" in lines[1]
    assert "the rule asks for" in pilot.rule_lines(extend, no_ext, candidate=True, frozen=no_ext)[1]
    _, only_alpha = pilot.verdict({160: bowl_table(cand, 9, 1e-6)}, cand)
    assert only_alpha == {"degree": False, "alpha": True}
    # 3. on an edge after the extension: W stays, and the paper says so
    best = {10: bowl_table(extended, 5, 1e-2), 160: bowl_table(extended, 21, 1e-8)}
    edges, extend = pilot.verdict(best, extended)
    assert edges[160] == {"highest_degree": True, "smallest_alpha": True} and extend == both
    assert pilot.rule_lines(extend, both) == [
        "rule: still on an edge after the extension (degree, alpha): W stays; the paper says so"]
    # the old edges are no edges of the extended grid
    _, extend = pilot.verdict({160: bowl_table(extended, 15, 1e-6)}, extended)
    assert extend == no_ext


# ---- (h) torques above the limit are clipped everywhere an error or a rollout is computed
BIG = 5.0 * U_MAX


def test_clipping_in_the_cv_error(monkeypatch):
    X, y, g = small_data()
    assert np.abs(y).max() <= U_MAX
    fold = baseline.trajectory_folds(g, np.random.default_rng(7))
    for c in (BIG, -BIG):
        want = [float(np.mean((np.sign(c) * U_MAX - y[fold == f]) ** 2)) for f in range(5)]
        raw = [float(np.mean((c - y[fold == f]) ** 2)) for f in range(5)]
        # ridge and wide ridge: baseline.cross_validate builds its models with make_model
        monkeypatch.setattr(baseline, "make_model", lambda degree, alpha, c=c: Constant(c))
        (row,) = sz.ridge_rows(X, y, g, np.random.default_rng(7), [{"degree": 1, "alpha": 1.0}])
        assert row["fold_mse"] == want and row["fold_mse"] != raw
        # forest and MLP: compare.grouped_cv on the same folds
        (row,) = compare.grouped_cv(lambda c=c, **_: Constant(c), [{}], X, y, fold)
        assert row["fold_mse"] == want and close(row["cv_mse"], np.mean(want), 1e-12)


def test_clipping_in_the_test_mse_and_the_closed_loop():
    test = rc.make_test_sets({"n_test_traj": 2, "n_test_starts": 30})
    ev = sz.evaluate(Constant(BIG), test)
    assert ev["test_mse"] == float(np.mean((U_MAX - test["y"]) ** 2))
    assert ev["test_mse"] < float(np.mean((BIG - test["y"]) ** 2))
    strong = Linear(-10.0 * K_LQR[0], -10.0 * K_LQR[1])
    assert np.abs(strong.predict(test["x0"])).max() > U_MAX
    assert np.abs(baseline.as_policy(strong)(test["x0"])).max() <= U_MAX
    states, torques = rollout(baseline.as_policy(strong), test["x0"])
    assert np.abs(torques).max() <= U_MAX and np.isclose(np.abs(torques).max(), U_MAX)
    ev = sz.evaluate(strong, test)
    assert np.array_equal(ev["states"], states)
    clipped_by_hand, _ = rollout(lambda x: np.clip(strong.predict(x), -U_MAX, U_MAX), test["x0"])
    assert np.array_equal(ev["states"], clipped_by_hand)


def test_clipping_in_the_probe_diagnostics():
    strong = Linear(-10.0 * K_LQR[0], -10.0 * K_LQR[1])
    G = sz.probe_grid(*sz.PROBE_BOXES["primary"])
    raw = strong.predict(G)
    assert np.abs(raw).max() > U_MAX
    u = np.clip(raw, -U_MAX, U_MAX)
    d = sz.probe_diagnostics(strong, "primary")
    assert close(d["near_mse"], np.mean((u - expert(G)) ** 2), 1e-12)
    assert not np.isclose(d["near_mse"], np.mean((raw - expert(G)) ** 2))
    design = np.column_stack([np.ones(len(G)), G])
    coef = np.linalg.lstsq(design, u, rcond=None)[0]
    assert np.allclose([d["offset"], d["gain_theta"], d["gain_omega"]], coef, rtol=1e-12, atol=1e-12)
    assert d["plane_rms"] > 0.0 and abs(d["gain_theta"]) < 10.0 * K_LQR[0]
    assert close(sz.probe_diagnostics(Constant(BIG), "primary")["offset"], U_MAX, 1e-12)
