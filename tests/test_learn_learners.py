"""Learn learners (``photontest/learn/learners.py``): ridge and logistic in NumPy, LightGBM trees, the target-kind
refusals, the missing-LightGBM fix text and the thread rule (one thread per fit, refits run side by side)."""
from __future__ import annotations

import builtins
import subprocess
import sys

import numpy as np
import pytest

from photontest.engine.setup_scheduler import SetupScheduler, SetupTask, use_scheduler
from photontest.learn import learners
from photontest.learn.learners import LEARNERS, check_learner, fit, learner_versions, predict


def _tiny():
    X = np.array([[1.0, 2.0], [2.0, 0.5], [3.0, 1.0], [4.0, 3.5], [5.0, 2.5], [6.0, 4.0]], dtype=np.float32)
    y = np.array([0.10, 0.05, 0.30, 0.20, 0.45, 0.40])
    w = np.array([1.0, 0.5, 2.0, 1.0, 1.5, 0.5])
    return X, y, w


def _panel(seed: int, rows: int = 4000, features: int = 4, binary: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, features)).astype(np.float32)
    X[rng.random((rows, features)) < 0.05] = np.nan
    y = 0.5 * np.nan_to_num(X[:, 0]) + 0.3 * np.nan_to_num(X[:, 1] * X[:, 2]) + rng.standard_normal(rows)
    w = rng.uniform(0.5, 1.5, rows)
    w *= rows / w.sum()
    return X, ((y > 0).astype(float) if binary else y), w


def test_learner_names() -> None:
    assert LEARNERS == ("ridge", "logistic", "trees", "lasso", "elastic_net", "random_forest", "extra_trees",
                        "xgboost", "catboost")


def test_ridge_equals_a_direct_numpy_solve_with_an_unpenalized_intercept() -> None:
    X, y, w = _tiny()
    fitted = fit("ridge", X, y, w, binary=False, seed=1)
    got = predict(fitted, X)
    assert got.dtype == np.float64 and got.shape == (6,)

    X64 = X.astype(np.float64)
    total = w.sum()
    mean = w @ X64 / total
    scale = np.sqrt(w @ (X64 - mean) ** 2 / total)
    A = np.column_stack([np.ones(6), (X64 - mean) / scale])
    penalty = np.diag([0.0, *[learners.RIDGE_L2 * total] * 2])
    beta = np.linalg.solve(A.T @ (w[:, None] * A) + penalty, A.T @ (w * y))
    np.testing.assert_allclose(got, A @ beta, rtol=1e-12, atol=1e-14)


def test_ridge_without_a_penalty_is_weighted_least_squares(monkeypatch) -> None:
    X, y, w = _tiny()
    monkeypatch.setattr(learners, "RIDGE_L2", 0.0)
    got = predict(fit("ridge", X, y, w, binary=False, seed=1), X)
    A = np.column_stack([np.ones(6), X.astype(np.float64)])
    root = np.sqrt(w)
    beta = np.linalg.lstsq(root[:, None] * A, root * y, rcond=None)[0]
    np.testing.assert_allclose(got, A @ beta, rtol=1e-10)


def test_ridge_weights_scale_does_not_change_the_fit() -> None:
    X, y, w = _tiny()
    one = predict(fit("ridge", X, y, w, binary=False, seed=1), X)
    many = predict(fit("ridge", X, y, 500.0 * w, binary=False, seed=1), X)
    np.testing.assert_allclose(one, many, rtol=1e-12)


def test_a_constant_feature_gets_no_weight_and_a_missing_feature_gives_a_missing_forecast() -> None:
    X, y, w = _tiny()
    base = fit("ridge", X, y, w, binary=False, seed=1)
    widened = np.column_stack([X, np.full(6, 7.0, dtype=np.float32)])
    with_constant = fit("ridge", widened, y, w, binary=False, seed=1)
    assert with_constant.coef[-1] == 0.0
    np.testing.assert_allclose(predict(with_constant, widened), predict(base, X), rtol=1e-12)

    probe = X.copy()
    probe[2, 1] = np.nan
    out = predict(base, probe)
    assert np.isnan(out[2]) and np.isfinite(np.delete(out, 2)).all()


def test_linear_training_skips_rows_with_a_missing_feature() -> None:
    X, y, w = _tiny()
    holed = np.vstack([X, np.array([[np.nan, 1.0]], dtype=np.float32)])
    fitted = fit("ridge", holed, np.append(y, 99.0), np.append(w, 1.0), binary=False, seed=1)
    assert fitted.rows == 6
    np.testing.assert_allclose(predict(fitted, X), predict(fit("ridge", X, y, w, binary=False, seed=1), X),
                               rtol=1e-12)
    with pytest.raises(ValueError, match="no training rows"):
        fit("ridge", np.full((3, 2), np.nan, dtype=np.float32), np.zeros(3), np.ones(3), binary=False, seed=1)


def test_logistic_matches_the_known_saturated_model_result(monkeypatch) -> None:
    # One yes/no feature and no penalty: the fitted probabilities are the weighted rates of each group.
    monkeypatch.setattr(learners, "LOGISTIC_L2", 0.0)
    X = np.array([[0], [0], [0], [0], [1], [1], [1], [1], [1]], dtype=np.float32)
    y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1], dtype=float)
    w = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0])
    fitted = fit("logistic", X, y, w, binary=True, seed=1)
    assert fitted.converged
    out = predict(fitted, np.array([[0], [1]], dtype=np.float32))
    np.testing.assert_allclose(out, [2.0 / 5.0, 4.0 / 7.0], rtol=1e-10)


def test_logistic_penalizes_slopes_only_so_the_mean_rate_is_kept() -> None:
    X, y, w = _panel(3, rows=600, binary=True)
    X = np.nan_to_num(X)
    fitted = fit("logistic", X, y, w, binary=True, seed=1)
    p = predict(fitted, X)
    assert fitted.converged and ((p > 0) & (p < 1)).all()
    assert abs(w @ p - w @ y) < 1e-8 * w.sum()  # unpenalized intercept: the weighted mean forecast is the mean rate
    assert fitted.coef[0] > 0  # the planted feature


def test_logistic_with_one_class_returns_the_constant_model() -> None:
    X, _, w = _tiny()
    for label, expected in ((0.0, 1e-6), (1.0, 1 - 1e-6)):
        fitted = fit("logistic", X, np.full(6, label), w, binary=True, seed=1)
        assert fitted.converged and not fitted.coef.any()
        np.testing.assert_allclose(predict(fitted, X), expected, rtol=1e-12)


def _penalized_gradient(fitted, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of the penalized log-likelihood at the fitted coefficients; zero at the unique optimum."""
    A = np.column_stack([np.ones(len(y)), (X.astype(np.float64) - fitted.mean) / fitted.scale])
    beta = np.r_[fitted.intercept, fitted.coef]
    p = 1.0 / (1.0 + np.exp(-(A @ beta)))
    penalty = np.r_[0.0, np.full(len(fitted.coef), learners.LOGISTIC_L2 * w.sum())]
    return A.T @ (w * (y - p)) - penalty * beta


def _one_feature_on_ten_rows(yes_rows: int):
    """1,000 equal-weight rows; the feature is 1 on the first ten rows and 0 elsewhere; the first ``yes_rows``
    rows are yes, every other row is no."""
    X = np.zeros((1000, 1), dtype=np.float32)
    X[:10, 0] = 1.0
    y = np.zeros(1000)
    y[:yes_rows] = 1.0
    return X, y, np.ones(1000)


@pytest.mark.parametrize("yes_rows", [1, 10], ids=["rare_event", "separable"])
def test_logistic_halves_overshooting_newton_steps_and_reaches_the_penalized_optimum(yes_rows) -> None:
    # Full Newton steps overshot here: the rare event (one yes among the ten) saturated every probability and the
    # next solve failed (Singular matrix); the separable case (all ten yes) stalled at a zero slope.
    X, y, w = _one_feature_on_ten_rows(yes_rows)
    fitted = fit("logistic", X, y, w, binary=True, seed=1)
    assert fitted.converged
    np.testing.assert_allclose(_penalized_gradient(fitted, X, y, w), 0.0, atol=1e-8)
    off, on = predict(fitted, np.array([[0.0], [1.0]], dtype=np.float32))
    assert 0.0 < off < on < 1.0 and on > yes_rows / 10 / 2  # the feature carries the yes rows
    p = predict(fitted, X)
    assert abs(w @ p - w @ y) < 1e-8 * w.sum()  # unpenalized intercept: the mean forecast is the mean rate


def test_a_logistic_fit_without_a_finite_optimum_is_refused_by_name(monkeypatch) -> None:
    # No penalty and a feature that splits yes from no exactly: the slope grows without end.
    monkeypatch.setattr(learners, "LOGISTIC_L2", 0.0)
    X, y, w = _one_feature_on_ten_rows(10)
    with pytest.raises(ValueError) as refused:
        fit("logistic", X, y, w, binary=True, seed=1)
    assert type(refused.value) is ValueError  # not a raw numpy LinAlgError
    assert str(refused.value).startswith("Learn: the logistic fit ")
    assert "did not converge" in str(refused.value) or "could not solve" in str(refused.value)


def test_the_learner_must_fit_the_target_kind() -> None:
    with pytest.raises(ValueError, match="model = ridge predicts numbers; a yes/no target needs model = logistic"):
        check_learner("ridge", True)
    with pytest.raises(ValueError, match="model = logistic predicts yes/no.*needs model = ridge or trees"):
        check_learner("logistic", False)
    with pytest.raises(ValueError, match="model = forest is not a learner"):
        check_learner("forest", False)
    check_learner("ridge", False)
    check_learner("logistic", True)
    X, y, w = _tiny()
    with pytest.raises(ValueError, match="model = ridge predicts numbers"):
        fit("ridge", X, (y > 0.2).astype(float), w, binary=True, seed=1)


@pytest.mark.parametrize("binary, other", [(False, "ridge"), (True, "logistic")])
def test_missing_lightgbm_names_the_extra_and_the_numpy_learner(monkeypatch, binary, other) -> None:
    monkeypatch.setitem(sys.modules, "lightgbm", None)  # find_spec and import now both say "not installed"
    text = f"model = trees needs LightGBM: pip install 'photontest[ml]', or set model = {other}"
    with pytest.raises(ValueError) as refused:
        check_learner("trees", binary)
    assert str(refused.value) == text
    X, y, w = _panel(1, rows=300, binary=binary)
    with pytest.raises(ValueError) as at_fit:
        fit("trees", X, y, w, binary=binary, seed=1)
    assert str(at_fit.value) == text
    check_learner(other, binary)  # the NumPy learners never need it


def test_lightgbm_that_cannot_load_gives_the_openmp_fix(monkeypatch) -> None:
    real_import = builtins.__import__

    def no_openmp(name, *args, **kwargs):
        if name == "lightgbm" or name.startswith("lightgbm."):
            raise OSError("libgomp.so.1: cannot open shared object file: No such file or directory")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_openmp)
    X, y, w = _panel(1, rows=300, binary=True)
    with pytest.raises(ValueError, match=r"LightGBM is installed but cannot load \(libgomp\.so\.1.*\).*"
                                         r"apt install libgomp1.*brew install libomp.*set model = logistic"):
        fit("trees", X, y, w, binary=True, seed=1)


def test_importing_and_checking_learners_never_imports_lightgbm() -> None:
    code = ("import sys\n"
            "from photontest.learn import learners\n"
            "for model, binary in (('ridge', False), ('logistic', True), ('trees', False)):\n"
            "    try:\n"
            "        learners.check_learner(model, binary)\n"
            "    except ValueError:\n"
            "        pass\n"
            "learners.learner_versions('trees')\n"
            "print('lightgbm' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == "False"


def test_learner_versions(monkeypatch) -> None:
    assert learner_versions("ridge") == {"numpy": np.__version__}
    assert learner_versions("logistic") == {"numpy": np.__version__}

    def missing(name):
        raise learners.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(learners.metadata, "version", missing)
    assert learner_versions("trees") == {"numpy": np.__version__, "lightgbm": "not installed"}


def test_trees_versions_name_the_installed_lightgbm() -> None:
    lightgbm = pytest.importorskip("lightgbm")
    assert learner_versions("trees") == {"numpy": np.__version__, "lightgbm": lightgbm.__version__}


def test_trees_settings_are_fixed_single_threaded_and_deterministic() -> None:
    params = learners.TREES_PARAMS
    assert params["num_threads"] == 1 and params["deterministic"] is True and params["force_col_wise"] is True
    assert "seed" not in params and "objective" not in params and "num_iterations" not in params
    assert learners.TREES_ROUNDS > 0


@pytest.mark.parametrize("binary", [False, True])
def test_trees_fits_repeat_exactly_and_find_a_planted_signal(binary) -> None:
    pytest.importorskip("lightgbm")
    X, y, w = _panel(7, binary=binary)
    first = predict(fit("trees", X, y, w, binary=binary, seed=1), X)
    second = predict(fit("trees", X, y, w, binary=binary, seed=1), X)
    assert first.dtype == np.float64 and first.shape == (len(y),)
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()  # trees route missing features instead of dropping the forecast
    if binary:
        assert ((first > 0) & (first < 1)).all()
    signal = 0.5 * np.nan_to_num(X[:, 0]) + 0.3 * np.nan_to_num(X[:, 1] * X[:, 2])
    assert np.corrcoef(first, signal)[0, 1] > 0.5
    other_seed = predict(fit("trees", X, y, w, binary=binary, seed=2), X)
    assert not np.array_equal(first, other_seed)  # bagging and feature sampling follow the seed


@pytest.mark.parametrize("binary", [False, True])
def test_four_trees_fits_side_by_side_equal_four_fits_in_order(binary) -> None:
    """The thread rule: one LightGBM thread per fit, refits run as setup tasks. Fits running at the same time in
    separate threads give the same numbers as the same fits run one after another."""
    pytest.importorskip("lightgbm")
    panels = [_panel(20 + index, rows=6000, binary=binary) for index in range(4)]

    def one(index: int) -> np.ndarray:
        X, y, w = panels[index]
        return predict(fit("trees", X, y, w, binary=binary, seed=1), X)

    in_order = [one(index) for index in range(4)]
    with use_scheduler(SetupScheduler(4)) as scheduler:
        side_by_side = scheduler.run([SetupTask(lambda index=index: one(index)) for index in range(4)])
    assert all(np.array_equal(a, b) for a, b in zip(in_order, side_by_side))


@pytest.mark.parametrize("model,binary", [("ridge", False), ("logistic", True)])
def test_a_constant_nonzero_feature_gets_no_weight_with_uneven_weights(model, binary):
    """A feature that stays at one nonzero value in training must not move forecasts when it changes later.
    With uneven weights its weighted mean is off by rounding, so an exact-zero scale test missed it."""
    rng = np.random.default_rng(3)
    for trial in range(50):
        rows = 200
        x = rng.normal(size=rows)
        X = np.column_stack([x, np.full(rows, 1.0)]).astype(np.float32)
        y = (x > 0).astype(float) if binary else 0.01 * x + rng.normal(0, 0.01, rows)
        w = rng.uniform(0.1, 3.0, rows)
        fitted = learners.fit(model, X, y, w, binary=binary, seed=1)
        probe = np.array([[0.3, 1.0], [0.3, 0.0], [0.3, 5.0]], dtype=np.float32)
        out = learners.predict(fitted, probe)
        assert out[0] == out[1] == out[2], (trial, out)
