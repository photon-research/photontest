"""More Learn learners (``photontest/learn/learners.py``): ``sk("module:Class", ...)`` models and their trust rule,
the short names ``lasso``, ``elastic_net``, ``random_forest`` and ``extra_trees``, ``xgboost`` and ``catboost``,
``monotone``, and which fits the fit store keeps (``learners.STORED``).

A test that needs scikit-learn, XGBoost or CatBoost skips when the package is not installed; the text and trust
checks never import any of them.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.learn import fit as fit_module
from photontest.learn import learners, store
from photontest.learn.learners import check_learner, fit, predict
from photontest.learn.spec import parse_learn_item, parse_sk, pinned_line, resolve_settings
from photontest.learn.targets import Labels, labels, parse_target
from tests import learn_fixtures as lf

DAILY = {"intraday": False, "trading_days_per_year": 252, "bars_per_session": 1}
LASSO = {"sk": "sklearn.linear_model:Lasso", "params": {"alpha": 0.01}}


def _panel(seed=1, rows=3000, features=3, binary=False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, features)).astype(np.float32)
    y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.standard_normal(rows)
    w = rng.uniform(0.5, 1.5, rows)
    w *= rows / w.sum()
    return X, ((y > 0).astype(float) if binary else y), w


def _item(text, context=None):
    spec, problems = parse_learn_item("Pred", text, context)
    assert not problems, problems
    return spec


# --- the sk(...) text ------------------------------------------------------------------------------------------------


def test_sk_text_parses_values_and_the_pinned_line_reads_back():
    spec = _item('Learn(target = FwdRet(5), features = [IBS], model = sk("sklearn.ensemble:RandomForestRegressor", '
                 'n_estimators = 50, max_features = 1.0, min_samples_leaf = 1e3, bootstrap = TRUE, '
                 'criterion = "squared_error", max_depth = None, ccp_alpha = -0.0))')
    assert spec["model"] == {"sk": "sklearn.ensemble:RandomForestRegressor", "params": {
        "n_estimators": 50, "max_features": 1.0, "min_samples_leaf": 1000.0, "bootstrap": True,
        "criterion": "squared_error", "max_depth": None, "ccp_alpha": -0.0}}
    assert isinstance(spec["model"]["params"]["n_estimators"], int)
    line = pinned_line(resolve_settings(spec, **DAILY))
    assert 'model = sk("sklearn.ensemble:RandomForestRegressor", n_estimators = 50, max_features = 1.0, ' in line
    assert "bootstrap = true, criterion = \"squared_error\", max_depth = None" in line
    again = _item(line.replace("FwdRet(5)", "FwdRet(5)"))
    assert again["model"] == spec["model"]


@pytest.mark.parametrize("text, problem", [
    ("sk(sklearn.linear_model:Lasso)", 'needs a quoted "module:Class" first'),
    ('sk("sklearn.linear_model:Lasso", 0.1)', "has no name"),
    ('sk("sklearn.linear_model:Lasso", alpha = C)', "must be a number, quoted text, true, false or None"),
    ('sk("sklearn.linear_model:Lasso", alpha = 1, alpha = 2)', "given more than once"),
    ('sk("sklearn.linear_model:Lasso") + 1', "must be the whole model value"),
])
def test_sk_text_problems(text, problem):
    spec, problems = parse_sk(text)
    assert spec is None and any(problem in item for item in problems), problems


def test_an_untrusted_sk_module_is_refused_without_importing_it(monkeypatch):
    monkeypatch.delenv(TRUSTED_COLUMN_MODULES_ENV, raising=False)
    text = 'Learn(target = FwdRet(5), features = [IBS], model = sk("tests.not_a_real_learner:Model"))'
    spec, problems = parse_learn_item("Pred", text)
    assert spec is None and "module 'tests.not_a_real_learner' is not trusted" in problems[0]
    assert "photontest.columns" in problems[0] and TRUSTED_COLUMN_MODULES_ENV in problems[0]
    with pytest.raises(ValueError, match="is not trusted"):
        pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model={"sk": "os:system", "params": {}})
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.not_a_real_learner")
    spec, problems = parse_learn_item("Pred", text)   # trusted: accepted, still not imported
    assert not problems and spec["model"]["sk"] == "tests.not_a_real_learner:Model"
    assert "tests.not_a_real_learner" not in sys.modules


def test_checking_an_sk_script_never_imports_scikit_learn(tmp_path):
    code = ("import sys\n"
            "from photontest.learn.spec import parse_learn_item\n"
            "from photontest.learn import learners\n"
            "for model in ('lasso', 'random_forest', 'xgboost', 'catboost', "
            "'sk(\"sklearn.svm:SVR\", C = 1.0)'):\n"
            "    text = f'Learn(target = FwdRet(5), features = [IBS], model = {model})'\n"
            "    spec, problems = parse_learn_item('P', text)\n"
            "    assert not problems, problems\n"
            "    try:\n"
            "        learners.check_learner(spec['model'], False)\n"
            "    except ValueError:\n"
            "        pass\n"
            "    learners.learner_versions(spec['model'])\n"
            "print(sorted(name for name in ('sklearn', 'xgboost', 'catboost', 'lightgbm') if name in sys.modules))\n")
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == "[]"


@pytest.mark.parametrize("model", ["lasso", "elastic_net"])
def test_numeric_only_models_refuse_a_yes_no_target_naming_logistic(model):
    with pytest.raises(ValueError, match="predicts numbers; a yes/no target needs model = logistic"):
        pt.Learn("FwdRet(5) > 0", ["IBS"], alias="Pred", model=model)


@pytest.mark.parametrize("package, model, extra", [
    ("sklearn", "random_forest", "ml"), ("sklearn", LASSO, "ml"), ("xgboost", "xgboost", "ml_more"),
    ("catboost", "catboost", "ml_more")])
def test_a_missing_package_names_its_extra(monkeypatch, package, model, extra):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ValueError, match=rf"pip install 'photontest\[{extra}\]', or set model = ridge"):
        check_learner(model, False)
    X, y, w = _panel(rows=300)
    with pytest.raises(ValueError, match=rf"photontest\[{extra}\]"):
        fit(model, X, y, w, binary=False, seed=1)


# --- scikit-learn fits -----------------------------------------------------------------------------------------------


def test_sk_models_get_the_seed_one_job_and_standardized_linear_inputs():
    pytest.importorskip("sklearn")
    X, y, w = _panel()
    forest = fit("random_forest", X, y, w, binary=False, seed=7)
    params = forest.estimator.get_params()
    assert params["random_state"] == 7 and params["n_jobs"] == 1 and params["n_estimators"] == 100
    assert type(forest.estimator).__name__ == "RandomForestRegressor" and forest.mean is None
    given = fit({"sk": "sklearn.ensemble:ExtraTreesClassifier", "params": {"random_state": 3, "n_estimators": 20}},
                X, (y > 0).astype(float), w, binary=True, seed=7)
    assert given.estimator.get_params()["random_state"] == 3 and given.estimator.get_params()["n_jobs"] == 1
    lasso = fit("lasso", X, y, w, binary=False, seed=1)
    assert lasso.mean is not None and lasso.y_scale > 0
    # A tiny alpha on standardized inputs is weighted least squares, scaled back to the target's units.
    tiny = fit({"sk": "sklearn.linear_model:Lasso", "params": {"alpha": 1e-12, "tol": 1e-12, "max_iter": 100000}},
               X, y, w, binary=False, seed=1)
    A = np.column_stack([np.ones(len(y)), X.astype(np.float64)])
    beta = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))
    np.testing.assert_allclose(predict(tiny, X[:50]), A[:50] @ beta, rtol=0, atol=1e-6)


def test_sk_yes_no_models_forecast_probabilities_and_one_class_is_constant():
    pytest.importorskip("sklearn")
    X, y, w = _panel(binary=True)
    forest = fit("random_forest", X, y, w, binary=True, seed=1)
    p = predict(forest, X)
    assert ((p >= 0) & (p <= 1)).all() and np.corrcoef(p, X[:, 0])[0, 1] > 0.3
    assert type(forest.estimator).__name__ == "RandomForestClassifier"
    np.testing.assert_array_equal(predict(forest, X), p)   # repeats
    one = fit("extra_trees", X, np.zeros(len(y)), w, binary=True, seed=1)
    np.testing.assert_array_equal(predict(one, X[:5]), np.full(5, learners.PROBABILITY_FLOOR))
    logistic = fit({"sk": "sklearn.linear_model:LogisticRegression", "params": {}}, X, y, w, binary=True, seed=1)
    assert np.corrcoef(predict(logistic, X), predict(fit("logistic", X, y, w, binary=True, seed=1), X))[0, 1] > 0.999


def test_a_trusted_non_sklearn_module_is_imported_only_at_the_fit(monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.learn_sk_model")
    monkeypatch.delitem(sys.modules, "tests.learn_sk_model", raising=False)
    model = {"sk": "tests.learn_sk_model:MeanModel", "params": {"shift": 0.5}}
    spec = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model=model)
    assert spec["model"] == model and "tests.learn_sk_model" not in sys.modules
    X, y, w = _panel(rows=200)
    fitted = fit(model, X, y, w, binary=False, seed=4)
    assert fitted.estimator.random_state == 4
    np.testing.assert_allclose(predict(fitted, X[:3]), np.full(3, np.average(y, weights=w) + 0.5))


# --- XGBoost and CatBoost --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["xgboost", "catboost"])
@pytest.mark.parametrize("binary", [False, True])
def test_xgboost_and_catboost_repeat_exactly_and_find_a_planted_signal(model, binary):
    pytest.importorskip(model)
    X, y, w = _panel(binary=binary)
    X[::7, 2] = np.nan   # both route missing features themselves
    first, second = (predict(fit(model, X, y, w, binary=binary, seed=1), X) for _ in range(2))
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all() and np.corrcoef(first, X[:, 0])[0, 1] > 0.5
    if binary:
        assert ((first > 0) & (first < 1)).all()


@pytest.mark.parametrize("model", ["trees", "xgboost", "catboost"])
@pytest.mark.parametrize("sign", [1, -1])
def test_monotone_makes_the_forecast_move_one_way_in_that_feature(model, sign):
    pytest.importorskip({"trees": "lightgbm"}.get(model, model))
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, (6000, 2)).astype(np.float32)
    y = np.sin(3 * X[:, 0]) + 0.5 * X[:, 1] + 0.3 * rng.standard_normal(6000)   # not monotone in feature 1
    w = np.ones(len(y))
    grid = np.column_stack([np.linspace(-2, 2, 200), np.full(200, 0.3)]).astype(np.float32)
    free = np.diff(predict(fit(model, X, y, w, binary=False, seed=1), grid))
    assert (free > 1e-9).any() and (free < -1e-9).any()
    steps = np.diff(predict(fit(model, X, y, w, binary=False, seed=1, monotone=[sign, 0]), grid))
    assert (sign * steps >= -1e-12).all()


@pytest.mark.parametrize("model", ["ridge", "random_forest", LASSO])
def test_monotone_with_another_learner_is_refused(model):
    with pytest.raises(ValueError, match="monotone works with trees, xgboost and catboost"):
        pt.Learn("FwdRet(5)", ["IBS", "C"], alias="Pred", model=model, monotone=[1, 0])


@pytest.mark.parametrize("monotone, problem", [
    ([1], "monotone has 1 entries for 2 features"), ([1, 2], r"monotone must be a list of -1, 0 or \+1"),
    ("1, 0", "monotone must be a list"), ([1.5, 0], "monotone must be a list")])
def test_monotone_needs_one_sign_per_feature(monotone, problem):
    with pytest.raises(ValueError, match=problem):
        pt.Learn("FwdRet(5)", ["IBS", "C"], alias="Pred", monotone=monotone)


# --- the fit store ---------------------------------------------------------------------------------------------------


def test_stored_learners():
    assert learners.STORED == ("ridge", "logistic", "trees", "xgboost")


@pytest.mark.parametrize("binary", [False, True])
def test_an_xgboost_fit_round_trips_bit_for_bit(binary):
    pytest.importorskip("xgboost")
    X, y, w = _panel(binary=binary)
    X[::5, 1] = np.nan
    fitted = fit("xgboost", X, y, w, binary=binary, seed=2, monotone=[1, 0, 0])
    key = hashlib.sha256(f"xgboost {binary}".encode()).hexdigest()
    store.save(key, [fitted], {"used": len(y)})
    (loaded,), meta = store.load(key)
    assert meta == {"used": len(y)} and loaded.model == "xgboost" and learners.feature_count(loaded) == 3
    np.testing.assert_array_equal(predict(loaded, X), predict(fitted, X))


def test_a_learner_without_a_safe_format_is_never_saved():
    pytest.importorskip("sklearn")
    X, y, w = _panel(rows=300)
    with pytest.raises(ValueError, match="no safe saved format"):
        store.save(hashlib.sha256(b"forest").hexdigest(), [fit("random_forest", X, y, w, binary=False, seed=1)], {})


def _walk(panel, model, monkeypatch=None, **settings):
    target = parse_target("FwdRet(3)")
    label = labels(target, panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    return fit_module.walk_forward({"f": panel.feature}, label, panel.member, panel.dates,
                                   {"target": "FwdRet(3)", "retrain": 40, "window": 150, "min_history_bars": 150,
                                    "pool": "all", **settings}, model=model, seed=1)


def _count_fits(monkeypatch):
    calls: list[str] = []
    original = learners.fit

    def counting(model, *args, **kwargs):
        calls.append(learners.model_name(model))
        return original(model, *args, **kwargs)

    monkeypatch.setattr(learners, "fit", counting)
    return calls


def test_xgboost_refits_come_from_the_store_and_sk_refits_never_do(monkeypatch):
    pytest.importorskip("xgboost")
    pytest.importorskip("sklearn")
    panel = lf.planted_edge(seed=3, days=400, symbols=6)
    calls = _count_fits(monkeypatch)
    first = _walk(panel, "xgboost")
    assert calls and set(calls) == {"xgboost", "ridge"}
    calls.clear()
    second = _walk(panel, "xgboost")
    assert calls == []
    np.testing.assert_array_equal(first["pred"], second["pred"])
    np.testing.assert_array_equal(first["baseline_ridge"], second["baseline_ridge"])
    _walk(panel, "extra_trees")
    calls.clear()
    _walk(panel, "extra_trees")
    assert calls and set(calls) == {"extra_trees"}   # its ridge baseline is stored, the forest is not


def test_the_report_notes_a_learner_that_is_not_stored():
    pytest.importorskip("sklearn")
    import photontest.learn.prepass as prepass
    from photontest.learn.spec import learn_specs

    panel = lf.planted_edge(seed=3, days=300, symbols=6)
    for model, noted in (("lasso", True), ("ridge", False)):
        specs = learn_specs({"learn": [pt.Learn("FwdRet(3)", ["F"], alias="Pred", model=model, retrain=40,
                                                window=150)]})
        _, block, notes = prepass.run_learn(specs, {"__learn_feature__0_0": panel.feature}, panel.O, panel.C,
                                            panel.member, panel.dates, list(panel.symbols), {})
        text = "model = lasso fits are not stored (no safe saved format), so every run fits them again"
        assert (text in block["items"][0]["warnings"]) is noted
        assert block["items"][0]["learner"].startswith(f"{model} (numpy ")


# --- phase 4 review fixes ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["lasso", "random_forest", "ridge"])
def test_a_forecast_window_with_no_rows_stays_missing(model, monkeypatch):
    if model != "ridge":
        pytest.importorskip("sklearn")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=3, days=330, symbols=6)
    rows = np.ones(panel.C.shape, dtype=bool)
    rows[191:231] = False   # nothing passes between the refits at rows 190 and 230
    label = labels(parse_target("FwdRet(3)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    out = fit_module.walk_forward({"f": panel.feature}, label, panel.member, panel.dates,
                                  {"target": "FwdRet(3)", "retrain": 40, "window": 150, "min_history_bars": 150,
                                   "pool": "all", "rows_text": "R"}, model=model, seed=1, rows=rows)
    assert np.isnan(out["pred"][191:231]).all() and np.isfinite(out["pred"][232:]).any()


def test_catboost_forecasts_a_weighted_constant_on_one_row_or_flat_labels():
    pytest.importorskip("catboost")
    X, y, w = _panel(rows=20)
    one = fit("catboost", X[:1], y[:1], w[:1], binary=False, seed=1)
    np.testing.assert_array_equal(predict(one, X[:3]), np.full(3, y[0]))
    flat = fit("catboost", X, np.full(20, 0.01), w, binary=False, seed=1)
    np.testing.assert_allclose(predict(flat, X[:3]), 0.01)
    yes = fit("catboost", X[:1], np.ones(1), w[:1], binary=True, seed=1)
    assert predict(yes, X[:2]).tolist() == [1 - learners.PROBABILITY_FLOOR] * 2


def test_catboost_forecasts_a_weighted_constant_on_features_that_cannot_split():
    pytest.importorskip("catboost")
    X, y, w = _panel(rows=20)
    flat = np.ones_like(X)
    regression = fit("catboost", flat, y, w, binary=False, seed=1)
    np.testing.assert_allclose(predict(regression, flat[:3]), w @ y / w.sum())
    yes = (y > 0).astype(np.float64)
    assert 0 < yes.sum() < yes.size
    classifier = fit("catboost", flat, yes, w, binary=True, seed=1)
    np.testing.assert_allclose(predict(classifier, flat[:3]), w @ yes / w.sum())
    # a search over catboost settings on a flat feature runs through and forecasts
    days = 40
    dates = pd.bdate_range("2024-01-01", periods=days)
    label = Labels(np.random.default_rng(42).normal(0.001, 0.01, (days, 6)), 2)
    out = fit_module.walk_forward({"X": np.ones_like(label.y)}, label, np.ones(label.y.shape, dtype=bool), dates,
                                  {"target": "FwdRet(1)", "window": 25, "retrain": "monthly", "min_history_bars": 20,
                                   "pool": "all", "budget": "thorough", "use_store": False}, model="catboost", seed=1)
    assert np.isfinite(out["pred"]).any()


@pytest.mark.parametrize("binary", [False, True])
def test_catboost_prepares_data_and_predicts_on_one_thread(binary, monkeypatch):
    catboost = pytest.importorskip("catboost")
    seen = []
    pool = catboost.Pool

    def counted_pool(*args, **kwargs):
        seen.append(("pool", kwargs.get("thread_count")))
        return pool(*args, **kwargs)

    monkeypatch.setattr(catboost, "Pool", counted_pool)
    X, y, w = _panel(rows=300, binary=binary)
    fitted = fit("catboost", X, y, w, binary=binary, seed=1)
    cls = type(fitted.estimator)
    method = "predict_proba" if binary else "predict"
    original = getattr(cls, method)

    def counted(self, data, *args, **kwargs):
        seen.append(("predict", kwargs.get("thread_count")))
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(cls, method, counted)
    predict(fitted, X[:5])
    assert seen == [("pool", 1), ("predict", 1)]


def test_a_custom_sk_model_sees_the_target_as_it_is():
    pytest.importorskip("sklearn")
    X, y, w = _panel(rows=500)
    positive = np.exp(0.2 * X[:, 0].astype(np.float64))   # PoissonRegressor needs labels of 0 and up
    poisson = fit({"sk": "sklearn.linear_model:PoissonRegressor", "params": {}}, X, positive, w, binary=False,
                  seed=1)
    assert poisson.mean is not None and (poisson.y_center, poisson.y_scale) == (0.0, 1.0)
    assert (predict(poisson, X[:20]) > 0).all()
    assert fit("lasso", X, y, w, binary=False, seed=1).y_scale != 1.0   # short names still scale the target


def test_learner_versions_ask_for_the_known_distribution_first(monkeypatch):
    pytest.importorskip("sklearn")  # without it the lookup falls back to the scan on purpose

    def slow():
        raise AssertionError("scanned every installed package")

    monkeypatch.setattr(learners.metadata, "packages_distributions", slow)
    versions = learners.learner_versions("random_forest")
    assert versions["scikit-learn"] != "not installed"
    assert set(learners.learner_versions("ridge")) == {"numpy"}



# --- which classes sk(...) builds -------------------------------------------------------------------------------------


@pytest.fixture
def small_sklearn(monkeypatch, tmp_path):
    """A stand-in scikit-learn: an estimator, and what its module imports for itself."""
    package = tmp_path / "packages" / "sklearn"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "base.py").write_text("class BaseEstimator:\n    pass\n")
    (package / "linear_model.py").write_text(
        "from io import FileIO\nfrom sklearn.base import BaseEstimator\nimport numpy as np\n\n\nclass Tag:\n    pass\n\n\n"
        "class Mean(BaseEstimator):\n    def fit(self, X, y, sample_weight=None):\n        self.mean_ = float(np.mean(y))\n"
        "        return self\n\n    def predict(self, X):\n        return np.full(len(X), self.mean_)\n")
    (tmp_path / "packages" / "my_models.py").write_text(
        "from pathlib import Path\nfrom io import FileIO\nfrom sklearn.linear_model import Mean\n\n\nclass Own(Mean.__mro__[-1]):\n"
        "    fit, predict = Mean.fit, Mean.predict\n")
    for name in [name for name in sys.modules if name.partition(".")[0] in ("sklearn", "my_models")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path / "packages"))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "my_models")
    yield tmp_path
    for name in [name for name in sys.modules if name.partition(".")[0] in ("sklearn", "my_models")]:
        del sys.modules[name]


@pytest.mark.parametrize("target", ["sklearn.linear_model:FileIO", "my_models:FileIO"])
def test_sk_builds_no_class_that_a_module_only_imports(small_sklearn, target):
    kept = small_sklearn / "notes.txt"
    kept.write_text("my notes")
    with pytest.raises(ValueError, match="FileIO is not a model"):
        fit({"sk": target, "params": {"file": str(kept), "mode": "w"}}, *_panel(), binary=False, seed=0)
    assert kept.read_text() == "my notes"


@pytest.mark.parametrize("target, works", [
    ("sklearn.linear_model:Mean", True), ("sklearn.linear_model:Tag", False), ("my_models:Mean", True),
    ("my_models:Own", True), ("my_models:Path", False)])
def test_sk_builds_estimators_and_the_trusted_modules_own_classes(small_sklearn, target, works):
    if works:
        assert np.isfinite(predict(fit({"sk": target, "params": {}}, *_panel(), binary=False, seed=0), _panel()[0])).all()
    else:
        with pytest.raises(ValueError, match="is not a model"):
            fit({"sk": target, "params": {}}, *_panel(), binary=False, seed=0)
