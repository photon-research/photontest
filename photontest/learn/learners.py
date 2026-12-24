# SPDX-License-Identifier: MIT
"""Learners: ``ridge`` and ``logistic`` in NumPy, ``trees`` (shallow LightGBM, ``photontest[ml]``), scikit-learn
models (``lasso``, ``elastic_net``, ``random_forest``, ``extra_trees`` and any ``sk("module:Class", ...)``, also
``photontest[ml]``), and ``xgboost`` and ``catboost`` (``photontest[ml_more]``).

Inputs: ``X`` is float32 rows x features, ``y`` one finite label per row (0 or 1 for a yes/no target), ``w`` one
positive weight per row. The caller scales weights to mean 1 over the training rows: ridge and logistic do not depend
on the weight scale, but LightGBM's leaf limits and L2 do.

``ridge`` and ``logistic`` standardize each feature with the weighted training mean and spread, put a small L2 penalty
on the slopes only (relative to the total weight) and leave the intercept free. A constant feature gets no weight.
They train on rows with every feature present and forecast missing for a row with a missing feature. ``trees``,
``xgboost`` and ``catboost`` route missing features themselves and always forecast (``MISSING_OK``); every other
learner works like ridge here.

A model is a short name (``MODELS``) or an sk spec ``{"sk": "module:Class", "params": {...}}``. Short names other
than the three above are fixed sk or library settings (``SK_SHORT``, ``XGBOOST_PARAMS``, ``CATBOOST_PARAMS``). An sk
model is built with its params; ``random_state`` is the Learn seed and ``n_jobs`` 1 unless given, when the class takes
them. Models from ``sklearn.linear_model`` see standardized features (as ridge), and the short-name regressors
there (``lasso``, ``elastic_net``) also a standardized target, so ``alpha`` reads on one scale for every target;
forecasts are scaled back. An ``sk(...)`` model sees the target as it is (a model may need labels of 0 and up).
CatBoost forecasts a weighted constant when a window has one row or flat labels. A yes/no target uses
``predict_proba`` when the model has it (else ``predict``); a training window with one class forecasts that class's
share, kept ``PROBABILITY_FLOOR`` from 0 and 1. Only modules under ``sklearn.`` are trusted without a word from the
user; any other module needs the trust of a ``Column`` (``photontest.columns.column_trust``). Nothing here imports a
learner library before a fit.

``monotone`` (one -1, 0 or +1 per feature) goes to ``trees`` (LightGBM ``monotone_constraints``), ``xgboost`` and
``catboost``; other learners refuse it.

Thread rule: every LightGBM, XGBoost, CatBoost and forest fit and prediction uses one thread with fixed,
deterministic settings, so a result never depends on the machine's core count or on how many fits run at once. Speed
comes from running refits side by side as setup tasks (``photontest.engine.setup_scheduler``; ``PARALLEL``).

``STORED`` lists the learners with a safe saved format (``photontest.learn.store``); others refit on every run.
``check_learner`` never imports a learner library; only a fit does.

Auto search (``budget = normal | thorough``; ``fast``, the default, searches nothing): ``candidates`` lists the
settings a search tries, in simplicity order. Without a model it is the ladder (``LADDERS``) of the target kind, each
learner with its grid (``GRIDS``); a ladder learner whose package is not installed is left out and named. With a
model it is that learner's grid only. A grid entry overrides the learner's fixed settings (``fit(..., params=...)``):
``l2`` for ridge and logistic, LightGBM, XGBoost, CatBoost and scikit-learn names otherwise, and ``rounds`` for the
boosting rounds of ``trees`` and ``xgboost``; ``{}`` is the default. Simplicity order: linear learners first, then
shallower trees, then fewer rounds, then ladder order, then grid order (linear grids go from the strongest penalty
down). ``live_capable`` says whether a spec uses only learners that live can run (``LIVE``) and no trade target;
``live_refusal`` gives the reason.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import importlib.util
import inspect
import re
import sys
from typing import Any, Mapping

import numpy as np

LEARNERS = ("ridge", "logistic", "trees", "lasso", "elastic_net", "random_forest", "extra_trees", "xgboost",
            "catboost")
#: Learners whose fits the fit store keeps (a safe saved format that predicts bit for bit the same after a reload).
STORED = ("ridge", "logistic", "trees", "xgboost")
#: Learners that take ``monotone``.
MONOTONE = ("trees", "xgboost", "catboost")
#: Learners that route a missing feature themselves: a row needs one present feature, not every one.
MISSING_OK = ("trees", "xgboost", "catboost")
#: Learners whose refits run side by side as setup tasks (each fit uses one thread).
PARALLEL = ("trees", "random_forest", "extra_trees", "xgboost", "catboost")
_NUMERIC_ONLY = ("ridge", "lasso", "elastic_net")
#: Learners a live account can run (phase 3).
LIVE = ("ridge", "logistic", "trees")

#: L2 penalty on standardized slopes, times the total training weight.
RIDGE_L2 = 1e-3
LOGISTIC_L2 = 1e-3
#: Newton (IRLS) stops when no coefficient moves more than this; a fit not there after LOGISTIC_STEPS steps is an
#: error. Each step is halved until the penalized loss does not go up.
LOGISTIC_TOL = 1e-8
LOGISTIC_STEPS = 50
#: The one-class constant model keeps its probability this far from 0 and 1.
PROBABILITY_FLOOR = 1e-6
#: Fixed LightGBM settings; each fit adds ``objective`` and ``seed``.
TREES_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 63,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 1,
    "verbosity": -1,
}
TREES_ROUNDS = 200
#: The scikit-learn short names: (class for a numeric target, class for a yes/no target or None, params).
SK_SHORT = {
    "lasso": ("sklearn.linear_model:Lasso", None, {"alpha": 0.005, "max_iter": 10000}),
    "elastic_net": ("sklearn.linear_model:ElasticNet", None, {"alpha": 0.01, "l1_ratio": 0.5, "max_iter": 10000}),
    "random_forest": ("sklearn.ensemble:RandomForestRegressor", "sklearn.ensemble:RandomForestClassifier",
                      {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 200, "max_features": 0.5,
                       "max_samples": 0.25}),
    "extra_trees": ("sklearn.ensemble:ExtraTreesRegressor", "sklearn.ensemble:ExtraTreesClassifier",
                    {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 200, "max_features": 0.5}),
}
#: Fixed XGBoost settings (CPU ``hist``, one thread); each fit adds ``objective`` and ``seed``.
XGBOOST_PARAMS = {
    "eta": 0.05,
    "max_depth": 3,
    "min_child_weight": 100,
    "subsample": 0.7,
    "colsample_bytree": 0.8,
    "lambda": 1.0,
    "max_bin": 63,
    "tree_method": "hist",
    "nthread": 1,
    "verbosity": 0,
}
XGBOOST_ROUNDS = 200
#: Fixed CatBoost settings; each fit adds ``loss_function`` and ``random_seed``.
CATBOOST_PARAMS = {
    "iterations": 200,
    "learning_rate": 0.05,
    "depth": 4,
    "l2_leaf_reg": 3.0,
    "thread_count": 1,
    "verbose": False,
    "allow_writing_files": False,
}
#: Search budgets; ``fast`` searches nothing.
BUDGETS = ("fast", "normal", "thorough")
#: The learners each budget tries when no model is given: by target kind (numeric covers return and rank targets).
LADDERS = {
    "normal": {"numeric": ("ridge", "trees"), "binary": ("logistic", "trees"), "fwdvol": ("ridge", "trees")},
    "thorough": {"numeric": ("ridge", "elastic_net", "trees", "extra_trees", "xgboost", "catboost"),
                 "binary": ("logistic", "trees", "extra_trees", "xgboost", "catboost"),
                 "fwdvol": ("ridge", "trees", "xgboost")},
}
_PENALTIES = {"normal": (1.0, 0.1, 0.01), "thorough": (10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01)}
#: Each learner's settings per budget, as overrides of its fixed settings ({} is the default). Linear grids go from
#: the strongest penalty down, so their order is their simplicity order. The ``thorough`` grids of the slow learners
#: are short to keep the ladder's cost down; an explicit model with ``thorough`` tries its ``normal`` entries too.
GRIDS = {
    "ridge": {budget: [*({"l2": value} for value in values), {}] for budget, values in _PENALTIES.items()},
    "logistic": {budget: [*({"l2": value} for value in values), {}] for budget, values in _PENALTIES.items()},
    "lasso": {
        "normal": [{"alpha": 0.02}, {}, {"alpha": 0.001}],
        "thorough": [{"alpha": 0.05}, {"alpha": 0.02}, {}, {"alpha": 0.002}, {"alpha": 0.001}],
    },
    "elastic_net": {
        "normal": [{"alpha": 0.03}, {}, {"alpha": 0.003}],
        "thorough": [{"alpha": 0.03}, {}, {"alpha": 0.003, "l1_ratio": 0.8}, {"alpha": 0.003},
                     {"alpha": 0.003, "l1_ratio": 0.2}, {"alpha": 0.001}],
    },
    "trees": {
        "normal": [{"max_depth": 2, "num_leaves": 3}, {"learning_rate": 0.1, "rounds": 100}, {}],
        "thorough": [{"max_depth": 2, "num_leaves": 3, "learning_rate": 0.1, "rounds": 100},
                     {"max_depth": 2, "num_leaves": 3}, {"learning_rate": 0.1, "rounds": 100},
                     {"min_data_in_leaf": 1000}, {}, {"max_depth": 6, "num_leaves": 31, "learning_rate": 0.1,
                                                      "rounds": 100}],
    },
    "random_forest": {
        "normal": [{"max_depth": 4}, {"n_estimators": 50}, {}],
        "thorough": [{"max_depth": 4, "n_estimators": 50}],
    },
    "extra_trees": {
        "normal": [{"max_depth": 4}, {"n_estimators": 100}, {}],
        "thorough": [{"max_depth": 4, "n_estimators": 100}],
    },
    "xgboost": {
        "normal": [{"max_depth": 2}, {"eta": 0.1, "rounds": 100}, {}],
        "thorough": [{"max_depth": 2, "eta": 0.1, "rounds": 100}, {}],
    },
    "catboost": {
        "normal": [{"depth": 2}, {"learning_rate": 0.1, "iterations": 100}, {}],
        "thorough": [{"learning_rate": 0.1, "iterations": 100}],
    },
}
#: The package and the extra behind each learner library.
_PACKAGES = {"lightgbm": ("LightGBM", "ml"), "sklearn": ("scikit-learn", "ml"), "xgboost": ("XGBoost", "ml_more"),
             "catboost": ("CatBoost", "ml_more")}
_SK_TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


@dataclass(frozen=True)
class Fitted:
    """A fitted learner. Linear learners keep ``mean``, ``scale``, ``coef`` (standardized) and ``intercept``;
    ``trees`` keeps the LightGBM ``booster``; ``xgboost``, ``catboost`` and sk models keep ``estimator`` (sk linear
    models also ``mean`` and ``scale`` of the features and ``y_center`` and ``y_scale`` of a numeric target). A model
    with none of ``coef``, ``booster`` and ``estimator`` forecasts ``intercept`` (a yes/no window with one class).
    ``rows`` counts the training rows used."""

    model: str
    binary: bool
    rows: int
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None
    intercept: float = 0.0
    converged: bool = True
    booster: Any = None
    estimator: Any = None
    y_center: float = 0.0
    y_scale: float = 1.0


def model_name(model: Any) -> str:
    """The learner name of a model: the short name, or ``sk`` for an sk spec."""
    return "sk" if isinstance(model, Mapping) else str(model)


def sk_trusted(target: str) -> bool:
    """True when the module of ``module:Class`` may be imported: under ``sklearn.``, or trusted like a Column
    module (``photontest.columns.column_trust``). Never imports."""
    module = str(target).partition(":")[0].strip()
    if module == "sklearn" or module.startswith("sklearn."):
        return True
    from photontest.columns import column_trust

    return column_trust(target)


def sk_problem(spec: Any) -> str | None:
    """Why an sk spec ``{"sk": "module:Class", "params": {...}}`` cannot be used, or None. Never imports."""
    if not isinstance(spec, Mapping) or set(spec) != {"sk", "params"}:
        return 'an sk model is {"sk": "module:Class", "params": {...}}'
    target, params = spec["sk"], spec["params"]
    if not isinstance(target, str) or not _SK_TARGET.fullmatch(target):
        return f'sk(...) needs a quoted "module:Class", not {target!r}'
    if not isinstance(params, Mapping):
        return "sk(...) params must be a mapping of names to values"
    for key, value in params.items():
        if not isinstance(key, str) or not _IDENTIFIER.fullmatch(key):
            return f"sk(...) parameter name {key!r} is not a Python name"
        if value is not None and not isinstance(value, (bool, int, float, str)):
            return f"sk(...) parameter {key} must be a number, quoted text, true, false or None, not {value!r}"
    if not sk_trusted(target):
        from photontest.columns import COLUMN_ENTRY_POINT_GROUP, TRUSTED_COLUMN_MODULES_ENV

        return (f"sk(...) module '{target.partition(':')[0]}' is not trusted; modules under sklearn. are, and another "
                f"module needs a '{COLUMN_ENTRY_POINT_GROUP}' entry point or a place in {TRUSTED_COLUMN_MODULES_ENV}")
    return None


def _other(binary: bool) -> str:
    return "logistic" if binary else "ridge"


def _missing(name: str, package: str, binary: bool) -> str:
    label, extra = _PACKAGES[package]
    return f"model = {name} needs {label}: pip install 'photontest[{extra}]', or set model = {_other(binary)}"


def _missing_lightgbm(binary: bool) -> str:
    return _missing("trees", "lightgbm", binary)


def _package(model: Any) -> str | None:
    """The top-level module a learner imports (None for ridge and logistic)."""
    name = model_name(model)
    if name == "sk":
        return model["sk"].partition(":")[0].split(".")[0]
    if name in SK_SHORT:
        return "sklearn"
    return {"trees": "lightgbm", "xgboost": "xgboost", "catboost": "catboost"}.get(name)


def check_kind(model: Any, binary: bool, monotone: Any = None) -> None:
    """Raise ValueError when the model is unknown, cannot serve this target or does not take ``monotone``.
    Checks an sk spec's text and trust. Never imports."""
    name = model_name(model)
    if name == "sk":
        problem = sk_problem(model)
        if problem:
            raise ValueError(problem)
    elif name not in LEARNERS:
        raise ValueError(f'model = {name} is not a learner; use one of {", ".join(LEARNERS)}, or '
                         'sk("module:Class", ...)')
    if name in _NUMERIC_ONLY and binary:
        raise ValueError(f"model = {name} predicts numbers; a yes/no target needs model = logistic or trees")
    if name == "logistic" and not binary:
        raise ValueError("model = logistic predicts yes/no targets; a numeric target needs model = ridge or trees")
    if monotone is not None and name not in MONOTONE:
        raise ValueError(f"monotone works with trees, xgboost and catboost, not model = {name}")


def check_learner(model: Any, binary: bool) -> None:
    """Raise ValueError with the fix text when the learner cannot serve this target or is not installed."""
    check_kind(model, binary)
    package = _package(model)
    if package is not None and importlib.util.find_spec(package) is None:   # a top-level name: never imports
        if package in _PACKAGES:
            raise ValueError(_missing(model_name(model), package, binary))
        raise ValueError(f"model = sk(\"{model['sk']}\"): module '{package}' is not installed")


def _imported(name: str, package: str, binary: bool) -> Any:
    try:
        return __import__(package)   # a top-level name, through builtins.__import__
    except ImportError as exc:
        raise ValueError(_missing(name, package, binary)) from exc
    except OSError as exc:  # the wheels load the system OpenMP runtime at import
        raise ValueError(f"model = {name}: {_PACKAGES[package][0]} is installed but cannot load ({exc}); install the "
                         f"OpenMP runtime (Debian/Ubuntu: apt install libgomp1; macOS: brew install libomp), or set "
                         f"model = {_other(binary)}") from exc


def _lightgbm(binary: bool) -> Any:
    return _imported("trees", "lightgbm", binary)


def _xgboost(binary: bool) -> Any:
    return _imported("xgboost", "xgboost", binary)


def _standardized(X: np.ndarray, y: np.ndarray, w: np.ndarray):
    keep = np.isfinite(X).all(axis=1)
    if not keep.any():
        raise ValueError("Learn: no training rows with every feature present")
    X, y, w = X[keep].astype(np.float64), y[keep].astype(np.float64), w[keep].astype(np.float64)
    total = w.sum()
    mean = w @ X / total
    # A constant feature is centered on its own value, so its column is exactly zero and its slope stays 0.
    # Its weighted mean alone can be off by rounding, which would give it a tiny scale and a huge slope.
    constant = np.ptp(X, axis=0) == 0
    mean[constant] = X[0, constant]
    scale = np.sqrt(w @ (X - mean) ** 2 / total)
    scale[constant] = 1.0
    return (X - mean) / scale, y, w, total, mean, scale


def _ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float | None = None) -> Fitted:
    Z, y, w, total, mean, scale = _standardized(X, y, w)
    ybar = w @ y / total
    gram = Z.T @ (w[:, None] * Z) + (RIDGE_L2 if l2 is None else l2) * total * np.eye(Z.shape[1])
    coef = np.linalg.solve(gram, Z.T @ (w * (y - ybar)))
    return Fitted("ridge", False, len(y), mean, scale, coef, float(ybar))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def _logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float | None = None) -> Fitted:
    Z, y, w, total, mean, scale = _standardized(X, y, w)
    rate = float(np.clip(w @ y / total, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR))
    beta = np.zeros(Z.shape[1] + 1)
    beta[0] = np.log(rate / (1 - rate))
    if (y == y[0]).all():  # one class: the constant model
        return Fitted("logistic", True, len(y), mean, scale, beta[1:], float(beta[0]))
    A = np.column_stack([np.ones(len(y)), Z])
    penalty = np.full(len(beta), (LOGISTIC_L2 if l2 is None else l2) * total)
    penalty[0] = 0.0

    def loss(b: np.ndarray) -> float:  # the penalized negative log-likelihood
        eta = A @ b
        return float(w @ (np.logaddexp(0.0, eta) - y * eta) + 0.5 * penalty @ b ** 2)

    current = loss(beta)
    for _ in range(LOGISTIC_STEPS):
        p = _sigmoid(A @ beta)
        gradient = A.T @ (w * (y - p)) - penalty * beta
        hessian = A.T @ ((w * p * (1 - p))[:, None] * A) + np.diag(penalty)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Learn: the logistic fit could not solve its Newton step ({exc})") from None
        if not np.isfinite(step).all():
            raise ValueError("Learn: the logistic fit could not solve its Newton step (it is not finite)")
        # A full Newton step can overshoot (a rare yes, a feature that splits yes from no): halve it until the loss
        # does not go up. A step shorter than the tolerance is taken as it is.
        size = 1.0
        while True:
            trial = beta + size * step
            trial_loss = loss(trial)
            if trial_loss <= current or size * np.max(np.abs(step)) < LOGISTIC_TOL:
                break
            size /= 2
        beta, current = trial, trial_loss
        if np.max(np.abs(step)) < LOGISTIC_TOL:
            return Fitted("logistic", True, len(y), mean, scale, beta[1:], float(beta[0]))
    raise ValueError(f"Learn: the logistic fit did not converge after {LOGISTIC_STEPS} Newton steps")


def _trees(X: np.ndarray, y: np.ndarray, w: np.ndarray, binary: bool, seed: int, monotone: Any,
           grid: Mapping[str, Any]) -> Fitted:
    lightgbm = _lightgbm(binary)
    grid = dict(grid)
    rounds = grid.pop("rounds", TREES_ROUNDS)
    params = {**TREES_PARAMS, **grid, "objective": "binary" if binary else "regression", "seed": int(seed)}
    if monotone is not None:
        params["monotone_constraints"] = [int(sign) for sign in monotone]
    data = lightgbm.Dataset(np.ascontiguousarray(X), label=y, weight=w, params=params)
    booster = lightgbm.train(params, data, num_boost_round=rounds)
    return Fitted("trees", binary, len(y), booster=booster)


def _one_class(name: str, y: np.ndarray, w: np.ndarray, flat: bool = False) -> Fitted | None:
    """The constant model of a yes/no window with one class (or any window when ``flat``), or None."""
    if not flat and not (y == y[0]).all():
        return None
    share = float(np.clip(w @ y / w.sum(), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR))
    return Fitted(name, True, len(y), intercept=share)


def _splittable(X: np.ndarray) -> bool:
    """True when some feature column holds two different values (missing counts as one), so a tree can split."""
    for column in np.asarray(X).T:
        finite = column[np.isfinite(column)]
        if finite.size and (finite.size < column.size or finite.min() < finite.max()):
            return True
    return False


def _xgboost_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, binary: bool, seed: int, monotone: Any,
                 grid: Mapping[str, Any]) -> Fitted:
    xgboost = _xgboost(binary)
    grid = dict(grid)
    rounds = grid.pop("rounds", XGBOOST_ROUNDS)
    params = {**XGBOOST_PARAMS, **grid, "objective": "binary:logistic" if binary else "reg:squarederror",
              "seed": int(seed)}
    if monotone is not None:
        params["monotone_constraints"] = "(" + ",".join(str(int(sign)) for sign in monotone) + ")"
    data = xgboost.DMatrix(np.ascontiguousarray(X), label=y, weight=w, nthread=1)
    booster = xgboost.train(params, data, num_boost_round=rounds)
    return Fitted("xgboost", binary, len(y), estimator=booster)


def _catboost_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, binary: bool, seed: int, monotone: Any,
                  grid: Mapping[str, Any]) -> Fitted:
    catboost = _imported("catboost", "catboost", binary)
    flat = not _splittable(X)   # CatBoost refuses features that cannot split; nothing to learn from them
    if binary:
        constant = _one_class("catboost", y, w, flat)
        if constant is not None:
            return constant
    elif flat or len(y) < 2 or (y == y[0]).all():   # nothing for a tree to split: the weighted mean
        return Fitted("catboost", False, len(y), intercept=float(w @ y / w.sum()))
    params = {**CATBOOST_PARAMS, **grid, "loss_function": "Logloss" if binary else "RMSE", "random_seed": int(seed)}
    if monotone is not None:
        params["monotone_constraints"] = [int(sign) for sign in monotone]
    model = (catboost.CatBoostClassifier if binary else catboost.CatBoostRegressor)(**params)
    model.fit(catboost.Pool(np.ascontiguousarray(X), y.astype(np.int64) if binary else y, weight=w, thread_count=1))
    return Fitted("catboost", binary, len(y), estimator=model)


def _sk_class(name: str, target: str, binary: bool) -> Any:
    """The class of ``module:Class``, imported after the trust check."""
    if not sk_trusted(target):
        raise ValueError(sk_problem({"sk": target, "params": {}}))
    module_name, _, attr = target.partition(":")
    package = module_name.split(".")[0]
    if package in _PACKAGES:
        _imported(name, package, binary)
    from photontest.columns import _import  # an agent module (--python-dir) loads from its own file

    try:
        module = _import(module_name)
    except Exception as exc:
        raise ValueError(f"model = {name}: cannot import '{module_name}': {type(exc).__name__}: {exc}") from exc
    cls = getattr(module, attr, None)
    if not isinstance(cls, type):
        raise ValueError(f"model = {name}: module '{module_name}' has no class '{attr}'")
    # A module also shows what it imports for itself, file classes among them. Building one can already do harm.
    base = getattr(sys.modules.get("sklearn.base"), "BaseEstimator", None)
    own = package != "sklearn" and cls.__module__.split(".")[0] == package
    if not own and not (base and issubclass(cls, base)):
        raise ValueError(f"model = {name}: {target} is not a model. Use a scikit-learn estimator, or a class of your own "
                         "module")
    return cls


def _sk_fit(model: Any, X: np.ndarray, y: np.ndarray, w: np.ndarray, binary: bool, seed: int,
            grid: Mapping[str, Any]) -> Fitted:
    name = model_name(model)
    if name == "sk":
        target, params = model["sk"], dict(model["params"])
    else:
        numeric, yes_no, defaults = SK_SHORT[name]
        target, params = (yes_no if binary else numeric), {**defaults, **grid}
    cls = _sk_class(name, target, binary)
    takes = inspect.signature(cls).parameters
    if "random_state" in takes:
        params.setdefault("random_state", int(seed))
    if "n_jobs" in takes:
        params.setdefault("n_jobs", 1)
    estimator = cls(**params)
    if "sample_weight" not in inspect.signature(estimator.fit).parameters:
        raise ValueError(f"model = {name}: {target} cannot be used, its fit() takes no sample_weight")
    mean = scale = None
    center, spread = 0.0, 1.0
    if target.partition(":")[0].startswith("sklearn.linear_model"):
        X, y, w, total, mean, scale = _standardized(X, y, w)
        if not binary and name != "sk":   # a custom model sees the target as it is (it may need y >= 0)
            center = float(w @ y / total)
            spread = float(np.sqrt(w @ (y - center) ** 2 / total)) or 1.0
            y = (y - center) / spread
    if binary:
        constant = _one_class(name, y, w)
        if constant is not None:
            return constant
        y = y.astype(np.int64)
    estimator.fit(np.ascontiguousarray(X), y, sample_weight=w)
    return Fitted(name, binary, len(y), mean=mean, scale=scale, estimator=estimator, y_center=center, y_scale=spread)


def fit(model: Any, X: np.ndarray, y: np.ndarray, w: np.ndarray, *, binary: bool, seed: int,
        monotone: Any = None, params: Mapping[str, Any] | None = None) -> Any:
    """Fit on float32 rows (rows, p); returns an opaque fitted object for ``predict``. ``monotone`` is one -1, 0 or
    +1 per feature (``trees``, ``xgboost`` and ``catboost`` only). ``params`` overrides the learner's fixed settings
    (a ``GRIDS`` entry of a short name)."""
    check_kind(model, binary, monotone)
    X, y, w = np.asarray(X), np.asarray(y), np.asarray(w)
    name = model_name(model)
    grid = dict(params or {})
    if grid and name == "sk":
        raise ValueError("Learn: an sk(...) model takes its settings in sk(...), not from a grid")
    if name in ("ridge", "logistic"):
        unknown = set(grid) - {"l2"}
        if unknown:
            raise ValueError(f"Learn: model = {name} takes only l2 from a grid, not {', '.join(sorted(unknown))}")
        return (_ridge if name == "ridge" else _logistic)(X, y, w, grid.get("l2"))
    if name == "trees":
        return _trees(X, y, w, binary, seed, monotone, grid)
    if name == "xgboost":
        return _xgboost_fit(X, y, w, binary, seed, monotone, grid)
    if name == "catboost":
        return _catboost_fit(X, y, w, binary, seed, monotone, grid)
    return _sk_fit(model, X, y, w, binary, seed, grid)


def predict(fitted: Any, X: np.ndarray) -> np.ndarray:
    """float64 (rows,) forecasts; probability for yes/no targets."""
    if fitted.booster is not None:
        out = fitted.booster.predict(np.ascontiguousarray(X), num_threads=1)
        return np.asarray(out, dtype=np.float64)
    if fitted.estimator is not None:
        X = np.asarray(X)
        if fitted.mean is not None:
            X = (X.astype(np.float64) - fitted.mean) / fitted.scale
        X = np.ascontiguousarray(X)
        estimator = fitted.estimator
        if fitted.model == "xgboost":
            out = estimator.inplace_predict(X)
        elif fitted.model == "catboost":
            out = (estimator.predict_proba(X, thread_count=1)[:, 1] if fitted.binary
                   else estimator.predict(X, thread_count=1))
        elif fitted.binary and hasattr(estimator, "predict_proba"):
            out = estimator.predict_proba(X)[:, list(estimator.classes_).index(1)]
        else:
            out = estimator.predict(X)
        return np.asarray(out, dtype=np.float64) * fitted.y_scale + fitted.y_center
    if fitted.coef is None:
        return np.full(len(X), fitted.intercept, dtype=np.float64)
    z = ((np.asarray(X, dtype=np.float64) - fitted.mean) / fitted.scale) @ fitted.coef + fitted.intercept
    return _sigmoid(z) if fitted.binary else z


def feature_count(fitted: Fitted) -> int:
    """How many features a fitted model reads (a stored model's check)."""
    if fitted.booster is not None:
        return int(fitted.booster.num_feature())
    if fitted.model == "xgboost" and fitted.estimator is not None:
        return int(fitted.estimator.num_features())
    return int(fitted.coef.size)


def _version(package: str) -> str:
    """The installed version of a top-level module's distribution: its known name first, the slow scan of every
    installed distribution only when that fails."""
    try:
        return metadata.version({"sklearn": "scikit-learn"}.get(package, package))
    except metadata.PackageNotFoundError:
        pass
    for name in metadata.packages_distributions().get(package, ()):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "not installed"


def learner_versions(model: Any) -> dict[str, str]:
    """Library versions behind a learner, for the report and the fit store key."""
    versions = {"numpy": np.__version__}
    package = _package(model)
    if package is not None:
        versions[{"sklearn": "scikit-learn"}.get(package, package)] = _version(package)
    return versions


# --- auto search ---------------------------------------------------------------------------------------------------


def _ladder_kind(binary: bool, fwdvol: bool) -> str:
    return "binary" if binary else "fwdvol" if fwdvol else "numeric"


def check_budget(budget: Any, model: Any, monotone: Any = None) -> None:
    """Raise ValueError when ``budget`` is not a budget, or a search cannot use the model or ``monotone``. Never
    imports."""
    if budget is None or budget == "fast":
        return
    if budget not in BUDGETS:
        raise ValueError(f"budget must be {', '.join(BUDGETS)}, not {budget}")
    if model is not None and model_name(model) not in GRIDS:
        raise ValueError(f"budget = {budget} searches the settings of {', '.join(GRIDS)}; model = "
                         f"{model_name(model)} has none to search, so leave budget out or pick one of those")
    if monotone is not None and model is None:
        raise ValueError(f"monotone with budget = {budget} needs model = trees, xgboost or catboost (the ladder "
                         "has learners that do not take it)")


def complexity(name: str, params: Mapping[str, Any]) -> tuple[int, float, float]:
    """(0 for a linear learner else 1, tree depth, rounds) of a grid entry: the simplicity order's first keys."""
    if name in ("ridge", "logistic", "lasso", "elastic_net"):
        return (0, 0.0, 0.0)
    if name == "trees":
        merged = {**TREES_PARAMS, "rounds": TREES_ROUNDS, **params}
        return (1, float(merged["max_depth"]), float(merged["rounds"]))
    if name == "xgboost":
        merged = {**XGBOOST_PARAMS, "rounds": XGBOOST_ROUNDS, **params}
        return (1, float(merged["max_depth"]), float(merged["rounds"]))
    if name == "catboost":
        merged = {**CATBOOST_PARAMS, **params}
        return (1, float(merged["depth"]), float(merged["iterations"]))
    merged = {**SK_SHORT[name][2], **params}
    return (1, float(merged["max_depth"]), float(merged["n_estimators"]))


def candidates(budget: str, model: Any, binary: bool, fwdvol: bool) -> tuple[list[tuple[str, dict]], list[str]]:
    """The (learner, grid entry) pairs a search tries, in simplicity order, and the ladder learners left out because
    their package is not installed. With a model, only its grid, with ``thorough`` also its ``normal`` entries
    (``check_learner`` refuses a missing package)."""
    check_budget(budget, model)
    if model is not None:
        check_learner(model, binary)
        names, skipped = (model_name(model),), []
    else:
        ladder = LADDERS[budget][_ladder_kind(binary, fwdvol)]
        installed = [name for name in ladder if _package(name) is None
                     or importlib.util.find_spec(_package(name)) is not None]
        names, skipped = tuple(installed), [name for name in ladder if name not in installed]

    def grid(name: str) -> list[dict]:
        own = list(GRIDS[name][budget])
        if model is not None and budget == "thorough":
            own += [params for params in GRIDS[name]["normal"] if params not in own]
        return own

    entries = [(rank, index, name, dict(params)) for rank, name in enumerate(names)
               for index, params in enumerate(grid(name))]
    entries.sort(key=lambda entry: (*complexity(entry[2], entry[3]), entry[0], entry[1]))
    return [(name, params) for _, _, name, params in entries], skipped


def missing_note(skipped: list[str], budget: str, binary: bool) -> str:
    """The report note for ladder learners left out because their package is not installed."""
    extras = sorted({_PACKAGES[_package(name)][1] for name in skipped})
    install = " and ".join(f"pip install 'photontest[{extra}]'" for extra in extras)
    return (f"budget = {budget} left out {', '.join(skipped)} (not installed); {install} to search "
            f"{'it' if len(skipped) == 1 else 'them'} too")


def settings_text(params: Mapping[str, Any]) -> str:
    """A grid entry as short text: ``max_depth 2, num_leaves 3``, or ``defaults``."""
    return ", ".join(f"{key} {value:g}" if isinstance(value, float) else f"{key} {value}"
                     for key, value in params.items()) or "defaults"


def live_refusal(spec: Mapping[str, Any]) -> str | None:
    """Why live and paper trading cannot run a Learn spec, as the text after ``Learn '<alias>'``, or None.

    A trade target (``TradeWon``, ``TradeRet``): its labels come from a backtest of the primary (the first pass),
    and which trades it makes depends on that backtest's path (where it starts, its starting positions and capital,
    the positions it holds, MaxPositions). A live refit fits on the deployment's committed bars, which can start on
    another bar and with other capital, so its labels and fits could differ from the backtest that was approved, and
    the refit would run a whole backtest inside its time and memory limits. A later version can pin the first pass to
    the version's history start in both and allow it with a parity test. A learner: every learner the spec may fit
    must be in ``LIVE``: its model, or with a budget and no model every learner of its ladder (installed or not)."""
    from photontest.learn.targets import parse_target

    target = parse_target(str(spec["target"]))
    if target.primary is not None:
        return (f"({target.canonical}): live and paper trading refuse trade targets. Its labels come from a backtest "
                f"of {target.primary} whose trades depend on that backtest's starting positions and capital, the "
                "positions it holds and MaxPositions; a live refit starts on the deployment's bars with other capital, "
                "so its fits could differ from the approved backtest's. Trade the forecasts' backtest, or use a "
                "Barrier target")
    model, budget = spec.get("model"), spec.get("budget") or "fast"
    if budget == "fast" or model is not None:
        capable = model_name(model or "trees") in LIVE
    else:
        capable = all(name in LIVE for name in LADDERS[budget][_ladder_kind(target.binary, target.kind == "fwdvol")])
    if capable:
        return None
    what = (f"model = {model_name(model)}" if model is not None
            else f"budget = {spec.get('budget')} may pick other models")
    return (f"({what}): live and paper trading run only {', '.join(LIVE)}. Use one of them as the model, or budget = "
            "normal")


def live_capable(spec: Mapping[str, Any]) -> bool:
    """True when live and paper trading can run a Learn spec (``live_refusal`` gives no reason)."""
    return live_refusal(spec) is None
