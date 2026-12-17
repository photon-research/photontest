"""``Learn(...)`` specs (``photontest/learn/spec.py``): the top-level splitter, the Data-item parser, ``pt.Learn``,
the options helpers, resolved defaults, the pinned line and the import-light rule.

The target parser is replaced by a small stand-in (``_fake_parse_target``) so these tests pin the spec rules on
their own; the tests at the end run against the real ``targets.parse_target`` once it exists.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import photontest as pt
from photontest.learn import learners, targets
from photontest.learn.spec import (
    Learn,
    learn_aliases,
    learn_specs,
    parse_learn_item,
    pinned_line,
    resolve_settings,
    split_learn_call,
    split_learn_list,
)

ROOT = Path(__file__).resolve().parents[1]
DAILY = {"intraday": False, "trading_days_per_year": 252, "bars_per_session": 1}
INTRADAY = {"intraday": True, "trading_days_per_year": 252, "bars_per_session": 78}
SPEC_KEYS = ["alias", "target", "target_text", "features", "feature_texts", "model", "retrain", "window", "pool",
             "seed"]

_TARGET = re.compile(r"(#PercentRank\s+)?Fwd(Ret|Vol)\(\s*([\w.]+)\s*(?:,\s*(C|Close)\s*)?\)(?:\s*>\s*(-?[\d.]+))?",
                     re.I)


def _fake_parse_target(text, static_context=None):
    """Enough of the target grammar for spec tests: FwdRet(n[, C]), FwdVol(n), #PercentRank FwdRet(n), FwdRet > x.
    Matches Parameters names in any case, as the real parser does."""
    match = _TARGET.fullmatch(text.strip())
    if match is None:
        raise ValueError("a target must be FwdRet(n), FwdRet(n, C), FwdVol(n), #PercentRank FwdRet(n) or a yes/no "
                         "compare of FwdRet with a number")
    rank, kind, n_text, close, number = match.groups()
    if n_text.isdigit():
        n = int(n_text)
    elif n_text.casefold() in (names := {str(key).casefold(): value for key, value in (static_context or {}).items()}):
        n = int(names[n_text.casefold()])
    else:
        raise ValueError(f"{n_text} is not a Parameters name")
    canonical = (f"{'#PercentRank ' if rank else ''}Fwd{kind.capitalize()}({n}{', C' if close else ''})"
                 f"{f' > {number}' if number is not None else ''}")
    vol = kind.casefold() == "vol"
    return targets.Target(kind="binary" if number else "rank" if rank else "fwdvol" if vol else "fwdret_open",
                          n=n, k=n if (close or vol) else n + 1, binary=number is not None, canonical=canonical,
                          text=text)


@pytest.fixture(autouse=True)
def _targets(monkeypatch):
    monkeypatch.setattr(targets, "parse_target", _fake_parse_target)


def _errors(text, context=None, namespace="", alias="Pred"):
    result, errors = parse_learn_item(alias, text, context, namespace)
    assert result is None
    assert errors and all(f"Learn '{alias}'" in error for error in errors), errors
    return errors


# --- split_learn_call -----------------------------------------------------------------------------------------------


def test_split_gives_keywords_values_and_value_spans() -> None:
    text = "Learn(Target = FwdRet(5), features = [IBS, RSI(C, 2)], MODEL = ridge)"
    pairs, problems = split_learn_call(text)
    assert problems == []
    assert [(keyword, value) for keyword, value, _ in pairs] == [
        ("target", "FwdRet(5)"), ("features", "[IBS, RSI(C, 2)]"), ("model", "ridge")]
    assert all(text[start:end] == value for _, value, (start, end) in pairs)


def test_split_keeps_a_percentrank_target_and_equality_in_a_feature() -> None:
    pairs, problems = split_learn_call("learn ( target = #PercentRank FwdRet(5), features = [C = H, H >= L, IBS] )")
    assert problems == []
    assert pairs[0][:2] == ("target", "#PercentRank FwdRet(5)")
    items, problems = split_learn_list(pairs[1][1])
    assert problems == [] and [item for item, _ in items] == ["C = H", "H >= L", "IBS"]


def test_split_tracks_quotes_and_nested_brackets() -> None:
    text = 'Learn(target = FwdRet(5), features = [F("a, b]", C), G(\'x, (y\'), Max(C[1], (H + L) / 2), C[2]])'
    pairs, problems = split_learn_call(text)
    assert problems == [] and [keyword for keyword, _, _ in pairs] == ["target", "features"]
    items, problems = split_learn_list(pairs[1][1])
    assert problems == []
    assert [item for item, _ in items] == ['F("a, b]", C)', "G('x, (y')", "Max(C[1], (H + L) / 2)", "C[2]"]
    assert all(pairs[1][1][start:end] == item for item, (start, end) in items)


@pytest.mark.parametrize("text, message", [
    ("Learn(target = FwdRet(5), target = FwdRet(2), features = [IBS])", "more than once"),
    ("Learn(target = FwdRet(5), TARGET = FwdRet(2), features = [IBS])", "more than once"),
    ("Learn(FwdRet(5), features = [IBS])", "has no name"),
    ("Learn(target == FwdRet(5), features = [IBS])", "has no name"),
    ("Learn(target = FwdRet(5),, features = [IBS])", "empty argument"),
    ("Learn(target = FwdRet(5), features = [IBS)", "not valid"),
    ("Learn(target = FwdRet(5), features = [IBS]", "not valid"),
    ('Learn(target = FwdRet(5), features = [F("a)])', "quote is never closed"),
    ("Learn(target = FwdRet(5), features = [IBS]) * 2", "whole Data item"),
    ("2 * Learn(target = FwdRet(5), features = [IBS])", "whole Data item"),
    ("MA(C, 20)", "expected Learn("),
])
def test_split_problems(text, message) -> None:
    pairs, problems = split_learn_call(text)
    assert pairs == []
    assert any(message in problem for problem in problems), problems


def test_split_ignores_one_trailing_comma_in_the_call_and_the_list() -> None:
    pairs, problems = split_learn_call("Learn(target = FwdRet(5), features = [IBS, ROC(C, 5),],)")
    assert problems == [] and len(pairs) == 2
    items, problems = split_learn_list(pairs[1][1])
    assert problems == [] and [item for item, _ in items] == ["IBS", "ROC(C, 5)"]


# --- parse_learn_item -----------------------------------------------------------------------------------------------


def test_parse_builds_a_json_spec_with_unwritten_settings_as_none() -> None:
    result, errors = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS, RSI(C, 2), ROC(C, 5)])")
    assert errors == []
    assert result == {"alias": "Pred", "target": "FwdRet(5)", "target_text": "FwdRet(5)",
                      "features": ["IBS", "RSI(C, 2)", "ROC(C, 5)"], "feature_texts": ["IBS", "RSI(C, 2)", "ROC(C, 5)"],
                      "model": None, "retrain": None, "window": None, "pool": None, "seed": None}
    assert list(result) == SPEC_KEYS
    json.dumps(result, allow_nan=False)


def test_parse_reads_a_multi_line_item() -> None:
    text = ("Learn(\n    target =\n        #PercentRank FwdRet(5),\n    features = [\n        IBS,\n"
            "        RSI(C,\n            2),\n        C = H,\n    ],\n    model = ridge,\n)")
    result, errors = parse_learn_item("Best", text)
    assert errors == []
    assert result["target_text"] == "#PercentRank FwdRet(5)"
    assert result["features"] == ["IBS", "RSI(C, 2)", "C = H"]
    assert result["model"] == "ridge"


def test_parse_reads_every_setting_quoted_or_bare_in_any_case() -> None:
    result, errors = parse_learn_item("Pred", 'Learn(target = FwdRet(5, C), features = [IBS], model = "Ridge", '
                                              "retrain = WEEKLY, window = 500, pool = 'symbol', seed = 0)")
    assert errors == []
    assert (result["target"], result["model"], result["retrain"], result["window"], result["pool"],
            result["seed"]) == ("FwdRet(5, C)", "ridge", "weekly", 500, "symbol", 0)


def test_parse_resolves_parameters_case_insensitively() -> None:
    context = {"N": 5, "Refit": 21, "w": 500.0, "SEED": 7}
    result, errors = parse_learn_item("Pred", "Learn(target = FwdRet(n), features = [IBS], retrain = REFIT, "
                                              "window = W, seed = seed)", context)
    assert errors == []
    assert (result["target"], result["target_text"]) == ("FwdRet(5)", "FwdRet(n)")
    assert (result["retrain"], result["window"], result["seed"]) == (21, 500, 7)
    assert isinstance(result["window"], int)


@pytest.mark.parametrize("text, message", [
    ("Learn(features = [IBS])", "needs target"),
    ("Learn(target = FwdRet(5))", "needs features"),
    ("Learn(target = , features = [IBS])", "target has no value"),
    ("Learn(target = FwdRet(5), Target = FwdRet(2), features = [IBS])", "more than once"),
    ("Learn(FwdRet(5), features = [IBS])", "has no name"),
    ("Learn(target = FwdRet(5), features = [IBS], alias = X)", "unknown keyword 'alias'"),
    ("Learn(target = FwdRet(5), features = [IBS], lookback = 5)", "unknown keyword 'lookback'"),
    ("Learn(target = FwdRet(5), features = IBS)", "list in brackets"),
    ("Learn(target = FwdRet(5), features = [])", "at least one"),
    ("Learn(target = FwdRet(5), features = [IBS] + 1)", "nothing after"),
    ("Learn(target = FwdRet(5), features = [IBS,, C])", "empty feature"),
    ("Learn(target = FwdRet(5), features = [IBS], model = forest)", "model must be"),
    ("Learn(target = FwdRet(5), features = [IBS], model = \"tree\")", "model must be"),
    ("Learn(target = FwdRet(5), features = [IBS], pool = sector)", "pool must be"),
    ("Learn(target = FwdRet(5), features = [IBS], retrain = Biweekly)", "Monthly"),
    ("Learn(target = FwdRet(5), features = [IBS], retrain = 0)", "retrain must be"),
    ("Learn(target = FwdRet(5), features = [IBS], window = 0)", "window must be"),
    ("Learn(target = FwdRet(5), features = [IBS], window = -5)", "window must be"),
    ("Learn(target = FwdRet(5), features = [IBS], window = 2.5)", "window must be"),
    ("Learn(target = FwdRet(5), features = [IBS], window = Unknown)", "Unknown is not a Parameters name"),
    ("Learn(target = FwdRet(5), features = [IBS], window = 252 * 2)", "no formulas"),
    ("Learn(target = FwdRet(5), features = [IBS], window = Half)", "window must be"),
    ("Learn(target = FwdRet(5), features = [IBS], seed = -1)", "seed must be"),
    ("Learn(target = FwdRet(5), features = [IBS], seed = 1.5)", "seed must be"),
    ("Learn(target = MA(C, 5), features = [IBS])", "target MA(C, 5)"),
    ("Learn(target = FwdRet(Missing), features = [IBS])", "Missing is not a Parameters name"),
])
def test_parse_errors_name_the_alias(text, message) -> None:
    errors = _errors(text, {"Half": 2.5})
    assert any(message in error for error in errors), errors


@pytest.mark.parametrize("text", [
    "Learn(target = FwdRet(5), features = [IBS], window = Ensemble(250, 500))",
    "Learn(target = FwdRet(Ensemble(5, 10)), features = [IBS])",
    "Learn(target = FwdRet(5), features = [IBS, RSI(C, Ensemble(2, 3))])",
])
def test_an_ensemble_call_anywhere_in_a_learn_is_refused(text) -> None:
    assert any("Ensemble(...) cannot be used inside Learn" in error for error in _errors(text))


@pytest.mark.parametrize("feature, name", [
    ("FwdRet(5)", "FwdRet"), ("IBS * fwdret(1, C)", "fwdret"), ("MA(FWDVOL (5), 3)", "FWDVOL"),
])
def test_a_feature_reading_a_forward_helper_is_refused_with_alias_and_index(feature, name) -> None:
    errors = _errors(f"Learn(target = FwdRet(5), features = [IBS, {feature}])")
    assert any(f"feature 2 ({feature})" in error and f"reads {name}(...)" in error for error in errors), errors


def test_names_that_only_contain_a_forward_word_are_features() -> None:
    result, errors = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [MyFwdRet(C, 2), FwdRetX])")
    assert errors == [] and result["features"] == ["MyFwdRet(C, 2)", "FwdRetX"]


def test_namespace_is_stripped_from_keyword_names_only() -> None:
    text = "Learn(inc.target = FwdRet(5), features = [inc.Flag = 1, IBS], INC.model = ridge, inc.window = inc.W)"
    result, errors = parse_learn_item("inc.Pred", text, {"inc.W": 300}, namespace="inc")
    assert errors == []
    assert result["features"] == ["inc.Flag = 1", "IBS"]
    assert (result["model"], result["window"]) == ("ridge", 300)
    assert any("unknown keyword 'inc.target'" in error for error in _errors(text, alias="inc.Pred"))
    assert any("more than once" in error for error in _errors(
        "Learn(target = FwdRet(5), inc.target = FwdRet(2), features = [IBS])", namespace="inc", alias="inc.Pred"))


@pytest.mark.parametrize("model, target", [("ridge", "FwdRet(5) > 0"), ("logistic", "FwdRet(5)"),
                                           ("logistic", "FwdVol(20)")])
def test_a_learner_that_cannot_serve_the_target_is_refused(model, target) -> None:
    errors = _errors(f"Learn(target = {target}, features = [IBS], model = {model})")
    assert any(model in error for error in errors), errors


@pytest.mark.parametrize("model", ["", ", model = trees"])
def test_trees_or_no_model_never_checks_the_learner_at_parse(monkeypatch, model) -> None:
    def refuse(model, binary):
        raise AssertionError("check_learner called")

    monkeypatch.setattr(learners, "check_learner", refuse)
    result, errors = parse_learn_item("Pred", f"Learn(target = FwdRet(5) > 0, features = [IBS]{model})")
    assert errors == [] and result["model"] == (model and "trees" or None)


def test_parse_never_fits_or_imports_lightgbm(monkeypatch) -> None:
    for name in ("fit", "predict"):
        monkeypatch.setattr(learners, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError(name)))
    before = "lightgbm" in sys.modules
    result, errors = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS], model = trees)")
    assert errors == [] and result is not None
    assert ("lightgbm" in sys.modules) == before


# --- pt.Learn -------------------------------------------------------------------------------------------------------


def test_python_learn_equals_the_parsed_data_item() -> None:
    made = Learn("FwdRet(5)", ["IBS", "RSI(C, 2)"], alias="Pred", model="Ridge", retrain="Monthly", window=500,
                 pool="symbol", seed=2)
    parsed, errors = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = ridge, "
                                              "retrain = Monthly, window = 500, pool = symbol, seed = 2)")
    assert errors == [] and made == parsed
    assert json.loads(json.dumps(made, allow_nan=False)) == made


def test_python_learn_takes_one_feature_text_and_whole_numbers() -> None:
    made = Learn("FwdRet(5) > 0", "(C - L) / (H - L)", alias="Up", retrain=21.0, window=300)
    assert made["features"] == ["(C - L) / (H - L)"]
    assert (made["retrain"], made["window"], made["model"]) == (21, 300, None)
    assert type(made["retrain"]) is int


@pytest.mark.parametrize("kwargs, message", [
    ({"alias": "SDz"}, "'SDz'"),
    ({"alias": "Close"}, "'Close'"),
    ({"alias": ""}, "alias"),
    ({"features": []}, "at least one"),
    ({"features": ["IBS", 3]}, "formula text"),
    ({"features": ["IBS", "FwdRet(5)"]}, "feature 2 (FwdRet(5))"),
    ({"target": 5}, "target must be formula text"),
    ({"target": "MA(C, 5)"}, "target MA(C, 5)"),
    ({"model": "forest"}, "model must be"),
    ({"model": "logistic"}, "logistic"),
    ({"pool": "sector"}, "pool must be"),
    ({"retrain": "biweekly"}, "retrain must be"),
    ({"retrain": True}, "retrain must be"),
    ({"window": 0}, "window must be"),
    ({"window": "500"}, "window must be"),
    ({"seed": -1}, "seed must be"),
])
def test_python_learn_refuses_bad_arguments_naming_the_alias(kwargs, message) -> None:
    arguments = {"target": "FwdRet(5)", "features": ["IBS"], "alias": "Pred", **kwargs}
    with pytest.raises(ValueError, match=re.escape(message)) as excinfo:
        Learn(**arguments)
    assert f"Learn '{arguments['alias']}'" in str(excinfo.value)


def test_pt_learn_is_the_lazy_public_export() -> None:
    assert "Learn" in pt.__all__
    assert pt.Learn is Learn and callable(pt.Learn)


# --- learn_specs and learn_aliases ----------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [None, {}, {"learn": None}, {"learn": []}, {"other": 1}])
def test_no_learn_items_give_empty_results(options) -> None:
    assert learn_specs(options) == []
    assert learn_aliases(options) == ()


def test_learn_specs_returns_python_and_imported_specs_unchanged() -> None:
    made = Learn("FwdRet(5)", ["IBS"], alias="Pred", window=300)
    imported = {"alias": "Best", "target": "#PercentRank FwdRet(5)", "target_text": "#PercentRank FwdRet(n)",
                "features": ["rt_stored_rsi(c, 2)", "ibs"], "feature_texts": ["RSI(C, 2)", "IBS"], "model": "ridge",
                "retrain": "monthly", "window": None, "pool": None, "seed": None}
    assert learn_specs({"learn": [made, imported]}) == [made, imported]
    assert learn_specs({"learn": made}) == [made]
    assert learn_aliases({"learn": [made, imported]}) == ("Pred", "Best")


def test_learn_specs_fills_missing_optional_keys() -> None:
    specs = learn_specs({"learn": [{"alias": "Pred", "target": "FwdRet(5)", "features": ["IBS"]}]})
    assert specs == [Learn("FwdRet(5)", ["IBS"], alias="Pred")]


@pytest.mark.parametrize("item, message", [
    ({"alias": "Pred", "target": "FwdRet(5)", "features": ["IBS"], "modle": "ridge"}, "unknown spec keys modle"),
    ({"alias": "Pred", "features": ["IBS"]}, "target must be"),
    ({"alias": "Pred", "target": "FwdRet(5)", "features": ["FwdVol(5)"]}, "feature 1"),
    ({"alias": "Pred", "target": "FwdRet(5) > 0", "features": ["IBS"], "model": "ridge"}, "ridge"),
    ({"alias": "Pred", "target": "FwdRet(5)", "features": ["IBS"], "feature_texts": ["IBS", "X"]},
     "one text per feature"),
    ({"alias": "Pred", "target": "FwdRet(5)", "features": "IBS"}, "list of formula texts"),
])
def test_learn_specs_refuses_bad_items_naming_the_alias(item, message) -> None:
    with pytest.raises(ValueError, match=re.escape(message)) as excinfo:
        learn_specs({"learn": [item]})
    assert "Learn 'Pred'" in str(excinfo.value)


def test_learn_specs_refuses_two_items_with_one_name_and_non_specs() -> None:
    with pytest.raises(ValueError, match="two Learn items have this name"):
        learn_specs({"learn": [Learn("FwdRet(5)", ["IBS"], alias="Pred"),
                               Learn("FwdRet(2)", ["IBS"], alias="pred")]})
    with pytest.raises(ValueError, match="must be a pt.Learn"):
        learn_specs({"learn": ["Learn(target = FwdRet(5))"]})


def test_learn_specs_leaves_the_lightgbm_check_to_the_run(monkeypatch) -> None:
    def refuse(model, binary):
        raise AssertionError("check_learner called")

    monkeypatch.setattr(learners, "check_learner", refuse)
    made = {"alias": "Pred", "target": "FwdRet(5)", "features": ["IBS"], "model": "trees"}
    assert learn_specs({"learn": [made]})[0]["model"] == "trees"


def test_learn_aliases_names_every_item_and_never_raises() -> None:
    options = {"learn": [{"alias": "Pred"}, {"target": "FwdRet(5)"}, "junk"]}
    assert learn_aliases(options) == ("Pred", "", "")
    assert learn_aliases({"learn": {"alias": "Pred"}}) == ("Pred",)


# --- resolve_settings and pinned_line -------------------------------------------------------------------------------


def _parsed(text, context=None):
    result, errors = parse_learn_item("Pred", text, context)
    assert errors == []
    return result


def test_daily_defaults() -> None:
    resolved = resolve_settings(_parsed("Learn(target = FwdRet(5), features = [IBS])"), **DAILY)
    assert {key: resolved[key] for key in ("model", "retrain", "window", "pool", "seed", "min_history_bars")} == {
        "model": "trees", "retrain": "monthly", "window": 2520, "pool": "all", "seed": 1, "min_history_bars": 756}


def test_intraday_defaults_count_bars_per_session() -> None:
    resolved = resolve_settings(_parsed("Learn(target = FwdRet(5), features = [IBS])"), **INTRADAY)
    assert (resolved["retrain"], resolved["window"], resolved["min_history_bars"]) == ("weekly", 39312, 9828)


def test_written_settings_win_and_a_short_window_sets_the_first_fit() -> None:
    text = ("Learn(target = FwdRet(5), features = [IBS], model = ridge, retrain = 21, window = 300, pool = symbol, "
            "seed = 0)")
    resolved = resolve_settings(_parsed(text), **DAILY)
    assert {key: resolved[key] for key in ("model", "retrain", "window", "pool", "seed", "min_history_bars")} == {
        "model": "ridge", "retrain": 21, "window": 300, "pool": "symbol", "seed": 0, "min_history_bars": 300}


def test_resolve_refuses_a_non_positive_year() -> None:
    with pytest.raises(ValueError, match="year of bars"):
        resolve_settings(_parsed("Learn(target = FwdRet(5), features = [IBS])"), intraday=True,
                         trading_days_per_year=252, bars_per_session=0)


def test_pinned_line_prints_every_resolved_setting() -> None:
    resolved = resolve_settings(_parsed("Learn(target = FwdRet(N), features = [IBS, RSI(C, 2)])", {"N": 5}), **DAILY)
    assert pinned_line(resolved) == ("Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = trees, "
                                     "retrain = Monthly, window = 2520, pool = all, seed = 1)")
    assert pinned_line(Learn("FwdRet(5)", ["IBS"], alias="Pred", retrain=21)) == (
        "Learn(target = FwdRet(5), features = [IBS], retrain = 21)")


@pytest.mark.parametrize("settings", [DAILY, INTRADAY])
@pytest.mark.parametrize("text, context", [
    ("Learn(target = FwdRet(5), features = [IBS, RSI(C, 2), ROC(C, 5)])", None),
    ("Learn(target = #PercentRank FwdRet(5), features = [IBS, C = H], model = ridge, retrain = 21, window = 300, "
     "pool = symbol, seed = 0)", None),
    ("Learn(target = FwdRet(5) > 0, features = [\n  IBS,\n  MA(C[1], 3),\n], model = logistic, retrain = Weekly)",
     None),
    ("Learn(target = FwdRet(n, C), features = [IBS], retrain = R, window = W)", {"n": 3, "r": 10, "w": 400}),
    ("Learn(target = FwdVol(20), features = [ATR(14) / C], model = ridge)", None),
])
def test_the_pinned_line_parses_back_to_the_same_resolved_spec(settings, text, context) -> None:
    resolved = resolve_settings(_parsed(text, context), **settings)
    again = resolve_settings(_parsed(pinned_line(resolved)), **settings)
    assert again == {**resolved, "target_text": resolved["target"]}
    assert pinned_line(again) == pinned_line(resolved)
    if context is None:  # the target was written in its canonical form
        assert again == resolved


def test_the_pinned_line_of_a_python_spec_parses_back() -> None:
    resolved = resolve_settings(Learn("FwdRet(5)", ["IBS", "MA(C, 3) > C"], alias="Pred", model="ridge"), **DAILY)
    assert resolve_settings(_parsed(pinned_line(resolved)), **DAILY) == resolved


# --- import-light ---------------------------------------------------------------------------------------------------


def _run(code: str) -> str:
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout


def test_importing_the_spec_module_loads_no_learner_or_target_code() -> None:
    loaded = set(_run("import sys, photontest.learn.spec; print(' '.join(sys.modules))").split())
    assert not loaded & {"lightgbm", "photontest.learn.targets", "photontest.learn.learners"}, loaded


def test_the_spec_module_needs_no_numpy() -> None:
    """Loaded on its own with numpy, pandas and lightgbm blocked, the module and its text helpers work."""
    code = f"""
import importlib.util, sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('numpy', 'pandas', 'lightgbm'):
            raise ImportError('blocked ' + name)
sys.meta_path.insert(0, Block())
found = importlib.util.spec_from_file_location('learn_spec_alone', {str(ROOT / 'photontest/learn/spec.py')!r})
module = importlib.util.module_from_spec(found)
found.loader.exec_module(module)
pairs, problems = module.split_learn_call('Learn(target = FwdRet(5), features = [IBS, C = H])')
assert problems == [] and module.split_learn_list(pairs[1][1])[0][1][0] == 'C = H'
assert module.learn_aliases({{'learn': [{{'alias': 'Pred'}}]}}) == ('Pred',)
spec = {{'alias': 'Pred', 'target': 'FwdRet(5)', 'features': ['IBS']}}
resolved = module.resolve_settings(spec, intraday=False, trading_days_per_year=252, bars_per_session=1)
print(module.pinned_line(resolved))
print(sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'pandas', 'lightgbm', 'photontest')))
"""
    lines = _run(code).splitlines()
    assert lines == ["Learn(target = FwdRet(5), features = [IBS], model = trees, retrain = Monthly, window = 2520, "
                     "pool = all, seed = 1)", "[]"]


# --- with the real target parser (skipped until photontest.learn.targets lands) -------------------------------------


@pytest.fixture
def real_targets(monkeypatch):
    monkeypatch.undo()
    try:
        targets.parse_target("FwdRet(5)", {})
    except NotImplementedError:
        pytest.skip("targets.parse_target is not built yet")


@pytest.mark.parametrize("written, context", [("FwdRet(n)", {"N": 5, "w": 300}), ("FwdRet(N)", {"n": 5, "W": 300})])
def test_real_target_parameters_resolve_case_insensitively(real_targets, written, context) -> None:
    window = "W" if "w" in context else "w"
    result, errors = parse_learn_item("Pred", f"Learn(target = {written}, features = [IBS], window = {window})",
                                      context)
    assert errors == []
    assert result["target_text"] == written
    assert result["target"] == "FwdRet(5)"
    assert result["window"] == 300


def test_real_targets_round_trip_through_the_pinned_line(real_targets) -> None:
    for text in ("FwdRet(5)", "#PercentRank FwdRet(5)", "FwdRet(5, Close)", "FwdVol(20)", "FwdRet(5) > 0"):
        resolved = resolve_settings(_parsed(f"Learn(target = {text}, features = [IBS])"), **DAILY)
        again = resolve_settings(_parsed(pinned_line(resolved)), **DAILY)
        assert again == {**resolved, "target_text": resolved["target"]}, text


def test_real_targets_refuse_a_one_bar_volatility(real_targets) -> None:
    assert _errors("Learn(target = FwdVol(1), features = [IBS])")
