"""Auto search (``budget = normal | thorough``): the spec, the candidates, the purge gap, the pick rules, the fit
store, the report, the audit and ``fast`` (the default) unchanged.

Learn items search ridge or logistic grids where they can (no LightGBM); tests of the ladder need LightGBM.
"""
from __future__ import annotations

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.cli import main
from photontest.learn import fit as fit_module
from photontest.learn import learners
from photontest.learn.report import learn_block, learn_lines
from photontest.learn.spec import learn_specs, parse_learn_item, pinned_line, resolve_settings
from photontest.learn.targets import Labels, labels, parse_target
from tests import learn_fixtures as lf
from tests.test_learn_export_cli import SCRIPT, _script

DAILY = {"intraday": False, "trading_days_per_year": 252, "bars_per_session": 1}
BASE = {"alias": "Pred", "retrain": 40, "window": 200, "min_history_bars": 150, "pool": "all", "seed": 1}


def _walk(panel, target="FwdRet(3)", model="ridge", budget="normal", **settings):
    label = labels(parse_target(target), panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    features = {"f": panel.feature, "g": np.roll(panel.feature, 1, axis=0)}
    full = {**BASE, "target": target, "model": model, "budget": budget, **settings}
    return fit_module.walk_forward(features, label, panel.member, panel.dates, full, model=model, seed=1), full, label


def _count_fits(monkeypatch):
    calls = []
    original = learners.fit

    def counted(*args, **kwargs):
        calls.append(kwargs.get("params"))
        return original(*args, **kwargs)

    monkeypatch.setattr(learners, "fit", counted)
    return calls


# --- the spec --------------------------------------------------------------------------------------------------------


def test_budget_parses_and_the_pinned_line_reads_back():
    spec, problems = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS], budget = Normal)")
    assert not problems and spec["budget"] == "normal" and spec["model"] is None
    resolved = resolve_settings(spec, **DAILY)
    assert resolved["model"] is None   # the search tries the ladder
    line = pinned_line(resolved)
    assert line == ("Learn(target = FwdRet(5), features = [IBS], budget = normal, retrain = Monthly, window = 2520, "
                    "pool = all, seed = 1)")
    again, problems = parse_learn_item("Pred", line)
    assert not problems and pinned_line(resolve_settings(again, **DAILY)) == line
    explicit = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="trees", budget="thorough")
    assert pinned_line(resolve_settings(explicit, **DAILY)).startswith(
        "Learn(target = FwdRet(5), features = [IBS], model = trees, budget = thorough, ")
    assert learn_specs({"learn": [explicit]}) == [explicit]


def test_budget_fast_is_the_spec_without_it():
    plain = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge")
    assert pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge", budget="fast") == plain
    spec, _ = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS], model = ridge, budget = fast)")
    assert spec == {**plain, "target_text": "FwdRet(5)"}
    assert resolve_settings(plain, **DAILY)["budget"] is None


@pytest.mark.parametrize("settings, problem", [
    ({"budget": "fastest"}, "budget must be fast, normal, thorough, not fastest"),
    ({"budget": "normal", "model": 'sk("sklearn.linear_model:Lasso")'}, "model = sk has none to search"),
    ({"budget": "normal", "monotone": [1]}, "monotone with budget = normal needs model = trees"),
])
def test_bad_budgets_are_refused_by_name(settings, problem):
    with pytest.raises(ValueError, match=problem):
        pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", **settings)


def test_every_built_in_learner_has_a_grid_and_explicit_thorough_keeps_several_settings():
    pytest.importorskip("sklearn")  # Learn(model=lasso) needs it
    assert set(learners.GRIDS) == set(learners.LEARNERS)
    for model, budget in [("lasso", "normal"), ("random_forest", "thorough")]:
        assert pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model=model, budget=budget)["budget"] == budget
    for model in ("lasso", "random_forest", "extra_trees", "catboost", "xgboost"):
        found, _ = learners.candidates("thorough", model, False, False)
        assert len(found) >= 3 and len(found) == len({json.dumps(params, sort_keys=True) for _, params in found})
    ladder = learners.candidates("thorough", None, False, False)[0]
    assert [params for name, params in ladder if name == "catboost"] == learners.GRIDS["catboost"]["thorough"]


def test_budget_with_a_monotone_learner_is_accepted():
    spec = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="trees", budget="normal", monotone=[1])
    assert spec["budget"] == "normal" and spec["monotone"] == [1]


# --- candidates and live ---------------------------------------------------------------------------------------------


def test_candidates_follow_the_ladder_in_simplicity_order():
    found, skipped = learners.candidates("normal", None, False, False)
    names = [name for name, _ in found]
    assert names[:4] == ["ridge"] * 4 and found[0] == ("ridge", {"l2": 1.0}) and found[3] == ("ridge", {})
    if importlib.util.find_spec("lightgbm") is not None:
        assert not skipped and found[4:] == [("trees", {"max_depth": 2, "num_leaves": 3}),
                                             ("trees", {"learning_rate": 0.1, "rounds": 100}), ("trees", {})]
    assert [name for name, _ in learners.candidates("normal", None, True, False)[0]][:4] == ["logistic"] * 4
    assert learners.candidates("normal", "ridge", False, False) == ([("ridge", params) for params in
                                                                     learners.GRIDS["ridge"]["normal"]], [])
    keys = [(*learners.complexity(name, params),) for name, params in found]
    assert keys == sorted(keys)


def test_a_missing_optional_package_is_left_out_with_a_note(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *args: None if name in ("lightgbm", "xgboost") else real(name, *args))
    found, skipped = learners.candidates("thorough", None, False, True)
    assert {name for name, _ in found} == {"ridge"} and skipped == ["trees", "xgboost"]
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    out, settings, label = _walk(panel, target="FwdVol(5)", model=None, budget="thorough")
    assert {pick["learner"] for pick in out["picks"]} == {"ridge"}
    item = learn_block([{"settings": settings, "fit": out, "labels": label, "dates": panel.dates,
                         "options": {}}])["items"][0]
    assert ("budget = thorough left out trees, xgboost (not installed); pip install 'photontest[ml]' and pip install "
            "'photontest[ml_more]' to search them too") in item["warnings"]


def test_live_capable_lists_only_live_learners():
    def spec(**settings):
        return pt.Learn(settings.pop("target", "FwdRet(5)"), ["IBS"], alias="Pred", **settings)

    assert learners.live_capable(spec()) and learners.live_capable(spec(model="ridge"))
    assert learners.live_capable(spec(budget="normal")) and learners.live_capable(spec(budget="normal",
                                                                                      target="FwdRet(5) > 0"))
    assert learners.live_capable(spec(model="trees", budget="thorough"))
    assert not learners.live_capable(spec(budget="thorough"))
    assert not learners.live_capable(spec(model="xgboost"))


# --- the purge gap ---------------------------------------------------------------------------------------------------


def test_split_holds_out_the_last_fifth_after_a_purge_gap():
    last, first = fit_module._split(0, 99, 5)
    assert first == 80 and last == 74 and last + 5 < first
    assert fit_module._split(10, 10, 3) == (6, 10)   # one row: it validates, nothing trains
    assert fit_module._split(5, 4, 3) == (4, 5)      # no rows at all


def test_no_validation_label_completes_inside_training(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    trained, scored = [], []
    train, date_scores = fit_module._train, fit_module._date_scores

    def spy_train(p, model, groups, c, lo, last, *args):
        rows = [r.max() + lo for _, (r, _), _ in groups if r.size]
        trained.append((c, lo, last, max(rows) if rows else None))
        return train(p, model, groups, c, lo, last, *args)

    def spy_scores(p, pred, rows, valid):
        scored.append(rows)
        return date_scores(p, pred, rows, valid)

    monkeypatch.setattr(fit_module, "_train", spy_train)
    monkeypatch.setattr(fit_module, "_date_scores", spy_scores)
    out, _, label = _walk(lf.planted_edge(seed=2, days=400, symbols=6), target="FwdRet(5)")
    k = label.k
    validation = [entry for entry in trained if entry[2] < entry[0]]
    assert validation and len(validation) == len(scored)
    for (c, lo, last, top), rows in zip(validation, scored):
        assert last + 1 == rows.start == fit_module._split(lo, c - k, k)[1] and rows.stop == c - k + 1
        assert top is None or top + k < rows.start   # the training label completes before the first validation row
    finals = [entry for entry in trained if entry[2] == entry[0]]
    assert [c for c, *_ in finals] == [int(c) for c in out["cutoffs"]]


# --- the pick rules --------------------------------------------------------------------------------------------------


def _noisy(means, dates=40, seed=3, noise=0.01):
    """Per-date scores: each candidate's mean exactly, plus noise of mean 0 over its dates."""
    own = np.random.default_rng(seed).normal(0.0, noise, (len(means), dates))
    return np.asarray(means, dtype=np.float64)[:, None] + own - own.mean(axis=1, keepdims=True)


AT = np.arange(40)


def test_every_candidate_is_scored_on_all_dates():
    scores = _noisy([0.3, 0.3, 0.2, 0.0])
    scores[3, 20:] = 1.0   # the best overall, but last on the first half of the dates
    pick = fit_module._pick(scores, AT, None, 1.0, 0, None)
    assert (pick["winner"], pick["why"]) == (3, "best")


def test_the_incumbent_stays_unless_a_challenger_beats_it_by_more_than_one_standard_error():
    incumbent = _noisy([0.3])[0]
    swing = 0.01 * (-1.0) ** np.arange(40)   # the challenger's lead swings by 0.01 around its mean every date

    def pick(lead):
        return fit_module._pick(np.stack([incumbent + lead + swing, incumbent]), AT, None, 1.0, 0, 1)

    close = pick(0.0005)   # se = 0.01 / sqrt(40), about 0.0016
    assert (close["winner"], close["why"], close["runner_up"]) == (1, "kept previous", 0)
    assert close["se"] == pytest.approx(0.01 / np.sqrt(40))
    assert (pick(0.002)["winner"], pick(0.002)["why"]) == (0, "best")


def test_an_incumbent_the_best_clearly_beats_goes_even_when_the_simplest_near_the_best_does_not_beat_it():
    swing = 0.5 * (-1.0) ** np.arange(40)
    scores = np.stack([0.299 + swing,          # simplest, noisy: within noise of the best
                       np.full(40, 0.25),      # the incumbent, 0.05 below the best on every date
                       np.full(40, 0.30)])     # the best
    pick = fit_module._pick(scores, AT, None, 1.0, 0, 1)
    assert (pick["winner"], pick["why"]) == (0, "simpler within noise")


def test_without_a_standard_error_the_best_wins_and_a_scored_incumbent_stays():
    losses = np.full((2, 5), np.nan)
    losses[:, 4] = [0.51, 0.08]   # one scored date: no standard error
    pick = fit_module._pick(losses, np.arange(5), None, -1.0, 0, None)
    assert (pick["winner"], pick["why"], pick["se"]) == (1, "best", None)
    assert fit_module._pick(losses, np.arange(5), None, -1.0, 0, 0)["why"] == "kept previous"


def test_recency_weights_count_from_the_latest_scored_date():
    scores = np.full((2, 1300), np.nan)
    scores[:, :3] = [[0.1, 0.1, 0.1], [0.2, 0.3, 0.4]]   # scores only at the start, a one-bar half-life
    pick = fit_module._pick(scores, np.arange(1300), 1.0, 1.0, 0, None)
    assert pick["winner"] == 1 and pick["why"] != "no validation score"
    assert pick["score"] == pytest.approx((0.2 / 4 + 0.3 / 2 + 0.4) / (1 / 4 + 1 / 2 + 1))


def test_the_simplest_candidate_within_one_standard_error_of_the_best_wins():
    near = _noisy([0.3, 0.1, 0.3005])
    pick = fit_module._pick(near, AT, None, 1.0, 0, None)
    assert (pick["winner"], pick["why"], pick["runner_up"]) == (0, "simpler within noise", 2)
    far = _noisy([0.3, 0.1, 0.4])
    assert fit_module._pick(far, AT, None, 1.0, 0, None)["winner"] == 2
    # lower is better for a loss: the sign turns it around
    assert fit_module._pick(far, AT, None, -1.0, 0, None)["winner"] == 1


def test_no_validation_score_keeps_the_incumbent_or_the_simplest():
    empty = np.full((3, 0), np.nan)
    assert fit_module._pick(empty, np.arange(0), 1.0, 1.0, 0, None)["winner"] == 0
    pick = fit_module._pick(empty, np.arange(0), None, 1.0, 0, 2)
    assert (pick["winner"], pick["why"], pick["score"]) == (2, "no validation score", None)


def test_volatility_candidates_are_scored_on_the_observed_labels():
    # One date: 100 volatilities of 1% and one of 50%. Training clips the 50% to the 99th percentile; the report and
    # the search score the observed values, where a 5% forecast beats a 1% one (lower QLIKE).
    y = np.full((1, 101), 0.01)
    y[0, -1] = 0.5
    labelled = np.ones(y.shape, dtype=bool)
    from photontest.learn.targets import VOL_FLOOR

    p = SimpleNamespace(kind="fwdvol", binary=False, y=y,
                        z=fit_module._training_values(y, labelled, "fwdvol", False, VOL_FLOOR))
    low, high = (fit_module._date_scores(p, np.full(y.shape, np.log(v)), slice(0, 1), labelled)[0]
                 for v in (0.01, 0.05))
    assert high < low
    header = fit_module._search_header("normal", [("ridge", {})], "fwdvol", False, 1, "all", 1, 5, {})
    assert header["search_revision"] == fit_module.SEARCH_REVISION == 2 and "scored_on" not in header
    assert "search_revision" not in fit_module._header("ridge", False, 1, "all", 1, 5)


def test_a_corrected_label_that_only_scoring_sees_misses_the_stored_search_scores(monkeypatch, tmp_path):
    # One symbol's held-out volatility goes from 1.1% to 50%: above the 99th percentile, so its clipped training
    # value stays the same, but the held-out score reads the observed label. A warm run must match a fresh one.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path))
    dates = pd.bdate_range("2024-01-01", periods=72)
    x = np.tile(np.linspace(-1, 1, 101), (len(dates), 1))
    y = 0.01 * np.exp(0.30 * x)
    validation = slice(47, 59)
    x[validation, :-1], x[validation, -1] = 0.0, 4.0
    y[validation, :-1], y[validation, -1] = 0.01, 0.011
    x[62:, -1] = 4.0
    edited = y.copy()
    edited[validation, -1] = 0.5
    member = np.ones(y.shape, dtype=bool)
    np.testing.assert_array_equal(fit_module._training_values(y, member, "fwdvol", False, 1e-4),
                                  fit_module._training_values(edited, member, "fwdvol", False, 1e-4))
    settings = {"target": "FwdVol(2)", "window": 61, "retrain": 60, "min_history_bars": 60, "pool": "all",
                "budget": "normal"}

    def run(values, use_store):
        return fit_module.walk_forward({"x": x}, Labels(values, 2), member, dates, {**settings, "use_store": use_store},
                                       model="ridge", seed=1)

    run(y, True)
    warm, fresh = run(edited, True), run(edited, False)
    assert warm["picks"] == fresh["picks"]
    np.testing.assert_array_equal(warm["pred"], fresh["pred"])


# --- runs ------------------------------------------------------------------------------------------------------------


def test_picks_repeat_across_runs(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=4, days=400, symbols=6)
    first, _, _ = _walk(panel, target="FwdRet(3) > 0", model="logistic")
    second, _, _ = _walk(panel, target="FwdRet(3) > 0", model="logistic")
    assert first["picks"] == second["picks"] and len(first["picks"]) == len(first["cutoffs"])
    np.testing.assert_array_equal(first["pred"], second["pred"])
    assert {pick["why"] for pick in first["picks"]} <= {"best", "kept previous", "simpler within noise",
                                                         "no validation score"}


def test_the_ladder_repeats_and_a_warm_run_fits_nothing(monkeypatch, tmp_path):
    pytest.importorskip("lightgbm")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    panel = lf.planted_edge(seed=4, days=360, symbols=6)
    calls = _count_fits(monkeypatch)
    cold, _, _ = _walk(panel, model=None)
    assert len(calls) > 2 * len(cold["cutoffs"])   # every candidate on every window, then the picks
    calls.clear()
    warm, _, _ = _walk(panel, model=None)
    assert calls == []
    assert warm["picks"] == cold["picks"]
    np.testing.assert_array_equal(warm["pred"], cold["pred"])
    np.testing.assert_array_equal(warm["baseline_ridge"], cold["baseline_ridge"])
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    fresh, _, _ = _walk(panel, model=None)
    assert fresh["picks"] == cold["picks"]
    np.testing.assert_array_equal(fresh["pred"], cold["pred"])


def test_a_learner_without_a_stored_format_refits_only_its_picks_on_a_warm_run(monkeypatch, tmp_path):
    pytest.importorskip("sklearn")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    panel = lf.planted_edge(seed=4, days=360, symbols=6)
    cold, _, _ = _walk(panel, model="elastic_net")
    calls = _count_fits(monkeypatch)
    warm, _, _ = _walk(panel, model="elastic_net")
    assert len(calls) == sum(1 for used in cold["rows_per_fit"] if used)   # the picks, not the search
    assert warm["picks"] == cold["picks"]
    np.testing.assert_array_equal(warm["pred"], cold["pred"])


def test_fast_is_todays_walk_forward(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    panel = lf.planted_edge(seed=4, days=360, symbols=6)
    plain, _, _ = _walk(panel, budget=None)
    calls = _count_fits(monkeypatch)
    fast, _, _ = _walk(panel, budget="fast")
    assert calls == [] and set(fast) == set(plain)   # the same store keys, and no search keys
    np.testing.assert_array_equal(fast["pred"], plain["pred"])


def test_a_pick_of_the_default_settings_shares_the_fast_fit(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    panel = lf.planted_edge(seed=4, days=360, symbols=6)
    searched, _, _ = _walk(panel)
    defaults = [i for i, pick in enumerate(searched["picks"]) if pick["settings"] == {}]
    calls = _count_fits(monkeypatch)
    fast, _, _ = _walk(panel, budget=None)
    assert len(calls) == len(searched["cutoffs"]) - len(defaults)
    for i in defaults:
        rows = slice(int(searched["cutoffs"][i]) + 1, int(searched["cutoffs"][i + 1]) + 1
                     if i + 1 < len(searched["cutoffs"]) else None)
        np.testing.assert_array_equal(fast["pred"][rows], searched["pred"][rows])


# --- the report and the audit ----------------------------------------------------------------------------------------


def test_the_report_has_a_picks_table_and_counts_the_changes(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    out, settings, label = _walk(panel, target="FwdVol(5)")
    block = learn_block([{"settings": settings, "fit": out, "labels": label, "dates": panel.dates, "options": {}}])
    json.dumps(block, allow_nan=False)
    item = block["items"][0]
    search, picks = item["search"], item["picks"]
    assert search["budget"] == "normal" and search["metric"] == "qlike"
    assert search["candidates"] == ["ridge (l2 1)", "ridge (l2 0.1)", "ridge (l2 0.01)", "ridge (defaults)"]
    assert len(picks) == search["refits"] == item["fits"]
    assert search["changes"] == sum((a["learner"], a["settings"]) != (b["learner"], b["settings"])
                                    for a, b in zip(picks, picks[1:]))
    assert set(picks[0]) == {"cutoff", "learner", "settings", "score", "runner_up", "runner_up_score", "se", "why"}
    assert item["learner"].startswith("auto search over ridge (numpy ")
    lines = learn_lines(block)
    assert any(line.startswith("  search: budget normal, 4 candidates, scored by QLIKE (lower is better)") and
               f"the pick changed at {search['changes']} of {len(picks) - 1} later refits" in line for line in lines)
    assert sum(line.startswith(f"    {pick['cutoff']}: ") for pick in picks for line in lines) == len(picks)


def test_the_audit_cut_test_passes_on_a_budget_normal_script(tmp_path, capsys):
    pytest.importorskip("lightgbm")
    text = SCRIPT.replace("model = ridge, retrain = 20", "budget = normal, retrain = 20")
    assert "budget = normal" in text
    assert main(["learn", "audit", str(_script(tmp_path, text, days=500)), "--core", "python"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert any(line.startswith("  cut test: PASS (history cut at ") for line in out), out
