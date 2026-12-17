"""The Learn audit (``options["learn_audit"]``); the commands ``photontest learn audit`` and ``learn clean`` are
tested in ``tests/test_learn_export_cli.py``.

In audit mode the Learn step also reruns each item as a placebo (labels one year of bars later, scored against those
labels) and runs the cut test (``causal_check.check_column(..., tests=("cut",))``) on its forecasts. The block items
get an ``audit`` key; forecasts and runs without the option do not change.
Panels come from ``tests.learn_fixtures`` and use ``model = ridge`` (no LightGBM).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import photontest as pt
import photontest.learn.fit as fit_module
import photontest.learn.prepass as prepass
from photontest import causal_check
from photontest.learn import learners
from photontest.learn.report import audit_failed, audit_lines
from photontest.learn.spec import learn_specs
from tests import learn_fixtures

DAYS = 800


def _run(panel, *, audit=True, target="FwdRet(5)", features=None, retrain=20, **options):
    specs = learn_specs({"learn": [pt.Learn(target, ["F"], alias="Pred", model="ridge", retrain=retrain,
                                            window=100)]})
    values = panel.feature if features is None else features
    opts = {"trading_days_per_year": 252, **options}
    if audit is not None and audit is not False:
        opts["learn_audit"] = {} if audit is True else audit
    return prepass.run_learn(specs, {"__learn_feature__0_0": values}, panel.O, panel.C, panel.member, panel.dates,
                             list(panel.symbols), opts)


def _audit(block):
    (item,) = block["items"]
    return item, item["audit"]


def _peek_one_label_row(monkeypatch):
    """Fits see, on each row, the label of the row ``k + 1`` bars later while it still claims completion ``k`` bars
    after its row: a fit with cutoff ``c`` trains on the label of row ``c + 1``, one row past its cutoff."""
    original = fit_module.walk_forward

    def peeking(features, labels, *args, **kwargs):
        from dataclasses import replace

        y = np.asarray(labels.y, dtype=np.float64)
        ahead = np.full(y.shape, np.nan)
        step = int(labels.k) + 1
        ahead[:-step] = y[step:]
        return original(features, replace(labels, y=ahead), *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", peeking)


# ---------------------------------------------------------------- the placebo


def test_no_edge_gives_a_placebo_near_zero():
    _, block, _ = _run(learn_fixtures.no_edge(seed=5, days=DAYS, symbols=8))
    _, audit = _audit(block)
    placebo = audit["placebo"]
    assert placebo["shift"] == 252 and placebo["metric"] == "rank_corr"
    assert placebo["dates"] > 100
    assert abs(placebo["value"]) < 3 * placebo["se"] and abs(placebo["value"]) < 0.05
    assert placebo["flag"] is None
    json.dumps(block, allow_nan=False)


def test_a_planted_edge_is_clearly_above_the_placebo():
    _, block, _ = _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8))
    item, audit = _audit(block)
    real, placebo = item["skill"], audit["placebo"]
    assert real["value"] > 0.1
    assert real["value"] - placebo["value"] > 3 * max(real["se"], placebo["se"])
    lines = audit_lines(block)
    assert lines[0] == "Learn Pred: audit"
    assert lines[1].startswith("  real skill: rank correlation ")
    assert lines[2].startswith("  placebo (labels 252 bars later): rank correlation ")


def test_the_placebo_scores_against_the_shifted_labels(monkeypatch):
    seen = []
    original = fit_module.walk_forward

    def spy(features, labels, member, dates, settings, **kwargs):
        seen.append(settings.get("label_shift") or 0)
        return original(features, labels, member, dates, settings, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", spy)
    _run(learn_fixtures.no_edge(seed=5, days=DAYS, symbols=8))
    assert seen[:2] == [0, 252]   # the real run, then the placebo; the cut reruns follow with no shift
    assert set(seen[2:]) == {0}


def test_a_placebo_far_from_zero_is_a_warning_and_a_note_for_fwdvol():
    from photontest.learn.report import placebo_entry

    skill = {"metric": "rank_corr", "value": 0.05, "se": 0.01, "dates": 300}
    entry = placebo_entry(skill, 252, "fwdret_open")
    assert entry["flag"] == "warning" and entry["errors"] == pytest.approx(5.0)
    assert placebo_entry({**skill, "value": 0.02}, 252, "fwdret_open")["flag"] is None
    vol = placebo_entry({**skill, "metric": "qlike"}, 252, "fwdvol")
    assert vol["flag"] == "note"
    block = {"items": [{"name": "Risk", "skill": {**skill, "metric": "qlike"},
                        "audit": {"placebo": vol, "cut": {"status": "pass", "dates": ["2018-01-02"],
                                                          "first_change": None, "reason": None}}}]}
    text = "\n".join(audit_lines(block))
    assert "note: volatility persists" in text and "warning" not in text


def test_fwdvol_placebo_runs():
    _, block, _ = _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8), target="FwdVol(5)",
                       features=np.abs(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8).feature))
    _, audit = _audit(block)
    assert audit["placebo"]["metric"] == "qlike" and audit["placebo"]["dates"] > 0
    assert audit["cut"]["status"] == "pass"


# ---------------------------------------------------------------- the cut test


def test_a_normal_learn_passes_the_cut_test():
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    _, block, _ = _run(panel, retrain=5)
    _, audit = _audit(block)
    cut = audit["cut"]
    assert cut["status"] == "pass" and cut["first_change"] is None
    cutoffs = fit_module.refit_cutoffs(panel.dates, 5, min_history_bars=100)
    after = [panel.dates[int(c) + 1].strftime("%Y-%m-%d") for c in cutoffs]
    assert cut["dates"] == [after[0], after[len(after) // 2], after[-1]]   # one bar after the first, middle, last refit
    assert not audit_failed(block)
    assert any(line.startswith("  cut test: PASS") for line in audit_lines(block))


def test_a_fit_that_reads_one_label_row_past_its_cutoff_fails_the_cut_test(monkeypatch):
    _peek_one_label_row(monkeypatch)
    _, block, _ = _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8), retrain=5)
    _, audit = _audit(block)
    cut = audit["cut"]
    assert cut["status"] == "fail"
    change = cut["first_change"]
    assert change["symbol"].startswith("S") and change["full"] != change["got"]
    assert audit_failed(block)
    json.dumps(block, allow_nan=False)
    line = next(line for line in audit_lines(block) if line.startswith("  cut test: FAIL"))
    assert change["symbol"] in line and change["date"] in line


def _peek_bars_past_the_cutoff(monkeypatch, m):
    """Fits train on the label of the row ``m`` bars later while it still claims completion ``k`` bars after its
    row: a fit with cutoff ``c`` reads labels that complete up to ``m`` bars past ``c``."""
    original = fit_module.walk_forward

    def peeking(features, labels, *args, **kwargs):
        from dataclasses import replace

        y = np.asarray(labels.y, dtype=np.float64)
        ahead = np.full(y.shape, np.nan)
        ahead[:-m] = y[m:]
        return original(features, replace(labels, y=ahead), *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", peeking)


@pytest.mark.parametrize("retrain", [5, 20, "monthly"])
@pytest.mark.parametrize("m", [1, 2, 4, 7])
def test_a_fit_that_reads_a_few_bars_past_its_cutoff_fails_the_cut_test(monkeypatch, retrain, m):
    _peek_bars_past_the_cutoff(monkeypatch, m)
    _, block, _ = _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8), retrain=retrain)
    _, audit = _audit(block)
    assert audit["cut"]["status"] == "fail"


@pytest.mark.parametrize("retrain", [20, "monthly"])
def test_the_cut_test_cuts_one_bar_after_refit_cutoffs(retrain):
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    _, block, _ = _run(panel, retrain=retrain)
    cut = _audit(block)[1]["cut"]
    assert cut["status"] == "pass" and len(cut["dates"]) == 3
    cutoffs = fit_module.refit_cutoffs(panel.dates, retrain, min_history_bars=100)
    after = {panel.dates[int(c) + 1].strftime("%Y-%m-%d") for c in cutoffs if int(c) + 1 < DAYS}
    assert set(cut["dates"]) <= after


def test_no_forecasts_to_compare_does_not_run_the_cut_test():
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    _, block, _ = _run(panel, features=np.full(panel.C.shape, np.nan))
    cut = _audit(block)[1]["cut"]
    assert cut["status"] == "not run" and "no forecast" in cut["reason"]
    assert not any(line.startswith("  cut test: PASS") for line in audit_lines(block))
    assert audit_failed(block)


def test_a_failed_cut_rerun_does_not_give_column_advice(monkeypatch):
    original = fit_module.walk_forward
    full = len(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8).dates)

    def failing_on_cut(features, labels, member, dates, *args, **kwargs):
        if len(dates) < full:
            raise RuntimeError("disk full")
        return original(features, labels, member, dates, *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", failing_on_cut)
    _, block, _ = _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8))
    cut = _audit(block)[1]["cut"]
    assert cut["status"] == "not run" and "disk full" in cut["reason"]
    assert "causal_check" not in cut["reason"]


def test_explicit_cut_rows_replace_the_default_ones():
    dates = pd.bdate_range("2020-01-01", periods=120)
    close = pd.DataFrame(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, (120, 2)), axis=0)),
                         index=dates, columns=["A", "B"])
    inputs = {"O": close, "C": close}
    seen = []

    def run(subset):
        seen.append(len(subset["C"]))
        return subset["C"].to_numpy()

    causal_check.check_column("Flat", run, inputs, close.to_numpy(), 0, "", tests=("cut",), cuts=[30, 10])
    assert seen == [11, 31]


def test_too_short_a_history_does_not_run_the_cut_test():
    _, block, _ = _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8), end_date=pd.Timestamp("2016-01-20"))
    _, audit = _audit(block)
    assert audit["cut"]["status"] == "not run" and "bars up to the test end" in audit["cut"]["reason"]
    # Codex M1 fix check 4: an audit whose cut test could not run is not a pass.
    assert audit_failed(block)
    assert any(line.startswith("  cut test: NOT RUN, so the audit fails: ") for line in audit_lines(block))


def test_the_cut_dates_lie_in_the_test_window():
    # Codex M1 fix check 4: forecasts before the test start are history the run does not trade on; the cuts that
    # matter are inside the window, so the cut test checks those.
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    start = panel.dates[500]
    _, block, _ = _run(panel, analysis_start=start.strftime("%Y-%m-%d"))
    cut = _audit(block)[1]["cut"]
    assert cut["status"] == "pass" and len(cut["dates"]) == 3, cut
    assert min(pd.Timestamp(day) for day in cut["dates"]) >= start, cut


def test_the_cut_keyword_runs_only_the_cut_test():
    dates = pd.bdate_range("2020-01-01", periods=120)
    close = pd.DataFrame(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, (120, 3)), axis=0)),
                         index=dates, columns=["A", "B", "C"])
    inputs = {"O": close, "H": close, "L": close, "C": close}

    def from_first_bar(subset):   # depends on where history starts: fails only the short-history test
        return (subset["C"] / subset["C"].iloc[0]).to_numpy()

    full = from_first_bar(inputs)
    causal_check.check_column("Base", from_first_bar, inputs, full, 5, "", tests=("cut",))
    with pytest.raises(causal_check.CausalCheckError, match="short-history test") as failed:
        causal_check.check_column("Base", from_first_bar, inputs, full, 5, "")
    assert failed.value.cell["test"] == "short-history test"

    def peek(subset):
        return subset["C"].shift(-1).to_numpy()

    with pytest.raises(causal_check.CausalCheckError, match="cut test") as failed:
        causal_check.check_column("Peek", peek, inputs, peek(inputs), 0, "", tests=("cut",))
    assert failed.value.cell["symbol"] == "A"
    with pytest.raises(ValueError, match="unknown tests"):
        causal_check.check_column("Peek", peek, inputs, peek(inputs), 0, "", tests=("cutt",))


def test_a_pass_of_only_the_cut_test_is_not_remembered():
    dates = pd.bdate_range("2020-01-01", periods=120)
    close = pd.DataFrame(np.ones((120, 2)), index=dates, columns=["A", "B"])
    inputs = {"O": close, "C": close}
    causal_check._PASSED.discard("only-cut")
    causal_check.check_column("Flat", lambda subset: subset["C"].to_numpy(), inputs, close.to_numpy(), 0,
                              "only-cut", tests=("cut",))
    assert "only-cut" not in causal_check._PASSED


# ---------------------------------------------------------------- the store, and runs without the audit


def test_a_second_audit_run_trains_only_the_cut_reruns(monkeypatch):
    """The real run and the placebo come from the store on a second audit; the cut reruns always fit afresh."""
    from photontest.learn import fit as fit_module

    fits, fresh = [], []
    original, walk = learners.fit, fit_module.walk_forward

    def counting(*args, **kwargs):
        fits.append(1)
        return original(*args, **kwargs)

    def tagged(*args, **kwargs):
        before = len(fits)
        out = walk(*args, **kwargs)
        if args[4].get("use_store", True) is False:
            fresh.append(len(fits) - before)
        return out

    monkeypatch.setattr(learners, "fit", counting)
    monkeypatch.setattr(fit_module, "walk_forward", tagged)
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    first = _run(panel)
    cold = len(fits)
    fresh.clear()
    second = _run(panel)
    assert 0 < len(fits) - cold == sum(fresh)
    np.testing.assert_array_equal(first[0]["Pred"], second[0]["Pred"])
    assert first[1] == second[1]


def test_without_the_option_nothing_changes():
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    plain = _run(panel, audit=None)
    audited = _run(panel)
    assert "audit" not in plain[1]["items"][0]
    np.testing.assert_array_equal(plain[0]["Pred"], audited[0]["Pred"])
    assert plain[2] == audited[2]
    assert {key: value for key, value in audited[1]["items"][0].items() if key != "audit"} == plain[1]["items"][0]


def test_the_options_accept_learn_audit():
    from photontest.engine.options import validate_photon_options
    from photontest.engine.rust.spec import _ALLOWED_OPTIONS

    assert validate_photon_options({"learn_audit": {}})["learn_audit"] == {}
    assert "learn_audit" in _ALLOWED_OPTIONS


def test_the_audit_accepts_true():
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    on = _run(panel, audit=None, learn_audit=True)
    assert on[1]["items"][0]["audit"] == _run(panel)[1]["items"][0]["audit"]


def test_the_audit_takes_no_keys():
    with pytest.raises(ValueError, match="learn_audit takes no keys, not short_history"):
        _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8), audit={"short_history": 50})



def test_the_cut_reruns_fit_afresh_so_a_stored_fit_cannot_hide_a_peek(monkeypatch):
    """A peek inside the training code (not visible in the store key) must still fail: the cut reruns never read
    the fit store, so they refit on the cut history."""
    from photontest.learn import fit as fit_module

    seen = []
    real = fit_module.walk_forward

    def spy(*args, **kwargs):
        seen.append(args[4].get("use_store", True))
        return real(*args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", spy)
    _run(learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8))
    assert False in seen


def test_a_fit_whose_first_forecast_comes_later_is_still_cut(monkeypatch):
    """When the bar after a refit has no forecast (missing inputs), the cut goes at the fit's first forecast."""
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    feature = np.array(panel.feature, dtype=float, copy=True)
    feature[np.arange(len(feature)) % 3 != 0] = np.nan    # most bars right after a refit have no forecast
    _peek_bars_past_the_cutoff(monkeypatch, 1)
    _, block, _ = _run(panel, features=feature)
    _, audit = _audit(block)
    assert audit["cut"]["status"] == "fail", audit["cut"]


@pytest.mark.parametrize("peek", [False, True])
def test_a_short_test_inside_one_fit_is_still_cut(monkeypatch, peek):
    # Codex M1 fix check 2: a test of a few days inside one fit (its refit came before the test start) trades on
    # that fit's forecasts, so the cut test checks them; it cut nothing and the audit failed as "not run".
    panel = learn_fixtures.planted_edge(seed=5, days=DAYS, symbols=8)
    cutoffs = [int(c) for c in fit_module.refit_cutoffs(panel.dates, 20, min_history_bars=100)]
    c = next(c for c in cutoffs if c > 500)
    start, end = panel.dates[c + 3], panel.dates[c + 8]
    if peek:
        _peek_bars_past_the_cutoff(monkeypatch, 1)
    _, block, _ = _run(panel, analysis_start=start.strftime("%Y-%m-%d"), end_date=end)
    cut = _audit(block)[1]["cut"]
    if peek:
        assert cut["status"] == "fail", cut
        return
    assert cut["status"] == "pass" and cut["dates"] == [start.strftime("%Y-%m-%d")], cut
    assert not audit_failed(block)
