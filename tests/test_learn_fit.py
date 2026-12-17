"""Learn walk-forward fits (``photontest/learn/fit.py``): refit cutoffs, training rows complete by each cutoff, date
weights, clipping, the row cap, baselines, the look-ahead property, worker-count independence, the fit store and the
label shift."""
from __future__ import annotations

from dataclasses import replace
import os
import sys
import threading
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
from photontest.learn import fit as fit_module
from photontest.learn import learners, store
from photontest.learn.fit import refit_cutoffs, walk_forward
from photontest.learn.spec import Learn, resolve_settings
from photontest.learn.targets import VOL_FLOOR, Labels, labels, parse_target
from tests import learn_fixtures as lf

KEYS = ("pred", "baseline_feature", "baseline_ridge", "cutoffs", "fit_of", "first_forecast_row",
        "rows_per_fit", "row_cap_applied")
T = 400   # the look-ahead row: predictions on rows <= T must not see anything after it


def _settings(target: str = "FwdRet(5)", *, retrain="monthly", window: int = 250, min_history: int = 120,
              pool: str = "all", **extra) -> dict:
    return {"target": target, "retrain": retrain, "window": window, "min_history_bars": min_history, "pool": pool,
            **extra}


def _momentum(C: np.ndarray, n: int = 5) -> np.ndarray:
    out = np.full(C.shape, np.nan)
    out[n:] = C[n:] / C[:-n] - 1.0
    return out


def _features(panel: lf.Panel) -> dict[str, np.ndarray]:
    """The planted feature and a causal 5-bar momentum, keyed as the engine keys Learn features."""
    return {"__learn_feature__0_0": panel.feature, "__learn_feature__0_1": _momentum(panel.C)}


def _labels(panel: lf.Panel, target: str) -> Labels:
    return labels(parse_target(target), panel.O, panel.C, panel.member, panel.dates, panel.symbols, panel.meta)


def _run(panel: lf.Panel, target: str = "FwdRet(5)", model: str = "ridge", seed: int = 1, features=None,
         **settings) -> tuple[dict, Labels]:
    lab = _labels(panel, target)
    out = walk_forward(_features(panel) if features is None else features, lab, panel.member, panel.dates,
                       _settings(target, **settings), model=model, seed=seed)
    return out, lab


def _date_rank_ic(pred: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Per-date Spearman correlation on ``rows`` (dates with at least 5 symbols having both values)."""
    out = []
    for t in rows:
        ok = np.isfinite(pred[t]) & np.isfinite(y[t])
        if ok.sum() >= 5:
            a = pd.Series(pred[t, ok]).rank().to_numpy()
            b = pd.Series(y[t, ok]).rank().to_numpy()
            if a.std() > 0 and b.std() > 0:
                out.append(np.corrcoef(a, b)[0, 1])
    return np.asarray(out)


def _scored(out: dict, k: int) -> np.ndarray:
    d = len(out["fit_of"])
    return np.flatnonzero((out["fit_of"] >= 0) & (np.arange(d) + k <= d - 1))


class _Spy:
    """Stands in for the learner: records every fit and forecasts a marker (the newest training row)."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []

    def fit(self, model, X, y, w, *, binary, seed):
        call = SimpleNamespace(model=model, X=np.array(X), y=np.array(y), w=np.array(w), binary=binary, seed=seed)
        self.calls.append(call)
        return SimpleNamespace(marker=float(np.max(X[:, 0])))

    @staticmethod
    def predict(fitted, X):
        return np.full(len(X), fitted.marker)


@pytest.fixture
def spy(monkeypatch) -> _Spy:
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")   # the marker fits are not real learners
    spy = _Spy()
    monkeypatch.setattr(learners, "fit", spy.fit)
    monkeypatch.setattr(learners, "predict", spy.predict)
    return spy


def _grid(days: int = 300, symbols: int = 6, seed: int = 5):
    """Row and symbol numbers as features (so a recorded fit shows its cells), random labels, all members."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(days, dtype=np.float64)[:, None], symbols, axis=1)
    cols = np.repeat(np.arange(symbols, dtype=np.float64)[None, :], days, axis=0)
    y = rng.normal(0.0, 0.02, (days, symbols))
    dates = pd.bdate_range("2020-01-01", periods=days)
    return {"row": rows, "sym": cols}, y, np.ones((days, symbols), dtype=bool), dates


def _date_limits(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 1% and 99% levels of each date (NaN for a date without values)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(values, [0.01, 0.99], axis=1)


def _cells(call: SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    return call.X[:, 0].astype(int), call.X[:, 1].astype(int)


# --- refit cutoffs ---------------------------------------------------------------------------------------------------


def test_monthly_and_weekly_cutoffs_are_the_first_bar_of_each_new_period_across_a_year_end():
    dates = pd.bdate_range("2020-11-02", "2021-03-05")   # 2020 has an ISO week 53: Friday 2021-01-01 is in it
    row = {day.strftime("%Y-%m-%d"): index for index, day in enumerate(dates)}
    monthly = refit_cutoffs(dates, "monthly")
    assert [dates[c].strftime("%Y-%m-%d") for c in monthly] == ["2020-12-01", "2021-01-01", "2021-02-01",
                                                                "2021-03-01"]
    weekly = refit_cutoffs(dates, "Weekly")
    assert row["2021-01-04"] in weekly and row["2021-01-01"] not in weekly
    assert all(dates[c].weekday() == 0 for c in weekly) and len(weekly) == 17
    assert monthly.dtype == np.int64 and weekly.dtype == np.int64


def test_bar_zero_is_never_a_cutoff_and_cutoffs_wait_for_the_history():
    dates = pd.bdate_range("2021-02-01", periods=120)        # row 0 opens a month and an ISO week
    assert 0 not in refit_cutoffs(dates, "monthly") and 0 not in refit_cutoffs(dates, "weekly")
    assert refit_cutoffs(dates, 1)[0] == 1
    every = refit_cutoffs(dates, "monthly")
    later = refit_cutoffs(dates, "monthly", min_history_bars=int(every[1]))
    assert list(later) == list(every[1:])
    assert refit_cutoffs(dates, "monthly", min_history_bars=int(every[1]) + 1).tolist() == every[2:].tolist()
    assert refit_cutoffs(dates, "monthly", min_history_bars=len(dates)).size == 0
    assert refit_cutoffs(dates[:0], "monthly").size == 0 and refit_cutoffs(dates[:1], 5).size == 0


def test_period_words_and_a_number_of_bars():
    dates = pd.bdate_range("2019-12-02", "2021-02-26")
    days = [dates[c].strftime("%Y-%m-%d") for c in refit_cutoffs(dates, "quarterly")]
    assert days == ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01", "2021-01-01"]
    assert [dates[c].strftime("%Y-%m-%d") for c in refit_cutoffs(dates, "YEARLY")] == ["2020-01-01", "2021-01-01"]
    assert refit_cutoffs(dates, "daily", min_history_bars=7).tolist() == list(range(7, len(dates)))
    assert refit_cutoffs(dates, 21, min_history_bars=100).tolist() == list(range(100, len(dates), 21))
    assert refit_cutoffs(dates, 21.0).tolist() == list(range(1, len(dates), 21))
    assert refit_cutoffs(dates, np.int64(30), min_history_bars=0).tolist() == list(range(1, len(dates), 30))


def test_intraday_periods_follow_the_session_day():
    """With an 18:00 session start, bars before 18:00 belong to the previous day's session: the session that opens
    on the evening of 2024-01-31 is January's last, and February's first starts at 18:00 on 2024-02-01."""
    stamps = pd.date_range("2024-01-30 00:00", "2024-02-02 23:00", freq="h")
    by_clock = refit_cutoffs(stamps, "monthly")
    assert [str(stamps[c]) for c in by_clock] == ["2024-02-01 00:00:00"]
    by_session = refit_cutoffs(stamps, "monthly", session_boundary_time="18:00")
    assert [str(stamps[c]) for c in by_session] == ["2024-02-01 18:00:00"]
    aware = stamps.tz_localize("America/New_York")
    assert [str(aware[c]) for c in refit_cutoffs(aware, "monthly", session_boundary_time="18:00")] == [
        "2024-02-01 18:00:00-05:00"]


@pytest.mark.parametrize("retrain", ["fortnightly", "", 0, -5, 2.5, True, None, float("nan")])
def test_retrain_must_be_a_period_word_or_a_positive_whole_number(retrain):
    with pytest.raises(ValueError, match="retrain must be Daily, Weekly, Monthly, Quarterly, Yearly or a positive "
                                         "whole number of bars"):
        refit_cutoffs(pd.bdate_range("2024-01-01", periods=30), retrain)


# --- which rows a fit trains on and predicts -------------------------------------------------------------------------


def test_fit_i_predicts_the_rows_after_its_cutoff_up_to_the_next_one(spy):
    features, y, member, dates = _grid()
    out = walk_forward(features, Labels(y=y, k=3), member, dates, _settings("FwdRet(2)", retrain=20, window=60,
                                                                            min_history=40), model="ridge", seed=1)
    assert set(out) == set(KEYS)
    cutoffs, fit_of, pred = out["cutoffs"], out["fit_of"], out["pred"]
    assert cutoffs.tolist() == list(range(40, 300, 20))
    assert (fit_of[:41] == -1).all() and np.isnan(pred[:41]).all()
    assert out["first_forecast_row"] == 41
    for i, c in enumerate(cutoffs):
        assert fit_of[c] == i - 1 and fit_of[c + 1] == i   # fit i predicts rows c_i + 1 to c_{i+1}
    rows = np.arange(41, 300)
    # Each row's forecast came from the fit of its own cutoff, whose newest training row is the cutoff minus k.
    np.testing.assert_array_equal(pred[rows], np.repeat((cutoffs[fit_of[rows]] - 3)[:, None], 6, axis=1))
    assert out["rows_per_fit"] == [len(call.y) for call in spy.calls]
    assert out["baseline_ridge"] is None and out["row_cap_applied"] is False
    assert pred.dtype == np.float64 and pred.shape == y.shape and out["baseline_feature"].shape == y.shape


def test_training_rows_are_complete_by_the_cutoff_and_inside_the_window(spy):
    features, y, member, dates = _grid()
    member[::7, 2] = False
    y[5::11, 4] = np.nan
    window, k = 50, 4
    out = walk_forward(features, Labels(y=y, k=k), member, dates,
                       _settings("FwdRet(3)", retrain="monthly", window=window, min_history=30), model="ridge", seed=1)
    assert len(spy.calls) == len(out["cutoffs"]) > 5
    for c, call in zip(out["cutoffs"], spy.calls):
        rows, syms = _cells(call)
        assert rows.max() + k <= c and rows.min() == max(0, c - window + 1)
        expected = {(t, j) for t in range(max(0, c - window + 1), c - k + 1) for j in range(6)
                    if member[t, j] and np.isfinite(y[t, j])}
        assert set(zip(rows.tolist(), syms.tolist())) == expected


def test_each_date_has_equal_total_weight_and_weights_average_one(spy):
    features, y, member, dates = _grid(seed=8)
    rng = np.random.default_rng(1)
    member &= rng.random(member.shape) > 0.3
    features["sym"][rng.random(member.shape) < 0.2] = np.nan     # a missing feature drops the cell for ridge
    walk_forward(features, Labels(y=y, k=2), member, dates, _settings("FwdRet(1)", retrain=40, window=80,
                                                                      min_history=60), model="ridge", seed=1)
    for call in spy.calls:
        rows = call.X[:, 0].astype(int)
        assert np.isfinite(call.X).all()
        np.testing.assert_allclose(call.w.mean(), 1.0, rtol=1e-12)
        per_date = np.bincount(rows, weights=call.w)[np.unique(rows)]
        np.testing.assert_allclose(per_date, per_date[0], rtol=1e-12)
        assert len(np.unique(np.bincount(rows)[np.unique(rows)])) > 1   # the dates really hold different counts


def test_regression_labels_are_clipped_per_date_and_yes_no_labels_are_not(spy):
    features, y, member, dates = _grid(symbols=12, seed=9)
    y[::3, 0] = 5.0                                               # an outlier on every third date
    member[:, 11] = False                                         # a non-member's label does not move the limits
    y[:, 11] = 100.0
    walk_forward(features, Labels(y=y, k=2), member, dates, _settings("FwdRet(1)", retrain=60, window=100,
                                                                      min_history=60), model="ridge", seed=1)
    lo, hi = _date_limits(np.where(member, y, np.nan))
    for call in spy.calls:
        rows, syms = _cells(call)
        np.testing.assert_allclose(call.y, np.clip(y[rows, syms], lo[rows], hi[rows]), rtol=1e-12)
        assert call.y.max() < 5.0

    spy.calls.clear()
    yes_no = (y > 0).astype(np.float64)
    walk_forward(features, Labels(y=yes_no, k=2), member, dates, _settings("FwdRet(1) > 0", retrain=60, window=100,
                                                                           min_history=60), model="logistic", seed=1)
    assert spy.calls and all(set(np.unique(call.y)) == {0.0, 1.0} and call.binary for call in spy.calls)


def test_fwdvol_fits_the_log_and_forecasts_stay_above_the_floor(spy):
    panel = lf.walk(seed=4, days=300, symbols=6)
    lab = _labels(panel, "FwdVol(10)")
    lab.y[40, 2] = 0.0                                           # flat prices: a zero label is floored before the log
    features, _, _, _ = _grid(days=300, symbols=6)
    out = walk_forward(features, lab, panel.member, panel.dates, _settings("FwdVol(10)", retrain=50, window=120,
                                                                           min_history=100), model="ridge", seed=1)
    z = np.log(np.maximum(lab.y, VOL_FLOOR))
    lo, hi = _date_limits(z)
    for call in spy.calls:
        rows, syms = _cells(call)
        np.testing.assert_allclose(call.y, np.clip(z[rows, syms], lo[rows], hi[rows]), rtol=1e-12)
    # The spy forecasts its newest training row (a number above 1) on the log scale; the output is its exp.
    rows = np.flatnonzero(out["fit_of"] >= 0)
    np.testing.assert_allclose(out["pred"][rows], np.exp(out["cutoffs"][out["fit_of"][rows]] - 10)[:, None]
                               * np.ones((1, 6)))
    # The baseline is the trailing realized volatility: the label of the row k bars back, complete on this bar.
    expected = np.maximum(lab.y[rows - 10], VOL_FLOOR)
    np.testing.assert_array_equal(out["baseline_feature"][rows], expected)
    assert np.isnan(out["baseline_feature"][out["fit_of"] < 0]).all()


def test_fwdvol_forecasts_are_positive_and_rank_the_volatility_levels():
    panel = lf.walk(seed=6, days=500, symbols=20)
    log_ret = np.full(panel.C.shape, np.nan)
    log_ret[1:] = np.log(panel.C[1:] / panel.C[:-1])
    trailing = pd.DataFrame(log_ret).rolling(20).std().to_numpy()
    features = {"vol": trailing, "bar": panel.feature}
    out, lab = _run(panel, "FwdVol(10)", features=features)
    pred = out["pred"]
    assert (pred[np.isfinite(pred)] >= VOL_FLOOR).all() and np.isfinite(pred[out["fit_of"] >= 0]).any()
    assert _date_rank_ic(pred, lab.y, _scored(out, lab.k)).mean() > 0.3


# --- the look-ahead property -----------------------------------------------------------------------------------------


def _never_arrives(panel: lf.Panel) -> lf.Panel:
    return lf.late_symbol(panel, -1, len(panel.dates))


LOOK_AHEAD = {
    "prices after T change": (lambda p: lf.future_changed(p, T), lambda p: p),
    "an open after T goes missing": (lambda p: lf.missing_open(p, 2, T + 2), lambda p: p),
    "a late peer arrives after T": (lambda p: lf.late_symbol(p, -1, T + 5), _never_arrives),
    "a halt resumes after T": (lambda p: lf.halt_then_resume(p, 3, T - 4, T + 6), None),
    "a delisting is dated after T": (lambda p: lf.dated_delisting(p, 4, T + 3), lambda p: p),
    "a delisting is dated on T": (lambda p: lf.dated_delisting(p, 4, T), None),
}


@pytest.mark.parametrize("target", ["FwdRet(5)", "#PercentRank FwdRet(3)", "FwdRet(4, Close)"])
@pytest.mark.parametrize("case", list(LOOK_AHEAD))
def test_forecasts_up_to_T_never_see_later_data(case, target):
    change, reference = LOOK_AHEAD[case]
    base = lf.planted_edge(seed=11, days=520, symbols=8)
    changed = change(base)
    schedule = {"retrain": 21, "min_history": 126}     # a cutoff on T - 1, so a fit's first forecast is on T
    full, _ = _run(changed, target, **schedule)
    cut, _ = _run(changed.cut(T + 1), target, **schedule)
    rows = slice(0, T + 1)
    assert T - 1 in full["cutoffs"] and np.isfinite(full["pred"][rows]).sum() > 500
    for key in ("pred", "baseline_feature"):
        np.testing.assert_array_equal(full[key][rows], cut[key][rows], err_msg=key)
    np.testing.assert_array_equal(full["fit_of"][rows], cut["fit_of"][rows])
    if reference is not None:
        before, _ = _run(reference(base), target, **schedule)
        for key in ("pred", "baseline_feature"):
            np.testing.assert_array_equal(full[key][rows], before[key][rows], err_msg=key)


def _intraday_delisting(later_print: bool) -> lf.Panel:
    """Seven hourly bars a day for 40 days. Symbol 4 is delisted on day 31 (rows 210 to 216): bars at 09:00 and 10:00,
    none at 11:00 and 12:00, and with ``later_print`` one more bar at 13:00; no bars after that."""
    base = lf.planted_edge(seed=11, days=7 * 40, symbols=8)
    hours = pd.DatetimeIndex([day + pd.Timedelta(hours=9 + hour) for day in pd.bdate_range("2024-01-02", periods=40)
                              for hour in range(7)])
    panel = lf.dated_delisting(replace(base, dates=hours), 4, 210 + (4 if later_print else 1))
    return lf.halt_then_resume(panel, 4, 212, 214) if later_print else panel


@pytest.mark.parametrize("later_print", [False, True])
@pytest.mark.parametrize("target", ["FwdRet(1)", "#PercentRank FwdRet(1)", "FwdRet(2, Close)"])
def test_a_later_print_on_an_intraday_delisting_day_does_not_change_an_earlier_fit(target, later_print):
    panel = _intraday_delisting(later_print)
    schedule = {"retrain": 1, "window": 1000, "min_history": 100}     # a fit on every bar
    full, _ = _run(panel, target, **schedule)
    for stop in range(211, 225):
        cut, _ = _run(panel.cut(stop), target, **schedule)
        for key in ("pred", "baseline_feature"):
            np.testing.assert_array_equal(full[key][:stop], cut[key][:stop], err_msg=f"{key}, data to row {stop - 1}")


# --- skill, baselines and learners -----------------------------------------------------------------------------------


def test_a_planted_edge_is_found_and_no_edge_stays_within_noise():
    found, lab = _run(lf.planted_edge(seed=3, days=700, symbols=30), window=250, min_history=250)
    ic = _date_rank_ic(found["pred"], lab.y, _scored(found, lab.k))
    se = ic.std(ddof=1) / np.sqrt(len(ic) / lab.k)     # the horizons overlap, so about len / k independent dates
    assert len(ic) > 300 and ic.mean() > 0.1 and ic.mean() / se > 4

    none, lab = _run(lf.no_edge(seed=3, days=700, symbols=30), window=250, min_history=250)
    ic = _date_rank_ic(none["pred"], lab.y, _scored(none, lab.k))
    se = ic.std(ddof=1) / np.sqrt(len(ic) / lab.k)
    assert abs(ic.mean()) < 3 * se


def test_the_feature_baseline_takes_the_best_feature_and_its_sign_from_training_dates():
    panel = lf.planted_edge(seed=3, days=600, symbols=20)
    noise = np.random.default_rng(0).normal(size=panel.C.shape)
    out, _ = _run(panel, features={"noise": noise, "flipped": -panel.feature})
    rows = np.flatnonzero(out["fit_of"] >= 0)
    # The flipped planted feature predicts negatively, so the baseline flips it back.
    np.testing.assert_array_equal(out["baseline_feature"][rows], panel.feature[rows])
    assert np.isnan(out["baseline_feature"][out["fit_of"] < 0]).all()


def test_the_feature_baseline_works_on_a_narrow_panel():
    """With fewer than 5 symbols no date has a rank correlation, so the pick uses all training cells together."""
    panel = lf.planted_edge(seed=3, days=600, symbols=2)
    noise = np.random.default_rng(0).normal(size=panel.C.shape)
    out, _ = _run(panel, features={"noise": noise, "planted": panel.feature})
    rows = np.flatnonzero(out["fit_of"] >= 0)
    np.testing.assert_array_equal(out["baseline_feature"][rows], panel.feature[rows])


def test_a_yes_no_target_gives_probabilities():
    panel = lf.planted_edge(seed=3, days=600, symbols=20)
    out, lab = _run(panel, "FwdRet(5) > 0", model="logistic")
    pred = out["pred"][np.isfinite(out["pred"])]
    assert pred.size > 1000 and ((pred > 0) & (pred < 1)).all()
    assert out["baseline_ridge"] is None
    assert _date_rank_ic(out["pred"], lab.y, _scored(out, lab.k)).mean() > 0.05


def test_pool_symbol_fits_one_model_per_symbol():
    rng = np.random.default_rng(2)
    days, width = 300, 6
    x = rng.normal(size=(days, width))
    sign = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    y = sign * x + rng.normal(0.0, 0.5, (days, width))
    dates = pd.bdate_range("2020-01-01", periods=days)
    member = np.ones((days, width), dtype=bool)
    settings = _settings("FwdRet(1)", retrain=20, window=100, min_history=60)

    def run(pool: str) -> dict:
        out = walk_forward({"x": x}, Labels(y=y, k=2), member, dates, {**settings, "pool": pool}, model="ridge",
                           seed=1)
        assert out["rows_per_fit"][0] == (60 - 2 + 1) * width
        return out

    def by_fit(out: dict) -> list[float]:
        """Correlation of forecasts and x over all symbols of one fit: 1 or -1 when one line serves them all."""
        return [abs(np.corrcoef(out["pred"][out["fit_of"] == i].ravel(), x[out["fit_of"] == i].ravel())[0, 1])
                for i in range(len(out["cutoffs"]))]

    by_symbol = run("symbol")
    rows = np.flatnonzero(by_symbol["fit_of"] >= 0)
    slopes = np.array([np.corrcoef(by_symbol["pred"][rows, j], x[rows, j])[0, 1] for j in range(width)])
    assert (slopes[:3] > 0.99).all() and (slopes[3:] < -0.99).all()
    assert max(by_fit(by_symbol)) < 0.5
    np.testing.assert_allclose(by_fit(run("all")), 1.0, rtol=1e-9)   # one model: one line for every symbol


def test_settings_from_the_spec_module_and_resolved_defaults_run():
    spec = Learn("FwdRet(5)", [lf.FEATURE, "ROC(C, 5)"], alias="Pred", model="ridge", window=250)
    settings = resolve_settings(spec, intraday=False, trading_days_per_year=252, bars_per_session=1)
    panel = lf.planted_edge(seed=3, days=400, symbols=8)
    lab = _labels(panel, settings["target"])
    out = walk_forward(_features(panel), lab, panel.member, panel.dates, settings, model=settings["model"],
                       seed=settings["seed"])
    assert settings["retrain"] == "monthly" and settings["min_history_bars"] == 250
    assert out["cutoffs"][0] >= 250 and out["first_forecast_row"] == out["cutoffs"][0] + 1


def test_too_little_history_gives_no_fit():
    panel = lf.planted_edge(seed=3, days=100, symbols=8)
    out, _ = _run(panel, min_history=200)
    assert out["cutoffs"].size == 0 and (out["fit_of"] == -1).all() and np.isnan(out["pred"]).all()
    assert out["first_forecast_row"] is None and out["rows_per_fit"] == [] and out["row_cap_applied"] is False
    assert np.isnan(out["baseline_feature"]).all() and out["baseline_ridge"] is None


@pytest.mark.parametrize("days, width", [(0, 3), (30, 0), (1, 3)])
@pytest.mark.parametrize("pool", ["all", "symbol"])
def test_a_panel_without_rows_or_symbols_gives_empty_results(days, width, pool):
    dates = pd.bdate_range("2020-01-01", periods=days)
    out = walk_forward({"a": np.zeros((days, width), np.float32)}, Labels(y=np.full((days, width), np.nan), k=2),
                       np.ones((days, width), dtype=bool), dates,
                       _settings("FwdRet(1)", retrain=5, window=20, min_history=10, pool=pool), model="ridge", seed=1)
    assert out["pred"].shape == (days, width) and out["first_forecast_row"] is None
    assert set(out["rows_per_fit"]) <= {0} and out["row_cap_applied"] is False


def test_a_panel_shorter_than_the_volatility_horizon():
    panel = lf.walk(seed=2, days=15, symbols=6)
    out, _ = _run(panel, "FwdVol(20)", retrain=5, window=10, min_history=5)
    assert len(out["cutoffs"]) == 2 and np.isnan(out["pred"]).all() and np.isnan(out["baseline_feature"]).all()


def test_a_fit_without_training_rows_forecasts_nothing():
    panel = lf.planted_edge(seed=3, days=300, symbols=8)
    late = np.full(panel.C.shape, np.nan)
    late[200:] = panel.feature[200:]                     # a long warm-up: early fits have no complete feature rows
    out, _ = _run(panel, features={"late": late}, retrain=20, window=60, min_history=100)
    assert out["rows_per_fit"][0] == 0 and out["rows_per_fit"][-1] > 0
    assert np.isnan(out["pred"][: out["cutoffs"][0] + 1]).all()
    assert out["first_forecast_row"] > out["cutoffs"][0] + 1 and np.isfinite(out["pred"][-1]).any()


def test_the_learner_must_suit_the_target_and_trees_need_lightgbm(monkeypatch):
    panel = lf.planted_edge(seed=3, days=300, symbols=8)
    with pytest.raises(ValueError, match="model = ridge predicts numbers; a yes/no target needs model = logistic"):
        _run(panel, "FwdRet(5) > 0", model="ridge")
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    with pytest.raises(ValueError) as refused:
        _run(panel, "FwdRet(5)", model="trees")
    assert str(refused.value) == "model = trees needs LightGBM: pip install 'photontest[ml]', or set model = ridge"


def test_inputs_must_share_one_shape_and_labels_must_match_the_target():
    features, y, member, dates = _grid(days=60, symbols=4)
    settings = _settings("FwdRet(2)", retrain=10, window=30, min_history=20)
    with pytest.raises(ValueError, match="feature 'row' has shape"):
        walk_forward({**features, "row": features["row"][:, :3]}, Labels(y=y, k=3), member, dates, settings,
                     model="ridge", seed=1)
    with pytest.raises(ValueError, match="member"):
        walk_forward(features, Labels(y=y, k=3), member[:, :3], dates, settings, model="ridge", seed=1)
    with pytest.raises(ValueError, match="dates"):
        walk_forward(features, Labels(y=y, k=3), member, dates[:50], settings, model="ridge", seed=1)
    with pytest.raises(ValueError, match="complete 4 bars"):
        walk_forward(features, Labels(y=y, k=4), member, dates, settings, model="ridge", seed=1)
    with pytest.raises(ValueError, match="at least one feature"):
        walk_forward({}, Labels(y=y, k=3), member, dates, settings, model="ridge", seed=1)
    with pytest.raises(ValueError, match="pool must be all or symbol"):
        walk_forward(features, Labels(y=y, k=3), member, dates, {**settings, "pool": "sector"}, model="ridge",
                     seed=1)


# --- the row cap -----------------------------------------------------------------------------------------------------


def test_the_row_cap_samples_every_date_and_repeats(monkeypatch, spy):
    features, y, member, dates = _grid(days=300, symbols=12, seed=3)
    member &= np.random.default_rng(6).random(member.shape) > 0.4     # dates hold different numbers of cells
    settings = _settings("FwdRet(1)", retrain=40, window=150, min_history=120)

    def run(seed: int = 1):
        spy.calls.clear()
        out = walk_forward(features, Labels(y=y, k=2), member, dates, settings, model="ridge", seed=seed)
        return out, [(call.X.copy(), call.w.copy()) for call in spy.calls]

    full, full_calls = run()
    assert full["row_cap_applied"] is False
    monkeypatch.setattr(fit_module, "ROW_CAP", 500)
    capped, calls = run()
    assert capped["row_cap_applied"] is True
    again, calls_again = run()
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(calls, calls_again))
    np.testing.assert_array_equal(capped["pred"], again["pred"])
    _, other_seed = run(seed=2)
    assert not np.array_equal(calls[0][0], other_seed[0][0])
    for (X, w), (X_full, _), used in zip(calls, full_calls, capped["rows_per_fit"]):
        rows = X[:, 0].astype(int)
        assert used == len(rows) <= 500 + len(np.unique(rows)) and len(rows) < len(X_full)
        dates_full, count_full = np.unique(X_full[:, 0].astype(int), return_counts=True)
        dates_kept, count_kept = np.unique(rows, return_counts=True)
        assert np.array_equal(dates_kept, dates_full)                      # every training date keeps cells
        share = 500 / len(X_full)                                          # the same share of each date
        np.testing.assert_array_equal(count_kept, np.maximum(1, np.rint(count_full * share)))
        per_date = np.bincount(rows, weights=w)[np.unique(rows)]
        np.testing.assert_allclose(per_date, per_date[0], rtol=1e-12)


# --- worker count ----------------------------------------------------------------------------------------------------


def _with_workers(workers: int, **kwargs) -> dict:
    panel = lf.planted_edge(seed=5, days=420, symbols=12)
    sparse = _momentum(panel.C)
    sparse[np.random.default_rng(4).random(sparse.shape) < 0.3] = np.nan
    with use_scheduler(SetupScheduler(workers)):
        out, _ = _run(panel, features={"bar": panel.feature, "sparse": sparse}, **kwargs)
    out["sparse"] = sparse
    return out


@pytest.mark.parametrize("target, model", [("FwdRet(5)", "ridge"), ("FwdRet(5) > 0", "logistic")])
def test_one_and_four_setup_workers_give_identical_forecasts(target, model):
    one = _with_workers(1, target=target, model=model, retrain=20)
    four = _with_workers(4, target=target, model=model, retrain=20)
    assert len(one["cutoffs"]) > 8
    for key in ("pred", "baseline_feature", "cutoffs", "fit_of"):
        np.testing.assert_array_equal(one[key], four[key], err_msg=key)
    assert one["rows_per_fit"] == four["rows_per_fit"]
    rows = np.flatnonzero(one["fit_of"] >= 0)
    # A linear learner needs every feature: no forecast where one is missing.
    assert np.array_equal(np.isfinite(one["pred"][rows]), np.isfinite(one["sparse"][rows]))


@pytest.mark.parametrize("target", ["FwdRet(5)", "FwdRet(5) > 0"])
def test_trees_on_one_and_four_workers_match_and_carry_a_linear_baseline(target):
    pytest.importorskip("lightgbm")
    one = _with_workers(1, target=target, model="trees", retrain="quarterly")
    four = _with_workers(4, target=target, model="trees", retrain="quarterly")
    for key in ("pred", "baseline_feature", "baseline_ridge"):
        np.testing.assert_array_equal(one[key], four[key], err_msg=key)
    rows = np.flatnonzero(one["fit_of"] >= 0)
    assert np.isfinite(one["pred"][rows]).all()          # trees route a missing feature themselves
    linear = one["baseline_ridge"][rows]                  # ridge, or logistic for yes/no: every feature needed
    assert np.array_equal(np.isfinite(linear), np.isfinite(one["sparse"][rows]))
    if target.endswith("> 0"):
        for values in (one["pred"][rows], linear[np.isfinite(linear)]):
            assert ((values > 0) & (values < 1)).all()


@pytest.mark.parametrize("model, target", [("ridge", "FwdRet(5)"), ("logistic", "FwdRet(5) > 0"),
                                           ("trees", "FwdRet(5)")])
def test_linear_fits_run_one_at_a_time_and_only_trees_fits_run_as_parallel_tasks(monkeypatch, model, target):
    """NumPy's BLAS may use several cores inside each ridge or logistic fit, so those fits (and the linear baseline
    of trees) run one at a time in the calling thread; trees fits use one thread each and run as setup tasks."""
    if model == "trees":
        pytest.importorskip("lightgbm")
    real, seen = learners.fit, []

    def fit(name, *args, **kwargs):
        seen.append((name, threading.current_thread() is threading.main_thread()))
        return real(name, *args, **kwargs)

    monkeypatch.setattr(learners, "fit", fit)
    _with_workers(4, target=target, model=model, retrain="quarterly")
    linear = {main for name, main in seen if name != "trees"}
    assert linear == {True}
    assert {main for name, main in seen if name == "trees"} == ({False} if model == "trees" else set())


def test_trees_find_the_planted_edge():
    pytest.importorskip("lightgbm")
    out, lab = _run(lf.planted_edge(seed=3, days=600, symbols=30), model="trees", retrain="quarterly",
                    min_history=250)
    ic = _date_rank_ic(out["pred"], lab.y, _scored(out, lab.k))
    assert ic.mean() > 0.08
    ridge_ic = _date_rank_ic(out["baseline_ridge"], lab.y, _scored(out, lab.k))
    assert ridge_ic.mean() > 0.08


@pytest.mark.parametrize("width", [8, 3])  # 3 symbols: the pooled fallback for narrow panels
def test_the_feature_baseline_is_picked_from_training_dates_only(width):
    """Feature A predicts the label before day 200 and feature B after it, over more days. A fit whose
    cutoff is before the switch has only seen A at work, so its baseline must be A; a pick that read later
    dates would choose B."""
    rng = np.random.default_rng(5)
    days, switch = 600, 200
    a, b = rng.normal(size=(days, width)), rng.normal(size=(days, width))
    y = np.where(np.arange(days)[:, None] < switch, a, b) + rng.normal(0.0, 0.3, (days, width))
    dates = pd.bdate_range("2020-01-01", periods=days)
    member = np.ones((days, width), dtype=bool)
    settings = _settings("FwdRet(1)", retrain=20, window=2000, min_history=60)
    out = walk_forward({"a": a, "b": b}, Labels(y=y, k=2), member, dates, settings, model="ridge", seed=1)
    early = [i for i, c in enumerate(out["cutoffs"]) if c + 2 < switch]
    rows = np.flatnonzero(np.isin(out["fit_of"], early))
    assert rows.size > 0
    np.testing.assert_array_equal(out["baseline_feature"][rows], a[rows])
    late_rows = np.flatnonzero(out["fit_of"] == len(out["cutoffs"]) - 1)
    np.testing.assert_array_equal(out["baseline_feature"][late_rows], b[late_rows])


# --- the fit store ---------------------------------------------------------------------------------------------------


class _Count:
    """Counts real learner fits by learner name (the fits still happen)."""

    def __init__(self, monkeypatch) -> None:
        self.names: list[str] = []
        real = learners.fit

        def fit(name, *args, **kwargs):
            self.names.append(name)
            return real(name, *args, **kwargs)

        monkeypatch.setattr(learners, "fit", fit)

    def take(self) -> list[str]:
        names, self.names = self.names, []
        return names


@pytest.fixture
def count(monkeypatch) -> _Count:
    return _Count(monkeypatch)


def _same(a: dict, b: dict) -> None:
    assert set(a) == set(b) == set(KEYS)
    for key in ("pred", "baseline_feature", "cutoffs", "fit_of"):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    if a["baseline_ridge"] is None:
        assert b["baseline_ridge"] is None
    else:
        np.testing.assert_array_equal(a["baseline_ridge"], b["baseline_ridge"], err_msg="baseline_ridge")
    for key in ("first_forecast_row", "rows_per_fit", "row_cap_applied"):
        assert a[key] == b[key], key


def _stored() -> list:
    return sorted(store.store_dir().glob("*.json.gz"))


STORE_CASES = [  # model, target, pool, row cap
    ("ridge", "FwdRet(5)", "all", None),
    ("ridge", "FwdRet(5)", "all", 600),
    ("logistic", "FwdRet(5) > 0", "all", None),
    ("ridge", "#PercentRank FwdRet(3)", "symbol", None),
    ("trees", "FwdRet(5)", "all", None),
    ("trees", "FwdRet(5) > 0", "all", 600),
    ("trees", "FwdRet(5)", "symbol", None),
]


@pytest.mark.parametrize("model, target, pool, cap", STORE_CASES)
def test_cold_warm_and_after_clean_runs_are_bit_identical(monkeypatch, count, model, target, pool, cap):
    if model == "trees":
        pytest.importorskip("lightgbm")
    if cap is not None:
        monkeypatch.setattr(fit_module, "ROW_CAP", cap)
    panel = lf.planted_edge(seed=7, days=420, symbols=10)
    sparse = _momentum(panel.C)
    sparse[np.random.default_rng(3).random(sparse.shape) < 0.2] = np.nan
    features = {"bar": panel.feature, "sparse": sparse}
    schedule = {"retrain": 40, "window": 150, "min_history": 150, "pool": pool}

    cold, _ = _run(panel, target, model=model, features=features, **schedule)
    fits = count.take()
    refits = len(cold["cutoffs"])
    assert refits > 4 and len(fits) == refits * (2 if model == "trees" else 1) * (10 if pool == "symbol" else 1)
    assert len(_stored()) == refits * (2 if model == "trees" else 1)     # one file per refit and learner
    assert cold["row_cap_applied"] is (cap is not None)

    warm, _ = _run(panel, target, model=model, features=features, **schedule)
    assert count.take() == []
    _same(cold, warm)

    files = len(_stored())
    assert store.clean()[0] == files and _stored() == []
    again, _ = _run(panel, target, model=model, features=features, **schedule)
    assert sorted(count.take()) == sorted(fits)
    _same(cold, again)


@pytest.mark.parametrize("model, learners_per_refit", [("ridge", 1), ("trees", 2)])
def test_one_added_bar_refits_only_the_new_cutoff(count, model, learners_per_refit):
    if model == "trees":
        pytest.importorskip("lightgbm")
    panel = lf.planted_edge(seed=9, days=400, symbols=8)
    schedule = {"retrain": 20, "window": 120, "min_history": 120}
    _run(panel.cut(380), model=model, **schedule)
    assert len(count.take()) == 13 * learners_per_refit                  # cutoffs 120, 140, ..., 360
    out, _ = _run(panel.cut(381), model=model, **schedule)              # row 380 is a new cutoff
    assert out["cutoffs"][-1] == 380 and len(count.take()) == learners_per_refit
    _run(panel.cut(382), model=model, **schedule)                       # row 381 is not
    assert count.take() == []
    store.clean()
    cold, _ = _run(panel.cut(381), model=model, **schedule)
    _same(out, cold)


def _rows_that_differ(*pairs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    differ = np.zeros(len(pairs[0][0]), dtype=bool)
    for a, b in pairs:
        differ |= ~((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)
    return np.flatnonzero(differ)


@pytest.mark.parametrize("target", ["FwdRet(5)", "FwdRet(4, Close)"])
def test_one_changed_price_refits_only_the_windows_that_contain_it(count, target):
    panel = lf.planted_edge(seed=4, days=400, symbols=8)
    C = panel.C.copy()
    C[250, 3] *= 1.03
    changed = replace(panel, C=C)
    schedule = {"retrain": 20, "window": 60, "min_history": 100}
    base, base_labels = _run(panel, target, **schedule)
    count.take()
    out, changed_labels = _run(changed, target, **schedule)
    refits = len(count.take())

    a, b = _features(panel), _features(changed)
    differ = _rows_that_differ(*((a[key], b[key]) for key in a), (base_labels.y, changed_labels.y))
    assert differ.size and differ.min() >= 245
    k = base_labels.k
    windows = [i for i, c in enumerate(out["cutoffs"])
               if ((differ >= max(0, c - 60 + 1)) & (differ <= c - k)).any()]
    assert 0 < refits == len(windows) < len(out["cutoffs"])
    np.testing.assert_array_equal(out["pred"][: differ.min()], base["pred"][: differ.min()])
    store.clean()
    cold, _ = _run(changed, target, **schedule)
    _same(out, cold)


def _from(panel: lf.Panel, first: int) -> lf.Panel:
    """The panel from row ``first`` on, as a run whose data starts there."""
    return replace(panel, dates=panel.dates[first:],
                   **{key: getattr(panel, key)[first:].copy() for key in ("O", "H", "L", "C", "V")})


def test_a_run_that_starts_earlier_reuses_the_fits_of_a_later_start(monkeypatch, count, tmp_path):
    monkeypatch.setattr(fit_module, "ROW_CAP", 400)                    # the sample is seeded by the cutoff date
    panel = lf.planted_edge(seed=12, days=600, symbols=8)
    late = _from(panel, 100)

    def run(p: lf.Panel) -> dict:
        features = {"bar": p.feature, "range": p.H / p.L - 1.0}       # row-local features: no warm-up
        out, _ = _run(p, features=features, retrain="monthly", window=120, min_history=120)
        return out

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    late_cold, full_cold = run(late), run(panel)
    assert late_cold["row_cap_applied"] and full_cold["row_cap_applied"]
    rows = np.flatnonzero(late_cold["fit_of"] >= 0)
    assert rows.size > 300
    np.testing.assert_array_equal(late_cold["pred"][rows], full_cold["pred"][rows + 100])
    count.take()

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    run(late)
    assert len(count.take()) == len(late_cold["cutoffs"])
    full = run(panel)
    assert len(count.take()) == len(full_cold["cutoffs"]) - len(late_cold["cutoffs"]) > 0
    _same(full, full_cold)


def test_with_the_store_off_every_run_refits_and_nothing_is_read_or_written(monkeypatch, count):
    panel = lf.planted_edge(seed=2, days=400, symbols=8)
    on, _ = _run(panel, retrain=20)
    fits, folder = len(count.take()), store.store_dir()
    files = sorted(folder.iterdir())
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    first, _ = _run(panel, retrain=20)
    second, _ = _run(panel, retrain=20)
    assert fits > 5 and len(count.take()) == 2 * fits
    _same(on, first)
    _same(on, second)
    assert store.store_dir() is None and sorted(folder.iterdir()) == files


def test_a_new_learner_setting_or_seed_is_a_new_fit(monkeypatch, count):
    panel = lf.planted_edge(seed=2, days=300, symbols=8)
    _run(panel, retrain=40)
    fits = len(count.take())
    _run(panel, retrain=40, seed=2)
    assert len(count.take()) == fits
    monkeypatch.setattr(learners, "RIDGE_L2", learners.RIDGE_L2 * 2)
    _run(panel, retrain=40)
    assert len(count.take()) == fits
    monkeypatch.setattr(fit_module, "FIT_REVISION", fit_module.FIT_REVISION + 1)
    _run(panel, retrain=40)
    assert len(count.take()) == fits
    _run(panel, retrain=40)
    assert count.take() == []


# --- the label shift -------------------------------------------------------------------------------------------------


def test_label_shift_trains_on_labels_s_bars_later_with_a_longer_horizon(spy):
    features, y, member, dates = _grid(days=300, symbols=6, seed=4)
    settings = _settings("FwdRet(2)", retrain=20, window=80, min_history=60)
    plain = walk_forward(features, Labels(y=y, k=3), member, dates, settings, model="ridge", seed=1)
    plain_calls = list(spy.calls)
    spy.calls.clear()
    again = walk_forward(features, Labels(y=y, k=3), member, dates, {**settings, "label_shift": 0}, model="ridge",
                         seed=1)
    _same(plain, again)
    assert all(np.array_equal(a.y, b.y) for a, b in zip(plain_calls, spy.calls))

    spy.calls.clear()
    s = 10
    shifted = walk_forward(features, Labels(y=y, k=3), member, dates, {**settings, "label_shift": s},
                           model="ridge", seed=1)
    moved = fit_module.shift_labels(Labels(y=y, k=3), s)
    assert moved.k == 3 + s and np.isnan(moved.y[-s:]).all()
    np.testing.assert_array_equal(moved.y[:-s], y[s:])
    lo, hi = _date_limits(moved.y)
    for c, call in zip(shifted["cutoffs"], spy.calls):
        rows, syms = _cells(call)
        assert rows.max() + 3 + s <= c
        np.testing.assert_allclose(call.y, np.clip(y[rows + s, syms], lo[rows], hi[rows]), rtol=1e-12)
    np.testing.assert_array_equal(shifted["cutoffs"], plain["cutoffs"])


@pytest.mark.parametrize("shift", [-1, 2.5, "x"])
def test_label_shift_must_be_a_whole_number_of_bars_from_zero(shift):
    features, y, member, dates = _grid(days=60, symbols=4)
    with pytest.raises(ValueError, match="label_shift"):
        walk_forward(features, Labels(y=y, k=3), member, dates,
                     {**_settings("FwdRet(2)", retrain=10, window=30, min_history=20), "label_shift": shift},
                     model="ridge", seed=1)


def test_a_store_that_cannot_be_written_warns_and_the_run_goes_on(monkeypatch, tmp_path):
    from photontest.learn import store

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))

    def fail(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(store, "save", fail)
    panel = lf.planted_edge(seed=3, days=400, symbols=8)
    with pytest.warns(UserWarning, match="could not save a fit"):
        out, _ = _run(panel)
    assert np.isfinite(out["pred"]).any()


# --- a damaged entry and an unusable store never change forecasts or stop a run ------------------------------------


def _rewrite_all(change) -> None:
    import gzip
    import json

    for path in _stored():
        doc = json.loads(gzip.decompress(path.read_bytes()))
        change(doc)
        path.write_bytes(gzip.compress(json.dumps(doc).encode()))


def _models_dropped(doc):
    doc["models"] = []


def _meta_emptied(doc):
    doc["meta"] = {}


def _used_off_by_one(doc):
    doc["meta"]["used"] += 1


def _capped_text(doc):
    doc["meta"]["capped"] = "no"


def _one_feature_more(doc):
    for entry in doc["models"]:
        for name in ("mean", "scale", "coef"):
            entry[name] = entry[name] + [0.0]


def _symbols_dropped(doc):
    del doc["meta"]["symbols"]


def _symbol_out_of_range(doc):
    doc["meta"]["symbols"][-1] = 99


def _other_learner(doc):
    for entry in doc["models"]:
        entry["model"], entry["binary"] = "logistic", True


DAMAGE = [  # model, pool, change
    ("ridge", "all", _models_dropped),
    ("ridge", "all", _meta_emptied),
    ("ridge", "all", _used_off_by_one),
    ("ridge", "all", _capped_text),
    ("ridge", "all", _one_feature_more),
    ("ridge", "all", _other_learner),
    ("ridge", "symbol", _symbols_dropped),
    ("ridge", "symbol", _symbol_out_of_range),
    ("ridge", "symbol", _models_dropped),
    ("trees", "all", _models_dropped),
]


@pytest.mark.parametrize("model, pool, change", DAMAGE, ids=lambda v: getattr(v, "__name__", str(v)))
def test_a_damaged_entry_under_its_own_key_is_refitted(count, model, pool, change):
    if model == "trees":
        pytest.importorskip("lightgbm")
    panel = lf.planted_edge(seed=5, days=360, symbols=8)
    schedule = {"retrain": 40, "window": 150, "min_history": 150, "pool": pool}
    cold, _ = _run(panel, model=model, **schedule)
    fits = sorted(count.take())
    _rewrite_all(change)
    warm, _ = _run(panel, model=model, **schedule)
    assert sorted(count.take()) == fits                 # every damaged entry is a miss and is fitted again
    _same(cold, warm)
    _run(panel, model=model, **schedule)
    assert count.take() == []                           # and written again whole


def _store_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "the run goes on" in str(w.message)]


def _run_recording(panel, **settings):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, _ = _run(panel, **settings)
    return out, _store_warnings(caught)


def test_a_store_path_that_is_a_file_warns_once_and_the_run_goes_on(monkeypatch, tmp_path):
    panel = lf.planted_edge(seed=3, days=400, symbols=8)
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    off, _ = _run(panel)
    path = tmp_path / "not_a_folder"
    path.write_text("x")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(path))
    out, said = _run_recording(panel)
    assert len(said) == 1 and "not_a_folder" in said[0]
    _same(off, out)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_a_read_only_store_over_its_cap_warns_once_and_the_run_goes_on(monkeypatch, tmp_path):
    import stat

    panel = lf.planted_edge(seed=3, days=400, symbols=8)
    folder = tmp_path / "ro"
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(folder))
    cold, _ = _run(panel)
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", "1e-9")
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        out, said = _run_recording(panel)
    finally:
        folder.chmod(stat.S_IRWXU)
    assert len(said) == 1 and "trim" in said[0]
    _same(cold, out)


def test_a_size_cap_with_a_unit_warns_and_the_run_goes_on(monkeypatch):
    panel = lf.planted_edge(seed=3, days=400, symbols=8)
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", "2GB")
    with pytest.warns(UserWarning, match="PHOTONTEST_LEARN_STORE_MAX_GB"):
        out, _ = _run(panel)
    assert np.isfinite(out["pred"]).any() and len(_stored()) == len(out["cutoffs"])


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_one_unreadable_fit_file_is_refitted_and_the_run_goes_on(count):
    panel = lf.planted_edge(seed=3, days=400, symbols=8)
    cold, _ = _run(panel)
    count.take()
    victim = _stored()[0]
    victim.chmod(0)
    out, _ = _run(panel)
    assert len(count.take()) == 1
    _same(cold, out)


def test_store_failures_on_every_refit_give_one_warning(monkeypatch, count):
    panel = lf.planted_edge(seed=3, days=400, symbols=8)

    def fail(*args, **kwargs):
        raise OSError("Input/output error")

    monkeypatch.setattr(store, "load", fail)
    monkeypatch.setattr(store, "save", fail)
    monkeypatch.setattr(store, "evict", fail)
    out, said = _run_recording(panel)
    assert len(out["cutoffs"]) > 5 and len(count.take()) == len(out["cutoffs"])
    assert len(said) == 1 and "Input/output error" in said[0]
