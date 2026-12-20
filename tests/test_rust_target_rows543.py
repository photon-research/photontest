"""543 audit row 46 shapes of target mode (DynamicSizing) on the Rust core, each against Python exactly."""
from __future__ import annotations

import pandas as pd
import pytest

from tests.test_rust_core_target import BASE, _assert_refused, _orders, _assert_strict, _panel, _rows, _rust, _target
from tests.test_rust_target_account_caps import _gapped, _reasons

pytest.importorskip("photon_rust_core")

WEIGHTS = [_target("t0", "If(C > C[2], 0.3, -0.2)", "weight"), _target("t1", "If(C > C[1], 0.25, 0.1)", "weight")]
SHARES = [_target("t0", "If(C > C[2], 400, -300)"), _target("t1", "If(C > C[1], 250, 100)")]


@pytest.mark.parametrize("caps", [{"max_gross_exposure": 40_000.0}, {"max_long_net_exposure": 30_000.0},
                                  {"max_short_net_exposure": 8_000.0}, {"max_net_exposure": 20_000.0},
                                  {"min_net_exposure": -5_000.0}, {"min_net_exposure": 0.0, "max_net_exposure": 25_000.0}],
                         ids=["gross", "long", "short", "max_net", "min_net", "net_band"])
@pytest.mark.parametrize("sleeves", ["weights", "shares"])
def test_dollar_account_caps_beside_target_sleeves(caps, sleeves):
    # exposure_mode='absolute' (the default): the caps are dollars; the planner divides them by its capital and the
    # fill checks compare dollars ([PY] driver.py _planner_cap, _scale_exposure_caps)
    strategies = WEIGHTS if sleeves == "weights" else SHARES
    _, capped = _assert_strict(strategies, _gapped(), 100_000.0, {**BASE, **caps})
    free = _rust(strategies, _gapped(), 100_000.0, BASE)
    assert _rows(capped)[0]["equity_curve"] != _rows(free)[0]["equity_curve"]  # the cap binds


# 543 row 46: a target strategy on a strategy clock other than the test clock decides on its own clock's decision
# rows only and reads its formula as of that clock ([PY] driver.py _process_target_boundary: _strategy_decision_due,
# execution_source_rows), on Rust exactly as on Python.
def _decisions(result):
    target = next(row for row in _rows(result) if row.get("target"))["target"]
    return [d for d in target["decisions"] if d["status"] == "planned"]


def _late(bars=80, listed=17):
    frame = _panel(bars=bars)
    dates = frame.index.get_level_values("date").unique()
    late = (frame.index.get_level_values("symbol") == "CCC") & (frame.index.get_level_values("date") < dates[listed])
    return frame[~late]


def _hourly_panel(days=12):
    from tests.test_daily_clock_columns import _rows as _clock_rows
    stamps = [d + pd.Timedelta(hours=h) for d in pd.bdate_range("2024-01-02", periods=days) for h in range(10, 16)]
    return _clock_rows(pd.DatetimeIndex(stamps), "1h", "end")


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_weekly_weight_target(timing):
    strategy = _target("w0", "If(C > C[1], 0.3, -0.2)", "weight", timing, decision_timeframe="1w")
    reference, _ = _assert_strict([strategy], _panel(bars=80), 100_000.0, BASE)
    assert 12 <= len(_decisions(reference)) <= 17  # once per week, not on every bar


def test_daily_target_beside_weekly_target():
    strategies = [_target("d0", "If(C > C[2], 0.25, -0.1)", "weight"),
                  _target("w0", "If(C > C[1], 0.3, -0.2)", "weight", decision_timeframe="1w")]
    _assert_strict(strategies, _panel(bars=80), 100_000.0, BASE)


def test_weekly_target_with_a_late_listing():
    # a constant target holds the unlisted symbol (no reference price) on the weekly decision rows only
    reference, _ = _assert_strict([_target("w0", "150", "shares", decision_timeframe="1w")], _late(), 100_000.0, BASE)
    assert 12 <= len(_decisions(reference)) <= 17


def test_weekly_formula_on_a_late_listing_stays_refused():
    # the rows before the listing would need the Weekly formula on the padded symbol (target.rs prepare): refused by
    # name, Python's result
    strategy = _target("w0", "If(C > C[1], 300, -200)", "shares", decision_timeframe="1w")
    _assert_refused([strategy], _late(), 100_000.0, BASE, "a target formula with a clock")


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_daily_target_on_hourly_bars(timing):
    strategy = _target("d0", "If(C > C[1], 0.4, -0.3)", "weight", timing, decision_timeframe="1d")
    options = {**BASE, "timeframe": "1h", "bar_label": "end", "bars_per_session": 6}
    reference, _ = _assert_strict([strategy], _hourly_panel(), 100_000.0, options)
    assert len(_decisions(reference)) <= 12  # once per day, not on every hourly bar


def test_daily_next_close_target_on_hourly_bars_stays_refused():
    # [PY] fills a clocked NextClose at the next period's decision row; target.rs fills at the next bar's close
    strategy = _target("d0", "If(C > C[1], 0.4, -0.3)", "weight", "next_close", decision_timeframe="1d")
    options = {**BASE, "timeframe": "1h", "bar_label": "end", "bars_per_session": 6}
    _assert_refused([strategy], _hourly_panel(), 100_000.0, options, "NextClose")


def test_test_clock_target_beside_a_daily_target_on_hourly_bars():
    strategies = [_target("h0", "If(C > C[2], 0.2, -0.1)", "weight"),
                  _target("d0", "If(C > C[1], 0.4, -0.3)", "weight", decision_timeframe="1d")]
    options = {**BASE, "timeframe": "1h", "bar_label": "end", "bars_per_session": 6}
    _assert_strict(strategies, _hourly_panel(), 100_000.0, options)


@pytest.mark.parametrize("owner_clock", [None, "1d"])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_daily_tracker_target_beside_a_real_owner_on_hourly_bars(timing, owner_clock):
    # a weight-books tracker (it plans alone, on its own equity and book) on its own Daily clock: it decides on the
    # Daily decision rows only, beside a real owner on the test clock or on a Daily clock too
    clock = {"decision_timeframe": owner_clock} if owner_clock else {}
    strategies = [_target("h0", "If(C > C[2], 0.2, -0.1)", "weight", timing, **clock),
                  _target("Benchmark", "If(C > C[1], -0.3, 0.15)", "weight", timing, is_tracker=True,
                          decision_timeframe="1d")]
    options = {**BASE, "timeframe": "1h", "bar_label": "end", "bars_per_session": 6}
    reference, _ = _assert_strict(strategies, _hourly_panel(), 100_000.0, options)
    tracker = next(row for row in _rows(reference) if row.get("strategy_name") == "Benchmark")["target"]
    assert 0 < len([d for d in tracker["decisions"] if d["status"] == "planned"]) <= 12  # once per day


def test_ordinary_daily_strategy_beside_a_target_on_hourly_bars_stays_refused():
    # the managed-clock path of an ordinary sleeve beside target sleeves is not proven exact: refused by name
    strategies = [_target("h0", "If(C > C[2], 0.2, -0.1)", "weight"), _orders("o0", decision_timeframe="1d")]
    options = {**BASE, "timeframe": "1h", "bar_label": "end", "bars_per_session": 6}
    _assert_refused(strategies, _hourly_panel(), 100_000.0, options, "an ordinary strategy on a strategy clock")


def _missing(weekday, symbol="BBB", bars=80):
    """The panel without one symbol's bar on the fourth week's given weekday (0 Monday, 4 Friday)."""
    frame = _panel(bars=bars)
    dates = frame.index.get_level_values("date")
    day = sorted({d for d in dates if d.dayofweek == weekday})[3]
    return frame[~((frame.index.get_level_values("symbol") == symbol) & (dates == day))]


@pytest.mark.parametrize("timing, weekday", [("next_open", 0), ("this_close", 4)])
def test_weekly_target_meeting_a_missing_bar_stays_refused(timing, weekday):
    # [PY] fills that symbol on its own later row (NextOpen) or at its last close of the week (ThisClose): refused at
    # run time by name, Python's result
    strategy = _target("w0", "If(C > C[1], 0.3, -0.2)", "weight", timing, decision_timeframe="1w")
    _assert_refused([strategy], _missing(weekday), 100_000.0, BASE, "a Weekly target meets")


def test_ordinary_weekly_strategy_beside_a_target_stays_refused():
    strategies = [_target("t0", "If(C > C[2], 0.2, -0.1)", "weight"), _orders("o0", decision_timeframe="1w")]
    _assert_refused(strategies, _panel(bars=80), 100_000.0, BASE, "an ordinary strategy on a strategy clock")
