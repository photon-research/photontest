"""Wave Q1/Q8 stay on Rust and retain the Python execution and reservation rules."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = {
    "timeframe": "1h", "selector_mode": "realtest", "allocator_mode": "realtest",
    "rt_selection_mode": "turns", "rt_source_lifecycle": True, "bar_core": "off",
    "allow_multi_strategy_same_symbol": True, "liquidate_on_end": True,
    "fee_model": "commission", "qty_round_step": 0.0, "time_index_guard": "off",
}


def _frame(prices):
    frame = pd.DataFrame(prices, columns=["O", "H", "L", "C"])
    frame["V"] = 1000.0
    frame.index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=len(frame), freq="h"), ["S"]],
        names=["date", "symbol"],
    )
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _strategy(name, **fields):
    return AdvancedStrategy(**{
        "name": name, "side": "long", "entry_setup": "BarNum == 1", "setup_score": "1",
        "exit_rule": "0", "qty_type": "shares", "quantity": 1.0,
        "qty_round": 0.0, "price_round": 0.0, "max_positions": 1, **fields,
    })


def _parity(strategies, frame, *, capital=1000.0, **options):
    options = {**OPTIONS, **options}
    reference = run_backtest(strategies, frame, capital, {**options, "core": "python"})
    candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return {row["strategy_name"]: row["trades"] for row in rows}


REENTRY_PRICES = [(100, 100.5, 99, 100), (100, 100.5, 99, 100),
                  (100, 102, 80, 85), (85, 102, 84, 85), (85, 102, 84, 85)]


@pytest.mark.parametrize("fields,entry", [
    ({"entry_time": "next_open"}, None),
    ({"entry_time": "next_open", "entry_order_tif": "day"}, None),
    ({"entry_limit": "99", "entry_order_tif": "day"}, (3, 85.0)),
    ({"entry_stop": "101", "entry_order_tif": "day"}, (3, 101.0)),
    ({"entry_limit": "99", "entry_order_tif": "bar"}, None),
    ({"entry_stop": "101", "entry_order_tif": "bar"}, None),
    ({"entry_time": "this_close"}, (2, 85.0)),
    ({"entry_time": "next_close"}, (2, 85.0)),
])
def test_reentry_executes_only_at_close_and_preserves_price_order_lifetime(fields, entry):
    signal = "BarNum == 3" if fields.get("entry_time") == "this_close" else "BarNum == 2"
    strategies = [
        _strategy("leader", entry_time="next_open", exit_stop="90"),
        _strategy("follower", entry_setup=signal, **fields),
    ]
    if entry is not None and fields.get("entry_order_tif") == "day":
        # A managed clock gives Day orders a session lifetime; legacy orders expire at EOB.
        strategies.append(_strategy("idle_daily", decision_timeframe="1d", entry_setup="0"))
    trades = _parity(strategies, _frame(REENTRY_PRICES), bars_per_session=5,
                     stats_groups={"Combined": {"members": "ALL", "max_same_symbol": 1}})
    assert [(t["exit_date"], t["exit_kind"]) for t in trades["leader"]] == [(2, "stop")]
    assert [(t["entry_date"], t["entry_price"]) for t in trades["follower"]] == (
        [] if entry is None else [entry])


@pytest.mark.parametrize("tif", ["bar", "day"])
@pytest.mark.parametrize("price_order", [{"entry_limit": "99"}, {"entry_stop": "101"}])
@pytest.mark.parametrize("managed", [False, True])
def test_reentry_price_reservation_blocks_close_until_the_order_expires(tif, price_order, managed):
    strategies = [
        _strategy("leader", entry_time="next_open", exit_stop="90"),
        _strategy("price", entry_setup="BarNum == 2", entry_order_tif=tif, **price_order),
        _strategy("close", entry_setup="BarNum == 3", entry_time="this_close"),
    ]
    if managed:
        strategies.append(_strategy("idle_daily", decision_timeframe="1d", entry_setup="0"))
    options = {"bars_per_session": 5, "stats_groups": {"Combined": {"members": "ALL", "max_same_symbol": 1}}}
    trades = _parity(strategies, _frame(REENTRY_PRICES), **options)
    # F2: an unscheduled intraday Day order rests for its session like a managed one (P7-O: on Rust too)
    rests = tif == "day"
    assert [t["entry_date"] for t in trades["close"]] == ([] if rests else [2])
    assert [t["entry_date"] for t in trades["price"]] == ([3] if rests else [])


def test_resting_stop_cannot_retry_the_open_after_an_intrabar_exit_frees_cash():
    frame = _frame([(30, 31, 29, 30), (30, 31, 29, 30), (90, 91, 20, 85),
                    (35, 45, 34, 40), (40, 41, 39, 40)])
    trades = _parity([
        _strategy("leader", entry_time="next_open", quantity=2.0, exit_stop="FillPrice * 0.9"),
        _strategy("resting", entry_stop="40", entry_order_tif="day", qty_round=1.0),
        _strategy("idle_daily", decision_timeframe="1d", entry_setup="0"),
    ], frame, capital=100.0, allow_negative_free_cash=False, bars_per_session=5)
    assert [(t["entry_date"], t["entry_price"]) for t in trades["resting"]] == [(3, 40.0)]


def test_suppressed_open_market_plan_does_not_trigger_a_price_order_release():
    # the open plan cannot fill at the open after the intrabar stop (Q1), so it must not hold
    # the freed slot: the ThisClose entry takes it at the close
    trades = _parity([
        _strategy("leader", entry_time="next_open", exit_stop="90"),
        _strategy("open", entry_setup="BarNum == 2", entry_time="next_open"),
        _strategy("close", entry_setup="BarNum == 3", entry_time="this_close"),
    ], _frame(REENTRY_PRICES), stats_groups={"Combined": {"members": "ALL", "max_same_symbol": 1}})
    assert not trades["open"] and [t["entry_date"] for t in trades["close"]] == [2]


@pytest.mark.parametrize("account_cap", [False, True])
def test_reentry_setup_skip_keeps_the_open_net_exposure_snapshot(account_cap):
    options = {"exposure_mode": "weight", **({"max_gross_exposure": 1.0} if account_cap else {})}
    trades = _parity([
        _strategy("leader", entry_time="next_open", quantity=6.0, exit_stop="90"),
        _strategy("follower", entry_setup="BarNum == 2", entry_limit="99", entry_order_tif="day",
                  setup_skip="NetExp > 0.5"),
        _strategy("idle_daily", decision_timeframe="1d", entry_setup="0"),
    ], _frame(REENTRY_PRICES), bars_per_session=5,
       stats_groups={"Combined": {"members": "ALL", "max_same_symbol": 1}}, **options)
    assert not trades["follower"]


def test_reentry_net_exposure_snapshot_includes_a_surviving_pyramid_add():
    other = _frame([(100, 101, 99, 100)] * 5)
    other.index = other.index.set_levels(["T"], level="symbol")
    frame = pd.concat([_frame(REENTRY_PRICES), other]).sort_index()
    trades = _parity([
        _strategy("leader", symbols=["S"], entry_time="next_open", quantity=6.0, exit_stop="90"),
        _strategy("pyramid", symbols=["T"], entry_setup="BarNum <= 2", entry_time="next_open",
                  allow_pyramid=True, max_pyramid=1),
        _strategy("follower", symbols=["S"], entry_setup="BarNum == 2", entry_limit="99", entry_order_tif="day",
                  setup_skip="Combined(PositionSum(Side > 0, Symbol)) > 0 or NetExp > 0.85"),
        _strategy("idle_daily", decision_timeframe="1d", entry_setup="0"),
    ], frame, bars_per_session=5)
    assert not trades["follower"]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("mode,kind", [("default", "stop"), ("stop", "stop"),
                                       ("target", "limit"), ("neither", "eod")])
def test_doji_takes_the_stop_only_under_the_corresponding_ambiguity_modes(side, mode, kind):
    stop, target = (95.0, 105.0) if side == "long" else (105.0, 95.0)
    trades = _parity(_strategy("doji", side=side, entry_time="next_open",
                              exit_stop=str(stop), exit_limit=str(target)),
                     _frame([(100, 100.5, 99.5, 100)] * 2 + [(100, 112, 88, 100)]
                            + [(100, 100.5, 99.5, 100)]), ambiguity_mode=mode)["doji"]
    expected = (3, "eod", 100.0) if kind == "eod" else (2, kind, stop if kind == "stop" else target)
    assert [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in trades] == [expected]


@pytest.mark.parametrize("close,kind,price", [(101, "stop", 95.0), (99, "limit", 105.0)])
def test_non_doji_default_ambiguity_keeps_the_bar_shape_outcome(close, kind, price):
    trades = _parity(_strategy("shape", entry_time="next_open", exit_stop="95", exit_limit="105"),
                     _frame([(100, 100.5, 99.5, 100)] * 2 + [(100, 112, 88, close)]
                            + [(100, 100.5, 99.5, 100)]))["shape"]
    assert [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in trades] == [(2, kind, price)]
