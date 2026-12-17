"""Exact Rust-versus-Python compares of Daily-only symbols on gapped fine data, under the RealTest selector.

[PY] driver.py px_open/px_close: in the intrabar phase a Daily-only symbol reads its last published mark. When a
session misses its first fine slot, the Daily open is published on its own event row and the Daily range on a later
row, so a stop already through at the open fills at that published open on the range row.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import python_close_rule_plus_one
from tests.test_mixed_source_execution import _coarse_strategy, _daily_frame, _fine_frame, _options
from tests.test_rust_core_real_eod_row import _both, _by_name, _items

pytest.importorskip("photon_rust_core")

_REALTEST = dict(allocator_mode="realtest", selector_mode="realtest", rt_selection_mode="turns", qty_round_step=0)


def _drop_last_slots(frame, drop):
    if not drop:
        return frame
    labels = frame.index.get_level_values("date")
    last = labels.max().normalize()
    slots = sorted(set(labels[labels.normalize() == last]))
    attrs = dict(frame.attrs)
    out = frame[~labels.isin(slots[-drop:])]
    out.attrs.update(attrs)
    return out


def _first_is_tracker(drop):
    strategies, frame, options, capital = corpus.coarse_case(7, "gaps")
    strategies = [replace(st, is_tracker=index == 0) for index, st in enumerate(strategies)]
    return strategies, _drop_last_slots(frame, drop), {**options, **_REALTEST, "liquidate_on_end": True}, capital


def _real_on_first_symbol(drop):
    strategies, frame, options, capital = corpus.coarse_case(21, "gaps")
    daily = [st for st in strategies if st.decision_timeframe == "1d"]
    symbols = sorted({symbol for st in daily for symbol in st.symbols})
    built = [replace(st, is_tracker=index != 0, symbols=[symbols[0]] if index == 0 else symbols[1:])
             for index, st in enumerate(daily)] + [st for st in strategies if st.decision_timeframe != "1d"]
    return built, _drop_last_slots(frame, drop), {**options, **_REALTEST, "liquidate_on_end": True}, capital


@pytest.mark.parametrize("drop", [0, 1])
def test_stop_through_the_published_daily_open_fills_at_that_open(drop):
    daily = _daily_frame()
    daily.loc[(pd.Timestamp("2025-01-07"), "COARSE"), list("OHLC")] = [90.0, 105.0, 85.0, 95.0]
    # The 08:30 end-labelled fine candle is absent, so the Daily open is published on
    # its own 08:00 event row before the 09:00 range row.
    fine = _fine_frame()
    fine = _drop_last_slots(fine[fine.index.get_level_values("date").hour != 8], drop)
    strategy = _coarse_strategy(
        entry_time="this_close", exit_rule="False", exit_stop="FillPrice * 0.99", exit_stop_time="intraday",
    )
    options = {**_options(), **_REALTEST, "tf_data": {"1d": daily}, "time_index_guard": "off"}
    reference, _ = _both([strategy], fine, options)
    [trade] = _by_name(reference, "coarse")["trades"]
    assert trade["exit_kind"] == "stop"
    assert trade["raw_exit_price"] == pytest.approx(90.0)
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-07 09:00Z")


def test_stop_through_the_published_open_without_a_tracker():
    strategies, frame, options, capital = _real_on_first_symbol(0)
    _both(strategies[:1], frame, options, capital)


@pytest.mark.parametrize("drop", [0, 1])
def test_supplied_daily_values_reach_the_core_bit_for_bit(drop):
    strategies, frame, options, capital = _first_is_tracker(drop)
    # KNOWN_BUGS Daily-Intraday-1 case 3 (Rust-only): c1's ThisClose `BarsHeld >= 2` read on a day's last row counts
    # the closes held before it, so its 1/7 close long (D00, Daily-only) has held 1/8 and 1/9 at 1/10's close and
    # exits there at D00's 1/10 Daily close ([PY]: 1/9; [PY] runs `BarsHeld >= 3` for the strict compare)
    _, candidate = _both(strategies, frame, options, capital, python=python_close_rule_plus_one(strategies))
    first = next(row for row in _items(candidate) if row["strategy_name"] == "c1")["trades"][0]
    close = options["tf_data"]["1d"].xs("D00", level=1)["C"]
    assert str(first["exit_timestamp"])[:10] == "2025-01-10"
    assert first["raw_exit_price"] == pytest.approx(float(close[close.index.strftime("%Y-%m-%d") == "2025-01-10"].iloc[0]),
                                                    rel=1e-6)


@pytest.mark.parametrize("order", [dict(entry_stop="C * 1.001"), dict(entry_limit="C * 0.999")])
def test_price_entry_on_a_daily_only_symbol_is_refused_by_name(order):
    strategies, frame, options, capital = corpus.coarse_case(1, "gaps")
    base = next(st for st in strategies if st.decision_timeframe == "1d")
    strategy = replace(base, is_tracker=False, side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1", exit_stop=None,
                       exit_limit=None, exit_stop_time=None, exit_limit_time=None, qty_type="shares", quantity=5.0,
                       entry_time="intraday", **order)
    result = run_backtest([strategy], frame, capital, {**options, **_REALTEST, "liquidate_on_end": True, "core": "rust"})
    row = _items(result)[0]
    assert row["core_path"] != "rust"
    assert "limit or stop entries on Daily-only (coarse) symbols" in str(row.get("core_fallback"))


@pytest.mark.parametrize(
    ("symbols", "global_scope", "expected"),
    [
        pytest.param(None, {}, [], id="default-scope"),
        pytest.param(["FINE"], {}, [], id="missing-daily-source"),
        pytest.param(None, {"symbols_include": ["FINE", "COARSE"]}, ["COARSE"], id="explicit-global-scope"),
    ],
)
def test_tracker_decisions_respect_the_supplied_daily_source_and_trade_scope(symbols, global_scope, expected):
    coarse = _coarse_strategy(entry_setup="False")
    tracker = _coarse_strategy(name="tracker", symbols=symbols, is_tracker=True)
    options = {**_options(), **_REALTEST, **global_scope}
    rust = run_backtest([coarse, tracker], _fine_frame(), 100_000, {**options, "core": "rust_only"})
    row = _by_name(rust, "tracker")
    assert row["core_path"] == "rust"
    assert [trade["symbol"] for trade in row["trades"]] == expected
    if expected:
        trade = row["trades"][0]
        assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
        assert trade["raw_entry_price"] == pytest.approx(101.0)


def test_tracker_only_run_reenters_at_the_same_close():
    # Native RealTest re-enters a Benchmark at the close it exits (control: S exits and re-enters on the same date).
    dates = pd.bdate_range("2024-01-02", periods=60)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.015, len(dates))))
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": close, "H": close * 1.01, "L": close * 0.99, "C": close, "V": 1e6}, index=index)
    strategy = AdvancedStrategy(name="t", side="long", is_tracker=True, entry_setup="C < C[1]", exit_rule="C > C[2]",
                                entry_time="this_close", exit_time="this_close", qty_type="shares", quantity=1,
                                max_positions=1)
    options = {**_REALTEST, "liquidate_on_end": True}
    reference, _ = _both([strategy], frame, options, 100_000.0)
    trades = _by_name(reference, "t")["trades"]
    assert any(a["exit_date"] == b["entry_date"] for a, b in zip(trades, trades[1:]))
