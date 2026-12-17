"""Hand-checked hourly funding timing; unresolved close ordering is explicit."""
from __future__ import annotations

import json
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.binance_funding_rates import funding_rate_per_bar
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(*, side="long", bar_label="start", entry_row=0, exit_signal=None,
         entry_time=None, exit_time="next_open", exit_qty="1", rate=0.01,
         accrue=True, attribute=True, events=None):
    # Four physical hours ending 07:00, 08:00, 09:00 and 10:00 UTC.
    # Ten shares at 100 and a 1% settlement at 08:00 => magnitude 10.
    ends = pd.date_range("2024-01-01 07:00", periods=4, freq="h", tz="UTC")
    bars = ends - pd.Timedelta(hours=1) if bar_label == "start" else ends
    if events is None:
        events = pd.DataFrame(
            {"funding_rate": [rate]}, index=pd.to_datetime(["2024-01-01 08:00Z"])
        )
    px = np.full((4, 1), 100.0)
    entry = np.zeros((4, 1), dtype=bool)
    entry[entry_row] = True
    exit_ = np.zeros((4, 1), dtype=bool)
    if exit_signal is not None:
        exit_[exit_signal] = True
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((4, 1), dtype=bool), "entry": entry, "exit": exit_,
        "funding_rate": funding_rate_per_bar(events, bars, bar_label).to_numpy()[:, None],
    }
    strategy = type("FundingTimingStrategy", (), dict(
        name="funding", side=side, max_positions=1, qty_type="shares", quantity=10.0,
        entry_setup="entry", setup_score="1", entry_limit=None, entry_stop=None,
        entry_time=entry_time, exit_rule="exit", exit_qty=exit_qty,
    ))()
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False},
        initial_capital=10000.0, dates=bars,
    )
    return run_simulation(portfolio, selector_mode="sequential", options={
        "timeframe": "1h", "bar_label": bar_label, "bars_per_session": 24,
        "bar_core": "off", "liquidate_on_end": True, "exit_time": exit_time,
        "accrue_funding": accrue, "attribute_funding_per_trade": attribute,
        "account_ledger_audit": True,
    })


def _assert_charge(state, expected):
    events = [e for e in state.account_ledger_events if e.component == "funding"]
    assert sum(e.cash_delta for e in events) == pytest.approx(expected)
    assert float(state.equity_curves[-1, 0]) == pytest.approx(10000.0 + expected)
    assert sum(trade["funding_accrual"] for trade in state.trades[0]) == pytest.approx(expected)
    assert all(e.transition_id.startswith("bar:1:") for e in events)


@pytest.mark.parametrize("bar_label", ["start", "end"])
@pytest.mark.parametrize("side,sign", [("long", -1), ("short", 1)])
@pytest.mark.parametrize("entry_row,magnitude", [(1, 10.0), (2, 0.0)])
def test_entry_before_or_after_settlement(bar_label, side, sign, entry_row, magnitude):
    state = _run(side=side, bar_label=bar_label, entry_row=entry_row)
    _assert_charge(state, sign * magnitude)


@pytest.mark.parametrize("bar_label", ["start", "end"])
@pytest.mark.parametrize("side,sign", [("long", -1), ("short", 1)])
@pytest.mark.parametrize("exit_signal,magnitude", [(0, 0.0), (1, 10.0)])
def test_exit_before_or_after_settlement(bar_label, side, sign, exit_signal, magnitude):
    state = _run(side=side, bar_label=bar_label, exit_signal=exit_signal)
    assert state.trades[0][0]["exit_date"] == exit_signal + 1
    _assert_charge(state, sign * magnitude)


@pytest.mark.parametrize("bar_label", ["start", "end"])
@pytest.mark.parametrize("side,sign", [("long", -1), ("short", 1)])
@pytest.mark.parametrize("exit_signal,magnitude", [(0, 5.0), (1, 10.0)])
def test_partial_exit_before_or_after_settlement(bar_label, side, sign, exit_signal, magnitude):
    state = _run(side=side, bar_label=bar_label, exit_signal=exit_signal, exit_qty="0.5")
    assert state.trades[0][0]["partial"] is True
    assert state.trades[0][0]["shares"] == 5.0
    _assert_charge(state, sign * magnitude)
    expected_parts = [0.0, sign * 5.0] if exit_signal == 0 else [sign * 5.0, sign * 5.0]
    assert [trade["funding_accrual"] for trade in state.trades[0]] == pytest.approx(expected_parts)


@pytest.mark.parametrize("bar_label", ["start", "end"])
@pytest.mark.parametrize("side,sign", [("long", -1), ("short", 1)])
def test_two_events_in_one_bar_with_unchanged_position(bar_label, side, sign):
    events = pd.DataFrame({"funding_rate": [0.003, 0.007]}, index=pd.to_datetime(
        ["2024-01-01 07:15Z", "2024-01-01 08:00Z"]
    ))
    _assert_charge(_run(side=side, bar_label=bar_label, events=events), sign * 10.0)


@pytest.mark.parametrize("side", ["long", "short"])
def test_zero_rate_matches_disabled_funding_byte_for_byte(side):
    enabled = _run(side=side, rate=0.0, attribute=False)
    disabled = _run(side=side, accrue=False, attribute=False)
    for field in fields(enabled):
        name = field.name
        a, b = getattr(enabled, name), getattr(disabled, name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert a.tobytes() == b.tobytes(), name
        else:
            assert json.dumps(a, sort_keys=True, default=str) == json.dumps(
                b, sort_keys=True, default=str
            ), name


# Close fills happen before a settlement at the bar's end (the close is the last trade before it):
# a close entry pays, a close exit does not pay for the part it closed.
@pytest.mark.parametrize("bar_label", ["start", "end"])
@pytest.mark.parametrize("side,sign", [("long", -1), ("short", 1)])
def test_entry_at_settlement_close_pays(bar_label, side, sign):
    _assert_charge(_run(side=side, bar_label=bar_label, entry_row=1, entry_time="this_close"), sign * 10.0)


@pytest.mark.parametrize("bar_label", ["start", "end"])
@pytest.mark.parametrize("side,sign", [("long", -1), ("short", 1)])
@pytest.mark.parametrize("exit_qty", ["1", "0.5"])
def test_exit_at_settlement_close_pays_only_for_what_stays_open(bar_label, side, sign, exit_qty):
    state = _run(side=side, bar_label=bar_label, exit_signal=1,
                 exit_time="this_close", exit_qty=exit_qty)
    _assert_charge(state, sign * 10.0 * (1.0 - float(exit_qty)))


@pytest.mark.parametrize("side,sign", [("long", 1), ("short", -1)])
def test_negative_rate_reverses_the_payment(side, sign):
    _assert_charge(_run(side=side, rate=-0.01), sign * 10.0)
