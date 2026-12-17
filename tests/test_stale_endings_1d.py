"""1d (finish plan, owner: sensible choice): a held symbol's data that stops is carried at its last close (Q5/G4),
but once the symbol has had no bar for 5 consecutive sessions the position closes at that carried close with exit
reason ``data_ended`` (cash, slot and caps freed; costs as at end of data). A bar before the 5th session keeps it an
ordinary gap. Causal: decided only from the sessions passed so far. Sessions are rows on daily data, and each row's
calendar session on intraday data (a session is known complete when the next one starts)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.driver_runtime import stale_close_table

ENGINES = ["off", "auto"]  # the Python loop and the Numba core
LIFECYCLE = [True, False]


def _run(*, core, lifecycle, end_missing, rows=14, back=None, slots=False, dates=None, timeframe="1d",
         liquidate_on_end=True, opts_extra=None, strategies=None):
    """END has bars on rows 0-3, none on ``end_missing`` rows after that, and bars again from ``back`` (if given).
    CTRL has a bar on every row. The held strategy buys END on row 0 (C == 100)."""
    close = np.column_stack([100.0 + np.arange(rows), 200.0 + np.arange(rows)])
    close[end_missing, 0] = np.nan
    if back is not None:
        close[back:, 0] = 100.0 + np.arange(back, rows)
    mats = {field: close.copy() for field in "OHLC"}
    mats["V"] = np.where(np.isfinite(close), 1000.0, np.nan)
    if strategies is None:
        extra = dict(symbols=["END", "CTRL"], max_positions=1) if slots else dict(symbols=["END"])
        strategies = [AdvancedStrategy(
            name="held", side="long", entry_setup="C == 100 or C >= 205", entry_time="this_close",
            exit_rule="False", qty_type="shares", quantity=1, **extra)]
    opts = {"timeframe": timeframe, "qty_round_step": 0, "liquidate_on_end": liquidate_on_end,
            "accounting_audit": True, "rt_source_lifecycle": lifecycle, **(opts_extra or {})}
    portfolio = compile_portfolio(strategies, mats, options=opts, initial_capital=10000, symbols=["END", "CTRL"])
    portfolio.bar_dates = list(dates if dates is not None else pd.date_range("2024-01-02", periods=rows, freq="D"))
    portfolio.symbols = ["END", "CTRL"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(portfolio, options=dict(opts, bar_core=core))
    if core == "auto":
        assert state.core_path == "core"
    return state


def _trades(state):
    return [(t["symbol_idx"], t["entry_date"], t["exit_date"], t["exit_price"], t["exit_kind"])
            for t in state.trades[0]]


@pytest.mark.parametrize("lifecycle", LIFECYCLE)
@pytest.mark.parametrize("core", ENGINES)
def test_takeover_closes_after_five_sessions_and_frees_the_slot(core, lifecycle):
    # XLNX-style: END's data stops after row 3 (no delisting record). Rows 4-8 are its 5 sessions without a bar:
    # the position closes on row 8 at the carried 103 (data_ended). MaxPositions 1: CTRL (C >= 205 from row 5)
    # was blocked by the held END; it enters on row 9, the next close after the slot is free.
    state = _run(core=core, lifecycle=lifecycle, end_missing=slice(4, None), slots=True)
    assert _trades(state) == [(0, 0, 8, 103.0, "data_ended"), (1, 9, 13, 213.0, "eod")]
    np.testing.assert_array_equal(state.equity_curves[:10, 0], [10000, 10001, 10002] + [10003] * 7)
    assert state.cash[0] == pytest.approx(10003 + (213 - 209))


@pytest.mark.parametrize("lifecycle", LIFECYCLE)
@pytest.mark.parametrize("core", ENGINES)
@pytest.mark.parametrize("gap", [3, 4])
def test_a_shorter_gap_is_an_ordinary_gap(core, lifecycle, gap):
    # 3 or 4 sessions without a bar, then END trades again: held (carried) over the gap, no close
    state = _run(core=core, lifecycle=lifecycle, end_missing=slice(4, 4 + gap), back=4 + gap)
    assert _trades(state) == [(0, 0, 13, 113.0, "eod")]


@pytest.mark.parametrize("lifecycle", LIFECYCLE)
@pytest.mark.parametrize("core", ENGINES)
def test_a_bar_after_the_fifth_session_does_not_move_the_close(core, lifecycle):
    # Append control: END back on row 12 (after the 5th session) or never; truncate control: the run ends on
    # row 8. The close on row 8 and everything before row 12 are the same in all three.
    ended = _run(core=core, lifecycle=lifecycle, end_missing=slice(4, None))
    back = _run(core=core, lifecycle=lifecycle, end_missing=slice(4, 12), back=12)
    cut = _run(core=core, lifecycle=lifecycle, end_missing=slice(4, None), rows=9)
    assert _trades(ended) == _trades(back) == _trades(cut) == [(0, 0, 8, 103.0, "data_ended")]
    np.testing.assert_array_equal(ended.equity_curves[:12], back.equity_curves[:12])
    np.testing.assert_array_equal(ended.equity_curves[:9], cut.equity_curves)


@pytest.mark.parametrize("core", ENGINES)
def test_the_close_takes_end_of_data_costs(core):
    # commission and close slippage as an ordinary close at that price (as end_of_data)
    state = _run(core=core, lifecycle=False, end_missing=slice(4, None),
                 opts_extra={"close_slip_bps": 100.0, "fee_model": "commission", "commission_fixed": 2.0})
    (_, _, exit_bar, exit_price, kind), = _trades(state)
    assert (exit_bar, kind) == (8, "data_ended")
    assert exit_price == pytest.approx(103.0 * 0.99)


@pytest.mark.parametrize("core", ENGINES)
def test_a_known_delisting_still_closes_at_its_last_bar(core):
    state = _run(core=core, lifecycle=False, end_missing=slice(4, None),
                 opts_extra={"instrument_metadata_by_symbol": {"END": {"delist_date": "2024-01-05"}}})
    assert _trades(state) == [(0, 0, 3, 103.0, "end_of_data")]


@pytest.mark.parametrize("core", ENGINES)
def test_intraday_counts_calendar_sessions(core):
    # Two hourly bars a day. END trades on day 0 and 1 (rows 0-3), has no bar on days 2-6 (5 sessions), and
    # the close is on the next session's first row (row 14), once day 6 is known complete. With a bar there
    # (it came back) the position stays.
    dates = [pd.Timestamp("2024-01-02 10:00") + pd.Timedelta(days=k // 2, hours=k % 2) for k in range(20)]
    ended = _run(core=core, lifecycle=False, end_missing=slice(4, None), rows=20, dates=dates, timeframe="1h")
    assert _trades(ended) == [(0, 0, 14, 103.0, "data_ended")]
    back = _run(core=core, lifecycle=False, end_missing=slice(4, 14), back=14, rows=20, dates=dates, timeframe="1h")
    assert _trades(back) == [(0, 0, 19, 119.0, "eod")]
    np.testing.assert_array_equal(ended.equity_curves[:14], back.equity_curves[:14])


def test_table_is_causal():
    rng = np.random.default_rng(7)
    observed = rng.random((60, 9)) < 0.6
    observed[10:30, 2] = False
    sessions = np.repeat(np.arange(30), 2)
    for table_sessions in (None, sessions):
        full = stale_close_table(observed, table_sessions)
        for cut in (17, 31, 44):
            part = stale_close_table(observed[:cut], None if table_sessions is None else sessions[:cut])
            np.testing.assert_array_equal(part, full[:, full[0] < cut])
