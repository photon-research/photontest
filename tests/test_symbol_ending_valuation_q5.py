"""Q5 (owner default 2026-11-16): an ending the engine cannot know at that time is a
valuation event, not an exit. The position stays open at its last close, keeps its cash,
exposure and slot, and settles with every other position at the test's end; a known
ending (a delisting record for that date) still settles on its last bar."""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.state_digest import state_digest

ENGINES = ["off"]  # the Python loop and the Numba core


def _run(*, lifecycle, core, last=3, append=False, metadata=None, exit_rule="False",
         liquidate_on_end=True, slots=False, timeframe="1d", rows=8, strategies=None):
    dates = pd.date_range("2024-01-02" if timeframe == "1d" else "2024-01-02 10:00", periods=rows,
                          freq="D" if timeframe == "1d" else "h")
    close = np.column_stack([100.0 + np.arange(rows), 200.0 + np.arange(rows)])
    close[last + 1:, 0] = np.nan
    if append:  # the same history with one later END bar: the ending becomes a gap
        close[rows - 1, 0] = 100.0 + rows - 1
    mats = {field: close.copy() for field in "OHLC"}
    mats["V"] = np.where(np.isfinite(close), 1000.0, np.nan)
    if strategies is None:
        extra = dict(symbols=["END", "CTRL"], max_positions=1) if slots else dict(symbols=["END"])
        strategies = [AdvancedStrategy(
            name="held", side="long", entry_setup="C == 100 or C >= 205",
            entry_time="this_close", exit_rule=exit_rule, qty_type="shares", quantity=1, **extra)]
    opts = {"timeframe": timeframe, "qty_round_step": 0, "liquidate_on_end": liquidate_on_end,
            "accounting_audit": True, "rt_source_lifecycle": lifecycle}
    if metadata is not None:
        opts["instrument_metadata_by_symbol"] = metadata
    portfolio = compile_portfolio(strategies, mats, options=opts, initial_capital=10000,
                                  symbols=["END", "CTRL"])
    portfolio.bar_dates = list(dates)
    portfolio.symbols = ["END", "CTRL"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = run_simulation(portfolio, options=dict(opts, bar_core=core))
    if core == "auto":
        assert state.core_path is None
    return state, [str(w.message) for w in caught]


def _trades(state):
    return [(t["symbol_idx"], t["entry_date"], t["exit_date"], t["exit_price"], t["exit_kind"])
            for t in state.trades[0]]


@pytest.mark.parametrize("core", ENGINES)
def test_appending_a_later_bar_does_not_change_the_history_before_it(core):
    # The control for the rule: the ending at row 3 becomes a gap when row 7 is appended.
    # Before row 7 the engine cannot tell them apart, so trades and equity must agree.
    ended, _ = _run(lifecycle=True, core=core)
    gapped, _ = _run(lifecycle=True, core=core, append=True)
    assert [t for t in _trades(ended) if t[2] < 7] == [t for t in _trades(gapped) if t[2] < 7] == []
    np.testing.assert_array_equal(ended.equity_curves[:7], gapped.equity_curves[:7])


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("core", ENGINES)
def test_unknown_ending_is_held_at_its_last_close_until_the_test_ends(lifecycle, core):
    state, messages = _run(lifecycle=lifecycle, core=core)
    # held through rows 4-7 at the last close 103, closed by the test's end at that mark
    assert _trades(state) == [(0, 0, 7, 103.0, "eod")]
    np.testing.assert_array_equal(state.equity_curves[:, 0], [10000, 10001, 10002] + [10003] * 5)
    assert state.symbol_data_endings[0]["last_bar"] == 3
    assert state.symbol_data_endings[0]["known_delisting"] is False
    warning, = [m for m in messages if "data ended early" in m]
    assert warning.startswith("END: data ended early, not a known delisting (last date: 2024-01-05")
    assert "no exit or stop can fill after it" in warning


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("core", ENGINES)
def test_unknown_ending_stays_open_without_test_end_liquidation(lifecycle, core):
    state, _ = _run(lifecycle=lifecycle, core=core, liquidate_on_end=False)
    assert state.trades[0] == []
    assert state.active[0, 0]
    assert state.equity_curves[-1, 0] == 10003


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("core", ENGINES)
def test_known_delisting_still_settles_on_its_last_bar(lifecycle, core):
    state, messages = _run(lifecycle=lifecycle, core=core,
                           metadata={"END": {"delist_date": "2024-01-05", "delisting_source": "exchange.csv"}})
    assert _trades(state) == [(0, 0, 3, 103.0, "end_of_data")]
    assert state.symbol_data_endings[0]["known_delisting"] is True
    assert not any("data ended early" in m for m in messages)


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("core", ENGINES)
def test_an_exit_signalled_after_the_last_bar_cannot_fill(lifecycle, core):
    # BarsHeld >= 2 fires on row 2 for the row 3 open; a later exit has no price to fill at.
    # 1d: rows 2-6 are END's 5 sessions without a bar, so it closes there at the carried 101 (was eod on row 7).
    state, _ = _run(lifecycle=lifecycle, core=core, last=1, exit_rule="BarsHeld >= 2")
    assert _trades(state) == [(0, 0, 6, 101.0, "data_ended")]


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("core", ENGINES)
def test_the_held_position_keeps_its_slot(lifecycle, core):
    # MaxPositions 1: CTRL's setup (C >= 205 from row 5) finds the slot taken by the held END.
    state, _ = _run(lifecycle=lifecycle, core=core, slots=True)
    assert _trades(state) == [(0, 0, 7, 103.0, "eod")]


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_held_ending_core_matches_loop(lifecycle, seed):
    kw = dict(lifecycle=lifecycle, last=1 + seed % 4, liquidate_on_end=bool(seed % 2),
              exit_rule="BarsHeld >= 2" if seed % 3 == 0 else "False", slots=seed % 3 == 1)
    loop, _ = _run(core="off", **kw)
    core, _ = _run(core="auto", **kw)
    core.core_path = loop.core_path = None
    assert state_digest(core) == state_digest(loop)


def _levels_run(core, lifecycle, append=False):
    # A held position with an exit rule, stop, limit and Slippage, all non-finite on END's empty rows.
    strategy = AdvancedStrategy(
        name="held", side="long", entry_setup="C == 100", entry_time="this_close",
        exit_rule="BarsHeld > 100 or C < 50", exit_stop="C - 50", exit_limit="C + 50",
        qty_type="shares", quantity=1, symbols=["END"])
    strategy.slippage = "0.01 * O"
    # 1d: 8 rows keep END's empty run at 4 rows (from 12): 5 sessions without a bar would close it (data_ended)
    return _run(lifecycle=lifecycle, core=core, rows=8, append=append, strategies=[strategy])


def _runtime_bars(state):
    bars: dict = {}
    for w in state.runtime_warnings:
        if w["stage"] == "runtime" and w["symbol"] == "END":
            bars.setdefault(w["handler"], []).append(w["bar"])
    return bars


@pytest.mark.parametrize("lifecycle", [True, False])
@pytest.mark.parametrize("core", ENGINES)
def test_a_held_ending_warns_once_per_handler_not_on_every_later_row(lifecycle, core):
    # G1: the exit rule and levels stay evaluated on every row after the ending (rows 5-7 read the
    # empty rows 4-6) but nothing can fill there; each is reported once, the first time.
    state, _ = _levels_run(core, lifecycle)
    assert _runtime_bars(state) == {"exit_rule_eval": [5], "exit_stop_level": [5], "exit_limit_level": [5],
                                    "slippage_eval": [7]}  # Slippage: the test-end close
    assert all("later rows not reported" in w["message"] for w in state.runtime_warnings if w["stage"] == "runtime")
    assert _trades(state) == [(0, 0, 7, 103.0, "eod")]
    np.testing.assert_array_equal(state.equity_curves[:, 0], [9999, 10000, 10001] + [10002] * 5)  # 1 entry slip


@pytest.mark.parametrize("core", ENGINES)
def test_a_gap_that_resumes_keeps_its_per_row_warnings(core):
    # G1 control: appended row 7 makes rows 4-6 a gap, not an ending, so its warnings stay per row. Only the rule has
    # them: stop and limit read END's own last bar (row 3) on rows 5-7, so they have a value (test_previous_own_bar).
    state, _ = _levels_run(core, True, append=True)
    assert _runtime_bars(state) == {"exit_rule_eval": [5, 6, 7]}
    assert not any("later rows not reported" in w["message"] for w in state.runtime_warnings)


@pytest.mark.parametrize("core", ENGINES)
def test_a_gap_without_the_lifecycle_is_carried_like_an_ending(core):
    # G4: rows 4-6 are an ending, or with row 7 appended a gap. A held position over the gap was a fail-closed
    # NonFiniteCloseViolation; it now carries the last close like the ending, so the two agree before row 7.
    ended, _ = _run(lifecycle=False, core=core)
    gapped, messages = _run(lifecycle=False, core=core, append=True)
    np.testing.assert_array_equal(ended.equity_curves[:7], gapped.equity_curves[:7])
    assert _trades(gapped) == [(0, 0, 7, 107.0, "eod")]
    gap, = [w for w in gapped.runtime_warnings if w["handler"] == "symbol_data_gap"]
    assert (gap["stage"], gap["symbol"], gap["bar"], gap["exception_type"]) == ("data", "END", 4, "DataCoverageWarning")
    assert "from 2024-01-06" in gap["message"] and "to 2024-01-08" in gap["message"] and "(3 rows)" in gap["message"]
    assert sum("no bar from" in m for m in messages) == 1
    assert not any(w["handler"] == "symbol_data_gap" for w in ended.runtime_warnings)


@pytest.mark.parametrize("core", ENGINES)
def test_a_gap_nobody_holds_does_not_warn(core):
    state, _ = _run(lifecycle=False, core=core, append=True, liquidate_on_end=False, strategies=[AdvancedStrategy(
        name="ctrl", side="long", entry_setup="C == 200", entry_time="this_close", exit_rule="False",
        qty_type="shares", quantity=1, symbols=["CTRL"])])
    assert not any(w["handler"] == "symbol_data_gap" for w in state.runtime_warnings)


@pytest.mark.parametrize("core", ENGINES)
def test_a_held_close_missing_on_a_bar_with_prices_still_fails_closed(core):
    # G4 keeps the strict check for a partly missing bar (a data error, not a missing bar)
    from photontest.engine.driver import NonFiniteCloseViolation

    close = np.column_stack([100.0 + np.arange(6), 200.0 + np.arange(6)])
    mats = {field: close.copy() for field in "OHLC"}
    mats["C"][3, 0] = np.nan
    mats["V"] = np.full(close.shape, 1000.0)
    strategy = AdvancedStrategy(name="held", side="long", entry_setup="C == 100", entry_time="this_close",
                                exit_rule="False", qty_type="shares", quantity=1, symbols=["END"])
    opts = {"timeframe": "1d", "qty_round_step": 0, "liquidate_on_end": True}
    portfolio = compile_portfolio([strategy], mats, options=opts, initial_capital=10000, symbols=["END", "CTRL"])
    portfolio.bar_dates = list(pd.date_range("2024-01-02", periods=6, freq="D"))
    portfolio.symbols = ["END", "CTRL"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NonFiniteCloseViolation):
            run_simulation(portfolio, options=dict(opts, bar_core=core))


def test_distinct_warnings_of_one_handler_are_not_repeats():
    # G1: a commission formula's two fallbacks on the same row (the crypto book's test-end close) are two warnings
    from photontest.engine.driver_runtime import after_ending_repeat

    seen, rows = set(), {"END": 3}
    base = {"stage": "runtime", "handler": "commission_formula_eval", "strategy": "s", "symbol": "END", "message": "m"}
    lifetime = dict(base, bar=9, fallback_action="treat_term_as_zero", expression="commission lifetime Sum")
    scalar = dict(base, bar=9, fallback_action="fallback_to_scalar_commission", expression="commission")
    assert after_ending_repeat(lifetime, rows, seen) is not None
    assert after_ending_repeat(scalar, rows, seen) is not None
    assert after_ending_repeat(dict(scalar, bar=10), rows, seen) is None
