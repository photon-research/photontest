"""E.4 tracker isolation: a tracker's clock must not move real strategies off the
single-clock path.

Real strategies that run on the legacy single-grid path alone must compile and run
the same when a tracker's decision_timeframe, session, DailySetup or context
expression puts the run on the scheduled-clock path. Each case compares the real
strategy alone with the same run plus the tracker, on the loop and on the core.
The core runs every such mixed run.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy


def _frame() -> pd.DataFrame:
    """3 days x 7 end-labelled hourly bars (10:00-16:00 UTC), one symbol."""
    days = pd.bdate_range("2024-01-02", periods=3, tz="UTC")
    index = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in range(10, 17)])
    closes = 100.0 + np.array(
        [0, 1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9], dtype=float
    )
    opens = np.r_[closes[0], closes[:-1]] + 0.5
    frame = pd.DataFrame(
        {"O": opens, "H": np.maximum(opens, closes) + 1.0, "L": np.minimum(opens, closes) - 1.0,
         "C": closes, "V": 100_000.0},
        index=pd.MultiIndex.from_product([index, ["S00"]], names=["date", "symbol"]),
    )
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


_BASE = {"timeframe": "1h", "bar_label": "end", "time_index_guard": "off", "fee_bps": 1.0,
         "slippage_bps": 2.0, "liquidate_on_end": True, "sessions": {"rth": "11:00 - 15:00"}}
_MODES = {
    "sequential": {},
    "realtest": {"allocator_mode": "realtest", "selector_mode": "realtest",
                 "working_orders_mode": "creation_time"},
}
_TRACKER_CLOCKS = {
    "tf_1d": {"decision_timeframe": "1d"},
    "tf_4h": {"decision_timeframe": "4h"},
    "session": {"session": "rth"},
    "daily_setup": {"daily_setup": "C > 0"},
    "context_expression": {"entry_setup": "Minute >= 0 and C > C[1]"},
}
_ENTRIES = {
    "this_close": {"entry_time": "this_close"},
    "next_open": {"entry_time": "next_open"},
    "next_close": {"entry_time": "next_close"},
    "intraday_limit": {"entry_time": "intraday", "entry_limit": "C - 0.25"},
}
_SIZING = {
    "shares": {"qty_type": "shares", "quantity": 10.0},
    "percent": {"qty_type": "percent", "quantity": 0.5},
    "money": {"qty_type": "money", "quantity": 20_000.0},
}


def _real(**overrides) -> AdvancedStrategy:
    spec = dict(name="Real", side="long", entry_setup="C > C[1]", setup_score="1",
                exit_rule="BarsHeld >= 2", entry_time="next_open", qty_type="percent",
                quantity=0.5, max_positions=1)
    spec.update(overrides)
    return AdvancedStrategy(**spec)


def _tracker(clock: str) -> AdvancedStrategy:
    spec = dict(name="Shadow", side="long", entry_setup="C > C[1]", setup_score="1",
                exit_rule="BarsHeld >= 1", entry_time="next_open", qty_type="shares",
                quantity=1.0, max_positions=1, is_tracker=True)
    spec.update(_TRACKER_CLOCKS[clock])
    return AdvancedStrategy(**spec)


def _run(strategies, options):
    captured = {}
    real_simulation = run_module.run_simulation

    def capture(portfolio, **kwargs):
        captured["portfolio"] = portfolio
        state = real_simulation(portfolio, **kwargs)
        captured["state"] = state
        return state

    run_module.run_simulation = capture
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, _frame(), 100_000.0, dict(options))
    finally:
        run_module.run_simulation = real_simulation
    rows = {row["strategy_name"]: row for row in (result if isinstance(result, list) else [result])}
    return rows, captured["portfolio"], captured["state"]


def _same_value(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _assert_same_trades(together, alone) -> None:
    assert len(together) == len(alone)
    for got, expected in zip(together, alone):
        assert sorted(got) == sorted(expected)
        different = [key for key in expected if not _same_value(got[key], expected[key])]
        assert not different, {key: (got[key], expected[key]) for key in different}


def _assert_real_unchanged(
    real: AdvancedStrategy, clock: str, options: dict, bar_core: str, *, core_runs: bool
) -> None:
    options = {**options, "bar_core": bar_core}
    alone, alone_portfolio, alone_state = _run([real], options)
    together, portfolio, state = _run([_tracker(clock), real], options)
    if bar_core == "auto" and core_runs:
        assert alone_state.core_path == "core"
        assert state.core_path == "core"
    assert alone_portfolio.strategies[0].execution_source_rows is None
    compiled_real = portfolio.strategies[1]
    assert compiled_real.execution_source_rows is None
    assert compiled_real.decision_mask is None
    assert compiled_real.next_open_source_rows is None
    assert compiled_real.next_close_source_rows is None
    assert portfolio.strategies[0].execution_source_rows is not None
    assert alone["Real"]["trades"], "the case must trade"
    _assert_same_trades(together["Real"]["trades"], alone["Real"]["trades"])
    np.testing.assert_array_equal(
        together["PORTFOLIO"]["equity_curve"], alone["Real"]["portfolio_equity_curve"]
    )
    np.testing.assert_array_equal(together["Real"]["equity_curve"], alone["Real"]["equity_curve"])
    assert together["Shadow"]["trades"]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("entry", sorted(_ENTRIES))
@pytest.mark.parametrize("clock", sorted(_TRACKER_CLOCKS))
def test_tracker_clock_keeps_real_on_single_clock_path(clock, entry, mode, bar_core):
    _assert_real_unchanged(
        _real(**_ENTRIES[entry]), clock, {**_BASE, **_MODES[mode]}, bar_core, core_runs=True
    )


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("sizing", sorted(_SIZING))
@pytest.mark.parametrize("real_clock", [None, "1h"])
def test_tracker_clock_keeps_real_sizing_and_modes(real_clock, sizing, mode, bar_core):
    real = _real(entry_time="this_close", decision_timeframe=real_clock, **_SIZING[sizing])
    _assert_real_unchanged(
        real, "tf_1d", {**_BASE, **_MODES[mode]}, bar_core, core_runs=True
    )
