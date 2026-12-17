"""P5 Slice B: scheduled rebalance — trim over-weight active positions toward per-strategy target.

v1 is trim-only (de-risk over-weight names); the calendar boundary logic itself is unit-tested in
test_rebalance_calendar. Off (rebalance_mode="none") => byte-identical (see test_p5_byte_identity).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(name="p", side="long", max_positions=4, qty=100.0):
    class _S:
        pass
    s = _S()
    s.name = name
    s.side = side
    s.max_positions = max_positions
    s.qty_type = "shares"
    s.quantity = qty
    s.entry_setup = "entry"
    s.setup_score = "1"
    s.entry_limit = None
    s.entry_stop = None
    s.exit_rule = "0"   # hold until rebalance trim / EOD
    s.allow_pyramid = False
    s.max_pyramid = 0
    return s


def _mats(prices, signal_bar=0):
    """prices: (d, n) per-symbol close path. Flat-within-bar OHLC. Entry on `signal_bar` for all syms."""
    C = np.asarray(prices, dtype=np.float64)
    d, n = C.shape
    O = C.copy()
    entry = np.zeros((d, n), dtype=bool)
    entry[signal_bar, :] = True
    return {"O": O, "H": C + 0.01, "L": C - 0.01, "C": C,
            "V": np.full((d, n), 1e9, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}


def _run(prices, *, mode="none", freq="monthly", threshold=5.0, weights=None,
         dates=None, cap=1e5):
    strat = _strat()
    p = compile_portfolio([strat], _mats(prices), options={"use_prev_bar_for_entries": False},
                          initial_capital=cap)
    if dates is not None:
        # engine stores bar_dates as a list (see driver `bar_dates or []`); a raw ndarray breaks it
        p.bar_dates = list(dates)
    opts = {"liquidate_on_end": True, "rebalance_mode": mode,
            "rebalance_frequency": freq, "rebalance_threshold_pct": threshold}
    if weights is not None:
        opts["rebalance_target_weights"] = weights
    return run_simulation(p, selector_mode="realtest", options=opts)


def _trims(st):
    return [t for t in st.trades[0] if t.get("exit_kind") == "rebalance_trim"]


def test_rebalance_off_no_trims():
    # mode="none" (default) => no rebalance activity at all.
    prices = np.tile([50.0, 150.0], (6, 1))
    st = _run(prices, mode="none")
    assert _trims(st) == []


def test_threshold_trims_only_overweight_position():
    # sym0 100sh@50 = $5k (5% of $100k), sym1 100sh@150 = $15k (15%). Target gross 20% => 10% per
    # position. sym1 is over-weight (15%>10%) and must be trimmed back to ~10% (=$10k => 66.67sh);
    # sym0 is under-weight (trim-only => left alone).
    prices = np.tile([50.0, 150.0], (6, 1))
    st = _run(prices, mode="threshold", threshold=2.0, weights={"p": 0.20})
    trims = _trims(st)
    assert len(trims) >= 1
    assert all(int(t["symbol_idx"]) == 1 for t in trims)        # only the over-weight sym1 trimmed
    # after the trim sym1 holds ~ $10k / $150 = 66.67 sh; the trim removed ~33.33 sh
    trimmed_sh = sum(float(t["shares"]) for t in trims)
    assert abs(trimmed_sh - (100.0 - 10000.0 / 150.0)) < 0.5


def test_threshold_within_band_no_trim():
    # Both positions already near the 10% target within the band => no trim. sym0 100sh@90=$9k(9%),
    # sym1 100sh@110=$11k(11%); target 20% => 10% each; drift 1% < 3% band.
    prices = np.tile([90.0, 110.0], (6, 1))
    st = _run(prices, mode="threshold", threshold=3.0, weights={"p": 0.20})
    assert _trims(st) == []


def test_equal_weight_default_when_no_target_dict():
    # No target dict => equal-weight across (one) strategy => target gross = 100% of equity. With only
    # ~20% invested, every position is far UNDER target => trim-only does nothing.
    prices = np.tile([50.0, 150.0], (6, 1))
    st = _run(prices, mode="threshold", threshold=2.0, weights=None)
    assert _trims(st) == []


def test_calendar_trims_on_month_boundary():
    # Daily bars crossing Jan->Feb; the rebalance fires on Feb-1 and trims the over-weight sym1.
    d = 40
    prices = np.tile([50.0, 150.0], (d, 1))
    dates = pd.date_range("2024-01-20", periods=d, freq="D")
    st = _run(prices, mode="calendar", freq="monthly", weights={"p": 0.20}, dates=dates)
    trims = _trims(st)
    assert len(trims) >= 1
    assert all(int(t["symbol_idx"]) == 1 for t in trims)
    # the trim must land on the first February bar
    feb1_pos = int(np.where((dates.month == 2) & (dates.day == 1))[0][0])
    assert any(int(t["exit_date"]) == feb1_pos for t in trims)


def test_calendar_without_bar_dates_disabled():
    # calendar mode with no bar_dates must safely disable (warn) rather than crash; no trims.
    prices = np.tile([50.0, 150.0], (6, 1))
    st = _run(prices, mode="calendar", freq="monthly", weights={"p": 0.20}, dates=None)
    assert _trims(st) == []
    assert np.all(np.isfinite(st.equity_curves))


def test_invalid_mode_disables():
    # Codex r-rebal #7: a typo'd mode must warn + disable, not silently no-op an enabled feature.
    prices = np.tile([50.0, 150.0], (6, 1))
    st = _run(prices, mode="calender", weights={"p": 0.20})  # typo
    assert _trims(st) == []
    assert np.all(np.isfinite(st.equity_curves))


def test_bad_weights_container_disables():
    # Codex r-rebal #4: a non-dict weights container must disable, not silently equal-weight.
    prices = np.tile([50.0, 150.0], (6, 1))
    st = _run(prices, mode="threshold", threshold=2.0, weights=[0.2, 0.2])  # list, not dict
    assert _trims(st) == []


def test_calendar_misaligned_dates_disabled():
    # Codex r-rebal #5: bar_dates not aligned to the bar grid must disable (no OOB indexing), no trims.
    prices = np.tile([50.0, 150.0], (6, 1))
    short_dates = pd.date_range("2024-01-28", periods=3, freq="D")  # len 3 != 6 bars
    st = _run(prices, mode="calendar", freq="monthly", weights={"p": 0.20}, dates=short_dates)
    assert _trims(st) == []
    assert np.all(np.isfinite(st.equity_curves))
