"""Row 36: NextOpen price orders and stop-limit entries on the Rust core, exactly as the Python loop (bar_core="off").

A stop-limit entry takes the route of a single price order of its timing ([PY] _resolve_stop_limit_order on the
order's fill bar): a Day order, an AllowMissingBar carry, an Intraday order on a managed clock (Daily or 4h over
hourly bars). Across a split its two legs follow the working order's units ([PY] pend_entry_stop_px /
pend_entry_limit_px / ratio). An explicit NextOpen price order (filled only at the open) is a Day order or an
AllowMissingBar carry the same way. Refused by name: an explicit NextOpen price order on a managed clock (C8: Python
raises), Weekly price orders (they wait for the weekly execution-clock work), Daily-only (coarse) symbols, and the
sequential selector.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.test_rust_core_batch_b import _frame, _hourly
from tests.test_rust_core_target import _assert_strict, _python, _rows

pytest.importorskip("photon_rust_core")

BASE = {"timeframe": "1d", "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
        "fee_model": "commission", "commission_fixed": 1.0, "bar_core": "off", "include_refused_entries": True,
        "entry_order_days": 3}
HOURLY = {**BASE, "timeframe": "1h", "bar_label": "end"}
# red: on the base every lifted shape met spec.py _check_price_orders' "... with carried or managed-clock orders are
# unsupported" (the split one "... with split adjustments to working orders are unsupported")
STOP_LIMIT_LONG = dict(entry_stop="H * 1.001", entry_limit="H * 1.005")
STOP_LIMIT_SHORT = dict(entry_stop="L * 0.999", entry_limit="L * 0.995")


def _strict(strategies, frame, options):
    reference, candidate = _assert_strict(strategies, frame, 100_000., options)
    assert [row.get("refused_entries") for row in _rows(reference)] == [
        row.get("refused_entries") for row in _rows(candidate)]
    return reference


def _trades(result):
    return sum(len(row.get("trades") or []) for row in _rows(result) if row.get("strategy_name") != "PORTFOLIO")


def _gappy(frame, seed=3, rate=0.15):
    rng = np.random.default_rng(seed)
    return frame.drop([(d, s) for d, s in frame.index if s != "A" and rng.random() < rate])


# ---- managed clocks: Intraday stop-limits on Daily / 4h clocks over hourly bars (C8) --------------------------------

@pytest.mark.parametrize("clock", ["1d", "4h"])
def test_intraday_stop_limit_on_a_managed_clock(clock):
    clocked = AdvancedStrategy(name="c", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                               qty_type="shares", quantity=10, max_positions=2, decision_timeframe=clock,
                               **STOP_LIMIT_LONG)
    base_clock = AdvancedStrategy(name="h", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3",
                                  qty_type="shares", quantity=5, max_positions=2, **STOP_LIMIT_SHORT)
    reference = _strict([clocked, base_clock], _hourly(days=20, symbols=("A", "B", "C")), HOURLY)
    assert _trades(reference) > 10


def test_explicit_next_open_price_order_on_a_managed_clock_is_python_s_error():
    """C8: [PY] compiler.py takes Intraday price entries only on a scheduled clock; the run reaches its error."""
    build = lambda: [AdvancedStrategy(name="n", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",  # noqa: E731
                                      qty_type="shares", quantity=10, decision_timeframe="1d", entry_time="next_open",
                                      entry_limit="C * 0.998")]
    frame = _hourly(days=10)
    with pytest.raises(ValueError, match="scheduled clock execution"):
        _python(build(), frame, 100_000., HOURLY)
    with pytest.raises(RustFallbackRefused, match="NextOpen price orders on a managed clock are refused by the Python"):
        run_backtest(build(), frame, 100_000., {**HOURLY, "core": "rust_only"})


# ---- Day orders ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("base", ["1h", "1d"])
@pytest.mark.parametrize("entry", [STOP_LIMIT_LONG, {"entry_limit": "C * 0.998", "entry_time": "next_open"},
                                   {"entry_stop": "H * 1.001", "entry_time": "next_open"}],
                         ids=["stop_limit", "next_open_limit", "next_open_stop"])
def test_day_price_orders_on_the_test_clock(base, entry):
    frame = _hourly(days=20, symbols=("A", "B", "C")) if base == "1h" else _frame(n=120)
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 4", qty_type="shares",
                         quantity=10, max_positions=3, entry_order_tif="day", **entry)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=5, max_positions=2, entry_order_tif="day", **STOP_LIMIT_SHORT)
    reference = _strict([a, b], frame, HOURLY if base == "1h" else BASE)
    assert _trades(reference) > 10


# ---- AllowMissingBar -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("base", ["1h", "1d"])
@pytest.mark.parametrize("entry", [STOP_LIMIT_LONG, {"entry_limit": "C * 0.998", "entry_time": "next_open"}],
                         ids=["stop_limit", "next_open_limit"])
def test_allow_missing_bar_price_orders(base, entry):
    frame = _gappy(_hourly(days=20, symbols=("A", "B", "C")) if base == "1h" else _frame(n=120))
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 4", qty_type="shares",
                         quantity=10, max_positions=3, allow_missing_bar=True, **entry)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=5, max_positions=2, allow_missing_bar=True, **STOP_LIMIT_SHORT)
    reference = _strict([a, b], frame, HOURLY if base == "1h" else BASE)
    assert _trades(reference) > 10


# ---- split inside a resting stop-limit -------------------------------------------------------------------------------

def _split_frame():
    """A at 100 until a 2:1 split on row 6 (prices halve); row 7 trades up to 53. The stop-limit set on row 3 (stop
    105, limit 108) rests: in post-split units 52.5 / 54, so row 7 fills it at its stop 52.5 only when both legs
    follow the split."""
    dates = pd.bdate_range("2024-01-02", periods=12)
    o = np.full(12, 100.0)
    h, l, c = o + 1.0, o - 1.0, o.copy()
    o[6:], h[6:], l[6:], c[6:] = 50.0, 50.5, 49.5, 50.0
    h[7], c[7] = 53.0, 52.0
    frame = pd.DataFrame({"O": o, "H": h, "L": l, "C": c, "V": 1e6, "split_ratio": 1.0},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    frame.iloc[6, frame.columns.get_loc("split_ratio")] = 2.0
    return frame


def test_resting_stop_limit_follows_a_split():
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="BarNum == 3", entry_stop="C * 1.05",
                                entry_limit="C * 1.08", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10,
                                max_positions=1)
    options = {**BASE, "entry_order_days": 6, "corporate_action_policy": "separate_actions"}
    reference = _strict([strategy], _split_frame(), options)
    trades = _rows(reference)[0]["trades"]
    assert len(trades) == 1 and trades[0]["entry_price"] == 52.5


# ---- still refused by name -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_weekly_stop_limit_stays_refused(core):
    # A Weekly clock of a Daily test runs [PY]'s legacy clock slice (543 row 37, sessions.prepare): the Python engine
    # itself rejects price entries there, and Rust raises the same error before any run (no Rust run, no fallback)
    strategy = AdvancedStrategy(name="w", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                qty_type="shares", quantity=10, decision_timeframe="1w", **STOP_LIMIT_LONG)
    with pytest.raises(ValueError, match="does not support entry_limit, entry_stop in the market-order clock slice"):
        run_backtest(strategy, _frame(n=120), 100_000., {**BASE, "core": core})


@pytest.mark.parametrize("own,reason", [
    (None, r"on Daily-only \(coarse\) symbols"),  # trading the coarse symbols: the earlier general price-entry refusal
    ({"symbols": ["F00"], "decision_timeframe": "30m"}, r"beside Daily-only \(coarse\) symbols"),  # a fine symbol
])
def test_stop_limit_beside_coarse_symbols_stays_refused(own, reason):
    strategies, frame, options, capital = corpus.coarse_case(1, "gaps")[:4]
    strategies = [replace(strategies[0], entry_time="intraday", entry_stop="C * 1.002", entry_limit="C * 1.006",
                          **(own or {})), *strategies[1:]]
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(strategies, frame, capital, {**options, "core": "rust_only"})


def test_sequential_stop_limit_stays_refused():
    strategy = AdvancedStrategy(name="q", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                qty_type="shares", quantity=10, **STOP_LIMIT_LONG)
    with pytest.raises(RustFallbackRefused, match="stop-limit entries require the RealTest selector"):
        run_backtest(strategy, _frame(n=60), 100_000.,
                     {**BASE, "selector_mode": "sequential", "allocator_mode": "sequential", "core": "rust_only"})
