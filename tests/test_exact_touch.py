"""A stop or limit is touched by the bar price equal to its level, on entries and exits, on every core.

Bars are stored as float32 and levels are float64, so 9.79 reads as 9.789999961853027 in a bar. The raw comparison
missed that touch at 384 of 800 cent prices (exits always, entries without a price step). RealTest fills all 800.
A bar that stops one float32 step short of the level never touches it."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

CORES = [("python", "off"), ("python", "auto"), ("rust_only", "off")]
CENTS = np.arange(1001, 1065)  # 10.01 .. 10.64: float32 stores 31 of them above and 30 below the cent price
STORED = (CENTS / 100).astype(np.float32)
LEGS = list(itertools.product(("stop", "limit"), ("long", "short")))
TOUCH = 3  # the bar that reaches the level


def _above(family, kind, side):
    return ((kind == "stop") == (side == "long")) == (family == "entry")


def _frame(above, where="extreme", short_of=False):
    away = -np.inf if above else np.inf
    level = np.nextafter(STORED, np.float32(away)).astype(float) if short_of else STORED.astype(float)
    base = CENTS / 100 + (-0.5 if above else 0.5)
    bars = {name: np.tile(base + shift, (6, 1)) for name, shift in (("O", 0.0), ("H", 0.25), ("L", -0.25), ("C", 0.0))}
    bars["H" if above else "L"][TOUCH] = level
    if where != "extreme":
        bars[where][TOUCH] = level
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=6), [f"S{k}" for k in CENTS]],
                                       names=["date", "symbol"])
    return pd.DataFrame({**{name: values.ravel() for name, values in bars.items()}, "V": 1e6,
                         "Cents": np.tile(CENTS, 6).astype(float)}, index=index)


def _trades(core, bar_core, frame, side, **fields):
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    count = len(CENTS)
    strategy = AdvancedStrategy(**{"name": "s", "side": side, "quantity": 4, "qty_type": "shares", "exit_rule": "0",
                                   "entry_setup": "BarNum == 1", "entry_time": "next_open", "max_positions": count,
                                   "max_per_turn": count, "max_setups": count, **fields})
    result = run_backtest([strategy], frame, initial_capital=1e9,
                          options={"core": core, "bar_core": bar_core, "liquidate_on_end": "entry_time" in fields})
    result = result[0] if isinstance(result, list) else result
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return result["trades"]


@pytest.mark.parametrize("price_round", ["0.01", None])
@pytest.mark.parametrize("core,bar_core", CORES)
def test_every_exact_touch_fills_and_no_near_miss_does(core, bar_core, price_round):
    for (kind, side), short_of in itertools.product(LEGS, (False, True)):
        expected = 0 if short_of else len(CENTS)
        frame = _frame(_above("exit", kind, side), short_of=short_of)
        trades = _trades(core, bar_core, frame, side, price_round=price_round, **{f"exit_{kind}": "Cents / 100"})
        assert [t["exit_kind"] for t in trades] == [kind] * expected, ("exit", kind, side, short_of)
        assert {t["exit_date"] for t in trades} <= {TOUCH}
        frame = _frame(_above("entry", kind, side), short_of=short_of)
        trades = _trades(core, bar_core, frame, side, price_round=price_round, entry_setup=f"BarNum == {TOUCH}",
                         entry_time=None, **{f"entry_{kind}": "Cents / 100"})
        assert [t["entry_kind"] for t in trades] == [kind] * expected, ("entry", kind, side, short_of)


@pytest.mark.parametrize("core,bar_core", CORES)
def test_a_limit_with_an_extra_fills_when_the_bar_reaches_the_extra_price(core, bar_core):
    """RealTest fills all 800 of these as well; a bar one step short of the extra price does not fill."""
    for side, short_of in itertools.product(("long", "short"), (False, True)):
        level = f"Cents / 100 {'+' if side == 'long' else '-'} 0.05"
        trades = _trades(core, bar_core, _frame(side == "short", short_of=short_of), side, price_round="0.01",
                         entry_setup=f"BarNum == {TOUCH}", entry_time=None, entry_limit=level, limit_extra="0.05")
        assert len(trades) == (0 if short_of else len(CENTS)), (side, short_of)


@pytest.mark.parametrize("time", ["this_close", "next_close", "next_open"])
@pytest.mark.parametrize("core,bar_core", CORES)
def test_close_judged_exits_use_the_same_rule(core, bar_core, time):
    for (kind, side), short_of in itertools.product(LEGS, (False, True)):
        trades = _trades(core, bar_core, _frame(_above("exit", kind, side), "C", short_of), side,
                         **{f"exit_{kind}": "Cents / 100", f"exit_{kind}_time": time})
        assert len(trades) == (0 if short_of else len(CENTS)), (kind, side, short_of)


@pytest.mark.parametrize("core,bar_core", CORES)
def test_an_open_exactly_at_the_level_fills_at_the_open(core, bar_core):
    for kind, side in LEGS:
        trades = _trades(core, bar_core, _frame(_above("exit", kind, side), "O"), side, price_round="0.01",
                         **{f"exit_{kind}": "Cents / 100"})
        filled = {int(t["symbol"][1:]): t for t in trades}
        assert [filled[k]["raw_exit_price"] for k in CENTS] == STORED.astype(float).tolist()


@pytest.mark.parametrize("core,bar_core", CORES)
def test_an_open_at_the_stop_exits_there_before_the_target(core, bar_core):
    """A falling bar takes a long's target first, unless it opened at the stop."""
    frame = _frame(False, "O")
    frame.loc[(frame.index.levels[0][TOUCH], slice(None)), "H"] = CENTS / 100 + 1.0
    frame.loc[(frame.index.levels[0][TOUCH], slice(None)), "L"] = CENTS / 100 - 0.5
    frame.loc[(frame.index.levels[0][TOUCH], slice(None)), "C"] = CENTS / 100 - 0.25
    trades = _trades(core, bar_core, frame, "long", exit_stop="Cents / 100", exit_limit="Cents / 100 + 0.9")
    assert [t["exit_kind"] for t in trades] == ["stop"] * len(CENTS)


@pytest.mark.parametrize("core,bar_core", CORES)
def test_same_bar_scale_out_and_moving_exits_use_the_same_rule(core, bar_core):
    count = len(CENTS)
    # a limit entry and its stop on one bar, both reached exactly
    frame = _frame(False)
    trades = _trades(core, bar_core, frame, "long", entry_setup=f"BarNum == {TOUCH}", entry_time=None,
                     entry_limit="Cents / 100 + 0.2", exit_stop="Cents / 100", price_round="0.01")
    assert [(t["entry_date"], t["exit_date"], t["exit_kind"]) for t in trades] == [(TOUCH, TOUCH, "stop")] * count
    # half of the position at the target
    trades = _trades(core, bar_core, _frame(True), "long", exit_limit="Cents / 100", exit_limit_qty="0.5")
    assert [(t["shares"], t["exit_kind"]) for t in trades] == [(2.0, "limit")] * count
    # a stop that moves up a cent each bar and arrives at the level on the bar that touches it
    trades = _trades(core, bar_core, frame, "long", exit_stop=f"Cents / 100 + 0.01 * (BarsHeld - {TOUCH - 1})")
    assert [(t["exit_date"], t["exit_kind"]) for t in trades] == [(TOUCH, "stop")] * count
