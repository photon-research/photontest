"""W2-0b scale-out legs, common form: the engine rules live builds on (both cores, Python's loop and bar core).

R1 a leg's ExitQty reads the actual entry fill (FillPrice), its level the order-price anchor of a limit filled
below its price; R2 a leg sized to nothing never takes the bar from the other leg; R5 a failed target ExitQty
drops the target and warns, the stop stays; R6 a session_close rule reads the position before a same-close level
fill (ExitNum 0); R7 a partial close-qualified level on the session's last bar keeps the remainder's session close.
"""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

CORES = [("python", "off"), ("python", "auto"), ("rust_only", "off")]


def _frame(rows):
    dates = pd.date_range("2025-01-06 00:00", periods=len(rows), freq="h", tz="UTC")
    o, h, l, c = zip(*rows)
    frame = pd.DataFrame({"O": o, "H": h, "L": l, "C": c, "V": 1000.0},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _trades(core, bar_core, rows, options=None, **fields):
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    strategy = AdvancedStrategy(**{"name": "P", "side": "long", "entry_setup": "BarNum = 1", "exit_rule": "0",
                                   "qty_type": "shares", "quantity": 100, "max_positions": 1, **fields})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, _frame(rows), options={"timeframe": "1h", "bar_label": "end", "core": core,
                                                               "market": "crypto", "bar_core": bar_core,
                                                               **(options or {})})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(t["exit_date"], t["shares"], round(t["exit_price"], 6), t["exit_kind"]) for t in result["trades"]]


FLAT = (100.0, 100.5, 99.5, 100.0)


@pytest.mark.parametrize("core,bar_core", CORES)
@pytest.mark.parametrize("kind", ["stop", "limit"])
def test_entry_bar_leg_quantity_reads_the_fill_and_its_level_the_order_price(core, bar_core, kind):
    """A buy limit at 100 fills at the 90 open: "45 / FillPrice" sizes 50 of 100 shares (the fill), and the level
    reads the order's 100 (a stop at 95 fills at the 90 fill; a target at 102 rests above it). Rust sized 45."""
    rows = [(101, 102, 100.5, 101)] * 3 + [(90, 103 if kind == "limit" else 92, 84, 91)] + [(95, 96, 94, 95)] * 4
    legs = ({"exit_stop": "FillPrice * 0.95", "exit_stop_qty": "45 / FillPrice"} if kind == "stop"
            else {"exit_limit": "FillPrice * 1.02", "exit_limit_qty": "45 / FillPrice"})
    first = _trades(core, bar_core, rows, entry_setup="BarNum = 3", entry_limit="100", **legs)[0]
    assert first == (3, 50.0, 90.0 if kind == "stop" else 102.0, kind)


@pytest.mark.parametrize("core,bar_core", CORES)
@pytest.mark.parametrize("kind", ["stop", "limit"])
def test_a_part_leg_sells_whole_lots_of_the_entry_step(core, bar_core, kind):
    """11 shares, a half leg, lot step 1: the leg sells 5 (rounded down, as live sells the venue's lots). A part
    stop sells half of what is left each time it fires (5, 3, 1: 2 still held); the part target sells 5 and the
    whole stop the other 6. Without a step the fraction is kept (5.5)."""
    rows = [FLAT] * 4 + [(100, 106, 94, 100), FLAT, (100, 100, 85, 86), (86, 86, 86, 86)]
    legs = ({"exit_stop": "95", "exit_stop_qty": "0.5", "exit_limit": "200"} if kind == "stop"
            else {"exit_stop": "90", "exit_limit": "105", "exit_limit_qty": "0.5"})
    trades = _trades(core, bar_core, rows, options={"qty_round_step": 1.0}, quantity=11, **legs)
    assert [(bar, shares) for bar, shares, _, _ in trades][:1] == [(4, 5.0)]
    assert [shares for _, shares, _, _ in trades] == ([5.0, 3.0, 1.0] if kind == "stop" else [5.0, 6.0])
    unrounded = _trades(core, bar_core, rows, quantity=11, **legs)
    assert unrounded[0][1] == 5.5


@pytest.mark.parametrize("core,bar_core", CORES)
def test_a_part_leg_rounds_its_decimal_product_before_the_lot_floor(core, bar_core):
    """M5: 100 x 0.29 is 28.999999999999996 in binary; the leg sells 29 (product rounded to 1e-9, then floored
    to the lot) on every core, as live sizes it (scheduled_exits.scale_out_target_quantity)."""
    rows = [FLAT] * 4 + [(100, 106, 94, 100), FLAT, (100, 100, 85, 86), (86, 86, 86, 86)]
    trades = _trades(core, bar_core, rows, options={"qty_round_step": 1.0}, quantity=100,
                     exit_stop="90", exit_limit="105", exit_limit_qty="0.29")
    assert [(bar, shares) for bar, shares, _, _ in trades][:1] == [(4, 29.0)]


@pytest.mark.parametrize("core,bar_core", CORES)
def test_a_target_sized_to_nothing_leaves_the_bar_to_the_stop(core, bar_core):
    """Both levels touch on one bar and the arbitration would pick the target; it sizes 0, so the stop fills."""
    rows = [FLAT] * 4 + [(100, 106, 89, 100), FLAT, FLAT]
    trades = _trades(core, bar_core, rows, exit_stop="90", exit_limit="105", exit_limit_qty="0")
    assert trades == [(4, 100.0, 90.0, "stop")]


@pytest.mark.parametrize("core,bar_core", CORES)
def test_a_failed_target_quantity_drops_the_target_and_keeps_the_stop(core, bar_core):
    """A target ExitQty that is not finite drops the target (it used to sell the whole position at the target);
    the whole stop still protects and fills later."""
    rows = [FLAT] * 4 + [(100, 106, 99, 100), FLAT, (100, 100, 85, 86), (86, 86, 86, 86)]
    trades = _trades(core, bar_core, rows, exit_stop="90", exit_limit="105", exit_limit_qty="1 / (C - 100)")
    assert trades == [(6, 100.0, 90.0, "stop")]


# Session-close cases on a one-minute equities clock (as tests/test_session_close_exit_1216.py).
TZ = "America/New_York"
SESSIONS = ("2026-11-25", "2026-11-27", "2026-11-30")
CLOCK = {"timeframe": "1m", "bar_label": "start", "timezone": TZ, "calendar": "XNYS"}


def _stamp(day, minute):
    return pd.Timestamp(f"{day} {minute}", tz=TZ)


def _panel():
    data = []
    for day, close in zip(SESSIONS, ("15:59", "12:59", "15:59")):
        for i, minute in enumerate(pd.date_range(_stamp(day, "09:30"), _stamp(day, close), freq="min")):
            price = 100.0 + i / 16
            data.append((minute, "AAA", price, price, price, price, 1_000))
    return pd.DataFrame(data, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def _session_run(core, data, **fields):
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    strategy = AdvancedStrategy(**{
        "name": "s", "side": "long", "qty_type": "shares", "quantity": 4, "max_positions": 1,
        "entry_setup": "Day == 25 and BarTime == 0931", "entry_time": "next_open", "exit_time": "session_close",
        "exit_stop": "99", "exit_stop_time": "this_close", "exit_stop_qty": "0.5", **fields})
    result = run_backtest([strategy], data, 10_000, {"core": core, **CLOCK, "fee_bps": 0.0, "slippage_bps": 0.0})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return sorted((str(result["bar_dates"][t["exit_date"]]), t["shares"], t["exit_kind"], t["raw_exit_price"])
                  for t in result["trades"])


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_session_close_rule_reads_exit_num_before_the_same_close_partial_level(core):
    """The 15:51 close qualifies the half stop and the rule decides on that bar: the rule reads ExitNum 0 (the
    position before the stop's fill), so the rest sells at the next bar's open (after the MOC deadline).
    Rust read ExitNum 1 after the fill and kept the rest."""
    data = _panel()
    signal, after = _stamp(SESSIONS[0], "15:51"), _stamp(SESSIONS[0], "15:52")
    data.loc[(signal, "AAA"), ["O", "H", "L", "C"]] = 98.0
    data.loc[(after, "AAA"), ["O", "H", "L", "C"]] = 101.0
    trades = _session_run(core, data, exit_rule="Day == 25 and BarTime == 1552 and ExitNum == 0")
    assert trades == [(str(signal), 2.0, "stop", 98.0), (str(after), 2.0, "market", 101.0)]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_partial_level_on_the_last_bar_keeps_the_queued_session_close(core):
    """Decided at 15:40 (before the MOC deadline) the exit is due at the 15:59 close; the half stop qualifies on
    that close too. The stop sells half and the queued session close still sells the rest at the same close
    (both cores used to drop it and carried the rest overnight)."""
    data = _panel()
    last = _stamp(SESSIONS[0], "15:59")
    data.loc[(last, "AAA"), ["O", "H", "L", "C"]] = 98.0
    trades = _session_run(core, data, exit_rule="Day == 25 and BarTime == 1541")
    assert trades == [(str(last), 2.0, "market", 98.0), (str(last), 2.0, "stop", 98.0)]
