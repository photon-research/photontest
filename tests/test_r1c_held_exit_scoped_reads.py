"""R1c: a held position's resting stop or limit (and its ExitQty) is set before the bar trades, so
the account, strategy and scoped reads in its formula (AccountEquity, OwnEquity, StrategyEquity,
StrategyM2M, Extern(@scope, RTExposure)) see the positions, cash and commission from before the bar's
entries, as R1/R1b's Cash, counts and period entries. Exits attached to a new entry read after it.
The setup is R1's: only B's bar-2 low changes (whether B's buy limit at 99 fills); A's decision on
bar 2 must not move."""
from __future__ import annotations

import pytest

from photontest.advanced_strategy import AdvancedStrategy

from tests.test_r1_resting_stop_entry_lookahead import _buyer, _holder, _one_strategy, _run, rust_strict

# B's fill: 10 shares at 99 marked at the formula bar's close of 100 (+10 equity, +1,000 exposure)
_LEVELS = [
    ("two", "if(AccountEquity > 10005, 101, 50)"),
    ("one", "if(OwnEquity > 10005, 101, 50)"),
    ("one", "if(StrategyEquity > 10005, 101, 50)"),
    ("one", "if(StrategyM2M > 5, 101, 50)"),
    ("one", "if(RTExposure > 0.15, 101, 50)"),
    ("two", "if(Extern(@b, RTExposure) > 0, 101, 50)"),
    ("two", "if(Extern(@combined, RTExposure) > Extern(@a, RTExposure), 101, 50)"),
]


def _a_rows(kind, level, bar_core, low_b, **kw):
    if kind == "two":
        return _run([_holder(level, **kw), _buyer()], bar_core=bar_core, low_b=low_b)
    return [r for r in _run([_one_strategy(level, **kw)], bar_core=bar_core, low_b=low_b) if r[1] == 0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("kind,level", _LEVELS)
def test_held_stop_does_not_read_a_later_intrabar_entry(kind, level, bar_core):
    # with look-ahead A's stop turns to 101 once B fills and A "exits" at its earlier open of 100
    calm = _a_rows(kind, level, bar_core, 99.5)
    fill = _a_rows(kind, level, bar_core, 98.0)
    assert calm == []
    assert fill == calm


# the core does not run AccountEquity in ExitQty (unsupported exit qty op), so that one is loop-only
@pytest.mark.parametrize("kind,qty,bar_core", [("two", "if(AccountEquity > 10005, 0.5, 1)", "off"),
                                               ("two", "if(Extern(@b, RTExposure) > 0, 0.5, 1)", "off"),
                                               ("two", "if(Extern(@b, RTExposure) > 0, 0.5, 1)", "auto")])
def test_held_exit_qty_does_not_read_a_later_intrabar_entry(kind, qty, bar_core):
    # A's stop at 100 trades on bar 2 either way; its ExitQty must stay the opening one (all)
    calm = _a_rows(kind, "if(BarsHeld >= 2, 100, 50)", bar_core, 99.5, exit_qty=qty)
    fill = _a_rows(kind, "if(BarsHeld >= 2, 100, 50)", bar_core, 98.0, exit_qty=qty)
    assert calm == [(0, 0, 0, 2, "stop", 100.0, 10.0)]
    assert fill == calm


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("level", ["if(AccountEquity > 10005, 98.5, 50)", "if(Extern(@b, RTExposure) > 0, 98.5, 50)"])
def test_attached_stop_of_the_new_entry_reads_the_account_after_it(level, bar_core):
    # B's own stop is attached to its bar-2 limit fill at 99 and sees that position
    fill = _run([_holder("50"), _buyer(exit_stop=level)], bar_core=bar_core, low_b=98.0)
    assert fill == [(1, 1, 2, 2, "stop", 98.5, 10.0)]


def _rust_exposure_case(entry_setup: str, qty: str, **order):
    # one strategy: A (price 100) from row 1, B (price 50) enters on a later row; A's stop trades on row 4
    import pandas as pd

    def panel(symbol, k):
        dates = pd.bdate_range("2024-09-03", periods=8)
        return pd.DataFrame(dict(O=100. * k, H=100.4 * k, L=99.6 * k, C=100. * k, V=1000.),
                            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
    frame = pd.concat([panel("A", 1.0), panel("B", 0.5)]).sort_index()
    build = lambda: [AdvancedStrategy(
        name="a", side="long", entry_setup=entry_setup, exit_rule="BarsHeld >= 9",
        exit_stop="if(BarsHeld >= 3, C * 1.005, C * 0.5)", exit_qty=qty, qty_type="shares", quantity=10.,
        max_positions=2, **order)]
    options = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
                   bar_core="off")
    # 8b B: with limit entries, the attached exits read the opening account with their own fill on both engines
    reference = rust_strict(build, frame, options)
    return [(t["symbol"], t["entry_date"], t["exit_date"], t["exit_kind"], abs(t["shares"])) for t in reference["trades"]]


@pytest.mark.parametrize("qty", ["if(RTExposure > 0.12, 0.5, 1)", "if(Extern(@combined, RTExposure) > 0.12, 0.5, 1)"])
def test_rust_sets_a_held_exit_qty_reading_rtexposure_before_a_later_entry(qty):
    # Wave S (P7-W): A's ExitQty is set after the open phase, before B's intrabar limit fill on row 4 (exposure 0.10,
    # not 0.15), on both engines: A exits all
    rows = _rust_exposure_case("(BarNum == 1 and C > 75) or (BarNum == 4 and C < 75)", qty, entry_limit="C * 0.999")
    assert [r for r in rows if r[0] == "A"] == [("A", 1, 4, "stop", 10.0)]


def test_rust_rtexposure_exit_qty_when_no_entry_meets_a_held_position():
    # both enter on row 1 and nothing enters later
    _rust_exposure_case("BarNum == 1", "if(RTExposure > 0.12, 0.5, 1)")


def _target_run(level, timing, change, fill, bar_core):
    # G2: A holds AAA from bar 0 with a resting stop; target-mode B holds 10 BBB and on bar 2 its NextClose
    # (decided on bar 1) or ThisClose (reads bar 2's close) target fill resizes it to 20 or closes it. That
    # fill runs before the intrabar pass but at bar 2's close: A's bar-2 stop must not read it.
    import numpy as np
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    d = 4
    o, h, low, c = (np.full((d, 2), 100.0) for _ in range(4))
    h += 1.0
    low -= 0.5
    entry_a = np.zeros((d, 2), dtype=bool)
    entry_a[0, 0] = True
    tgt = np.full((d, 2), 10.0)
    new_qty = 20.0 if change == "resize" else 0.0
    if timing == "this_close":
        if fill:
            c[2, 1] = 99.6
        qty = f"if(C < 99.8, {new_qty:g}, 10)"
    else:
        if fill:
            tgt[1:, 1] = new_qty
        qty = "tgt_b"
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((d, 2), 1e6),
            "is_in_universe": np.ones((d, 2), dtype=bool), "entry_a": entry_a, "tgt_b": tgt,
            "false_mat": np.zeros((d, 2), dtype=bool)}
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", exit_rule="false_mat",
                         exit_stop=level, max_positions=2, qty_type="shares", quantity=10.0, symbols=["AAA"])
    b = AdvancedStrategy(name="b", position_mode="target", side="long", entry_setup="", exit_rule="",
                         quantity_expr=qty, qty_type="shares", entry_time=timing, exit_time=timing,
                         symbols=["BBB"])
    portfolio = compile_portfolio([a, b], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=10_000.0, symbols=["AAA", "BBB"])
    state = run_simulation(portfolio, selector_mode="sequential", options={
        "bar_core": bar_core, "fee_bps": 0.0, "slippage_bps": 0.0, "liquidate_on_end": False})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    fills = [(int(f["bar_index"]), float(f["signed_quantity"])) for f in state.target_state.fills
             if f.get("strategy_name") == "b" and f.get("record_type") != "target_external_fill"]
    assert any(bar == 2 for bar, _ in fills) == fill  # the control: B fills on bar 2 only when asked
    return [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in state.trades[0] if t["exit_date"] <= 2]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("timing,change,level", [
    ("next_close", "resize", "if(AccountEquity > 10002, 101, 50)"),
    ("next_close", "resize", "if(Extern(@b, RTExposure) > 0.15, 101, 50)"),
    ("this_close", "resize", "if(AccountEquity > 10002, 101, 50)"),
    ("this_close", "resize", "if(Extern(@b, RTExposure) > 0.15, 101, 50)"),
    ("next_close", "close", "if(Extern(@combined, RTExposure) > 0.15, 101, 50)"),
])
def test_held_stop_does_not_read_a_later_target_close_fill(timing, change, level, bar_core):
    calm = _target_run(level, timing, change, False, bar_core)
    fill = _target_run(level, timing, change, True, bar_core)
    assert fill == calm
