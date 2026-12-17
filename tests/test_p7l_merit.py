"""P7-L merit fixes (raised by the Rust session), each on the Python loop and the compiled core.

M1a A plain Slippage formula of a strategy that can fill at a bar's open or intrabar passes the shared look-ahead
    check (only the fill bar's open and completed bars); one reading that bar's high, low, close or volume is refused
    with the strategy named. A strategy whose every fill is at a bar's close keeps any formula.
M1b FillPrice inside the plain Slippage formula is the current fill's raw price on entries and exits alike
    (as RealTest); a Photon-semantics exit no longer reads its entry's price.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
import photontest.engine.run as run_module


def _frame(rows):
    """rows: one (O, H, L, C, V) per daily bar of one symbol AAA."""
    dates = pd.bdate_range("2024-01-02", periods=len(rows))
    frame = pd.DataFrame(rows, columns=["O", "H", "L", "C", "V"])
    frame["date"], frame["symbol"] = dates, "AAA"
    return frame.set_index(["date", "symbol"])


def _run(frame, bar_core, monkeypatch, strategy, options=None):
    """One backtest on the loop (bar_core off) or the compiled core (auto); asserts the path taken."""
    states = []
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    result = run_module.run_backtest(strategy, frame, 1e9, {"bar_core": bar_core, **(options or {})})
    assert len(states) == 1
    assert states[0].core_path == ("core" if bar_core == "auto" else None)
    return result


def _strategy(**fields):
    base = dict(name="s", side="long", entry_setup="BarNum == 2", entry_time="next_open",
                exit_rule="BarsHeld >= 1", exit_time="next_open", qty_type="shares", quantity=10.0,
                max_positions=1)
    base.update(fields)
    return AdvancedStrategy(**base)


def _trade(result):
    trades = result["trades"]
    assert len(trades) == 1, trades
    return trades[0]


# BarNum == 2 decides on row 1; a NextOpen entry fills on row 2 (close 120 unknown at its open 100), exits on row 3.
ROWS = [(100.0, 101.0, 99.0, 100.0, 1e6)] * 2 + [(100.0, 130.0, 90.0, 120.0, 1e6)] + [(110.0, 111.0, 109.0, 110.0, 1e6)] * 4


# ── M1a ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("slippage", ["0.01 * C", "0.001 * V", "H - L", "0.1 * ATR(2)"])
def test_open_fill_slippage_reading_the_fill_bar_is_refused(slippage, bar_core, monkeypatch):
    with pytest.raises(ValueError, match=r"strategy 's'.*[Ss]lippage.*look-ahead"):
        _run(_frame(ROWS), bar_core, monkeypatch, _strategy(slippage=slippage))


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_intrabar_fill_slippage_reading_the_fill_bar_is_refused(bar_core, monkeypatch):
    strategy = _strategy(entry_time="this_close", exit_time="this_close", exit_stop="FillPrice * 0.5",
                         slippage="0.01 * C")
    with pytest.raises(ValueError, match=r"strategy 's'.*[Ss]lippage.*look-ahead"):
        _run(_frame(ROWS), bar_core, monkeypatch, strategy)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_open_fill_slippage_may_read_the_open_and_completed_bars(bar_core, monkeypatch):
    # Entry at row 2's open 100: slip 0.01*O + 0.01*C[1] = 1 + 1; the fill bar's close 120 is not read.
    trade = _trade(_run(_frame(ROWS), bar_core, monkeypatch, _strategy(slippage="if(IsExit, 0, 0.01 * O + 0.01 * C[1])")))
    assert trade["entry_price"] == pytest.approx(102.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_close_only_strategy_keeps_a_fill_bar_formula(bar_core, monkeypatch):
    # Every fill is at a close, so the fill bar's close is known: entry at row 1's close 100, slip 0.01*C = 1.
    strategy = _strategy(entry_time="this_close", exit_time="this_close", slippage="if(IsExit, 0, 0.01 * C)")
    assert _trade(_run(_frame(ROWS), bar_core, monkeypatch, strategy))["entry_price"] == pytest.approx(101.0)


# ── M1b ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("realtest_costs", [False, True])
def test_exit_slippage_fill_price_is_the_exit_raw_price(realtest_costs, bar_core, monkeypatch):
    # Entry at row 2's open 100, exit at row 3's open 110: an exit's FillPrice is 110, not the entry's 100.
    trade = _trade(_run(_frame(ROWS), bar_core, monkeypatch, _strategy(slippage="0.01 * FillPrice"),
                        {"realtest_cost_semantics": realtest_costs}))
    assert trade["entry_price"] == pytest.approx(101.0)
    assert trade["exit_price"] == pytest.approx(108.9)


# ── M2 ────────────────────────────────────────────────────────────────────────────────────────

def _gappy_frame():
    """AAA trades every row; BBB is listed from row 3 and has no bar on row 6."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    rows = []
    for i, date in enumerate(dates):
        rows.append((date, "AAA", 100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i, 1e6))
        if i >= 3 and i != 6:
            rows.append((date, "BBB", 50.0 + i, 51.0 + i, 49.0 + i, 50.0 + i, 1e6))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("setup, entry_rows", [
    ("1", [4, 5, 8, 9]),                # was also row 3 (decided on row 2, before the listing) and row 7 (row 6)
    ("IsNaN(C)", []),                   # was rows 3 and 7: true only on rows without a bar
    ("DayOfWeek >= 0 and Extern(@combined, PositionSum(1)) >= 0", [4, 5, 8, 9]),  # a runtime setup
    # Row 8 fills on row 7's setup, which reads row 5's close. Row 6 still produces no setup for row 7.
    ("C[1] > 0", [5, 8, 9]),
])
def test_no_bar_on_a_row_means_no_setup_on_that_row(setup, entry_rows, bar_core, monkeypatch):
    # A NextOpen entry fills on the row after its setup; a setup on row 5 would fill on row 6, which has no bar.
    strategy = AdvancedStrategy(name="s", side="long", entry_setup=setup, entry_time="next_open", exit_rule="1",
                                exit_time="this_close", qty_type="shares", quantity=1.0, max_positions=5)
    trades = _run(_gappy_frame(), bar_core, monkeypatch, strategy)["trades"]
    assert sorted(int(t["entry_date"]) for t in trades if t["symbol"] == "BBB") == entry_rows


# 1e item 5: no bar on the formula row means no NextOpen exit decision there (agreed with the Rust core, as M2).
@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("exit_rule, closed", [
    ("BarDate == 20240110 or BarDate == 20240111", [("BBB", 4, 8)]),  # was row 7: decided on row 6 (no BBB bar)
    ("BarDate == 20240110", []),                                       # was row 7; now still held at the end
    ("IsNaN(C)", []),                                                  # was row 7: true only on the row without a bar
])
def test_no_bar_on_a_row_means_no_exit_decision_on_that_row(exit_rule, closed, bar_core, monkeypatch):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="BarDate == 20240105 and C < 80",
                                entry_time="next_open", exit_rule=exit_rule, exit_time="next_open",
                                qty_type="shares", quantity=1.0, max_positions=5)
    trades = _run(_gappy_frame(), bar_core, monkeypatch, strategy, {"liquidate_on_end": False})["trades"]
    assert [(t["symbol"], int(t["entry_date"]), int(t["exit_date"])) for t in trades] == closed
