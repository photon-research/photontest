"""Settings ShrinkToFit (PhotonTest extension, Rust core only): an entry that would breach a Combined exposure cap is cut
to the room left under it instead of refused whole.

Rule: size = min(intended, room under the binding Combined cap), the room counting positions, every working order and
this bar's earlier admissions (the engine's own cap book); refused as before when that is below the minimum fraction
of the intended size. The size never grows (RealTest's Reduce: did grow it when MinNetExp bound). Off by default:
the run is then the RealTest-parity run, unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

CAPITAL = 100_000.0


def _frame(n_sym=2, bars=30):
    dates = pd.bdate_range("2023-01-02", periods=bars)
    frames = []
    for k in range(n_sym):
        close = (50.0 + 10 * k) * (1 + 0.002 * np.arange(bars))
        open_ = close * 0.999
        frames.append(pd.DataFrame({"O": open_, "H": close * 1.01, "L": open_ * 0.99, "C": close,
                                    "V": np.full(bars, 1e6)},
                                   index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _strategy(name, side, quantity, symbol="S0", setup="C > 0"):
    return AdvancedStrategy(name=name, side=side, entry_setup=setup, exit_rule="BarsHeld >= 100",
                            qty_type="percent", quantity=quantity, max_positions=1, symbols=[symbol])


def _run(specs, combined, shrink=None, **extra):
    options = dict(timeframe="1d", core="rust", selector_mode="realtest", allocator_mode="realtest",
                   rt_group_caps=True, allow_multi_strategy_same_symbol=True, allow_opposite_same_sym=True, liquidate_on_end=True,
                   stats_groups=[{"name": "Combined", "strategies": "ALL", **combined}], **extra)
    if shrink is not None:
        options["shrink_to_fit"] = shrink
    rows = run_backtest(specs(), _frame(), CAPITAL, options)
    port = rows[-1] if isinstance(rows, list) else rows
    assert port["core_path"] == "rust", port.get("core_fallback")
    return port


def _entries(port):
    """First entry of each strategy: (strategy, shares, decision close)."""
    trades = pd.DataFrame(port["trades"])
    if trades.empty:
        return {}, trades
    first = trades.sort_values("entry_date").groupby("strategy", sort=False).head(1)
    return {row.strategy: abs(float(row.shares)) for row in first.itertuples()}, trades


def _decision_close(symbol="S0"):
    return float(_frame().xs(symbol, level="symbol")["C"].iloc[0])


def test_shrunk_fill_is_the_room_left_under_max_sym_exp():
    # a takes 6 % of S0, b wants 6 % more of S0 under a 10 % coin cap: dropped whole without the setting, 4 % with it.
    specs = lambda: [_strategy("a", "long", .06), _strategy("b", "long", .06)]
    off, _ = _entries(_run(specs, {"max_symbol_exposure": .1}))
    on, _ = _entries(_run(specs, {"max_symbol_exposure": .1}, shrink=.25))
    assert "b" not in off
    px = _decision_close()
    assert on["a"] == pytest.approx(off["a"])
    assert on["a"] == pytest.approx(.06 * CAPITAL / px, abs=1)
    # the room: 10 % of equity less a's order, at the order price (a whole-unit tolerance)
    assert on["b"] == pytest.approx((.1 * CAPITAL - on["a"] * px) / px, abs=1)
    assert on["b"] < on["a"]


def test_never_above_intended():
    # b wants 3 % with 4 % room: unchanged; MinNetExp binds a short at 2 % while the coin cap leaves 20 %: cut to the
    # 2 % (RealTest's Reduce: sized such shorts up to the coin cap's room)
    specs = lambda: [_strategy("a", "long", .06), _strategy("b", "long", .03)]
    off, _ = _entries(_run(specs, {"max_symbol_exposure": .1}))
    on, _ = _entries(_run(specs, {"max_symbol_exposure": .1}, shrink=.25))
    assert on == pytest.approx(off)
    shorts = lambda: [_strategy("s1", "short", .03, "S0"), _strategy("s2", "short", .03, "S1")]
    on, _ = _entries(_run(shorts, {"max_symbol_exposure": .2, "min_net_exposure": -.05}, shrink=.25))
    intended = .03 * CAPITAL / _decision_close("S1")
    assert on["s2"] < intended
    room = .05 * CAPITAL - on["s1"] * _decision_close("S0")
    assert on["s2"] == pytest.approx(room / _decision_close("S1"), abs=1)


def test_room_counts_an_older_resting_order():
    # a's limit order (6 % of S0, never filled) rests from the first bar; b's 6 % comes three bars later: it sees the
    # resting order in the coin cap and is cut to 4 %, without the setting it is dropped.
    def specs():
        a = _strategy("a", "long", .06)
        a.entry_limit = "C * 0.5"
        return [a, _strategy("b", "long", .06, setup="BarNum >= 4")]
    off, trades_off = _entries(_run(specs, {"max_symbol_exposure": .1}, entry_order_days=20))
    on, trades_on = _entries(_run(specs, {"max_symbol_exposure": .1}, shrink=.25, entry_order_days=20))
    assert "a" not in on and "b" not in off
    px = float(_frame().xs("S0", level="symbol")["C"].iloc[int(trades_on.entry_date.min()) - 1])
    a_value = .06 * CAPITAL   # the resting order counts at its order price, where it was sized
    assert on["b"] == pytest.approx((.1 * CAPITAL - a_value) / px, abs=1)


def test_below_the_minimum_fraction_is_refused():
    # a takes 9 %, b wants 6 %: 1 % room is 1/6 of b's order, under 25 % -> refused; with a 10 % minimum it fills 1 %
    specs = lambda: [_strategy("a", "long", .09), _strategy("b", "long", .06)]
    off, trades_off = _entries(_run(specs, {"max_symbol_exposure": .1}))
    on, trades_on = _entries(_run(specs, {"max_symbol_exposure": .1}, shrink=.25))
    assert "b" not in off and "b" not in on
    assert len(trades_on) == len(trades_off)
    low, _ = _entries(_run(specs, {"max_symbol_exposure": .1}, shrink=.10))
    assert low["b"] == pytest.approx(.01 * CAPITAL / _decision_close(), abs=1)


def test_setting_off_or_slack_caps_give_identical_trades():
    specs = lambda: [_strategy("a", "long", .06), _strategy("b", "long", .06), _strategy("c", "short", .05, "S1")]
    plain = _run(specs, {"max_symbol_exposure": .1})
    off = _run(specs, {"max_symbol_exposure": .1}, shrink=None)
    pd.testing.assert_frame_equal(pd.DataFrame(plain["trades"]), pd.DataFrame(off["trades"]))
    assert np.array_equal(plain["equity_curve"], off["equity_curve"])
    slack_off = _run(specs, {"max_symbol_exposure": .5})
    slack_on = _run(specs, {"max_symbol_exposure": .5}, shrink=.25)
    pd.testing.assert_frame_equal(pd.DataFrame(slack_off["trades"]), pd.DataFrame(slack_on["trades"]))


def test_python_engine_refuses_the_setting():
    with pytest.raises(ValueError, match="Rust core only"):
        run_backtest([_strategy("a", "long", .06)], _frame(), CAPITAL,
                     {"timeframe": "1d", "core": "python", "shrink_to_fit": .25})


@pytest.mark.parametrize(("raw", "expected"), [("25", .25), ("0", 0.0), ("100", 1.0), ("-5", None), ("abc", None)])
def test_rts_settings_shrink_to_fit(tmp_path: Path, raw, expected):
    from photontest.rts_import import import_rts

    path = tmp_path / "s.rts"
    path.write_text("Settings:\n    BarSize: Daily\n    ShrinkToFit: " + raw + "\n\n"
                    "Strategy: A\n    Side: Long\n    EntrySetup: C > 0\n    ExitRule: BarsHeld >= 2\n"
                    "    Quantity: 5\n    QtyType: Percent\n\nCombined:\n    MaxSymExp: 10\n")
    cfg, notes = import_rts(path)
    notes = [n for n in notes if "ShrinkToFit" in str(n.path)]
    if expected is None:
        assert "shrink_to_fit" not in cfg.get("engine_options", {})
        assert notes and notes[0].level == "error"
    else:
        assert cfg["engine_options"]["shrink_to_fit"] == pytest.approx(expected)
        assert notes and notes[0].level == "info"
