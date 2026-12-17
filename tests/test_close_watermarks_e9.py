"""Close watermarks contain completed C values, never entry fill prices."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
import photontest.engine.run as run_module


def _frame(opens, closes, *, highs=None, lows=None):
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-02", periods=len(opens)),
        "symbol": "AAA", "O": opens, "C": closes,
        "H": highs if highs is not None else np.maximum(opens, closes) + 1,
        "L": lows if lows is not None else np.minimum(opens, closes) - 1,
        "V": 1e6, "signal": [True] + [False] * (len(opens) - 1),
    }).set_index(["date", "symbol"])


def _run(frame, bar_core, monkeypatch, *, options=None, **fields):
    strategy_fields = dict(
        name="close_watermark", side="long", entry_setup="signal",
        entry_time="next_open", exit_time="next_open", exit_rule="False",
        qty_type="shares", quantity=1, max_positions=1,
    )
    strategy_fields.update(fields)
    states = []
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    result = run_module.run_backtest(
        AdvancedStrategy(**strategy_fields), frame, 100_000,
        {"bar_core": bar_core, "liquidate_on_end": False, **(options or {})},
    )
    assert len(states) == 1
    assert states[0].core_path == ("core" if bar_core == "auto" else None)
    return result, states[0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("entry_time", ["next_open", "intraday"])
def test_gap_fill_is_not_a_completed_close(bar_core, side, entry_time, monkeypatch):
    # The original four-bar S3 reproducer, mirrored for CloseLowSinceEntry.
    fill = 120 if side == "long" else 80
    frame = _frame([100, fill, 110, 110], [100, 110, 110, 110])
    rule = ("C < close_high_since_entry - 9" if side == "long"
            else "C > close_low_since_entry + 9")
    result, state = _run(frame, bar_core, monkeypatch, side=side,
                         entry_time=entry_time, exit_rule=rule)
    assert result["trades"] == []
    assert state.active[0, 0]
    assert state.fill_price[0, 0] == fill
    assert state.close_high_since_entry[0, 0] == 110
    assert state.close_low_since_entry[0, 0] == 110
    # Ordinary open fills lie within H/L and retain the bar's price extremes.
    assert state.high_since_entry[0, 0] == frame.iloc[1:]["H"].max()
    assert state.low_since_entry[0, 0] == frame.iloc[1:]["L"].min()


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_intraday_limit_fill_is_not_a_close(bar_core, side, monkeypatch):
    fill, open_px, close = (120, 125, 110) if side == "long" else (80, 75, 90)
    frame = _frame([100, open_px, close, close], [100, close, close, close])
    rule = ("C < close_high_since_entry - 9" if side == "long"
            else "C > close_low_since_entry + 9")
    result, state = _run(frame, bar_core, monkeypatch, side=side,
                         entry_time="intraday", entry_limit=str(fill), exit_rule=rule)
    assert result["trades"] == []
    assert state.active[0, 0] and state.fill_price[0, 0] == fill
    assert state.close_high_since_entry[0, 0] == close
    assert state.close_low_since_entry[0, 0] == close


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("entry_time", ["this_close", "next_close"])
@pytest.mark.parametrize("pre_fee", [False, True])
def test_close_entry_starts_at_close_without_fill_costs(bar_core, side, entry_time, pre_fee, monkeypatch):
    # ThisClose must exclude its pre-entry bar range; neither close field includes slippage.
    frame = _frame([120], [110]) if entry_time == "this_close" else _frame([100, 120], [100, 110])
    _, state = _run(frame, bar_core, monkeypatch, side=side,
                    entry_time=entry_time, slippage="10",
                    options={"rt_fillprice_pre_fee": pre_fee})
    assert state.active[0, 0]
    assert state.fill_price_exec[0, 0] != 110
    assert state.close_high_since_entry[0, 0] == 110
    assert state.close_low_since_entry[0, 0] == 110


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("entry_time", ["next_open", "intraday"])
def test_entry_bar_close_rule_sees_completed_close(bar_core, side, entry_time, monkeypatch):
    fill = 120 if side == "long" else 80
    frame = _frame([100, fill, 110], [100, 110, 110])
    _, state = _run(frame, bar_core, monkeypatch, side=side, entry_time=entry_time,
                    exit_time="this_close",
                    exit_rule="close_high_since_entry == 110 & close_low_since_entry == 110")
    trades = state.trades[0]
    assert len(trades) == 1
    assert trades[0]["entry_date"] == trades[0]["exit_date"] == 1
    assert trades[0]["exit_price"] == 110


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_attached_stop_has_no_close_before_entry_bar_completes(bar_core, side, monkeypatch):
    if side == "long":
        frame = _frame([100, 120, 110], [100, 110, 110],
                       highs=[101, 121, 111], lows=[99, 100, 105])
        stop = "close_high_since_entry - 9"
    else:
        frame = _frame([100, 80, 90], [100, 90, 90],
                       highs=[101, 100, 95], lows=[99, 79, 89])
        stop = "close_low_since_entry + 9"
    result, state = _run(frame, bar_core, monkeypatch, side=side,
                         exit_stop=stop, exit_stop_time="intraday")
    assert result["trades"] == []
    assert state.active[0, 0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_carried_intraday_stop_uses_only_prior_completed_closes(bar_core, side, monkeypatch):
    close = 130 if side == "long" else 70
    open_px = 110 if side == "long" else 90
    frame = _frame([100, 100, open_px], [100, 100, close])
    stop = "close_high_since_entry - 9" if side == "long" else "close_low_since_entry + 9"
    result, state = _run(frame, bar_core, monkeypatch, side=side,
                         exit_stop=stop, exit_stop_time="intraday")
    assert result["trades"] == []
    assert state.active[0, 0]
    assert state.close_high_since_entry[0, 0] == max(100, close)
    assert state.close_low_since_entry[0, 0] == min(100, close)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_broker_seed_rebuilds_closes_separately_from_fill(bar_core, side, entry_time, monkeypatch):
    fill = 120 if side == "long" else 80
    frame = _frame([100, fill, 110, 110], [100, 110, 110, 110])
    if entry_time == "this_close":
        frame["signal"] = [False, True, False, False]
    entry_row = 1  # a completed prefix exercises the core before the seed is installed
    entry_ts = frame.index.get_level_values("date")[entry_row]
    seed = {"bar": entry_ts, "positions": [{
        "owner_key": "close_watermark", "symbol": "AAA",
        "quantity": 0.5 if side == "long" else -0.5,
        "entry_ts": entry_ts, "entry_price": fill,
    }]}
    rule = ("C < close_high_since_entry - 9" if side == "long"
            else "C > close_low_since_entry + 9")
    result, state = _run(frame, bar_core, monkeypatch, side=side, entry_time=entry_time,
                         exit_rule=rule, options={"seed": seed})
    assert result["trades"] == []
    assert state.active[0, 0] and state.shares[0, 0] == 0.5
    assert state.close_high_since_entry[0, 0] == 110
    assert state.close_low_since_entry[0, 0] == 110


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_latency_spill_first_slice_at_close_seeds_that_close(bar_core):
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    closes = np.array([[100.0], [100.0], [110.0]])
    opens = np.array([[100.0], [100.0], [120.0]])
    matrices = {
        "O": opens, "C": closes, "H": np.maximum(opens, closes) + 1,
        "L": np.minimum(opens, closes) - 1, "V": np.array([[1.0], [1.0], [2.0]]),
        "entry": np.array([[True], [False], [False]]),
        "is_in_universe": np.ones((3, 1), dtype=bool),
    }
    strategies = [AdvancedStrategy(
        name=name, side="long", entry_setup="entry", entry_time="this_close",
        exit_rule="False", max_positions=1, qty_type="shares", quantity=1,
    ) for name in ("A", "B")]
    portfolio = compile_portfolio(strategies, matrices, initial_capital=100_000,
                                  options={"use_prev_bar_for_entries": False})
    state = run_simulation(portfolio, selector_mode="realtest", options={
        "bar_core": bar_core, "liquidate_on_end": False, "fill_latency_bars": 1,
        "max_volume_participation": 1.0, "volume_overflow": "spill",
        "allow_multi_strategy_same_symbol": True,
    })
    assert state.core_path == ("core" if bar_core == "auto" else None)
    assert state.active[1, 0] and state.entry_bar_idx[1, 0] == 2
    assert state.fill_price[1, 0] == 110 and state.shares[1, 0] == 1
    assert state.close_high_since_entry[1, 0] == 110
    assert state.close_low_since_entry[1, 0] == 110
