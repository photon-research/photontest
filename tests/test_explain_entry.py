"""X-IDEA-01: explain one entry decision from the engine's own allocator trace."""

from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest
from photontest.engine.explain import explain_entry, explain_options

DAY = "2020-01-02"  # first allocation bar: AAA enters, BBB loses on capacity, CCC is skipped


def _data() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=6, freq="D")
    frames = []
    for symbol, px in (("AAA", 300.0), ("BBB", 200.0), ("CCC", 100.0), ("DDD", 50.0)):
        frame = pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99, "close": px,
                              "volume": 1000.0}, index=dates)
        frame.index.name = "timestamp"
        frame["symbol"] = symbol
        frames.append(frame.reset_index().set_index(["timestamp", "symbol"]))
    return pd.concat(frames).sort_index()


def _strategy() -> AdvancedStrategy:
    # DDD (50) never signals; CCC (100) signals but SetupSkip drops it; AAA outranks BBB.
    return AdvancedStrategy(name="mom", side="long", entry_setup="C > 60", setup_score="C",
                            setup_skip="C < 150", exit_rule="bars_held >= 2", exit_stop="fill_price * 0.9",
                            max_positions=1, qty_type="percent", quantity=0.5)


OPTIONS = {"selector_mode": "realtest"}


def _explain(symbol: str, date: str = DAY) -> dict:
    return explain_entry(_strategy(), _data(), 10000.0, dict(OPTIONS), strategy="mom", symbol=symbol, date=date)


def test_traded_symbol_is_filled_at_rank_one_with_its_sizing() -> None:
    plain = run_backtest(_strategy(), _data(), 10000.0, dict(OPTIONS))
    trade = next(t for t in plain["trades"] if t["symbol"] == "AAA" and t["entry_date"] == 1)

    out = _explain("AAA")

    assert out["decision"] == "filled"
    assert out["rank"] == 1 and out["score"] == 300.0
    assert out["cutoff_score"] == 300.0
    assert out["sizing"]["sizing_final_shares"] == pytest.approx(trade["shares"])
    assert out["fill"]["filled_shares"] == pytest.approx(trade["shares"])
    assert out["fill"]["exec_price"] == pytest.approx(trade["entry_price"])
    assert out["trade"] == trade
    assert out["exit"]["exit_stop"] == "fill_price * 0.9"
    assert out["exit"]["exit_rule"] == "bars_held >= 2"
    assert out["exit"]["exit_price"] == pytest.approx(trade["exit_price"])
    assert out["signal_date"] == "2020-01-01" and out["allocation_date"] == DAY


def test_capacity_loser_is_rejected_below_the_cutoff() -> None:
    out = _explain("BBB")

    assert out["decision"] == "rejected"
    assert out["reason"] == "max positions"
    assert out["rank"] == 2
    assert out["score"] == 200.0 < out["cutoff_score"]
    assert out["fill"] is None and out["trade"] is None


def test_setup_skip_symbol_shows_its_reason() -> None:
    out = _explain("CCC")

    assert out["decision"] == "rejected"
    assert out["reason"] == "setup_skip_or_nonfinite_or_active"
    assert out["setup_skip"]["setup_skip"] is True
    assert out["setup_skip"]["setup_skip_final"] is True
    assert out["setup_skip"]["expression"] == "C < 150"


def test_symbol_without_a_signal() -> None:
    out = _explain("DDD")

    assert out["decision"] == "no_signal"
    assert out["rank"] is None and out["score"] is None
    assert out["cutoff_score"] == 300.0


def test_unknown_date_or_strategy_is_refused() -> None:
    with pytest.raises(ValueError, match="bar"):
        _explain("AAA", date="2019-06-01")
    with pytest.raises(ValueError, match="strategy"):
        explain_entry(_strategy(), _data(), 10000.0, dict(OPTIONS), strategy="nope", symbol="AAA", date=DAY)


def test_trades_are_identical_with_and_without_explain() -> None:
    plain = run_backtest(_strategy(), _data(), 10000.0, dict(OPTIONS))
    traced = run_backtest(_strategy(), _data(), 10000.0, explain_options(OPTIONS, strategy="mom", date=DAY))

    assert traced["trades"] == plain["trades"]
    assert traced["final_equity"] == plain["final_equity"]


def test_explain_rerun_does_not_overwrite_the_original_run_diagnostics() -> None:
    opts = {**OPTIONS, "allocator_trace_path": "/x/trace.jsonl", "phase_timing_path": "/x/timing.json"}
    out = explain_options(opts, strategy="mom", date=DAY)
    assert "allocator_trace_path" not in out and "phase_timing_path" not in out
    assert "allocator_trace_path" in opts and "phase_timing_path" in opts
