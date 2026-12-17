"""Per-fill lifetime Sum in commission formulas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_expression
from photontest.engine.run import run_backtest
from tests.test_scheduled_market_execution import _end_labeled_hourly_frame


def _daily_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-08", periods=5)
    close = np.array([100.0, 101.0, 103.0, 107.0, 109.0])
    return pd.DataFrame(
        {"O": close, "H": close, "L": close, "C": close, "V": 1000.0},
        index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]),
    )


def _strategy(*, commission: str, decision_timeframe: str | None = None, partial: bool = False):
    strategy = AdvancedStrategy(
        name="lifetime", side="long", decision_timeframe=decision_timeframe,
        entry_setup="BarDate = 20240108" if decision_timeframe is None else "BarDate = 20250106",
        entry_time="this_close", exit_rule="BarsHeld >= 2", exit_time="this_close",
        qty_type="shares", quantity=10.0, commission=commission,
    )
    if partial:
        strategy = type("PartialStrategy", (), {**strategy.__dict__, "exit_qty": "0.5"})()
    return strategy


def test_lifetime_sum_uses_held_daily_rows_and_exit_fill_shares() -> None:
    formula = "if(IsExit, Sum(Shares * C * 0.01, BarsHeld), 0)"
    result = run_backtest(
        _strategy(commission=formula), _daily_frame(), 100_000.0,
        {"fee_model": "commission"},
    )
    trade = result["trades"][0]
    assert trade["entry_commission"] == 0.0
    assert trade["bars_held"] == 2
    assert trade["exit_commission"] == pytest.approx(10 * (101 + 103) * 0.01)


def test_runtime_library_aliases_supply_a_per_bar_holding_fee() -> None:
    result = run_backtest(
        _strategy(commission="if(charge_holding_fee and IsExit, total_holding_fee, 0)"),
        _daily_frame(), 100_000.0,
        {"fee_model": "commission", "library": {
            "charge_holding_fee": 1,
            "daily_fee_rate": 0.005,
            "fee_per_bar": "Side * Shares * C * daily_fee_rate",
            "total_holding_fee": "Sum(fee_per_bar, BarsHeld)",
        }},
    )
    trade = result["trades"][0]
    assert trade["entry_commission"] == 0.0
    assert trade["exit_commission"] == pytest.approx(10 * (101 + 103) * 0.005)


def test_position_side_in_funding_formula_credits_short_exits() -> None:
    strategy = _strategy(
        commission="if(IsExit, -Sum(-Side * Shares * C * 0.01, BarsHeld), 0)"
    )
    strategy.side = "short"
    result = run_backtest(
        strategy, _daily_frame(), 100_000.0, {"fee_model": "commission"}
    )
    assert result["trades"][0]["exit_commission"] == pytest.approx(
        -10 * (101 + 103) * 0.01
    )


def test_next_open_entry_commission_cannot_see_fill_bar_close() -> None:
    strategy = _strategy(commission="Shares * C * 0.01")
    strategy.entry_time = "next_open"
    strategy.exit_time = "next_open"

    def entry_fee(fill_close):
        frame = _daily_frame()
        frame.loc[(pd.Timestamp("2024-01-09"), "AAA"), ["H", "C"]] = fill_close
        result = run_backtest(strategy, frame, 100_000.0,
                              {"fee_model": "commission", "bar_core": "off"})
        return result["trades"][0]["entry_commission"]

    assert entry_fee(101.0) == pytest.approx(10.0)
    assert entry_fee(1003.0) == pytest.approx(10.0)


def test_precomputed_static_sum_in_commission_remains_available() -> None:
    result = run_backtest(
        _strategy(commission="if(IsExit, rolling_close, 0)"),
        _daily_frame(), 100_000.0,
        {"fee_model": "commission", "library": {"rolling_close": "Sum(C, 2)"}},
    )
    assert result["trades"][0]["exit_commission"] == pytest.approx(101 + 103)


@pytest.mark.parametrize("exit_time", ["this_close", "next_open"])
def test_daily_strategy_on_hourly_source_sums_once_per_daily_bar(exit_time: str) -> None:
    frame = _end_labeled_hourly_frame()
    extra = pd.DataFrame(
        {"O": [106.0, 107.0], "H": [106.0, 107.0],
         "L": [106.0, 107.0], "C": [106.0, 107.0], "V": [1000.0, 1000.0]},
        index=pd.MultiIndex.from_product(
            [pd.to_datetime(["2025-01-09 09:00", "2025-01-09 10:00"]), ["SYNTH"]],
            names=["date", "symbol"],
        ),
    )
    frame = pd.concat([frame, extra])
    frame.attrs.update(timeframe="1h", bar_label="end")
    formula = "if(IsExit, Sum(Shares * C * 0.01, BarsHeld), 0)"
    strategy = _strategy(commission=formula, decision_timeframe="1d")
    strategy.exit_time = exit_time
    result = run_backtest(
        strategy, frame, 100_000.0,
        {"timeframe": "1h", "fee_model": "commission", "time_index_guard": "off"},
    )
    trade = result["trades"][0]
    assert trade["entry_commission"] == 0.0
    assert trade["bars_held"] == 2
    assert trade["exit_commission"] == pytest.approx(10 * (103 + 105) * 0.01)


def test_next_open_lifetime_sum_cannot_see_fill_bar_close() -> None:
    frame = _daily_frame()
    fill_row = (frame.index.get_level_values("date")[2], "AAA")
    frame.loc[fill_row, "H"] = 1003.0
    strategy = _strategy(
        commission="if(IsExit, Sum(Shares * C * 0.01, BarsHeld), 0)"
    )
    strategy.exit_rule = "BarsHeld >= 2"
    strategy.exit_time = "next_open"

    def run(close_on_fill_bar: float) -> dict:
        prices = frame.copy()
        prices.loc[fill_row, "C"] = close_on_fill_bar
        return run_backtest(strategy, prices, 100_000.0, {"fee_model": "commission"})["trades"][0]

    base = run(103.0)
    perturbed = run(1003.0)
    assert base["entry_price"] == perturbed["entry_price"]
    assert base["exit_price"] == perturbed["exit_price"]
    assert base["bars_held"] == 2
    # At the next open, the last two completed formula rows are entry day and day 1.
    assert base["exit_commission"] == pytest.approx(10 * (100 + 101) * 0.01)
    assert perturbed["exit_commission"] == base["exit_commission"]


def test_partial_exit_lifetime_sum_uses_each_fill_quantity() -> None:
    formula = "if(IsExit, Sum(Shares * C * 0.01, BarsHeld), 0)"
    result = run_backtest(
        _strategy(commission=formula, partial=True), _daily_frame(), 100_000.0,
        {"fee_model": "commission"},
    )
    trades = result["trades"]
    assert trades[0]["partial"] is True
    assert trades[0]["shares"] == pytest.approx(5.0)
    assert trades[0]["exit_commission"] == pytest.approx(5 * (101 + 103) * 0.01)
    assert trades[1]["shares"] == pytest.approx(2.5)
    assert trades[1]["exit_commission"] == pytest.approx(2.5 * (101 + 103 + 107) * 0.01)


@pytest.mark.parametrize("expression", [
    "Sum(C, BarsHeld + 1)",
    "Sum(C, Shares)",
    "Sum(Shares * C, 2)",
    "Sum(Sum(C, BarsHeld), BarsHeld)",
    "Sum(C, BarsHeld) + Sum(C, BarsHeld)",
])
def test_commission_rejects_other_dynamic_sum_shapes(expression: str) -> None:
    with pytest.raises(ValueError, match="commission.*Sum.*BarsHeld"):
        run_backtest(
            _strategy(commission=expression), _daily_frame(), 100_000.0,
            {"fee_model": "commission"},
        )


def test_dynamic_sum_is_rejected_outside_commission() -> None:
    with pytest.raises(ValueError, match="Sum.*BarsHeld.*commission"):
        compile_expression(
            "Sum(C, BarsHeld)", ["BarsHeld"],
            {"C": np.array([[1.0], [2.0]])}, field_name="exit_rule",
        )
