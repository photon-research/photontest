from __future__ import annotations

import pandas as pd
import pytest

import photontest as pt
from photontest.engine.run import run_backtest
from photontest.realtest_execution import _run_photon


def _frame() -> pd.DataFrame:
    dates = pd.to_datetime(
        [
            "2024-01-08",
            "2024-01-09",
            "2024-01-10",
            "2024-01-11",
            "2024-01-12",
            "2024-01-15",
        ]
    )
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": "TEST",
            "O": [90.0, 96.0, 98.0, 100.0, 108.0, 120.0],
            "H": [96.0, 98.0, 100.0, 108.0, 110.0, 122.0],
            "L": [89.0, 95.0, 97.0, 99.0, 107.0, 119.0],
            "C": [95.0, 97.0, 99.0, 107.0, 109.0, 121.0],
            "V": 1000.0,
        }
    ).set_index(["date", "symbol"])


def _strategy(
    *,
    exit_rule: str = "BarsHeld = 1",
    exit_time: str | None = None,
) -> pt.AdvancedStrategy:
    return pt.AdvancedStrategy(
        name="timing",
        side="long",
        entry_setup="BarDate = 20240110",
        exit_rule=exit_rule,
        exit_time=exit_time,
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )


def _trade(result: dict) -> dict:
    trades = list(result.get("trades") or [])
    assert len(trades) == 1
    return trades[0]


def _assert_exit(trade: dict, *, bar: int, price: float) -> None:
    assert int(trade["exit_date"]) == bar
    assert float(trade["exit_price"]) == pytest.approx(price)


def test_native_unset_exit_time_defaults_to_next_open() -> None:
    trade = _trade(run_backtest(_strategy(), _frame()))
    _assert_exit(trade, bar=4, price=108.0)


def test_full_rt_compatibility_native_unset_exit_time_defaults_to_next_open() -> None:
    trade = _trade(
        run_backtest(
            _strategy(),
            _frame(),
            options={"full_rt_compatibility": True},
        )
    )
    _assert_exit(trade, bar=4, price=108.0)


def test_official_realtest_execution_route_remains_explicit_next_open() -> None:
    imported_config = {
        "parameters": {},
        "strategies": [
            {
                "name": "timing",
                "side": "long",
                "entry_setup": "BarDate = 20240110",
                "exit_rule": "BarsHeld = 1",
                "max_positions": 1,
                "qty_type": "shares",
                "quantity": 1.0,
            }
        ],
    }
    manifest = {"initial_capital": 100000.0, "engine_options": {}}

    default_result = _run_photon(imported_config, manifest, _frame())[0]
    explicit_result = _run_photon(
        imported_config,
        manifest,
        _frame(),
        engine_option_overrides={"exit_time": "next_open"},
    )[0]

    default_trade = _trade(default_result)
    explicit_trade = _trade(explicit_result)
    assert default_trade == explicit_trade
    _assert_exit(default_trade, bar=4, price=108.0)


def test_explicit_global_this_close_is_honored() -> None:
    trade = _trade(
        run_backtest(
            _strategy(),
            _frame(),
            options={"exit_time": "this_close"},
        )
    )
    _assert_exit(trade, bar=4, price=109.0)


def test_per_strategy_this_close_overrides_global_next_open() -> None:
    trade = _trade(
        run_backtest(
            _strategy(exit_time="this_close"),
            _frame(),
            options={"exit_time": "next_open"},
        )
    )
    _assert_exit(trade, bar=4, price=109.0)


def test_non_barsheld_exit_rule_defaults_to_next_open_after_trigger_close() -> None:
    trade = _trade(
        run_backtest(
            _strategy(exit_rule="C >= 105"),
            _frame(),
        )
    )
    _assert_exit(trade, bar=4, price=108.0)
