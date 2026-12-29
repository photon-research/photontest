from __future__ import annotations

import pandas as pd
import pytest

import photontest
from photontest.advanced_strategy import AdvancedStrategy
from tests.engine_fixtures import make_ohlcv


def _tiny_backtest_result() -> dict:
    data = make_ohlcv(n_bars=8, symbols=("AAA",), seed=7)
    strategy = AdvancedStrategy(
        name="result_helpers",
        side="long",
        entry_setup="C > 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    return photontest.run_backtest_advanced_fast(
        strategy,
        data,
        initial_capital=10_000.0,
        options={"engine": "photon"},
    )


def test_result_helpers_render_metrics_and_timestamped_trades():
    result = _tiny_backtest_result()

    rendered = photontest.summary(result)
    trades = photontest.trades_frame(result)

    assert rendered
    assert "Sharpe" in rendered
    assert not trades.empty
    assert pd.api.types.is_datetime64_any_dtype(trades["entry_date"])
    assert pd.api.types.is_datetime64_any_dtype(trades["exit_date"])


def test_trades_frame_without_bar_dates_preserves_trade_values():
    frame = photontest.trades_frame(
        {"trades": [{"entry_date": 2, "exit_date": 4, "pnl": 12.0}]}
    )

    assert frame.loc[0, "entry_date"] == 2
    assert frame.loc[0, "exit_date"] == 4


@pytest.mark.parametrize(
    ("entry_setup", "entry_stop", "expected_guidance"),
    [
        ("C < 0", None, "probe_signals"),
        ("C > 0", "C * 100", "capacity and fill conditions"),
    ],
)
def test_summary_explains_why_a_backtest_has_zero_trades(
    entry_setup: str,
    entry_stop: str | None,
    expected_guidance: str,
):
    data = make_ohlcv(n_bars=8, symbols=("AAA",), seed=7)
    strategy = AdvancedStrategy(
        name="zero_trade_guidance",
        side="long",
        entry_setup=entry_setup,
        entry_stop=entry_stop,
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    result = photontest.run_backtest_advanced_fast(
        strategy,
        data,
        initial_capital=10_000.0,
        options={"engine": "photon"},
    )
    rendered = photontest.summary(result)

    assert len(result["trades"]) == 0
    assert (result["entry_signal_matches"] == 0) is (entry_setup == "C < 0")
    assert expected_guidance in rendered


def test_entry_signal_matches_excludes_warmup_bars_before_start_idx():
    data = make_ohlcv(n_bars=8, symbols=("AAA",), seed=7)
    strategy = AdvancedStrategy(
        name="warmup_only_matches",
        side="long",
        entry_setup="BarNum < 3",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    result = photontest.run_backtest_advanced_fast(
        strategy,
        data,
        initial_capital=10_000.0,
        options={"engine": "photon", "start_idx": 4, "use_prev_bar_for_entries": False},
    )

    assert result["entry_signal_matches"] == 0
    assert "No static entry signals matched in the compiled panel" in photontest.summary(result)


def test_result_helpers_select_portfolio_from_list_results():
    portfolio_trade = {
        "strategy": "MeanReversion",
        "entry_date": 0,
        "exit_date": 1,
        "pnl": 25.0,
    }
    results = [
        {
            "strategy_name": "MeanReversion",
            "initial_capital": 5_000.0,
            "final_equity": 5_025.0,
            "equity_curve": [5_000.0, 5_025.0],
            "trades": [{"entry_date": 0, "exit_date": 1, "pnl": 25.0}],
        },
        {
            "strategy_name": "PORTFOLIO",
            "initial_capital": 10_000.0,
            "final_equity": 10_025.0,
            "equity_curve": [10_000.0, 10_025.0],
            "bar_dates": ["2026-01-02", "2026-01-05"],
            "trades": [portfolio_trade],
        },
    ]

    rendered = photontest.summary(results)
    trades = photontest.trades_frame(results)

    assert "Sharpe" in rendered
    assert trades.loc[0, "strategy"] == "MeanReversion"
    assert trades.loc[0, "pnl"] == 25.0


def test_result_row_kind_names_the_account_leftover_cash_trackers_and_strategies():
    from photontest.result_helpers import result_row_kind

    assert result_row_kind({"strategy_name": "PORTFOLIO"}) == "account"
    assert result_row_kind({"name": "UNALLOCATED_CASH"}) == "leftover_cash"
    assert result_row_kind({"strategy_name": "Spy", "is_tracker": True}) == "tracker"
    assert result_row_kind({"strategy_name": "Portfolio"}) == "strategy"  # a strategy the user named so
    assert result_row_kind("UNALLOCATED_CASH") == "leftover_cash"


def test_a_position_still_open_is_not_called_an_order_that_did_not_fill():
    strategy = AdvancedStrategy(name="hold", side="long", entry_setup="C > 0", exit_rule="C < 0", max_positions=1, qty_type="percent", quantity=0.5)
    result = photontest.run_backtest(strategy, make_ohlcv(n_bars=8, symbols=("AAA",), seed=7), 10_000.0, {"liquidate_on_end": False})
    assert not result["trades"] and max(result["gross_exposure_frac"]) > 0
    assert "no trade was closed" in photontest.summary(result) and "no orders" not in photontest.summary(result)
