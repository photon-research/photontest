from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.engine.run import run_backtest
from tests.test_scheduled_market_execution import _two_symbol_hourly_frame


def _mixed_clock_costed_results() -> tuple[list[dict], object]:
    data = _two_symbol_hourly_frame({
        "A": (100.0, 102.0, 105.0),
        "B": (200.0, 203.0, 207.0),
    })
    data.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in ("A", "B")
    }
    strategies = [
        AdvancedStrategy(
            name="Hourly",
            symbols=["A"],
            side="long",
            decision_timeframe="1h",
            entry_setup="C > 0",
            entry_time="next_open",
            exit_rule="False",
            qty_type="shares",
            quantity=2.0,
            allocation=0.5,
        ),
        AdvancedStrategy(
            name="Daily",
            symbols=["B"],
            side="long",
            decision_timeframe="1d",
            entry_setup="C > 0",
            entry_time="next_open",
            exit_rule="False",
            qty_type="shares",
            quantity=3.0,
            allocation=0.5,
        ),
    ]
    raw = run_backtest(
        strategies,
        data,
        initial_capital=100_000.0,
        options={
            "timeframe": "1h",
            "shared_cash": True,
            "fee_model": "commission",
            "commission_fixed": 2.0,
            "liquidate_on_end": True,
            "time_index_guard": "off",
        },
    )
    assert isinstance(raw, list)
    return raw, data


def test_shared_account_mixed_clock_net_attribution_assigns_direct_costs_once() -> None:
    raw, _ = _mixed_clock_costed_results()
    rows = {row["strategy_name"]: row for row in raw}
    sleeves = [rows["Hourly"], rows["Daily"]]

    for sleeve in sleeves:
        costs = sum(float(trade["direct_costs"]) for trade in sleeve["trades"])
        gross = np.asarray(sleeve["equity_curve_alloc"], dtype=float)
        net = np.asarray(sleeve["equity_curve_alloc_net"], dtype=float)
        assert gross[-1] - net[-1] == pytest.approx(costs)
        assert sleeve["equity_curve_alloc_basis"] == "gross_before_direct_costs"
        assert sleeve["equity_curve_alloc_net_basis"] == "gross_plus_position_carry_less_direct_costs"

    combined = np.asarray(rows["PORTFOLIO"]["equity_curve"], dtype=float)
    attributed_net = sum(
        np.asarray(sleeve["equity_curve_alloc_net"], dtype=float)
        for sleeve in sleeves
    )
    np.testing.assert_allclose(attributed_net, combined, rtol=0.0, atol=1e-9)


def test_adapter_uses_net_strategy_attribution_for_reconciliation(monkeypatch) -> None:
    from photontest.app_services.adapters import photontest_adapter as adapter
    import photontest.engine_advanced_fast as engine

    raw, data = _mixed_clock_costed_results()
    monkeypatch.setattr(
        engine,
        "run_backtest_advanced_fast",
        lambda strategies, frame, initial_capital, options: raw,
    )
    config = PortfolioConfig(
        name="Costed",
        strategies=[StrategyConfig(name="Hourly"), StrategyConfig(name="Daily")],
    )
    spec = RunSpec(
        "Costed",
        "synthetic",
        "2025-01-06",
        "2025-01-08",
        engine_options={"engine": "photon", "use_portfolio_config": True},
    )

    normalized = adapter.run_backtest(spec, data, portfolio_config=config)
    model = adapter.convert_to_result_model("costed", spec, normalized, {})

    assert model.equity_reconciliation is not None
    assert model.equity_reconciliation["final_residual"] == pytest.approx(0.0, abs=1e-9)
    assert model.equity_reconciliation["max_abs_residual"] == pytest.approx(0.0, abs=1e-9)
