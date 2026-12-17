from __future__ import annotations

import pandas as pd
import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.research import optimizer as OPT
from photontest.research import portfolio_adapter as PA


def _frame() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    rows = []
    for i, date in enumerate(dates):
        price = 100.0 + i
        rows.append((date, "AAA", price, price + 1, price - 1, price, 1_000.0))
    return pd.DataFrame(
        rows,
        columns=["date", "symbol", "O", "H", "L", "C", "V"],
    ).set_index(["date", "symbol"])


def _portfolio(entry_setup: str, vars_: dict[str, str]) -> PortfolioConfig:
    return PortfolioConfig(
        name="candidate-receipt",
        data_source="synthetic:test",
        start_date="2024-01-01",
        end_date="2024-01-08",
        strategies=[
            StrategyConfig(
                name="threshold",
                entry_setup=entry_setup,
                exit_rule="bars_held >= 999",
                max_positions=1,
                quantity=1.0,
                vars=vars_,
            )
        ],
        engine_options={"liquidate_on_end": True},
    )


def test_strategy_parameter_changes_executed_identity_and_trades():
    result = PA.optimize_portfolio(
        _portfolio("C > threshold", {"threshold": "0"}),
        _frame(),
        {"strategy.threshold.threshold": [95, 1_000]},
        objective=lambda _metrics, run: run.get("final_equity"),
    )

    assert [trial.status for trial in result.trials] == ["ok", "ok"]
    assert all(trial.candidate_id for trial in result.trials)
    assert all(trial.executed_run_identity for trial in result.trials)
    assert len({trial.executed_run_identity for trial in result.trials}) == 2
    assert [len(trial.trades or []) for trial in result.trials] == [1, 0]
    assert all(trial.runtime_seconds is not None for trial in result.trials)
    assert all(trial.sample_descriptor["role"] == "in_sample" for trial in result.trials)


def test_declared_but_unused_strategy_parameter_is_refused():
    portfolio = _portfolio("C > 0", {"threshold": "0"})
    with pytest.raises(ValueError, match="does not affect an executable expression"):
        PA.optimize_portfolio(
            portfolio,
            _frame(),
            {"strategy.threshold.threshold": [95, 1_000]},
            objective="Sharpe",
        )


def test_failed_candidate_has_receipt_runtime_and_no_score(monkeypatch):
    def fail(_strategies, _cache, _capital, options=None):
        raise RuntimeError(f"candidate failed at {options['slippage_bps']}")

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fail)
    result = PA.optimize_portfolio(
        _portfolio("C > threshold", {"threshold": "0"}),
        _frame(),
        {"slippage_bps": [7.0]},
        objective="Sharpe",
    )

    trial = result.trials[0]
    assert trial.status == "error"
    assert trial.objective is None
    assert trial.metrics == {}
    assert trial.candidate_id
    assert trial.executed_run_identity
    assert trial.runtime_seconds is not None
    assert "candidate failed at 7.0" in trial.error


def test_serialized_candidate_receipt_is_bounded_and_complete(monkeypatch):
    def fake(_strategies, _cache, _capital, options=None):
        return {
            "name": "PORTFOLIO",
            "equity_curve": [100.0, 101.0],
            "final_equity": 101.0,
            "initial_capital": 100.0,
            "trades": [],
        }

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    result = PA.optimize_portfolio(
        _portfolio("C > threshold", {"threshold": "0"}),
        _frame(),
        {"slippage_bps": [2.0]},
        objective=lambda _metrics, run: run["final_equity"],
    )
    row = PA.serialize_optimize_result(result)["best"]

    assert row["candidate_id"] == result.best.candidate_id
    assert row["executed_run_identity"] == result.best.executed_run_identity
    assert row["parameters"] == {"slippage_bps": 2.0}
    assert row["sample_descriptor"]["start"] == "2024-01-01T00:00:00"
    assert isinstance(row["runtime_seconds"], float)
