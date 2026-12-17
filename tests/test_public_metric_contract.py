from __future__ import annotations

import pytest

from photontest.app_services.adapters.photontest_adapter import (
    calculate_metrics_safe,
    convert_to_result_model,
)
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.services.run_resolution import RunResolutionError
from photontest.metrics.benchmark import calculate_benchmark_metrics


def _results(**changes):
    payload = {
        "equity_curve": [100.0, 110.0, 105.0, 120.0],
        "initial_capital": 100.0,
        "final_equity": 120.0,
        "trades": [],
        "position_history": [0, 1, 1, 0],
        "timeframe": "1d",
        "trading_days_per_year": 252,
    }
    payload.update(changes)
    return payload


def test_public_metrics_do_not_publish_fake_benchmark_ratios() -> None:
    from photontest.metrics.calculator import MetricsCalculator

    raw_metrics = MetricsCalculator(_results()).calculate_all()
    metrics = calculate_metrics_safe(_results(), initial_capital=100.0)

    assert "InformationRatio" not in raw_metrics
    assert "TreynorRatio" not in raw_metrics
    assert "InformationRatio" not in metrics
    assert "TreynorRatio" not in metrics
    assert metrics["Calmar"] == metrics["MAR"]


def test_benchmark_metrics_require_exact_alignment_and_real_variance() -> None:
    metrics = calculate_benchmark_metrics(
        [100.0, 102.0, 101.0, 105.0],
        [100.0, 101.0, 103.0, 102.0],
        periods_per_year=252,
        benchmark_id="fixture:BM",
    )
    assert metrics["benchmark_id"] == "fixture:BM"
    assert set(metrics) >= {"InformationRatio", "Alpha", "Beta", "TreynorRatio"}

    with pytest.raises(ValueError, match="aligned"):
        calculate_benchmark_metrics(
            [100.0, 101.0, 102.0], [100.0, 101.0],
            periods_per_year=252, benchmark_id="fixture:BM"
        )


def test_non_daily_annualization_requires_an_explicit_basis() -> None:
    with pytest.raises(RunResolutionError, match="annualization_periods_per_year"):
        calculate_metrics_safe(_results(timeframe="1w"), initial_capital=100.0)

    metrics = calculate_metrics_safe(
        _results(timeframe="1w", annualization_periods_per_year=52),
        initial_capital=100.0,
    )
    assert metrics["Periods"] == 4


def test_result_records_strategy_reconciliation_residual() -> None:
    result = convert_to_result_model(
        "run",
        RunSpec("P", "data", "2024-01-01", "2024-01-04", initial_capital=100.0),
        _results(
            dates=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            _strategy_curves={
                "Strategy: A [alloc]": [50.0, 55.0, 54.0, 60.0],
                "Strategy: B [alloc]": [50.0, 54.0, 52.0, 58.0],
            },
        ),
        {"CAGR": 0.1},
    )

    assert result.metric_definitions_version == "photontest.metrics.v2"
    assert result.equity_reconciliation is not None
    assert result.equity_reconciliation["residual"] == [0.0, 1.0, -1.0, 2.0]
