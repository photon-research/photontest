"""Benchmark-relative metrics with an explicit aligned benchmark dependency."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .intraday_aggregation import reporting_session_frame


def calculate_benchmark_metrics(
    strategy_equity: list[float],
    benchmark_equity: list[float],
    *,
    periods_per_year: int,
    benchmark_id: str,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    """Calculate named benchmark metrics or refuse an unusable comparison."""
    strategy = np.asarray(strategy_equity, dtype=np.float64)
    benchmark = np.asarray(benchmark_equity, dtype=np.float64)
    if strategy.ndim != 1 or benchmark.ndim != 1 or len(strategy) != len(benchmark):
        raise ValueError("strategy and benchmark equity must be aligned one-dimensional series")
    if len(strategy) < 3 or not np.isfinite(strategy).all() or not np.isfinite(benchmark).all():
        raise ValueError("benchmark metrics require at least three finite aligned equity values")
    if np.any(strategy[:-1] == 0) or np.any(benchmark[:-1] == 0):
        raise ValueError("benchmark metrics require non-zero prior equity values")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    strategy_returns = np.diff(strategy) / strategy[:-1]
    benchmark_returns = np.diff(benchmark) / benchmark[:-1]
    active = strategy_returns - benchmark_returns
    tracking_error = float(np.std(active, ddof=1))
    benchmark_variance = float(np.var(benchmark_returns, ddof=1))
    if tracking_error == 0 or benchmark_variance == 0:
        raise ValueError("benchmark metrics are undefined for zero tracking error or beta variance")

    beta = float(np.cov(strategy_returns, benchmark_returns, ddof=1)[0, 1] / benchmark_variance)
    annual_strategy = float(np.mean(strategy_returns) * periods_per_year)
    annual_benchmark = float(np.mean(benchmark_returns) * periods_per_year)
    alpha = annual_strategy - (risk_free_rate + beta * (annual_benchmark - risk_free_rate))
    information_ratio = float(np.mean(active) * np.sqrt(periods_per_year) / tracking_error)
    if beta == 0:
        raise ValueError("Treynor ratio is undefined for zero beta")

    return {
        "benchmark_id": str(benchmark_id),
        "periods_per_year": int(periods_per_year),
        "InformationRatio": information_ratio,
        "Alpha": float(alpha),
        "Beta": beta,
        "TreynorRatio": float((annual_strategy - risk_free_rate) / beta),
    }


def _curve_statistics(equity: list[float], *, periods_per_year: int) -> dict[str, float]:
    """Use the canonical Python metric implementations for a bare session curve."""
    from .basic_metrics import BasicMetrics
    from .calculator import MetricsCalculator
    from .risk_metrics import RiskMetrics

    calculator = MetricsCalculator(
        {
            "equity_curve": equity,
            "initial_capital": float(equity[0]),
            "final_equity": float(equity[-1]),
        },
        periods_per_year=periods_per_year,
    )
    basic = BasicMetrics(calculator).calculate()
    risk = RiskMetrics(calculator).calculate()
    return {
        "TotalReturnPct": float((equity[-1] / equity[0] - 1.0) * 100.0),
        "CAGR": float(basic["ROR"]),
        "MaxDD": float(basic["MaxDD"]),
        "Volatility": float(risk["Volatility"]),
        "Sharpe": float(risk["Sharpe"]),
    }


def build_benchmark_comparison(
    strategy_results: Mapping[str, Any],
    benchmark_results: Mapping[str, Any],
    *,
    benchmark_id: str,
    benchmark_label: str,
    return_basis: str = "adjusted_price_return",
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    """Build the canonical comparison payload on common reporting sessions.

    Expected data/metadata gaps are represented as an unavailable payload so a
    missing reference cannot invalidate an otherwise completed simulation.
    """
    from .calculator import calendar_periods_per_year

    periods_per_year = calendar_periods_per_year(
        strategy_results.get("bar_dates"), strategy_results.get("trading_days_per_year"),
        strategy_results.get("session_labels"))
    base: dict[str, Any] = {
        "status": "unavailable",
        "benchmark_id": str(benchmark_id),
        "benchmark_label": str(benchmark_label),
        "periods_per_year": periods_per_year,
        "return_basis": str(return_basis),
        "alignment_basis": "common_reporting_sessions",
    }
    if periods_per_year <= 0:
        return {**base, "diagnostic": "periods_per_year must be positive"}
    try:
        strategy = reporting_session_frame(strategy_results)
        benchmark = reporting_session_frame(benchmark_results)
    except (TypeError, ValueError) as exc:
        return {**base, "diagnostic": str(exc)}
    if strategy.empty or benchmark.empty:
        return {**base, "diagnostic": "no reporting sessions are available"}

    common = strategy.merge(
        benchmark[["session_key", "value"]],
        on="session_key",
        how="inner",
        suffixes=("_strategy", "_benchmark"),
        validate="one_to_one",
    )
    if len(common) < 3:
        return {
            **base,
            "diagnostic": "benchmark comparison requires at least three common reporting sessions",
        }
    # Dropping an interior session would annualize a multi-session return as one day.
    # Edge coverage can differ, but the compared interval must retain the strategy grid.
    interval_sessions = strategy.loc[
        strategy["session_key"].between(common["session_key"].iloc[0], common["session_key"].iloc[-1])
    ]
    if len(interval_sessions) != len(common):
        return {
            **base,
            "diagnostic": "benchmark has missing reporting sessions inside the comparison interval",
        }
    strategy_equity = common["value_strategy"].astype(float).tolist()
    benchmark_equity = common["value_benchmark"].astype(float).tolist()
    if strategy_equity[0] == 0.0 or benchmark_equity[0] == 0.0:
        return {**base, "diagnostic": "comparison curves require non-zero starting values"}

    payload = {
        **base,
        "status": "available",
        "diagnostic": None,
        "interval": {
            "start": str(common["session_key"].iloc[0]),
            "end": str(common["session_key"].iloc[-1]),
            "observations": int(len(common)),
        },
        "strategy": _curve_statistics(
            strategy_equity, periods_per_year=periods_per_year
        ),
        "benchmark": _curve_statistics(
            benchmark_equity, periods_per_year=periods_per_year
        ),
    }
    try:
        relative = calculate_benchmark_metrics(
            strategy_equity,
            benchmark_equity,
            periods_per_year=periods_per_year,
            benchmark_id=benchmark_id,
            risk_free_rate=risk_free_rate,
        )
    except ValueError as exc:
        payload["relative"] = {}
        payload["relative_status"] = "unavailable"
        payload["relative_diagnostic"] = str(exc)
    else:
        payload["relative"] = {
            key: value
            for key, value in relative.items()
            if key in {"InformationRatio", "Alpha", "Beta", "TreynorRatio"}
        }
        payload["relative_status"] = "available"
        payload["relative_diagnostic"] = None
    return payload


def project_reference_to_chart(
    strategy_results: Mapping[str, Any],
    benchmark_results: Mapping[str, Any],
    *,
    initial_capital: float,
) -> list[float]:
    """Project only already-available reference closes onto the raw chart grid."""
    strategy = reporting_session_frame(strategy_results)
    benchmark = reporting_session_frame(benchmark_results)
    raw_dates = strategy_results.get("bar_dates")
    if raw_dates is None:
        raw_dates = strategy_results.get("dates")
    size = len(raw_dates) if raw_dates is not None else 0
    projected = np.full(size, np.nan, dtype=np.float64)
    if strategy.empty or benchmark.empty:
        return projected.tolist()
    prices = {
        str(row.session_key): float(row.value)
        for row in benchmark.itertuples(index=False)
    }
    ordered_reference = sorted(prices.items())
    available: float | None = None
    previous_end = -1
    reference_index = 0
    for row in strategy.itertuples(index=False):
        session_key = str(row.session_key)
        while (
            reference_index < len(ordered_reference)
            and ordered_reference[reference_index][0] < session_key
        ):
            available = ordered_reference[reference_index][1]
            reference_index += 1
        end = int(row.bar_index)
        if available is not None and end > previous_end + 1:
            projected[previous_end + 1:end] = available
        if (
            reference_index < len(ordered_reference)
            and ordered_reference[reference_index][0] == session_key
        ):
            available = ordered_reference[reference_index][1]
            reference_index += 1
        if available is not None:
            projected[end] = available
        previous_end = end
    # Carry a known close forward, but never backward into bars before it existed.
    for index in range(1, size):
        if np.isnan(projected[index]) and np.isfinite(projected[index - 1]):
            projected[index] = projected[index - 1]
    valid = np.flatnonzero(np.isfinite(projected))
    if len(valid) == 0 or projected[valid[0]] == 0.0:
        return projected.tolist()
    projected[valid] = projected[valid] / projected[valid[0]] * float(initial_capital)
    return projected.tolist()
