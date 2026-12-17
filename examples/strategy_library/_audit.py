from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from examples.strategy_library import STRATEGY_LIBRARY_PRESETS
from examples.strategy_library._common import load_data_source
from photontest.metrics import calculate_metrics
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig


DEFAULT_OUTPUT_DIR = Path("output") / "strategy_library_audit"
DEFAULT_JSON_PATH = DEFAULT_OUTPUT_DIR / "strategy_library_stats_guardrailed.json"
DEFAULT_CSV_PATH = DEFAULT_OUTPUT_DIR / "strategy_library_stats_guardrailed.csv"


def select_audit_base_result(result: dict[str, Any] | list[dict[str, Any]], strategy_count: int) -> dict[str, Any]:
    if isinstance(result, list):
        portfolio_rows = [row for row in result if row.get("strategy_name") == "PORTFOLIO"]
        if portfolio_rows:
            return portfolio_rows[0]
        if len(result) == strategy_count + 1 and isinstance(result[-1], dict):
            return result[-1]
        return result[0]
    return result


def count_result_trades(result: dict[str, Any] | list[dict[str, Any]]) -> int:
    if isinstance(result, list):
        strategy_rows = [row for row in result if row.get("strategy_name") != "PORTFOLIO"]
        if strategy_rows:
            return sum(len(row.get("trades", [])) for row in strategy_rows)
        return len(result[0].get("trades", [])) if result else 0
    return len(result.get("trades", []))


def classify_sample_guardrail(trades: int) -> str:
    if trades < 5:
        return "insufficient"
    if trades < 20:
        return "thin"
    return "ok"


def classify_oos_guardrail(trades: int, total_return_pct: float | None) -> str:
    if trades < 3:
        return "insufficient"
    if total_return_pct is None:
        return "unavailable"
    if total_return_pct <= 0.0:
        return "negative"
    return "ok"


def decision_grade(sample_guardrail: str, oos_guardrail: str) -> str:
    if sample_guardrail == "ok" and oos_guardrail == "ok":
        return "candidate"
    return "research_only"


def build_guardrail_notes(sample_guardrail: str, oos_guardrail: str) -> str:
    notes: list[str] = []
    if sample_guardrail == "insufficient":
        notes.append("full-sample trades < 5")
    elif sample_guardrail == "thin":
        notes.append("full-sample trades < 20")
    if oos_guardrail == "insufficient":
        notes.append("out-of-sample trades < 3")
    elif oos_guardrail == "negative":
        notes.append("out-of-sample return <= 0")
    elif oos_guardrail == "unavailable":
        notes.append("out-of-sample metrics unavailable")
    return "; ".join(notes)


def _slice_from_start(data: pd.DataFrame, start_date: pd.Timestamp) -> pd.DataFrame:
    start_ts = pd.Timestamp(start_date)
    if isinstance(data.index, pd.MultiIndex):
        mask = pd.to_datetime(data.index.get_level_values(0)) >= start_ts
        return data[mask]
    return data[pd.to_datetime(data.index) >= start_ts]


def _oos_start_date(data: pd.DataFrame, fraction: float) -> pd.Timestamp | None:
    if fraction <= 0.0 or fraction >= 1.0:
        raise ValueError("oos_fraction must be between 0 and 1")
    if isinstance(data.index, pd.MultiIndex):
        dates = pd.Index(pd.to_datetime(data.index.get_level_values(0).unique())).sort_values()
    else:
        dates = pd.Index(pd.to_datetime(data.index.unique())).sort_values()
    if len(dates) < 4:
        return None
    start_idx = max(1, int(len(dates) * (1.0 - fraction)))
    return pd.Timestamp(dates[start_idx])


def _run_portfolio(portfolio: PortfolioConfig, data: pd.DataFrame) -> tuple[dict[str, Any] | list[dict[str, Any]], list[Any]]:
    strategies = build_advanced_strategies_from_config(portfolio)
    options = {**portfolio.engine_options, "library": dict(portfolio.library)}
    if len(strategies) > 1:
        options["return_portfolio"] = True
    result = run_backtest_advanced_fast(
        strategies if len(strategies) != 1 else strategies[0],
        data,
        initial_capital=portfolio.initial_capital,
        options=options,
    )
    return result, strategies


def _safe_metric_pct(value: Any, *, scale_100: bool = False) -> float | None:
    if value is None:
        return None
    try:
        metric = float(value)
    except Exception:
        return None
    if scale_100:
        metric *= 100.0
    return round(metric, 2)


def audit_strategy_library(*, oos_fraction: float = 0.30) -> list[dict[str, Any]]:
    cache: dict[tuple[str, str | None, str | None], pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []

    for preset_name in sorted(STRATEGY_LIBRARY_PRESETS):
        portfolio = PortfolioConfig.from_dict(STRATEGY_LIBRARY_PRESETS[preset_name])
        cache_key = (portfolio.data_source, portfolio.start_date, portfolio.end_date)
        if cache_key not in cache:
            cache[cache_key] = load_data_source(
                portfolio.data_source,
                start=portfolio.start_date,
                end=portfolio.end_date,
            )
        data = cache[cache_key]
        full_result, strategies = _run_portfolio(portfolio, data)
        full_base = select_audit_base_result(full_result, len(strategies))
        full_metrics = calculate_metrics(full_base)
        trades = count_result_trades(full_result)
        final_equity = float(full_base.get("final_equity", portfolio.initial_capital))
        total_return_pct = (final_equity / portfolio.initial_capital - 1.0) * 100.0

        oos_start = _oos_start_date(data, oos_fraction)
        if oos_start is not None:
            oos_data = _slice_from_start(data, oos_start)
            oos_result, _ = _run_portfolio(portfolio, oos_data)
            oos_base = select_audit_base_result(oos_result, len(strategies))
            oos_trades = count_result_trades(oos_result)
            oos_final_equity = float(oos_base.get("final_equity", portfolio.initial_capital))
            oos_total_return_pct = (oos_final_equity / portfolio.initial_capital - 1.0) * 100.0
        else:
            oos_trades = 0
            oos_total_return_pct = None

        sample_guardrail = classify_sample_guardrail(trades)
        oos_guardrail = classify_oos_guardrail(oos_trades, oos_total_return_pct)
        rows.append(
            {
                "preset": preset_name,
                "engine": portfolio.engine_options.get("engine", "advanced_fast"),
                "strategies": len(strategies),
                "trades": trades,
                "final_equity": round(final_equity, 2),
                "total_return_pct": round(total_return_pct, 2),
                "ror_pct": _safe_metric_pct(full_metrics.get("ROR"), scale_100=True),
                "max_dd_pct": _safe_metric_pct(full_metrics.get("MaxDD")),
                "sharpe": _safe_metric_pct(full_metrics.get("Sharpe")),
                "oos_trades": oos_trades,
                "oos_return_pct": None if oos_total_return_pct is None else round(oos_total_return_pct, 2),
                "sample_guardrail": sample_guardrail,
                "oos_guardrail": oos_guardrail,
                "decision_grade": decision_grade(sample_guardrail, oos_guardrail),
                "guardrail_notes": build_guardrail_notes(sample_guardrail, oos_guardrail),
            }
        )

    return rows


def write_audit(rows: list[dict[str, Any]], *, json_path: Path = DEFAULT_JSON_PATH, csv_path: Path = DEFAULT_CSV_PATH) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
