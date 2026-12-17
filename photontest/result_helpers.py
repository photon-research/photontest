"""Small presentation helpers for public result dictionaries."""

from __future__ import annotations

from numbers import Integral
from typing import Any, Mapping

import pandas as pd

from .metrics.reporting import calculate_stats


def zero_trade_guidance(*, trade_count: int, entry_signal_matches: Any) -> str | None:
    """Return focused guidance when a completed result contains no trades."""
    if trade_count != 0 or entry_signal_matches is None:
        return None
    if int(entry_signal_matches) == 0:
        return (
            "No static entry signals matched in the compiled panel; runtime and gated "
            "entry signals are not counted here. Use probe_signals to inspect the entry "
            "rule, and check runtime gates, capacity and fill conditions."
        )
    return (
        "Entry signals matched, but no orders were accepted or filled; "
        "check capacity and fill conditions."
    )


def _portfolio_result(
    result: Mapping[str, Any] | list[Mapping[str, Any]],
) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result
    if not result:
        raise ValueError("result list is empty")
    if len(result) == 1:
        return result[0]
    for item in result:
        if str(item.get("strategy_name") or item.get("name") or "").upper() == "PORTFOLIO":
            return item
    raise ValueError("multi-strategy result list has no PORTFOLIO row")


def summary(result: Mapping[str, Any] | list[Mapping[str, Any]]) -> str:
    """Render a compact metrics table for a backtest result dictionary."""
    result = _portfolio_result(result)
    keys = ("NetProfit", "ROR", "MaxDD", "Sharpe", "Trades", "PeriodsPerYear")
    if result.get("offset_set") is not None and isinstance(result.get("metrics"), Mapping):
        # an offset set's curve is real-clock marks; its metrics come from the daily view (offset_set._daily_view)
        stats = pd.Series({key: result["metrics"][key] for key in keys if key in result["metrics"]})
    else:
        stats = calculate_stats(dict(result), metric_keys=keys)
    rendered = stats.rename_axis("Metric").to_frame("Value").to_string()
    guidance = zero_trade_guidance(
        trade_count=len(result.get("trades") or []),
        entry_signal_matches=result.get("entry_signal_matches"),
    )
    return f"{rendered}\n\n{guidance}" if guidance else rendered


def trades_frame(result: Mapping[str, Any] | list[Mapping[str, Any]]) -> pd.DataFrame:
    """Return result trades, mapping bar-number dates to timestamps when available."""
    result = _portfolio_result(result)
    frame = pd.DataFrame(result.get("trades") or []).copy()
    bar_dates = result.get("bar_dates")
    if frame.empty or bar_dates is None:
        return frame

    dates = list(bar_dates)
    for column in ("entry_date", "exit_date"):
        if column not in frame.columns:
            continue

        def resolve(value: Any) -> Any:
            if isinstance(value, Integral):
                index = int(value)
                return dates[index] if 0 <= index < len(dates) else pd.NaT
            return value

        frame[column] = pd.to_datetime(frame[column].map(resolve), errors="coerce")
    return frame


__all__ = ["summary", "trades_frame", "zero_trade_guidance"]
