"""Per-strategy statistics for stored runs (strategy drill-down).

The full-run numbers are the engine's own per-strategy metrics, saved with the
run (``result_data.strategy_metrics``). A date window (IS, OOS, a year) slices
the stored strategy curve, trades and position counts and recomputes with the
engine's per-strategy function
(``photontest_adapter.calculate_strategy_metrics``), so the full window equals
the saved values. Percentages are on the money the strategy sizes its trades
from, saved with the run (``equity_series.strategy_percent``; a run without it
is older and used an equal share of the account). Window rules match ``run_stats``: the bar before the window
opens it, and a trade belongs to the window it exits in.

Two columns are derived here rather than by the engine:
- ``contribution``: the strategy's NetProfit as a percent of the portfolio's, None for a
  tracker, which trades beside the account;
- ``corr_to_book``: correlation of the strategy's bar returns with the
  portfolio's over the window.

Runs saved before per-strategy metrics were kept have no strategy rows
(``saved`` is False); the drill-down says so instead of re-deriving them.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any

import numpy as np

from photondesk.services.run_stats import (
    StatsInputError,
    _day,
    _rebased_trade,
    _trade_exit_index,
    compute_window_metrics,
    exposure_values,
    intraday_bar_fields,
    primary_curve_key,
    run_periods_per_year,
    window_accounting,
    window_indices,
    window_percent,
)

STRATEGY_PREFIX = "Strategy: "
STRATEGY_SUFFIX = " [alloc]"

_CACHE_MAX = 2048
_cache: OrderedDict[tuple, tuple[dict, dict]] = OrderedDict()
_cache_lock = threading.Lock()


def strategy_curve_key(name: str) -> str:
    return f"{STRATEGY_PREFIX}{name}{STRATEGY_SUFFIX}"


def strategy_names(run: Any, data: dict) -> list[str]:
    """Strategy names in engine order (saved metrics first, else the curves)."""
    names = [str(m["name"]) for m in data.get("strategy_metrics") or [] if m.get("name")]
    if names:
        return names
    curves = (run.equity_series or {}).get("curves") or {}
    return [
        key[len(STRATEGY_PREFIX):-len(STRATEGY_SUFFIX)]
        for key in curves
        if key.startswith(STRATEGY_PREFIX) and key.endswith(STRATEGY_SUFFIX)
    ]


def tracker_names(run: Any, data: dict) -> set[str]:
    """The run's trackers. A run stored before its metrics named them tells by their trades."""
    return ({str(m.get("name")) for m in data.get("strategy_metrics") or [] if m.get("is_tracker")}
            | {str(_trade_strategy(t)) for t in run.trades or [] if t.get("is_tracker")})


def strategies_saved(data: dict) -> bool:
    return bool(data.get("strategy_metrics"))


def _saved_by_name(data: dict, key: str) -> dict[str, dict]:
    return {str(item.get("name")): item for item in data.get(key) or [] if isinstance(item, dict)}


def _trade_strategy(trade: dict) -> str | None:
    value = trade.get("strategy_name", trade.get("strategy"))
    return None if value is None else str(value)


def _returns(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return np.asarray([], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.diff(arr) / arr[:-1]
    return np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)


def _correlation(a: list[float], b: list[float]) -> float | None:
    ra, rb = _returns(a), _returns(b)
    if ra.size < 3 or ra.size != rb.size or np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return round(float(np.corrcoef(ra, rb)[0, 1]), 6)


def _window_slice(curve: list, i0: int, i1: int) -> list[float]:
    start = i0 - 1 if i0 > 0 else 0
    return [float(v) for v in curve[start: i1 + 1]]


def _calculate(run: Any, data: dict, name: str, curve: list, series: dict,
               dates: list, i0: int, i1: int) -> tuple[dict, dict]:
    from photontest.app_services.adapters.photontest_adapter import calculate_strategy_metrics
    from photontest.metrics.calculator import REALTEST_ACCOUNTING_KEYS

    saved = _saved_by_name(data, "strategy_metrics").get(name) or {}
    offset = i0 - 1 if i0 > 0 else 0
    if i0 > 0:
        initial = float(curve[i0 - 1])
    else:
        saved_initial = saved.get("Initial Capital")
        initial = float(saved_initial if saved_initial is not None else curve[0])
    equity = _window_slice(curve, i0, i1)

    trades = []
    for trade in run.trades or []:
        if _trade_strategy(trade) != name:
            continue
        exit_idx = _trade_exit_index(trade)
        if exit_idx is None or i0 <= exit_idx <= i1:
            trades.append(_rebased_trade(trade, offset) if offset else trade)

    positions = ((data.get("positions_count") or {}).get(strategy_curve_key(name))) or []
    results = {
        "equity_curve": equity,
        "initial_capital": initial,
        "final_equity": equity[-1],
        "trades": trades,
        "position_history": list(positions[offset: i1 + 1]) if positions else [],
        "is_intraday": series.get("is_intraday"),
        "bars_per_session": series.get("bars_per_session"),
        "timeframe": series.get("timeframe"),
        "trading_days_per_year": series.get("trading_days_per_year") or 252,
        "annualization_periods_per_year": run_periods_per_year(series, dates),
    }
    if series.get("is_intraday"):
        results.update(intraday_bar_fields(series, offset, i1 + 1))
    percent = (series.get("strategy_percent") or {}).get(strategy_curve_key(name)) or {}
    results.update(window_percent(percent, i0, i1))
    if percent.get("realtest_period_profit"):
        results.update(window_accounting({key: percent[key] for key in REALTEST_ACCOUNTING_KEYS if key in percent},
                                         dates, i0, i1, bool(series.get("is_intraday"))))
    stored_exposure = (data.get("exposure") or {}).get(strategy_curve_key(name))
    if not stored_exposure:
        return calculate_strategy_metrics(results, initial)
    results["gross_exposure_frac"] = list(stored_exposure[offset: i1 + 1])
    metrics, states = calculate_strategy_metrics(results, initial)
    if offset != i0:
        # As in run_stats: exposure counts window bars only; the opening bar
        # supplies capital for returns, not another holding observation.
        exposure_results = {
            **results,
            "equity_curve": [float(v) for v in curve[i0: i1 + 1]],
            "bar_dates": list(dates[i0: i1 + 1]),
            "position_history": list(positions[i0: i1 + 1]) if positions else [],
            "gross_exposure_frac": list(stored_exposure[i0: i1 + 1]),
        }
        if series.get("is_intraday"):
            exposure_results.update(intraday_bar_fields(series, i0, i1 + 1))
        exposure_metrics, exposure_states = calculate_strategy_metrics(exposure_results, initial)
        for key in ("AvgExposure", "AvgExposure_1y", "MaxExposure"):
            if key in exposure_metrics:
                metrics[key] = exposure_metrics[key]
            if key in exposure_states:
                states[key] = exposure_states[key]
            else:
                states.pop(key, None)
    if series.get("daily_values"):
        metrics["MaxExposure"] = None  # as in run_stats
    return metrics, states


def strategy_window(run: Any, data: dict, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """Portfolio and per-strategy metrics for one window of one run.

    Returns ``{start, end, bars, saved, portfolio, strategies}``; each strategy
    item is ``{strategy, is_tracker, metrics, metric_states, source,
    contribution, corr_to_book}``. ``source`` is ``"engine"`` for the saved full-run values
    and ``"window"`` for a recomputed window. An account that held money no strategy
    owns ends with one item for it: ``strategy`` None and only its NetProfit.
    """
    series = run.equity_series or {}
    dates = list(series.get("dates") or [])
    curves = series.get("curves") or {}
    book_key = primary_curve_key(curves)
    if not dates or book_key is None:
        raise StatsInputError(f"run {run.id} has no stored equity curve")
    portfolio = compute_window_metrics(run, start, end)
    window = window_indices(dates, start, end)
    saved = strategies_saved(data)
    out = {
        "start": portfolio["start"],
        "end": portfolio["end"],
        "bars": portfolio["bars"],
        "saved": saved,
        "portfolio": portfolio,
        "strategies": [],
    }
    if window is None or not saved:
        return out
    i0, i1 = window
    full = i0 == 0 and i1 == len(dates) - 1
    saved_metrics = _saved_by_name(data, "strategy_metrics")
    saved_states = _saved_by_name(data, "strategy_metric_states")
    book_curve = _window_slice(curves[book_key], i0, i1)
    book_profit = (portfolio.get("metrics") or {}).get("NetProfit")
    placed = 0.0  # deposits that went into a strategy
    trackers = tracker_names(run, data)
    for name in strategy_names(run, data):
        curve = curves.get(strategy_curve_key(name))
        percent = (series.get("strategy_percent") or {}).get(strategy_curve_key(name)) or {}
        if full:
            metrics = {k: v for k, v in (saved_metrics.get(name) or {}).items() if k not in ("name", "is_tracker")}
            states = dict((saved_states.get(name) or {}).get("states") or {})
            source = "engine"
        elif curve:
            cache_key = (run.id, getattr(run, "finished_at", None), name, i0, i1)
            with _cache_lock:
                cached = _cache.get(cache_key)
                if cached is not None:
                    _cache.move_to_end(cache_key)
            if cached is None:
                cached = _calculate(run, data, name, curve, series, dates, i0, i1)
                with _cache_lock:
                    _cache[cache_key] = cached
                    while len(_cache) > _CACHE_MAX:
                        _cache.popitem(last=False)
            metrics, states = cached
            source = "window"
        else:
            metrics, states, source = None, {}, "missing"
        tracker = name in trackers
        profit = None if tracker else (metrics or {}).get("NetProfit")
        if isinstance(profit, (int, float)) and metrics.get("Final Equity") is not None:
            placed += metrics["Final Equity"] - metrics["Initial Capital"] - profit
        contribution = None
        if isinstance(profit, (int, float)) and isinstance(book_profit, (int, float)) and book_profit != 0:
            contribution = round(float(profit) / float(book_profit) * 100.0, 6)
        out["strategies"].append({
            "strategy": name,
            "is_tracker": tracker,
            "metrics": metrics,
            "metric_states": states,
            "source": source,
            "contribution": contribution,
            "corr_to_book": _correlation(window_percent(percent, i0, i1).get("equity_curve_percent") or _window_slice(curve, i0, i1),
                                         book_curve) if curve else None,
        })
    leftover = data.get("leftover_cash")
    if leftover and isinstance(book_profit, (int, float)):
        stored_initial = (run.metrics or {}).get("Initial Capital") if i0 == 0 else None
        opening = float(stored_initial if stored_initial is not None else book_curve[0])
        # A deposit that no strategy got raises the leftover cash too, but nobody earned it.
        deposits = book_curve[-1] - opening - float(book_profit) - placed
        profit = float(leftover[i1]) - float(leftover[max(i0 - 1, 0)]) - deposits
        out["strategies"].append({
            "strategy": None, "metrics": {"NetProfit": profit}, "metric_states": {},
            "source": "window",
            "contribution": round(profit / float(book_profit) * 100.0, 6) if book_profit else None,
            "corr_to_book": None,
        })
    return out


def strategy_exposure(run: Any, data: dict) -> dict[str, Any]:
    """Gross exposure per bar (percent of the money it sizes from) per strategy.

    Uses the engine's exposure function on the same inputs as the run path's
    per-strategy metrics, so each series' mean equals that strategy's
    AvgExposure.
    """
    series = run.equity_series or {}
    dates = list(series.get("dates") or [])
    curves = series.get("curves") or {}
    if not dates:
        raise StatsInputError(f"run {run.id} has no stored equity curve")
    saved = _saved_by_name(data, "strategy_metrics")
    positions = data.get("positions_count") or {}
    out_dates: list[str] = []
    values: dict[str, list[float]] = {}
    for name in strategy_names(run, data):
        key = strategy_curve_key(name)
        curve = curves.get(key)
        if not curve:
            continue
        initial = (saved.get(name) or {}).get("Initial Capital")
        trades = [t for t in run.trades or [] if _trade_strategy(t) == name]
        result_dates, exposure = exposure_values(
            [float(v) for v in curve],
            float(initial if initial is not None else curve[0]),
            trades,
            series,
            dates,
            position_history=positions.get(key),
            gross_exposure_frac=(data.get("exposure") or {}).get(key),
        )
        out_dates = out_dates or result_dates
        values[name] = exposure
    return {"dates": out_dates or [_day(d) for d in dates], "series": values}


def strategy_openings(run: Any, data: dict) -> dict[str, float]:
    """Opening value per stored strategy curve, for period returns."""
    out: dict[str, float] = {}
    for name, metrics in _saved_by_name(data, "strategy_metrics").items():
        initial = metrics.get("Initial Capital")
        if isinstance(initial, (int, float)):
            out[strategy_curve_key(name)] = float(initial)
    for key, item in ((run.equity_series or {}).get("strategy_percent") or {}).items():
        if item.get("equity_curve_percent"):
            out[key] = float(item["percent_start"])
    return out
