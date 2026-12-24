"""Independent daily offset backtests outside the engine core.

Fixed per-fill commissions remain unchanged in each sleeve and do not scale
with capital. Funding retains the engine's daily accrual approximation: a
position closed before accrual escapes earlier events in that bar. Combined
session marks are taken at different boundaries, not at one simultaneous time.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from photontest.data import load_binance_vision_offset_daily_many
from photontest.engine.run import coerce_strategies, run_backtest
from photontest.metrics import calculate_metrics
from photontest.offset_bars import shifted_session_date
from photontest.tree._sleeve import sleeve_columns
from photontest.result_contract import (
    RESULT_SCHEMA_VERSION, build_account_summary, build_temporal_contract,
    validate_sleeve_options,
)

_EXPOSURE_KEYS = ("gross_exposure_frac", "net_exposure_frac",
                  "long_exposure_frac", "short_exposure_frac")


def run_sleeves(
    config: Mapping[str, Any],
    offsets: list[int] | int | None = None,
    weights: list[float] | None = None,
    *,
    symbols: list[str],
    start: str,
    end: str,
    sync: bool = True,
    chunk_size: int = 1,
    prepare: Callable[[int, pd.DataFrame], tuple[pd.DataFrame, Mapping[str, Any]]] | None = None,
    **bv_kwargs,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Run a native portfolio config on Binance USD-M shifted daily bars.

    ``strategies`` accepts the same objects/dicts as ``run_backtest``. Shared
    Library/Parameters/Data/IncludeList definitions use their engine options.
    Offsets/weights default to ``portfolio_options`` (or engine_options for a
    scalar native run). A single sleeve returns the engine result unchanged;
    metrics can be calculated with ``calculate_metrics`` exactly as for that
    run. Multiple sleeves return a combined account result with metrics and
    per-sleeve results, including separate strategy/tracker analytics.
    ``prepare(offset, frame)`` may enrich each loaded sleeve and return extra
    engine options, which override the shared options for that sleeve.
    """
    options = dict(config.get("engine_options") or {})
    options.update(config.get("portfolio_options") or {})
    if offsets is not None:
        options["bar_offset_minutes"] = offsets
    if weights is not None:
        options["sleeve_weights"] = weights
    offsets, weights = validate_sleeve_options(options)
    return _run_sleeves(config, offsets, weights, symbols=symbols, start=start,
                       end=end, sync=sync, chunk_size=chunk_size, prepare=prepare,
                       **bv_kwargs)


def _run_sleeves(config, offsets, weights, *, symbols, start, end,
                 sync=True, chunk_size=1, prepare=None, **bv_kwargs):
    # Kept below distinct-offset validation for the repeated-offset linearity control.
    options = dict(config.get("engine_options") or {})
    options.update(config.get("portfolio_options") or {})
    options.pop("sleeve_weights", None)
    options.pop("bar_offset_minutes", None)
    if options.get("fixed_sizing_capital") is not None:
        raise ValueError("sleeves do not support fixed_sizing_capital")
    strategies, options = sleeve_columns(config.get("strategies", []), options)
    strategies, _ = coerce_strategies(strategies)
    if not strategies:
        raise ValueError("sleeves require at least one strategy")
    for strategy in strategies:
        if str(getattr(strategy, "qty_type", "percent")).lower() not in {"percent", "fraction", "weight"}:
            raise ValueError("sleeves require percent-of-equity sizing; fixed-quantity sizing is unsupported")
        if getattr(strategy, "bar_size", None) is not None or getattr(strategy, "decision_timeframe", None) not in {None, "1d", "daily"}:
            raise ValueError("sleeves support daily strategies only")
    if options.get("timeframe", "1d") != "1d" or options.get("sessions") or options.get("tf_data"):
        raise ValueError("sleeves support the daily-only data path")
    capital = float(config.get("initial_capital", 100000.0))
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    for key in ("library", "parameters", "data_definitions", "include_lists"):
        if key in config:
            options[key] = config[key]
    configured_funding = options.pop("include_funding_rates", options.get("accrue_funding"))
    funding = bv_kwargs.pop("include_funding_rates", configured_funding)
    if options.get("accrue_funding") and funding is False:
        raise ValueError("accrue_funding requires include_funding_rates")
    frames = load_binance_vision_offset_daily_many(
        symbols, offsets, start, end, market="um", sync=sync, chunk_size=chunk_size,
        include_funding_rates=funding, **bv_kwargs,
    )
    results = []
    for offset, weight in zip(offsets, weights):
        frame = frames[offset]
        extra_options = {}
        if prepare is not None:
            frame, extra_options = prepare(offset, frame)
        results.append(run_backtest(deepcopy(strategies), frame, capital * weight,
                                   options={**options, **extra_options,
                                            "bar_offset_minutes": offset}))
    if len(results) == 1:
        return results[0]
    return combine_sleeves(results, offsets, weights, capital)


def _account_result(result, capital):
    rows = result if isinstance(result, list) else [result]
    strategies = [row for row in rows if "is_tracker" in row]
    tracker_only = bool(strategies) and all(row["is_tracker"] for row in strategies)
    if isinstance(result, list):
        result = next(row for row in result if row.get("strategy_name") == "PORTFOLIO")
    curve = result.get("portfolio_equity_curve", result["equity_curve"])
    account = {**result, "equity_curve": curve, "initial_capital": capital,
               "final_equity": curve[-1], "equity_curve_role": "account", "equity_curve_percent": None}
    for key in _EXPOSURE_KEYS:
        account[key] = result.get("portfolio_" + key, result[key])
    if tracker_only:
        account["trades"] = []
        for key in _EXPOSURE_KEYS:
            account[key] = [0.0] * len(curve)
    return account


def combine_sleeves(results, offsets, weights, initial_capital):
    """Sum account marks on closed sessions; never carry an open missing mark."""
    accounts = [_account_result(result, initial_capital * weight)
                for result, weight in zip(results, weights)]
    marks = []
    for account, offset in zip(accounts, offsets):
        sessions = pd.DatetimeIndex([
            pd.Timestamp(shifted_session_date(pd.Timestamp(ts), offset), tz="UTC")
            for ts in account["bar_dates"]
        ])
        if sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing:
            raise ValueError("sleeve account marks must contain unique ordered daily sessions")
        frame = pd.DataFrame({"equity": account["equity_curve"]}, index=sessions)
        for key in _EXPOSURE_KEYS:
            frame[key] = account[key]
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("sleeve account contains a missing or non-finite mark")
        marks.append(frame)
    span = pd.date_range(min(f.index[0] for f in marks), max(f.index[-1] for f in marks), freq="D")
    if span.empty:
        raise ValueError("sleeves have no common reporting span")
    aligned = []
    for frame, account in zip(marks, accounts):
        expanded = frame.reindex(span)
        for i, session in enumerate(span):
            if session < frame.index[0]:
                expanded.loc[session] = [account["initial_capital"], 0., 0., 0., 0.]
            elif pd.isna(expanded.at[session, "equity"]):
                previous = expanded.iloc[i - 1]
                if previous["gross_exposure_frac"] != 0:
                    raise ValueError(f"missing account mark while positions are open at {session.date()}")
                expanded.loc[session] = previous
        aligned.append(expanded)
    equity = np.sum([frame["equity"].to_numpy() for frame in aligned], axis=0)
    combined = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "engine": "photon", "strategy_name": "PORTFOLIO", "name": "PORTFOLIO",
        "equity_curve_role": "account", "equity_curve": equity.tolist(),
        "initial_capital": float(initial_capital), "final_equity": float(equity[-1]),
        "bar_dates": list(span), "timeframe": "1d", "is_intraday": False,
        "trading_days_per_year": accounts[0]["trading_days_per_year"],
        "trades": [], "order_history": [], "position_history": [],
        "symbols": sorted({symbol for account in accounts for symbol in account.get("symbols", [])}),
        "sleeves": [], "bar_offset_minutes": list(offsets), "sleeve_weights": list(weights),
    }
    if any(a["trading_days_per_year"] != combined["trading_days_per_year"] for a in accounts):
        raise ValueError("sleeve annualization bases must match")
    for key in _EXPOSURE_KEYS:
        notional = np.sum([f[key].to_numpy() * f["equity"].to_numpy() for f in aligned], axis=0)
        combined[key] = np.divide(notional, equity, out=np.zeros_like(equity), where=equity != 0).tolist()
    for sleeve, (result, account, offset, weight, frame) in enumerate(zip(results, accounts, offsets, weights, marks)):
        combined["sleeves"].append({"sleeve": sleeve, "offset_minutes": offset,
            "weight": weight, "result": account, "strategy_results": result})
        for original in account.get("trades", []):
            trade = {**original, "strategy": original.get("strategy", account["strategy_name"]), "sleeve": sleeve}
            for key in ("entry_date", "exit_date"):
                index = trade.get(key)
                if isinstance(index, (int, np.integer)) and 0 <= index < len(frame):
                    trade[key] = int(span.get_indexer([frame.index[index]])[0])
            combined["trades"].append(trade)
    combined["portfolio_equity_curve"] = combined["equity_curve"]
    combined["portfolio"] = {"equity_curve": combined["equity_curve"], "engine": "photon"}
    if all("account_summary" in account for account in accounts):
        summaries = [account["account_summary"] for account in accounts]
        combined["account_summary"] = build_account_summary(
            initial_equity=initial_capital, final_equity=equity[-1],
            free_cash=sum(summary["free_cash"] for summary in summaries),
            position_mark_value=(sum(summary["position_mark_value"] for summary in summaries)
                if all(summary["position_mark_value"] is not None for summary in summaries) else None),
            curve_role="account",
        )
    combined["temporal_contract"] = build_temporal_contract(
        timeframe="1d", is_intraday=False, bars_per_session=1,
        trading_days_per_year=combined["trading_days_per_year"], bar_count=len(span),
        session_labels=None, session_policy=None, valuation_timing="closed_shifted_session_marks",
    )
    combined["temporal_contract"]["bar_offset_minutes"] = list(offsets)
    combined["metrics"] = calculate_metrics(combined)
    return combined
