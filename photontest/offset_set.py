"""Offset sets: one book run as independent sub-portfolios on bars that close at different minutes.

The engine behind the RTS ``Offsets:`` section. Each offset folds the same fine bars to its own
close grid (``fold_bars``), runs as an ordinary ``run_backtest`` child with capital ``C * weight`` and its own
parameter values, and the children are combined on the real clock (``combine_offsets``).

Children trade separately: their trades stay child records at ``C * weight`` dollars, tagged with ``offset``. Under
``rebalance="continuous"`` the portfolio is rebalanced to the weights at every UTC midnight, so the trades do not
reconcile to the portfolio curve's daily transfers.

Two metric sets: ``result["metrics"]`` has the usual ``calculate_metrics`` keys, computed on a daily view of the
union curve (its last point of each UTC day, 365 days a year), so ``summary()`` and other consumers read it as any
result. ``result["offset_set"]["portfolio"]`` (``curve_metrics``) holds the exact union-curve numbers: CAGR from
elapsed real time and the max drawdown over every point, not only the day ends.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.engine.run import coerce_strategies, run_backtest
from photontest.metrics import calculate_metrics
from photontest.metrics.trade_metrics import closed_trades
from photontest.offset_bars import fold_bars, validate_bar_offset, weights_sum_to_one
from photontest.result_contract import (
    RESULT_SCHEMA_VERSION, build_account_summary, build_temporal_contract, validate_sleeve_options,
)
from photontest.sleeves import _EXPOSURE_KEYS, _account_result
from photontest.tree._sleeve import sleeve_columns

_DAY_NS = 86_400_000_000_000
_REBALANCE = ("continuous", "none")


@dataclass(frozen=True)
class OffsetSpec:
    """One offset of a set: ``offset`` minutes off the round close, its weight and parameter overrides."""

    offset: int
    weight: float | None = None
    params: Mapping[str, float] = field(default_factory=dict)


def run_offset_set(
    config: Mapping[str, Any],
    specs: Sequence[OffsetSpec],
    fine_bars: pd.DataFrame,
    *,
    bar: str = "1d",
    label: str = "start",
    rebalance: str = "continuous",
    compare: bool = True,
    fine_minutes: int | None = None,
) -> dict[str, Any]:
    """Run ``config`` once per offset on ``fine_bars`` folded to ``bar`` and combine the children on the real clock.

    ``config`` takes ``strategies``, ``initial_capital``, ``engine_options`` (the caller's ``core`` included) and the
    shared ``library``/``parameters``/``data_definitions``/``include_lists``. Weights default to equal. The Compare
    run (offset 0, no overrides, capital ``C``) is reported beside the portfolio, never in it. One offset with
    ``compare=False`` returns its child result unchanged. ``fine_minutes``, when given, must equal the fine bars'
    inferred cadence; without it, a ``fine_bars.attrs["timeframe"]`` of ``1m``, ``5m`` or ``10m`` is used. A parameter override may not name a parameter a strategy sets in its own ``parameters`` (the
    engine applies those last, so the override would not take effect).
    """
    specs = list(specs)
    if not specs:
        raise ValueError("an offset set needs at least one offset")
    if rebalance not in _REBALANCE:
        raise ValueError(f"rebalance must be one of {_REBALANCE}")
    given = [spec.weight is not None for spec in specs]
    if any(given) and not all(given):
        raise ValueError("give a weight for every offset or for none")
    offsets, weights = validate_sleeve_options({
        "bar_offset_minutes": [spec.offset for spec in specs],
        "sleeve_weights": [spec.weight for spec in specs] if all(given) else None,
    })
    # An hourly offset is m00 to m55 (validate_bar_offset), and the offsets are distinct, so no two of them can
    # name the same minute of the hour: the duplicate case the range used to allow cannot arise. Checked before
    # any child folds; an unsupported bar name is still fold_bars' to refuse, in the order it always did.
    if bar == "1h":
        for offset in offsets:
            validate_bar_offset(offset, bar)
    strategies, options = sleeve_columns(config.get("strategies", []), dict(config.get("engine_options") or {}))
    strategies, _ = coerce_strategies(strategies)
    if not strategies:
        raise ValueError("an offset set needs at least one strategy")
    capital = float(config.get("initial_capital", 100000.0))
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    for key in ("library", "parameters", "data_definitions", "include_lists"):
        if key in config:
            options[key] = config[key]
    if options.get("tf_data"):
        raise ValueError("Offset runs do not take a second clock yet (v1): supplied timeframe bars (tf_data) are "
                         "on the round grid and would be mixed into a shifted book")
    base_parameters = dict(options.get("parameters") or {})
    for spec in specs:
        unknown = sorted(set(spec.params) - set(base_parameters))
        if unknown:
            raise ValueError(f"offset {spec.offset}: unknown parameters {unknown}")
    _refuse_local_overrides(strategies, specs)
    if fine_minutes is None:
        # A declared cadence is checked, not inferred: a gappy 5-minute frame must not pass as 10-minute bars.
        fine_minutes = {"1m": 1, "5m": 5, "10m": 10}.get(str(fine_bars.attrs.get("timeframe") or "").casefold())

    def child(offset: int, params: Mapping[str, float], child_capital: float):
        frame = fold_bars(fine_bars, offset, bar, label=label, fine_minutes=fine_minutes)
        child_options = {**options, "timeframe": bar, "bar_label": "end",
                         # The engine sees ordinary bars: no core reads bar_offset_minutes (it reaches only the
                         # result's temporal contract), so children run with 0 and the offset is recorded on
                         # the result instead.
                         "bar_offset_minutes": 0}
        if child_options.get("flexdata_timeframe"):
            # the source clock is now the folded bar, not the fine bars
            child_options["flexdata_timeframe"] = bar
        if params:
            child_options["parameters"] = {**base_parameters, **params}
        result = run_backtest(deepcopy(strategies), frame, child_capital, options=child_options)
        for row in (result if isinstance(result, list) else [result]):
            row["bar_offset_minutes"] = offset
            contract = row.get("temporal_contract")
            if isinstance(contract, dict) and offset:
                contract["bar_offset_minutes"] = offset
        return result

    results = [child(spec.offset, spec.params, capital * weight) for spec, weight in zip(specs, weights)]
    if len(results) == 1 and not compare:
        return results[0]
    compare_result = child(0, {}, capital) if compare else None

    return combine_children(specs, weights, results, compare_result, capital, bar=bar, rebalance=rebalance)


def _refuse_local_overrides(strategies: Sequence[Any], specs: Sequence[OffsetSpec]) -> None:
    """Refuse an override of a parameter a strategy sets itself: the engine merges strategy-local values last."""
    for strategy in strategies:
        local = strategy.get("parameters") if isinstance(strategy, Mapping) else getattr(strategy, "parameters", None)
        if not isinstance(local, Mapping):
            continue
        for spec in specs:
            clash = sorted(set(spec.params) & set(local))
            if clash:
                name = strategy.get("name") if isinstance(strategy, Mapping) else getattr(strategy, "name", "?")
                raise ValueError(f"offset {spec.offset}: strategy {name!r} sets {clash} in its own parameters, which "
                                 "the engine applies after the shared ones; move them to config['parameters'] to "
                                 "override them per offset")


def combine_children(
    specs: Sequence[OffsetSpec],
    weights: Sequence[float],
    results: Sequence[Any],
    compare_result: Any,
    capital: float,
    *,
    bar: str,
    rebalance: str,
    compare_offset: int = 0,
) -> dict[str, Any]:
    """The combined result of an offset set from its finished child results (``run_offset_set`` and the RTS
    ``Offsets:`` runner). Each child ran with capital ``capital * weight``; the Compare child with ``capital``."""
    offsets = [spec.offset for spec in specs]
    accounts = [_account_result(result, capital * weight) for result, weight in zip(results, weights)]
    marks = [_marks(account) for account in accounts]
    curve = combine_offsets(marks, weights, capital, rebalance)
    times = curve.index

    combined: dict[str, Any] = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "engine": "photon", "strategy_name": "PORTFOLIO", "name": "PORTFOLIO",
        "equity_curve_role": "account", "equity_curve": curve["equity"].tolist(),
        "initial_capital": capital, "final_equity": float(curve["equity"].iloc[-1]),
        "bar_dates": list(times), "timeframe": bar, "is_intraday": False,
        "trading_days_per_year": accounts[0].get("trading_days_per_year"),
        "rebalance": rebalance, "bar_offset_minutes": list(offsets), "offset_weights": list(weights),
        "symbols": sorted({symbol for account in accounts for symbol in account.get("symbols", [])}),
        "trades": [], "offsets": [],
    }
    if accounts[0].get("currency"):  # every offset holds the same symbols at the same daily rates
        combined["currency"] = accounts[0]["currency"]
    for key in _EXPOSURE_KEYS:
        combined[key] = curve[key].tolist()
    for spec, weight, result, account in zip(specs, weights, results, accounts):
        combined["offsets"].append({"offset": spec.offset, "weight": weight, "params": dict(spec.params),
                                    "result": account, "strategy_results": result})
        dates = list(account["bar_dates"])
        for original in closed_trades(account):
            trade = {**original, "strategy": original.get("strategy", account["strategy_name"]),
                     "offset": spec.offset}
            for key in ("entry_date", "exit_date"):
                index = trade.get(key)
                if isinstance(index, (int, np.integer)) and 0 <= index < len(dates):
                    trade[key] = pd.Timestamp(dates[index])
            combined["trades"].append(trade)
    compare_account = _account_result(compare_result, capital) if compare_result is not None else None
    combined["compare"] = (None if compare_account is None else
                           {"offset": compare_offset, "weight": 1.0, "result": compare_account,
                            "strategy_results": compare_result})
    combined["portfolio_equity_curve"] = combined["equity_curve"]
    combined["portfolio"] = {"equity_curve": combined["equity_curve"], "engine": "photon"}

    # Cash and position values add up only for separate accounts that all end on the window's last mark and start
    # from their own capital.
    end = times[-1]
    if (rebalance == "none" and all("account_summary" in account for account in accounts)
            and all(m.index[-1] == end and m["equity"].iloc[0] == account["initial_capital"]
                    and m.index[0] <= times[0] for m, account in zip(marks, accounts))):
        summaries = [account["account_summary"] for account in accounts]
        combined["account_summary"] = build_account_summary(
            initial_equity=capital, final_equity=combined["final_equity"],
            free_cash=sum(summary["free_cash"] for summary in summaries),
            position_mark_value=(sum(summary["position_mark_value"] for summary in summaries)
                                 if all(summary["position_mark_value"] is not None for summary in summaries)
                                 else None),
            curve_role="account",
        )
    contract = build_temporal_contract(
        timeframe=bar, is_intraday=False, bars_per_session=1,
        trading_days_per_year=int(combined["trading_days_per_year"] or 365), bar_count=len(times),
        session_labels=None, session_policy=None, bar_label="end", valuation_timing="real_clock_offset_marks",
    )
    contract["bar_offset_minutes"] = list(offsets)
    combined["temporal_contract"] = contract
    combined["metrics"] = calculate_metrics(_daily_view(curve, combined["trades"], capital), periods_per_year=365)
    combined["offset_set"] = _set_statistics(curve["equity"], capital, specs, weights, marks,
                                             None if compare_account is None else _marks(compare_account),
                                             compare_offset)
    return combined


def _daily_view(curve: pd.DataFrame, trades: Sequence[Mapping[str, Any]], capital: float) -> dict[str, Any]:
    """The union curve as an ordinary daily result for ``calculate_metrics``: the last point of each UTC day (a point
    exactly at midnight closes the day before it), exposures likewise, and trades with integer ``entry_date`` /
    ``exit_date`` = the index of the day-end sample of the day that holds the time (clipped to the window)."""
    days = (curve.index.as_unit("ns").asi8 - 1) // _DAY_NS
    last = np.r_[days[1:] != days[:-1], True]
    sample, day_numbers = curve[last], days[last]
    view: dict[str, Any] = {
        "equity_curve": sample["equity"].tolist(), "initial_capital": capital,
        "final_equity": float(sample["equity"].iloc[-1]),
        "bar_dates": list(pd.DatetimeIndex(day_numbers * _DAY_NS, tz="UTC")),
        "timeframe": "1d", "is_intraday": False, "trading_days_per_year": 365, "trades": [],
    }
    for key in _EXPOSURE_KEYS:
        if key in sample:
            view[key] = sample[key].tolist()
    for original in trades:
        trade = dict(original)
        for key in ("entry_date", "exit_date"):
            value = trade.get(key)
            if isinstance(value, pd.Timestamp) and not pd.isna(value):
                stamp = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
                day = (stamp.as_unit("ns").value - 1) // _DAY_NS
                trade[key] = int(min(np.searchsorted(day_numbers, day), len(day_numbers) - 1))
        view["trades"].append(trade)
    return view


def _marks(account: Mapping[str, Any]) -> pd.DataFrame:
    """A child's account marks at their real close times (naive stamps are UTC)."""
    index = pd.DatetimeIndex(account["bar_dates"])
    if index.tz is None:
        index = index.tz_localize("UTC")
    frame = pd.DataFrame({"equity": np.asarray(account["equity_curve"], dtype=float)}, index=index)
    for key in _EXPOSURE_KEYS:
        frame[key] = np.asarray(account[key], dtype=float)
    return frame


def combine_offsets(
    marks: Sequence[pd.DataFrame],
    weights: Sequence[float],
    initial_capital: float,
    rebalance: str = "continuous",
) -> pd.DataFrame:
    """Combine child account marks (UTC close-time index, ``equity`` plus optional exposure-fraction columns).

    One point at every child close from the latest first mark to the earliest last mark; each child holds its last
    mark at or before a point. ``continuous``: ``base_total * sum_k w_k * eq_k(t) / eq_k(base)`` with the base reset
    at each UTC midnight (a mark exactly at midnight closes the day before it). ``none``: separate accounts,
    ``sum_k w_k * C * eq_k(t) / eq_k(first)``. Exposure: each child's fraction times its share of the portfolio.
    """
    if rebalance not in _REBALANCE:
        raise ValueError(f"rebalance must be one of {_REBALANCE}")
    if not marks or len(marks) != len(weights):
        raise ValueError("combine_offsets needs one weight per child")
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or (w <= 0).any() or not weights_sum_to_one(w):
        raise ValueError("combine_offsets weights must be finite, positive and sum to 1")
    frames = []
    for frame in marks:
        index = pd.DatetimeIndex(frame.index)
        if index.empty or index.tz is None or str(index.tz) != "UTC":
            raise ValueError("child marks need a non-empty UTC DatetimeIndex")
        if not index.is_monotonic_increasing or index.has_duplicates:
            raise ValueError("child marks must be strictly increasing in time")
        equity = frame["equity"].to_numpy(dtype=float)
        if not np.isfinite(equity).all() or (equity <= 0).any():
            raise ValueError("child equity must be finite and positive")
        frames.append(frame.set_axis(index.as_unit("ns")))
    start = max(frame.index[0] for frame in frames)
    end = min(frame.index[-1] for frame in frames)
    if end < start:
        raise ValueError("the offsets' marks do not overlap")
    times = frames[0].index[:0].append([frame.index for frame in frames]).unique().sort_values()
    times = times[(times >= start) & (times <= end)]
    # each child's last mark at or before every point (the window start seeds from the last mark at or before it)
    held = [frame.reindex(times, method="ffill") for frame in frames]
    equity = np.column_stack([frame["equity"].to_numpy() for frame in held])
    capital = float(initial_capital)
    if rebalance == "none":
        parts = capital * w * equity / equity[0]
    else:
        days = (times.asi8 - 1) // _DAY_NS
        firsts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
        parts = np.empty_like(equity)
        base_total, base = capital, equity[0]
        for a, b in zip(firsts, np.r_[firsts[1:], len(times)]):
            if a > 0:
                base_total, base = parts[a - 1].sum(), equity[a - 1]
            parts[a:b] = base_total * w * equity[a:b] / base
    total = parts.sum(axis=1)
    out = pd.DataFrame({"equity": total}, index=times)
    for key in _EXPOSURE_KEYS:
        if all(key in frame for frame in held):
            fractions = np.column_stack([frame[key].to_numpy(dtype=float) for frame in held])
            out[key] = (parts * fractions).sum(axis=1) / total
    return out


def _day_end(curve: pd.Series) -> pd.Series:
    """The last point of each UTC day (a point exactly at midnight closes the day before it)."""
    days = (pd.DatetimeIndex(curve.index).as_unit("ns").asi8 - 1) // _DAY_NS
    return curve.groupby(days).last()


def curve_metrics(curve: pd.Series, initial_capital: float) -> dict[str, float]:
    """Headline numbers of a real-clock equity curve: returns between the day-end samples of consecutive UTC days (a
    missing day is no return), Sharpe and volatility on 365 days, CAGR from elapsed real time, max drawdown over every
    point. A curve shorter than one day annualizes as if it were one day long, and the annualized growth is capped at
    ``exp(700)`` so it stays a finite float."""
    values = curve.to_numpy(dtype=float)
    returns = _daily_returns(curve).dropna()
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    index = pd.DatetimeIndex(curve.index)
    years = max((index[-1] - index[0]) / pd.Timedelta(days=365.25), 1.0 / 365.25)
    growth = values[-1] / float(initial_capital)
    cagr = float(np.expm1(min(np.log(growth) / years, 700.0))) if growth > 0 else -1.0
    return {
        "final_equity": float(values[-1]),
        "total_return": float(growth - 1.0),
        "cagr": cagr,
        "sharpe": float(returns.mean() / std * np.sqrt(365.0)) if std > 0 else 0.0,
        "volatility": float(std * np.sqrt(365.0)),
        "max_drawdown": float((values / np.maximum.accumulate(values) - 1.0).min()),
    }


def _on_window(marks: pd.DataFrame, start, end, capital: float) -> pd.Series:
    """A child's equity on the portfolio window ``[start, end]``, scaled to start at ``capital``: seeded at ``start``
    from its last mark at or before it and held to ``end`` from its last mark at or before that, so every series
    spans the same window. Empty when the child has no mark inside the window (older marks alone are no series)."""
    equity = marks["equity"]
    window = equity[(equity.index >= start) & (equity.index <= end)]
    if not len(window):
        return window
    before = equity[equity.index <= start]
    if len(before) and window.index[0] > start:
        window = pd.concat([pd.Series([before.iloc[-1]], index=pd.DatetimeIndex([start])), window])
    if window.index[-1] < end:
        window = pd.concat([window, pd.Series([window.iloc[-1]], index=pd.DatetimeIndex([end]))])
    return window * (capital / window.iloc[0])


def _window_metrics(window: pd.Series, capital: float) -> dict[str, float] | None:
    return curve_metrics(window, capital) if len(window) else None


def _daily_returns(curve: pd.Series) -> pd.Series:
    """Day-end returns over consecutive UTC days only: a missing day leaves NaN, never a two-day return."""
    ends = _day_end(curve)
    ends = ends.reindex(np.arange(ends.index.min(), ends.index.max() + 1)) if len(ends) else ends
    return ends.pct_change(fill_method=None)


def _set_statistics(portfolio, capital, specs, weights, marks, compare_marks, compare_offset=0) -> dict[str, Any]:
    start, end = portfolio.index[0], portfolio.index[-1]
    windows = [_on_window(m, start, end, capital) for m in marks]
    no_marks = "no marks in the portfolio window"
    stats: dict[str, Any] = {
        "window": {"start": start, "end": end},
        "portfolio": curve_metrics(portfolio, capital),
        "offsets": [{"offset": spec.offset, "weight": weight, "params": dict(spec.params),
                     "on_window": _window_metrics(window, capital), **({} if len(window) else {"note": no_marks})}
                    for spec, weight, window in zip(specs, weights, windows)],
        "compare": None, "vs_compare": None,
    }
    if compare_marks is not None:
        compare = _window_metrics(_on_window(compare_marks, start, end, capital), capital)
        stats["compare"] = {"offset": compare_offset, "on_window": compare, **({} if compare else {"note": no_marks})}
        stats["vs_compare"] = None if compare is None else {
            key: stats["portfolio"][key] - compare[key] for key in ("cagr", "sharpe", "max_drawdown", "volatility")}
    returns = pd.concat({str(spec.offset): _daily_returns(window) for spec, window in zip(specs, windows)},
                        axis=1).dropna()
    matrix = returns.corr()
    stats["correlation"] = {"names": list(matrix.columns), "matrix": matrix.to_numpy().tolist()}
    return stats


__all__ = ["OffsetSpec", "run_offset_set", "combine_children", "combine_offsets", "curve_metrics"]
