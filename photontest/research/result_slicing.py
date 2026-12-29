"""A date window of a result: its bars, the money before its first bar, and its trades.

The one place that cuts a window. Walk-forward, cross-validation and PhotonDesk's fixed-parameter walk-forward cut
result rows with ``slice_economic_result`` and chain windows with ``join_windows``; PhotonDesk's Compare reads a script
row's numbers through ``window_accounting``.
"""
from __future__ import annotations

from numbers import Integral
from typing import Any, Iterable

import pandas as pd


_TRADE_ENTRY_KEYS = ("entry_bar_idx", "entry_date_idx", "entry_date")
_TRADE_EXIT_KEYS = ("exit_bar_idx", "exit_date_idx", "exit_date")
_ORDER_BAR_KEYS = (
    "bar_index",
    "bar",
    "date_idx",
    "created_bar_index",
    "fill_bar_index",
)


def _integer_index(record: dict[str, Any], keys: tuple[str, ...], *, kind: str) -> int:
    for key in keys:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if isinstance(value, Integral) and not isinstance(value, bool):
            return int(value)
        raise ValueError(f"{kind} {key} must be an integer bar index, got {value!r}")
    raise ValueError(f"{kind} has no bar index ({', '.join(keys)})")


def _shift_integer_fields(record: dict[str, Any], keys: tuple[str, ...], offset: int) -> None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, Integral) and not isinstance(value, bool):
            record[key] = int(value) - int(offset)


def window_accounting(row: dict[str, Any], dates: list, start: int, stop: int) -> dict[str, Any]:
    """A script row's own accounting for bars ``[start, stop)`` of ``dates``, as the metrics read it."""
    profit = list(row["realtest_period_profit"])
    first = row.get("realtest_first_entry_date")
    if first is not None and len(str(dates[0])) <= 10:
        first = str(first)[:10]  # stored daily bars are dates; the entry may keep its time and zone
    if first is not None and start > 0 and pd.Timestamp(first) < pd.Timestamp(dates[start]):
        # Held when the window opens: it compounds from the opening-capital bar before it.
        first = dates[start - 1]
    # A run that does not compound measures every window on the same start; its drawdown falls from what it had by then.
    prior, grows = float(sum(profit[:start])), row["realtest_compounded"]
    return {
        "realtest_start_equity": float(row["realtest_start_equity"]) + (prior if grows else 0.0),
        "realtest_prior_profit": 0.0 if grows else prior,
        "realtest_first_entry_date": first,
        **{key: list(row[key])[start:stop] for key in
           ("realtest_period_profit", "realtest_period_allocation", "realtest_session_high") if key in row},
    }


def window_percent_start(row: dict[str, Any], start: int) -> float:
    """What the percentages of a window from bar ``start`` are measured on: the percent curve just before it. A script
    that does not compound measures every window on the same start."""
    if start == 0 or row.get("realtest_compounded") is False:
        return row["percent_start"]
    opening = row["equity_curve_percent"][start - 1]
    return float("nan") if opening is None else float(opening)


def join_windows(windows: Iterable[tuple[list, list, float]], opening: float) -> tuple[list, list]:
    """Chain ``(dates, equity, opening equity)`` windows into one curve from ``opening``: each window grows from the
    level the last one ended on, its first day included. A window that opened with no money is left out."""
    all_dates: list = []
    curve: list = []
    for dates, equity, start in windows:
        if start:
            level = curve[-1] if curve else opening
            curve.extend(level * (value / start) for value in equity)
            all_dates.extend(dates)
    return all_dates, curve


def slice_economic_result(
    result: dict[str, Any],
    *,
    start: int,
    stop: int,
) -> dict[str, Any]:
    """Return the half-open ``[start, stop)`` economic sample.

    Bar-aligned series are sliced together. Closed trades are attributed by
    realization (their exit bar): a position opened during warm-up and closed
    in the sample is included, while a warm-up-only trade is excluded. Bar
    indices retained in trades/orders are rebased to the sample. This makes a
    boundary-spanning trade's entry negative, which correctly lets exposure
    fallbacks clamp it to the first sample bar while preserving its full holding
    duration and realized PnL.

    So trade-based metrics of the sample (ProfitFactor, PctWins, Expectancy, ...) count the
    boundary trade's FULL PnL, including the part earned during warm-up, while the equity-based
    metrics count only the sample bars (RES-08). Prefer equity-based objectives for OOS windows.
    """
    equity = list(result.get("equity_curve") or [])
    n_bars = len(equity)
    lo = int(start)
    hi = int(stop)
    if lo < 0 or hi < lo or hi > n_bars:
        raise ValueError(f"invalid result slice [{lo}, {hi}) for {n_bars} bars")
    if lo == hi:
        raise ValueError("economic result slice cannot be empty")

    from photontest.engine.run import _BAR_ALIGNED_RESULT_KEYS

    sliced = dict(result)
    for key in (*_BAR_ALIGNED_RESULT_KEYS, "account_interest_curve", "bar_dates", "dates", "session_labels"):
        values = result.get(key)
        if values is None:
            continue
        if not isinstance(values, (list, tuple)):
            try:
                values = list(values)
            except TypeError:
                continue
        if len(values) == n_bars:
            sliced[key] = list(values[lo:hi])

    nested_portfolio = result.get("portfolio")
    if isinstance(nested_portfolio, dict):
        nested = dict(nested_portfolio)
        nested_curve = nested.get("equity_curve")
        if isinstance(nested_curve, (list, tuple)) and len(nested_curve) == n_bars:
            nested["equity_curve"] = list(nested_curve[lo:hi])
        sliced["portfolio"] = nested

    trades: list[dict[str, Any]] = []
    for raw_trade in result.get("trades") or []:
        trade = dict(raw_trade)
        exit_index = _integer_index(trade, _TRADE_EXIT_KEYS, kind="trade")
        if not (lo <= exit_index < hi):
            continue
        _integer_index(trade, _TRADE_ENTRY_KEYS, kind="trade")
        _shift_integer_fields(trade, _TRADE_ENTRY_KEYS + _TRADE_EXIT_KEYS, lo)
        trades.append(trade)
    sliced["trades"] = trades

    orders: list[dict[str, Any]] = []
    for raw_order in result.get("order_history") or []:
        order = dict(raw_order)
        bar_index = _integer_index(order, _ORDER_BAR_KEYS, kind="order")
        if not (lo <= bar_index < hi):
            continue
        _shift_integer_fields(order, _ORDER_BAR_KEYS, lo)
        orders.append(order)
    sliced["order_history"] = orders

    if result.get("futures_rolls") and len(result.get("bar_dates") or ()) == n_bars:
        first, last = (str(result["bar_dates"][bar])[:10] for bar in (lo, hi - 1))
        sliced["futures_rolls"] = [roll for roll in result["futures_rolls"] if first <= roll["date"] <= last]

    sample_equity = list(sliced.get("equity_curve") or [])
    if lo > 0:
        opening_capital = equity[lo - 1]
    else:
        opening_capital = result.get("initial_capital")
        if opening_capital is None:
            raise ValueError(
                "economic result slice starting at zero requires declared initial_capital"
            )
    sliced["initial_capital"] = opening_capital
    sliced["final_equity"] = sample_equity[-1]
    if result.get("equity_curve_percent") is not None:
        sliced["percent_start"] = window_percent_start(result, lo)
    if result.get("realtest_period_profit") is not None:
        sliced.update(window_accounting(result, result["bar_dates"], lo, hi))
    sliced["sample_returns_from_initial_capital"] = True
    sliced["source_bar_offset"] = int(result.get("source_bar_offset") or 0) + lo
    sliced["sample_bar_range"] = [lo, hi]
    sliced["sample_trade_attribution"] = "exit_in_window"
    for key in ("account_summary", "idle_cash_interest", "idle_cash_sharpe", "after_tax"):
        sliced.pop(key, None)  # numbers of the whole run
    temporal = sliced.get("temporal_contract")
    if isinstance(temporal, dict):
        temporal = dict(temporal)
        temporal["bar_count"] = len(sample_equity)
        sliced["temporal_contract"] = temporal
    return sliced


__all__ = ["join_windows", "slice_economic_result", "window_accounting", "window_percent_start"]
