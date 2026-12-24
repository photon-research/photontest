"""Economic sample slicing for research result dictionaries.

An equity-only slice is not a valid research sample: trade statistics and
exposure can otherwise retain warm-up observations.  This module keeps the
small public result dictionary shape while applying one explicit attribution
rule to every WFO/CV caller.
"""
from __future__ import annotations

from numbers import Integral
from typing import Any


BAR_ALIGNED_RESULT_KEYS = frozenset(
    {
        "equity_curve",
        "equity_curve_alloc",
        "equity_curve_alloc_net",
        "equity_curve_percent",
        "portfolio_equity_curve",
        "position_history",
        "gross_exposure_frac",
        "net_exposure_frac",
        "long_exposure_frac",
        "short_exposure_frac",
        "bar_dates",
        "dates",
        "session_labels",
    }
)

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

    sliced = dict(result)
    for key in BAR_ALIGNED_RESULT_KEYS:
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
    if lo > 0 and result.get("equity_curve_percent") is not None:
        sliced["percent_start"] = result["equity_curve_percent"][lo - 1]
    sliced["sample_returns_from_initial_capital"] = True
    sliced["source_bar_offset"] = int(result.get("source_bar_offset") or 0) + lo
    sliced["sample_bar_range"] = [lo, hi]
    sliced["sample_trade_attribution"] = "exit_in_window"
    sliced.pop("account_summary", None)
    temporal = sliced.get("temporal_contract")
    if isinstance(temporal, dict):
        temporal = dict(temporal)
        temporal["bar_count"] = len(sample_equity)
        sliced["temporal_contract"] = temporal
    return sliced


__all__ = ["BAR_ALIGNED_RESULT_KEYS", "slice_economic_result"]
