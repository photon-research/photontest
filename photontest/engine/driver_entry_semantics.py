from __future__ import annotations

from typing import Sequence

import numpy as np

from photontest.engine.driver_fill_math import (
    price_qualifies_limit,
    price_qualifies_stop,
    round_order_price,
    sanitize_limit_extra,
)


def entry_fill_class_priority(fill_class: str) -> int:
    if fill_class == "open":
        return 0
    if fill_class == "intraday":
        return 1
    if fill_class == "close":
        return 2
    return 99


def entry_time_allows_working_orders(entry_time_mode: str | None) -> bool:
    return entry_time_mode in {None, "intraday"}


def pending_entry_latency_blocked(
    *,
    volume_spill_enabled: bool,
    pending_unfilled_qty: float,
    was_pending_at_bar_start: bool,
    pending_age: int,
    fill_latency_bars: int,
) -> bool:
    if bool(volume_spill_enabled) and float(pending_unfilled_qty) != 0.0:
        return False
    if not bool(was_pending_at_bar_start):
        return True
    return int(pending_age) < int(fill_latency_bars)


def resolve_market_entry(
    *,
    entry_time_mode: str | None,
    open_price: float,
    close_price: float,
    price_on_market: str,
) -> tuple[float | None, str | None, str | None]:
    if entry_time_mode in {"intraday", "next_open"}:
        return float(open_price), "market", "open"
    if entry_time_mode in {"this_close", "next_close"}:
        return float(close_price), "market", "close"
    if price_on_market == "open":
        return float(open_price), "market", "open"
    return float(close_price), "market", "close"


def resolve_scheduled_order_price_anchor(
    *,
    entry_limit_price: float,
    entry_stop_price: float,
    order_bar_price: float,
    fallback_price: float,
    side: int,
    price_round_step_ge1: float,
    price_round_step_lt1: float,
) -> float:
    if np.isfinite(entry_limit_price):
        return round_order_price(
            float(entry_limit_price),
            side,
            "limit",
            price_round_step_ge1=price_round_step_ge1,
            price_round_step_lt1=price_round_step_lt1,
        )
    if np.isfinite(entry_stop_price):
        return round_order_price(
            float(entry_stop_price),
            side,
            "stop",
            price_round_step_ge1=price_round_step_ge1,
            price_round_step_lt1=price_round_step_lt1,
        )
    if np.isfinite(order_bar_price) and float(order_bar_price) > 0.0:
        return float(order_bar_price)
    return float(fallback_price)


def resolve_stop_limit_entry(  # noqa: PLR0913
    *,
    side: int,
    stop_price: float,
    limit_price: float,
    limit_extra: float,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    entry_time_mode: str | None,
    price_round_step_ge1: float,
    price_round_step_lt1: float,
) -> tuple[float | None, str | None, str | None]:
    entry_px: float | None = None
    entry_kind: str | None = None
    fill_class: str | None = None
    limit_extra_eff = sanitize_limit_extra(limit_extra)
    if np.isfinite(stop_price):
        stop_price = round_order_price(
            float(stop_price),
            side,
            "stop",
            price_round_step_ge1=price_round_step_ge1,
            price_round_step_lt1=price_round_step_lt1,
        )
    if np.isfinite(limit_price):
        limit_price = round_order_price(
            float(limit_price),
            side,
            "limit",
            price_round_step_ge1=price_round_step_ge1,
            price_round_step_lt1=price_round_step_lt1,
        )

    if np.isfinite(stop_price) and np.isfinite(limit_price):
        return _resolve_stop_limit_order(
            side, stop_price, limit_price, limit_extra_eff, open_price, high_price, low_price,
            close_price, entry_time_mode,
        )
    if entry_time_mode in {"this_close", "next_close"}:
        close_px = float(close_price)
        if np.isfinite(stop_price) and price_qualifies_stop(side, close_px, stop_price):
            return close_px, "stop", "close"
        if np.isfinite(limit_price) and price_qualifies_limit(side, close_px, limit_price):
            return close_px, "limit", "close"
        return None, None, None
    if entry_time_mode == "next_open":
        open_px = float(open_price)
        if np.isfinite(stop_price) and price_qualifies_stop(side, open_px, stop_price):
            return open_px, "stop", "open"
        if np.isfinite(limit_price) and price_qualifies_limit(side, open_px, limit_price):
            return open_px, "limit", "open"
        return None, None, None
    if np.isfinite(stop_price):
        if (
            side > 0
            and np.isfinite(high_price)
            and price_qualifies_stop(side, float(high_price), float(stop_price))
        ):
            if np.isfinite(open_price) and price_qualifies_stop(side, float(open_price), float(stop_price)):
                entry_px = float(open_price)
                fill_class = "open"
            else:
                entry_px = float(stop_price)
                fill_class = "intraday"
            entry_kind = "stop"
        elif (
            side < 0
            and np.isfinite(low_price)
            and price_qualifies_stop(side, float(low_price), float(stop_price))
        ):
            if np.isfinite(open_price) and price_qualifies_stop(side, float(open_price), float(stop_price)):
                entry_px = float(open_price)
                fill_class = "open"
            else:
                entry_px = float(stop_price)
                fill_class = "intraday"
            entry_kind = "stop"
    if entry_px is None and np.isfinite(limit_price):
        if side > 0:
            limit_touch_price = float(limit_price - limit_extra_eff)
            if np.isfinite(open_price) and price_qualifies_limit(side, float(open_price), float(limit_price)):
                entry_px = float(open_price)
                entry_kind = "limit"
                fill_class = "open"
            elif np.isfinite(low_price) and price_qualifies_limit(side, float(low_price), limit_touch_price):
                entry_px = float(limit_price)
                entry_kind = "limit"
                fill_class = "intraday"
        elif side < 0:
            limit_touch_price = float(limit_price + limit_extra_eff)
            if np.isfinite(open_price) and price_qualifies_limit(side, float(open_price), float(limit_price)):
                entry_px = float(open_price)
                entry_kind = "limit"
                fill_class = "open"
            elif np.isfinite(high_price) and price_qualifies_limit(side, float(high_price), limit_touch_price):
                entry_px = float(limit_price)
                entry_kind = "limit"
                fill_class = "intraday"
    return entry_px, entry_kind, fill_class


def _resolve_stop_limit_order(  # noqa: PLR0913
    side: int,
    stop_price: float,
    limit_price: float,
    limit_extra: float,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    entry_time_mode: str | None,
) -> tuple[float | None, str | None, str | None]:
    """A stop-limit entry (native RealTest, engine batch cases sl_*): the stop
    triggers it, then it fills only within the limit. Triggered at the open: the open if
    within the limit (sl_long_open_between), else the limit when the bar reaches it later
    (sl_long_stop_below_open 99.5, sl_long_gap_then_limit 101), else no fill
    (sl_long_gap_above_limit). Triggered inside the bar: the stop price when it is within
    the limit (sl_long_classic 100.5); a limit beyond the stop would need the bar's path
    after the trigger, which native skips as ambiguous timing (sl_long_limit_below_stop).
    A single-price entry (open or close only) fills at that price when both legs accept it."""
    if entry_time_mode in {"this_close", "next_close", "next_open"}:
        at_close = entry_time_mode != "next_open"
        px = float(close_price) if at_close else float(open_price)
        if price_qualifies_stop(side, px, stop_price) and price_qualifies_limit(side, px, limit_price):
            return px, "stop", "close" if at_close else "open"
        return None, None, None
    if not np.isfinite(open_price):
        return None, None, None
    if price_qualifies_stop(side, float(open_price), stop_price):
        if price_qualifies_limit(side, float(open_price), limit_price):
            return float(open_price), "stop", "open"
        touch_px = float(low_price) if side > 0 else float(high_price)
        touch_limit = limit_price - limit_extra if side > 0 else limit_price + limit_extra
        if np.isfinite(touch_px) and price_qualifies_limit(side, touch_px, touch_limit):
            return float(limit_price), "limit", "intraday"
        return None, None, None
    trigger_px = float(high_price) if side > 0 else float(low_price)
    within_limit = stop_price <= limit_price if side > 0 else stop_price >= limit_price
    if np.isfinite(trigger_px) and price_qualifies_stop(side, trigger_px, stop_price) and within_limit:
        return float(stop_price), "stop", "intraday"
    return None, None, None


def runtime_trace_date_key(
    bar_index: int, runtime_bar_date_keys: Sequence[str]
) -> str | None:
    if 0 <= int(bar_index) < len(runtime_bar_date_keys):
        return runtime_bar_date_keys[int(bar_index)]
    return None


def entry_signal_source_bar_index(
    strategy_index: int,
    bar_index: int,
    entry_times: Sequence[str | None],
    use_prev_bar_for_entries: bool,
) -> int | None:
    entry_time_mode = (
        entry_times[int(strategy_index)]
        if 0 <= int(strategy_index) < len(entry_times)
        else None
    )
    shifted = (
        bool(use_prev_bar_for_entries)
        if entry_time_mode is None
        else entry_time_mode != "this_close"
    )
    source_bar = int(bar_index) - 1 if shifted else int(bar_index)
    return source_bar if source_bar >= 0 else None


def entry_signal_source_date_key(
    strategy_index: int,
    bar_index: int,
    entry_times: Sequence[str | None],
    use_prev_bar_for_entries: bool,
    runtime_bar_date_keys: Sequence[str],
) -> str | None:
    source_bar = entry_signal_source_bar_index(
        strategy_index=int(strategy_index),
        bar_index=int(bar_index),
        entry_times=entry_times,
        use_prev_bar_for_entries=bool(use_prev_bar_for_entries),
    )
    if source_bar is None:
        return None
    return runtime_trace_date_key(int(source_bar), runtime_bar_date_keys)


def shifted_source_universe_allows(
    strategy_index: int,
    symbol_index: int,
    bar_index: int,
    is_in_universe: np.ndarray,
    entry_times: Sequence[str | None],
    use_prev_bar_for_entries: bool,
) -> bool:
    bars, symbols = is_in_universe.shape
    if not (0 <= int(bar_index) < int(bars) and 0 <= int(symbol_index) < int(symbols)):
        return False
    if bool(is_in_universe[int(bar_index), int(symbol_index)]):
        return True
    source_bar = entry_signal_source_bar_index(
        strategy_index=int(strategy_index),
        bar_index=int(bar_index),
        entry_times=entry_times,
        use_prev_bar_for_entries=bool(use_prev_bar_for_entries),
    )
    if source_bar is None or int(source_bar) == int(bar_index):
        return False
    if not (0 <= int(source_bar) < int(bars)):
        return False
    return bool(is_in_universe[int(source_bar), int(symbol_index)])
