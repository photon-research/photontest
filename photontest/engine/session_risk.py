"""Session risk options of the backtest engine, shared by both cores.

``flatten_bars_before_close: k`` (int, k >= 1): the last k timestamp slots of each session are the window. From the
slot before it (the cutoff) no entry fills and the working entry orders are cancelled; at the open of every window
bar each held position takes a full-size market exit (a normal open exit, not the maintenance queue). Slots come
from the declared session calendar by timestamp (a missing bar never moves them); crypto without a calendar needs a
declared ``session_boundary_time``, read in UTC (as the live side reads it).

``daily_loss_limit: X`` (0 < X < 1): the reference is the account equity at the prior session's last close (the
starting capital on the first session, before its fees), moved by deposits and withdrawals. From a close with the
account equity at or below reference x (1 - X), no entry fills for the rest of that session and the working entry
orders are cancelled. Backtest only: live strips it (the live day loss limit is the live authority), and a seeded
book (``seed``) refuses it. A crypto session without a calendar is the flatten one: the UTC day from
``session_boundary_time`` (00:00 when undeclared). On a daily clock every bar is its own session, so the limit does
nothing (warned once).

``flatten_exit`` (``"next_open"``, the default, or ``"session_close"``; Rust core only): with ``"session_close"`` the
window takes no market exits. Instead, at the close of the cutoff bar (the decision bar, which ends k bars before the
close) every held position gets a session_close exit by the session_close route of that bar: a bar that ends before
close - 11:30 sells at the session close (live: a MOC), a later one at the next bar's open (live: a market order).
A decision bar that ends at or after close - 3:00 is refused (``check_flatten_close_routes``): its route would hold
the exit to the next session's open. Once the closing exit is pending, rule exits no longer act on that position.
An exit routed to an open is due at the symbol's first open, also on the next session when the symbol has no later
bar that day, whatever the strategy's exit time. ``exit_volume_participation`` is refused beside it: the per-bar cap
would leave part of the closing exit open overnight.

Trackers are exempt from both.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping
import warnings

import numpy as np
import pandas as pd

OPEN, CUTOFF, WINDOW = 0, 1, 2
_CRYPTO_MARKETS = {"crypto", "um", "cm", "spot"}  # timeframe.BARS_PER_SESSION's crypto names


@lru_cache(maxsize=1)
def _warn_daily_clock() -> None:
    """Once per process: pandas resets Python's own once-per-place memory inside every run."""
    warnings.warn("daily_loss_limit does nothing on a daily clock: each bar is its own session, so no later entry of "
                  "the session is left to stop", UserWarning, stacklevel=3)


def check_session_risk(options: Mapping[str, Any], *, intraday: bool, target: bool, session_close: bool) -> None:
    """Refuse the forms neither core runs (the same messages on both)."""
    flatten = options.get("flatten_bars_before_close")
    loss = options.get("daily_loss_limit")
    if target and (flatten or loss):
        name = "flatten_bars_before_close" if flatten else "daily_loss_limit"
        raise ValueError(f"{name} is not supported in target mode")
    if loss and options.get("seed") is not None:
        raise ValueError("daily_loss_limit cannot run on a seeded book (the seed carries no session reference equity "
                         "or loss latch)")
    if loss and not intraday:
        _warn_daily_clock()
    if not flatten:
        return
    if not intraday:
        raise ValueError("flatten_bars_before_close needs an intraday clock (a daily clock has no slots to flatten in)")
    if session_close:
        raise ValueError("flatten_bars_before_close cannot be combined with session_close exits (the closing "
                         "auction exit and the market exit would both sell the position)")
    if options.get("flatten_exit") == "session_close" and float(options.get("exit_volume_participation") or 0.0) > 0.0:
        raise ValueError("flatten_exit 'session_close' cannot be combined with exit_volume_participation (the per-bar "
                         "cap would leave part of the closing exit open overnight)")


def exits_at_an_open(strategy: Any, exit_time: Any, options: Mapping[str, Any]) -> bool:
    """Whether a strategy whose other fills are all at a close can still exit at a bar's open: flatten_bars_before_close
    sells at the window bars' opens (trackers exempt), and an intraday session_close exit decided late fills at the
    next open (orders_mode.session_close_ranges). The Slippage look-ahead check of both compilers reads it."""
    if options.get("flatten_bars_before_close") and not getattr(strategy, "is_tracker", False):
        return True
    if exit_time != "session_close":
        return False
    from photontest.timeframe import make_timeframe_config

    bars = options.get("bars_per_session")
    return make_timeframe_config(timeframe=str(options.get("timeframe", "1d") or "1d"),
                                 market=str(options.get("market", "equity") or "equity"),
                                 bars_per_session=None if bars is None else int(bars)).is_intraday


def _crypto_bar_starts(dates: pd.DatetimeIndex, options: Mapping[str, Any]) -> pd.DatetimeIndex:
    """Each bar's start in UTC (naive stamps are UTC): the time that places a crypto bar in its session."""
    from photontest.bar_context import _edge_label, _intraday_minutes

    minutes = _intraday_minutes(options.get("timeframe"))
    dates = dates if dates.tz is None else dates.tz_convert("UTC")
    ended = _edge_label(options.get("bar_label")) == "end" and minutes
    return dates - pd.Timedelta(minutes=minutes) if ended else dates


def flatten_rows(dates: Any, options: Mapping[str, Any]) -> np.ndarray | None:
    """Per row: OPEN, CUTOFF (from the cutoff slot on: no entry fills, working entry orders cancelled) or WINDOW
    (also every held position exits at this bar's open). None when the option is off."""
    k = options.get("flatten_bars_before_close")
    if not k:
        return None
    from photontest.bar_context import _intraday_minutes, build_bar_context_vectors, parse_session_boundary_minutes

    dates = pd.DatetimeIndex(dates)
    timeframe = options.get("timeframe")
    minutes = _intraday_minutes(timeframe)
    calendar = options.get("calendar") or None
    if calendar:
        left = np.asarray(build_bar_context_vectors(
            dates, options.get("session_boundary_time"), timeframe=timeframe, calendar=calendar,
            bar_label=options.get("bar_label"))["BarsLeft"], dtype=np.float64)
        if np.isnan(left).any():
            raise ValueError("flatten_bars_before_close needs bar_label 'start' or 'end' to place each bar in its "
                             "session")
    elif str(options.get("market") or "").lower() in _CRYPTO_MARKETS and options.get("session_boundary_time") \
            and minutes and 1440 % minutes == 0:
        boundary = parse_session_boundary_minutes(options.get("session_boundary_time"))
        starts = _crypto_bar_starts(dates, options)
        minute = starts.hour.to_numpy() * 60 + starts.minute.to_numpy()
        left = (1440 // minutes - 1 - ((minute - boundary) % 1440) // minutes).astype(np.float64)
    else:
        raise ValueError("flatten_bars_before_close needs a session calendar (calendar=...), or on crypto a "
                         "declared session_boundary_time")
    return np.where(left < k, WINDOW, np.where(left <= k, CUTOFF, OPEN)).astype(np.int8)


def check_flatten_close_routes(rows: np.ndarray | None, routes: np.ndarray, dates: Any, k: int) -> None:
    """flatten_exit "session_close": refuse a run whose decision bar (a CUTOFF row) has the session_close route that
    holds the exit to the next session's open (route 2: the bar ends at or after close - 3:00), on any session of
    the run, full or half day."""
    if rows is None:
        return
    late = np.flatnonzero((rows[:len(routes)] == CUTOFF) & (np.asarray(routes) == 2))
    if len(late):
        bar = pd.DatetimeIndex(dates)[late[0]]
        raise ValueError(f"flatten_exit 'session_close' with flatten_bars_before_close {k}: the decision bar {bar} "
                         "does not end before close - 3:00, so its closing exit would wait for the next session's "
                         "open; choose a larger flatten_bars_before_close")


def loss_limit_sessions(dates: Any, options: Mapping[str, Any]) -> np.ndarray | None:
    """Each row's session id for ``daily_loss_limit``; None when the option is off or the clock is daily."""
    from photontest.bar_context import _intraday_minutes, engine_session_ids

    if not options.get("daily_loss_limit") or not _intraday_minutes(options.get("timeframe")):
        return None
    dates, calendar = pd.DatetimeIndex(dates), options.get("calendar") or None
    if not calendar and str(options.get("market") or "").lower() in _CRYPTO_MARKETS:
        dates = _crypto_bar_starts(dates, options)
    return np.asarray(engine_session_ids(dates, options.get("session_boundary_time"), calendar=calendar,
                                         timeframe=options.get("timeframe"), bar_label=options.get("bar_label")),
                      dtype=np.int64)
