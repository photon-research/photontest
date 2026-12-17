"""Diagnostic reproduction of measured native future market prices (saved comparison runner only).

This is deliberately absent from public option registries. The context-local
scope is entered only by the saved native comparison runner, never a public run.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Mapping

import numpy as np
import pandas as pd

_OPTION = 'rt_compare_native_lookahead'
_NATIVE_COMPARISON = ContextVar('native_comparison', default=False)


@contextmanager
def _native_comparison_scope():
    """Authorize the comparison runner's private option for this call context."""
    token = _NATIVE_COMPARISON.set(True)
    try:
        yield
    finally:
        _NATIVE_COMPARISON.reset(token)


def _validate_comparison_option(options: Mapping[str, Any]) -> None:
    if _OPTION not in options:
        return
    if not _NATIVE_COMPARISON.get():
        raise ValueError(f'{_OPTION} is accepted only by the native comparison runner')
    if not isinstance(options[_OPTION], bool):
        raise ValueError(f'{_OPTION} must be a boolean')
    core = str(options.get('core', '')).strip().lower()
    if options[_OPTION] and core in {'rust', 'rust_only'}:
        raise ValueError(f"{_OPTION} does not support core={core!r}; use core='python'")


def _comparison_prices(portfolio, options):
    """Return strategy flags and raw execution references, never valuation prices.

    .30b control o_native_lookahead establishes last available source open at or
    before 22:00 on each source-start date, including missing-hour and terminal
    truncation. Other clock/session semantics are intentionally not reproduced.
    """
    _validate_comparison_option(options)
    if not options.get(_OPTION, False):
        return np.zeros(0, dtype=np.bool_), np.zeros((0, 0), dtype=np.float64)
    source_tf = (portfolio.execution_source_timeframe or options.get('timeframe'))
    if str(source_tf).lower() not in {'1h', 'hourly', '60m'}:
        raise ValueError(f'{_OPTION} requires 1h source bars')
    starts = portfolio.execution_bar_starts
    if starts is None:
        starts = pd.DatetimeIndex(portfolio.bar_dates)
        if str(options.get('bar_label', 'end')).lower() in {'end', 'close'}:
            starts = starts - pd.Timedelta(hours=1)
    starts = pd.DatetimeIndex(starts)
    opens = portfolio.matrices['O']
    if len(starts) != opens.shape[0] or not starts.is_monotonic_increasing:
        raise ValueError(f'{_OPTION} requires source starts aligned to the price grid')
    plans = getattr(portfolio, 'strategy_clock_plans', None)
    flags = []
    for si, (st, authored) in enumerate(zip(portfolio.strategies, portfolio.strategy_objs)):
        plan = plans[si] if plans is not None else None
        # A compiled bar_size 'daily' is the test grid (an unset clock). The resolved
        # clock, or explicit decision_timeframe, distinguishes real Daily from 1h.
        timeframe = (plan.bar_size if plan is not None else
                     getattr(authored, 'decision_timeframe', None))
        if timeframe is None:
            timeframe = source_tf if str(st.bar_size).lower() == 'daily' else st.bar_size
        flags.append(str(timeframe).lower() in {'daily', '1d'}
                     and not (getattr(authored, 'session', None) or options.get('session')))
    flags = np.asarray(flags, dtype=np.bool_)
    if len(flags) != len(portfolio.strategies):
        raise ValueError(f'{_OPTION} requires authored strategy session metadata')
    prices = np.full(opens.shape, np.nan, dtype=np.float64)
    days = starts.normalize()
    boundaries = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(starts)]
    within_cutoff = (starts.hour * 60 + starts.minute) <= 22 * 60
    for first, end in zip(boundaries[:-1], boundaries[1:]):
        candidates = np.flatnonzero(within_cutoff[first:end]) + first
        if not len(candidates):
            continue
        values = np.asarray(opens[candidates], dtype=np.float64)
        valid = np.isfinite(values) & (values > 0)
        has_price = valid.any(axis=0)
        last = len(candidates) - 1 - valid[::-1].argmax(axis=0)
        reference = values[last, np.arange(opens.shape[1])]
        reference[~has_price] = np.nan
        prices[first:end] = reference
    return flags, prices
