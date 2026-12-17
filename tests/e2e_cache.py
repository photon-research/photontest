"""Helpers to cache identical E2E backtest runs within a pytest module.

The goal is to avoid re-running expensive backtests for neighboring assertions
that inspect the same strategy/data/options combination.
"""
from __future__ import annotations

from typing import Any, Callable, Hashable

import pandas as pd


def _freeze(value: Any) -> Hashable:
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze(v) for v in value))
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return repr(value)


def _strategy_identity(strategy: Any) -> Hashable:
    if isinstance(strategy, (list, tuple)):
        return tuple(_strategy_identity(item) for item in strategy)

    identity: dict[str, Any] = {
        "class": f"{strategy.__class__.__module__}.{strategy.__class__.__name__}",
    }
    for attr in (
        "name",
        "side",
        "entry_setup",
        "exit_rule",
        "setup_score",
        "max_positions",
        "quantity",
        "qty_type",
        "entry_limit",
        "entry_stop",
        "exit_limit",
        "exit_stop",
        "timeframe",
    ):
        if hasattr(strategy, attr):
            identity[attr] = getattr(strategy, attr)

    if len(identity) == 1 and hasattr(strategy, "__dict__"):
        state = {
            key: value
            for key, value in vars(strategy).items()
            if isinstance(value, (str, int, float, bool, type(None), tuple))
        }
        if state:
            identity["state"] = tuple(sorted(state.items()))

    return _freeze(identity)


def _dataframe_identity(df: pd.DataFrame) -> Hashable:
    if df.empty:
        bounds = (None, None)
    else:
        bounds = (str(df.index[0]), str(df.index[-1]))
    return (id(df), df.shape, tuple(df.index.names), bounds)


def cached_backtest_result(
    cache: dict[Hashable, Any],
    *,
    strategy: Any,
    df: pd.DataFrame,
    options: dict[str, Any] | None,
    runner: Callable[[], Any],
) -> Any:
    """Return a cached result for an identical strategy/data/options run."""
    key = (
        _strategy_identity(strategy),
        _dataframe_identity(df),
        _freeze(options or {}),
    )
    if key not in cache:
        cache[key] = runner()
    return cache[key]