# SPDX-License-Identifier: MIT
"""Backtest a table of portfolio weights on the normal Photon target-mode engine."""
from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

#: Engine option keys that ``costs`` may set (see ``photontest/engine/options.py``).
COST_KEYS = frozenset({
    "slippage_bps", "fee_bps", "fee_model", "entry_fee_rate", "exit_fee_rate",
    "commission_fixed", "commission_rate", "open_slip_bps", "close_slip_bps",
    "slippage_model", "slippage_model_coef", "impact_model", "impact_model_coef",
})

_WEIGHT_FIELD = "target_weight"
# Fractional quantity step for fractional_shares=True (fine enough for crypto).
_FRACTIONAL_LOT = 1e-8


def backtest_weights(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    costs: float | Mapping[str, Any] = 0.0,
    initial_capital: float = 100_000.0,
    fractional_shares: bool = True,
) -> dict[str, Any]:
    """Run a backtest that holds the given portfolio weights.

    Timing (fixed, no option): the ``weights`` row dated ``t`` is the target
    decided after the close of ``t``. Shares are sized from the close of ``t``
    and filled at the open of the next bar (``t+1``), the engine's normal
    target-mode ``next_open`` rule. A weight change at ``t`` therefore moves P&L
    only from ``t+1`` on. With close-only ``prices`` the open equals the close, so
    the fill is at the close of ``t+1``.

    Args:
        weights: dates x symbols, a signed fraction of account equity per symbol
            (0.25 = 25% long, -0.1 = 10% short). Every date must be a price date.
            A missing date or a NaN cell keeps the current position; a symbol
            missing from the columns is never held.
        prices: either dates x symbols closes, or a PhotonTest OHLCV frame with a
            ``(date, symbol)`` MultiIndex and columns ``O, H, L, C`` (``V`` optional).
        costs: a number is bps per side, charged in the fill price
            (``slippage_bps``); a dict sets engine cost options directly, for
            example ``{"fee_model": "commission", "commission_fixed": 1.0}``.
        initial_capital: starting account equity.
        fractional_shares: trade fractional quantities; False rounds to whole shares.

    Buys are limited by cash at the fill (no leverage), as in every target-mode
    run. Returns the engine's normal result dict (``photontest.summary`` reads it).
    """
    if isinstance(costs, Mapping):
        unknown = sorted(set(costs) - COST_KEYS)
        if unknown:
            raise ValueError(f"unknown cost option(s) {unknown}; allowed: {sorted(COST_KEYS)}")
        options: dict[str, Any] = dict(costs)
    else:
        options = {"slippage_bps": float(costs)}
    if fractional_shares:
        options["qty_lot_size"] = _FRACTIONAL_LOT

    if isinstance(prices.index, pd.MultiIndex):
        frame = prices.reorder_levels(["date", "symbol"]).copy()
    else:
        closes = prices.copy()
        closes.index.name = "date"
        closes.columns.name = "symbol"
        frame = closes.stack(future_stack=True).dropna().rename("C").to_frame()
        for field in ("O", "H", "L"):
            frame[field] = frame["C"]
    if _WEIGHT_FIELD in frame.columns:
        raise ValueError(f"prices may not contain a {_WEIGHT_FIELD!r} column")
    dates = frame.index.get_level_values("date").unique()
    symbols = frame.index.get_level_values("symbol").unique()
    if isinstance(dates, pd.DatetimeIndex):
        # Python dates and date strings name the same bars as the price timestamps.
        weights = weights.set_axis(pd.to_datetime(weights.index), axis=0)

    # Checked with the labels the reindex below uses: a label that only looks like a price
    # label (the number 1 for symbol "1") would become an all-zero row or column.
    extra_symbols = [str(s) for s in weights.columns[~weights.columns.isin(symbols)]]
    if extra_symbols:
        raise ValueError(f"weights name symbols without prices: {sorted(extra_symbols)}")
    extra_dates = weights.index[~weights.index.isin(dates)]
    if len(extra_dates):
        raise ValueError(f"weights dates without a price bar: {list(extra_dates[:5])}")
    held = weights.reindex(columns=symbols, fill_value=0.0).reindex(dates)
    held.index.name, held.columns.name = "date", "symbol"
    frame[_WEIGHT_FIELD] = held.stack(future_stack=True).reindex(frame.index)

    from .advanced_strategy import AdvancedStrategy
    from .engine_advanced_fast import run_backtest_advanced_fast
    from .shared_cache import SharedDataCache

    strategy = AdvancedStrategy(
        name="weights",
        side="long",  # target mode takes the side from the signed target
        position_mode="target",
        entry_setup="",
        exit_rule="",
        quantity_expr=_WEIGHT_FIELD,
        qty_type="weight",
        quantity=1.0,
        entry_time="next_open",
        exit_time="next_open",
    )
    # float64 keeps the weights exact (the default cache stores float32).
    cache = SharedDataCache.from_df(frame.sort_index(), dtype="float64")
    return run_backtest_advanced_fast(
        strategy, cache, initial_capital=float(initial_capital), options=options
    )
