# SPDX-License-Identifier: MIT
"""The first library methods: combiners (``weighted_sum``, ``priority``), node overlays (``vol_target``,
``drawdown_brake``) and event overlays (``hedge``, ``interval_cap``). Each is a pure function on DataFrames."""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from photontest.tree._book import Part, weighted_sum

#: Trading days per year, to annualize a daily volatility.
YEAR = 252


def _priority(children: list[pd.DataFrame], weights: list[float], budget: float) -> pd.DataFrame:
    remaining = np.full(len(children[0]), float(budget))
    total = np.zeros(children[0].shape)
    for frame, weight in zip(children, weights):
        tier = frame.to_numpy(dtype=float) * weight
        gross = np.abs(tier).sum(axis=1)
        scale = np.ones_like(gross)
        used = gross > 0
        scale[used] = np.minimum(1.0, remaining[used] / gross[used])
        total += tier * scale[:, None]
        remaining = np.maximum(remaining - scale * gross, 0.0)
    return pd.DataFrame(total, index=children[0].index, columns=children[0].columns)


def priority(budget: float) -> Part:
    """Combiner: children in order are tiers sharing a gross ``budget``.

    Each child frame is first multiplied by its weight. Per row, tier i's gross g_i is the sum of its absolute
    weights; its scale is min(1, remaining / g_i) (1 when g_i = 0), applied to the whole tier; remaining drops by
    the scaled gross. The result is the sum of the scaled tiers (opposite signs net)."""
    return Part(fn=_priority, params=(("budget", float(budget)),), name="priority")


def _vol_target(weights: pd.DataFrame, returns: pd.Series, bars: Any, target: float, lookback: int,
                max_scale: float = 1.0) -> pd.DataFrame:
    vol = returns.rolling(int(lookback), min_periods=int(lookback)).std() * math.sqrt(YEAR)
    scale = (float(target) / vol).clip(upper=float(max_scale))
    return weights.mul(scale, axis=0)


def vol_target(target: float, lookback: int, max_scale: float = 1.0) -> Part:
    """Node overlay: scale = target / realized volatility of the node's model returns over ``lookback`` rows
    (sample standard deviation, annualized by sqrt(252)), at most ``max_scale``."""
    return Part(fn=_vol_target, params=(("lookback", int(lookback)), ("max_scale", float(max_scale)),
                                        ("target", float(target))),
                warmup=lambda lookback: int(lookback), name="vol_target")


def _brake(drawdown: pd.Series, weights: pd.DataFrame, limit: float, floor: float) -> pd.DataFrame:
    scale = 1.0 - (1.0 - float(floor)) * (drawdown / float(limit)).clip(lower=0.0, upper=1.0)
    return weights.mul(scale, axis=0)


def _window_drawdown(returns: np.ndarray) -> float:
    """Drawdown at the window's last row of the equity rebuilt inside the window; 1 (full) when it reaches 0."""
    equity = np.cumprod(1.0 + returns)
    return 1.0 if np.any(equity <= 0) else 1.0 - equity[-1] / equity.max()


def _drawdown_brake_rolling(weights: pd.DataFrame, returns: pd.Series, bars: Any, limit: float, floor: float,
                            lookback: int) -> pd.DataFrame:
    drawdown = returns.rolling(int(lookback), min_periods=int(lookback)).apply(_window_drawdown, raw=True)
    return _brake(drawdown, weights, limit, floor)


def _drawdown_brake_full(weights: pd.DataFrame, returns: pd.Series, bars: Any, limit: float,
                         floor: float) -> pd.DataFrame:
    equity = (1.0 + returns).cumprod()
    # equity at or below 0 (a loss of 100 % or more) is a full drawdown from then on
    drawdown = (1.0 - equity / equity.cummax()).where(~(equity <= 0).cummax(), 1.0)
    return _brake(drawdown, weights, limit, floor)


def drawdown_brake(limit: float, floor: float, *, lookback: int = YEAR, full_history: bool = False) -> Part:
    """Node overlay: scale 1 at no drawdown of the node's model equity, falling linearly to ``floor`` at a drawdown
    of ``limit`` (and ``floor`` beyond). The peak is the highest equity of the last ``lookback`` rows, or with
    ``full_history=True`` the running peak since the start (declared, so the short-history check skips it). Over a
    window, equity is rebuilt inside the window, so a loss of 100 % or more is a full drawdown while it is in the
    window; from the start, equity at or below 0 is a full drawdown from then on."""
    if full_history:
        return Part(fn=_drawdown_brake_full, params=(("floor", float(floor)), ("limit", float(limit))),
                    full_history=True, name="drawdown_brake")
    return Part(fn=_drawdown_brake_rolling, params=(("floor", float(floor)), ("limit", float(limit)),
                                                    ("lookback", int(lookback))),
                warmup=lambda lookback: int(lookback), name="drawdown_brake")


def _hedge(slots: Mapping[str, pd.DataFrame], bars: Any, symbol: str, lookback: int) -> dict[str, pd.DataFrame]:
    close = bars.C
    if symbol not in close.columns:
        raise ValueError(f"hedge: the run's data has no prices for {symbol!r}")
    moves = close / close.shift(1) - 1.0
    hedge_moves = moves[symbol]
    window = int(lookback)
    variance = hedge_moves.rolling(window, min_periods=window).var()
    known = variance > 0
    beta = moves.rolling(window, min_periods=window).cov(hedge_moves).div(variance, axis=0)
    beta.loc[~known.to_numpy()] = 0.0
    beta = beta.fillna(0.0)
    beta[symbol] = known.astype(float)  # the hedge symbol's own beta is 1: an existing holding there nets out
    result = {}
    for name, weights in slots.items():
        hedged = weights.copy()
        hedged[symbol] = hedged[symbol] - (weights * beta).sum(axis=1)
        result[name] = hedged
    return result


def hedge(symbol: str, lookback: int) -> Part:
    """Event overlay: per slot, add -sum_j w_j * beta_j over all symbols on ``symbol`` (to any weight it already has
    there), so each slot nets to beta zero.

    beta_j = rolling covariance of symbol j's close-to-close returns with the hedge symbol's over ``lookback`` rows,
    divided by the hedge symbol's variance; the hedge symbol's own beta is 1. Every beta is 0 until known."""
    return Part(fn=_hedge, params=(("lookback", int(lookback)), ("symbol", str(symbol))),
                warmup=lambda lookback: int(lookback) + 1, name="hedge")


def _interval_cap(slots: Mapping[str, pd.DataFrame], bars: Any, overnight: float, day: float,
                  margin: Mapping[str, float] | None = None) -> dict[str, pd.DataFrame]:
    columns = slots["close_to_close"].columns
    rate = pd.Series(dict(margin or {}), dtype=float).reindex(columns).fillna(1.0)
    held_overnight = slots["close_to_close"] + slots["overnight"]
    held_day = slots["close_to_close"] + slots["day"]
    need_overnight = held_overnight.abs().mul(rate, axis=1).sum(axis=1)
    need_day = held_day.abs().mul(rate, axis=1).sum(axis=1)
    def room(cap: float, need: pd.Series) -> np.ndarray:  # a zero requirement is unconstrained
        need = need.to_numpy()
        return np.divide(float(cap), need, out=np.full(len(need), np.inf), where=need > 0)

    scale = np.minimum.reduce([np.ones(len(need_day)), room(overnight, need_overnight), room(day, need_day)])
    scale = pd.Series(scale, index=need_day.index)
    return {name: weights.mul(scale, axis=0) for name, weights in slots.items()}


def interval_cap(overnight: float, day: float, margin: Mapping[str, float] | None = None) -> Part:
    """Event overlay: cap the requirement of the overnight holding (close_to_close + overnight) at ``overnight``
    and of the day holding (close_to_close + day) at ``day``. Requirement = sum_j |w_j| * m_j, m_j from ``margin``
    (a per-symbol rate, default 1: gross). One common scale min(1, overnight / need, day / need) multiplies every
    slot; an interval with no requirement does not constrain it. Run it after a hedge."""
    return Part(fn=_interval_cap, params=(("day", float(day)), ("margin", dict(margin) if margin else None),
                                          ("overnight", float(overnight))), name="interval_cap")


__all__ = ["drawdown_brake", "hedge", "interval_cap", "priority", "vol_target", "weighted_sum"]
