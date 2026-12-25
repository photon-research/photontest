# SPDX-License-Identifier: MIT
"""The library methods: combiners (``weighted_sum``, ``priority``, ``inverse_vol``), node overlays (``rebalance``,
``vol_target``, ``drawdown_brake``, ``gross_cap``, ``scale``, ``weekday_scale``, ``vol_ratio``, ``dispersion_scale``,
``atr_gate``), event overlays (``hedge``, ``interval_cap``, ``symbol_caps``, ``pair_netting``, ``min_change``,
``event_window``, ``stress_scale``, ``drawdown_ladder``; ``vol_target`` too) and the event-totals helper ``to_slots``. Each is a pure function on DataFrames;
each constructor refuses invalid input by name, and so does each run function for a value a sweep passes at run
time. Each block's docstring says how many rows its rolling statistics need before they count."""
from __future__ import annotations

from dataclasses import replace
import functools
import math
from typing import Any, Callable, Mapping
import warnings

import numpy as np
import pandas as pd

from photontest.bar_context import calendar_sessions
from photontest.engine.driver_runtime import DATA_ENDED_SESSIONS
from photontest.tree._book import FOLD, NEXT_OPEN, Part, model_returns, slot_moves, to_slots, weighted_sum

#: Trading days of a stock year: the bars a year of ``vol_target`` when none are stated.
YEAR = 252


def _makes(kind: str) -> Callable[[Callable[..., Part]], Callable[..., Part]]:
    """Marks a block's constructor: it and the parts it makes carry ``kind`` (``Part.kind``)."""
    def mark(make: Callable[..., Part]) -> Callable[..., Part]:
        @functools.wraps(make)
        def made(*args: Any, **kwargs: Any) -> Part:
            return replace(make(*args, **kwargs), kind=kind)

        made.kind = kind  # type: ignore[attr-defined]
        return made

    return mark


def _priority(children: list[pd.DataFrame], weights: list[float], budget: float,
              tiers: list[float] | None = None) -> pd.DataFrame:
    priority(budget, tiers)
    if tiers is not None and len(tiers) != len(children):
        raise ValueError(f"priority: tiers has {len(tiers)} numbers for {len(children)} children (one per child)")
    order = range(len(children)) if tiers is None else sorted(range(len(children)), key=lambda i: -float(tiers[i]))
    groups: list[list[int]] = []
    for position in order:  # without tiers each child is its own tier; with them equal numbers share one
        if groups and tiers is not None and float(tiers[groups[-1][0]]) == float(tiers[position]):
            groups[-1].append(position)
        else:
            groups.append([position])
    remaining = np.full(len(children[0]), float(budget))
    total = np.zeros(children[0].shape)
    for group in groups:
        tier = sum(children[i].to_numpy(dtype=float) * weights[i] for i in group)
        gross = np.abs(tier).sum(axis=1)
        scale = np.ones_like(gross)
        used = gross > 0
        scale[used] = np.minimum(1.0, remaining[used] / gross[used])
        total += tier * scale[:, None]
        remaining = np.maximum(remaining - scale * gross, 0.0)
    return pd.DataFrame(total, index=children[0].index, columns=children[0].columns)


@_makes("combiner")
def priority(budget: float, tiers: list[float] | None = None) -> Part:
    """Combiner: tiers sharing a gross ``budget``, the first tier first.

    Each child frame is first multiplied by its weight. Without ``tiers`` each child is a tier, in order; with
    ``tiers`` (one number per child) children with the same number add up into one tier and the tiers run from the
    highest number down. Per row, tier i's gross g_i is the sum of its absolute weights; its scale is
    min(1, remaining / g_i) (1 when g_i = 0), applied to the whole tier; remaining drops by the scaled gross. The
    result is the sum of the scaled tiers (opposite signs net). One tier for all children is a capped sum."""
    budget = _number("priority", "budget", budget, low=0.0)
    if tiers is not None:
        if isinstance(tiers, str):
            raise ValueError(f"priority: tiers must be a list of numbers, one per child, not {tiers!r}")
        tiers = [_number("priority", "each tier", value) for value in tiers]
    return Part(fn=_priority, params=(("budget", budget), ("tiers", tiers)), name="priority")


def _inverse_vol(children: list[pd.DataFrame], weights: list[float], bars: Any, slot: str,
                 vol_lookback: int) -> pd.DataFrame:
    inverse_vol(vol_lookback)
    lookback = int(vol_lookback)
    moves = slot_moves(slot, bars).to_numpy(dtype=float)
    has_move = np.isfinite(moves)
    moves = np.where(has_move, moves, 0.0)
    rows = len(moves)
    shares = np.zeros((len(children), rows))
    for part, (child, weight) in enumerate(zip(children, weights)):
        held = child.to_numpy(dtype=float)
        used = np.flatnonzero((held != 0).any(axis=0))
        held, own_moves, has_own = held[:, used], moves[:, used], has_move[:, used]
        past = np.full((rows, lookback), np.nan)  # row t, column k: the return on row t - k of what row t holds
        for k in range(min(lookback, rows)):
            now, then = held[k:], slice(0, rows - k)
            known = ((now != 0) & has_own[then]).any(axis=1)
            past[k:, k] = np.where(known, (now * own_moves[then]).sum(axis=1), np.nan)
        count = np.isfinite(past).sum(axis=1)
        spread = past - (np.nansum(past, axis=1) / np.maximum(count, 1))[:, None]
        vol = np.sqrt(np.nansum(spread * spread, axis=1) / np.maximum(count - 1, 1))
        known = (count >= max(_half(lookback), 2)) & (vol > 1e-12)
        shares[part, known] = float(weight) / vol[known]
    total = np.abs(shares).sum(axis=0)
    shares = np.divide(shares, total, out=np.zeros_like(shares), where=total > 0)
    return weighted_sum([child.mul(share, axis=0) for child, share in zip(children, shares)], [1.0] * len(children))


@_makes("combiner")
def inverse_vol(vol_lookback: int = 60) -> Part:
    """Combiner: the parts weighted by risk; the calmer a part, the larger its share.

    A part's volatility on row t is the sample standard deviation of the returns that its weights of row t would have
    made on each of the last ``vol_lookback`` rows (t included), in the node's slot; rows without a return of anything
    it holds are left out, and at least half of ``vol_lookback`` must remain. Its share is (part weight / volatility)
    over the sum of these for all parts, so the shares add up to 1 and a part's weight is its risk budget: a part of
    weight 2 runs at twice the volatility of a part of weight 1. A part that holds nothing, or whose volatility is not known yet
    or is 0, has no share and the others divide the whole. Correlations are not used."""
    return Part(fn=_inverse_vol, params=(("vol_lookback", _whole("inverse_vol", "vol_lookback", vol_lookback, 2)),),
                warmup=lambda vol_lookback: int(vol_lookback), name="inverse_vol")


def _vol_target(weights: pd.DataFrame, returns: pd.Series, bars: Any, target: float, lookback: int,
                max_scale: float = 1.0, bars_per_year: float = YEAR) -> pd.DataFrame:
    vol_target(target, lookback, max_scale, bars_per_year)
    vol = returns.rolling(int(lookback), min_periods=int(lookback)).std() * math.sqrt(bars_per_year)
    scale = (float(target) / vol).clip(upper=float(max_scale))
    return weights.mul(scale, axis=0)


@_makes("size")
def vol_target(target: float, lookback: int, max_scale: float = 1.0, bars_per_year: float | None = None) -> Part:
    """Node overlay: scale = target / realized volatility of the node's model returns over ``lookback`` rows
    (sample standard deviation over all ``lookback`` rows, times the square root of ``bars_per_year``), at most
    ``max_scale``. ``bars_per_year``: the rows the run has in a year, 252 (stock days) unless stated; it is a parameter of
    the book only then. Among a book's event overlays it sizes the whole book, all slots by one scale, from the model
    return of the whole book."""
    where = "vol_target"
    year = () if bars_per_year is None else (("bars_per_year", _positive(where, "bars_per_year", bars_per_year)),)
    return Part(fn=_vol_target, params=(*year, ("lookback", _whole(where, "lookback", lookback, 2)),
                                        ("max_scale", _positive(where, "max_scale", max_scale)),
                                        ("target", _positive(where, "target", target))),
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
    drawdown_brake(limit, floor, lookback=lookback)
    drawdown = returns.rolling(int(lookback), min_periods=int(lookback)).apply(_window_drawdown, raw=True)
    return _brake(drawdown, weights, limit, floor)


def _drawdown_brake_full(weights: pd.DataFrame, returns: pd.Series, bars: Any, limit: float,
                         floor: float) -> pd.DataFrame:
    drawdown_brake(limit, floor, full_history=True)
    equity = (1.0 + returns).cumprod()
    # equity at or below 0 (a loss of 100 % or more) is a full drawdown from then on
    drawdown = (1.0 - equity / equity.cummax()).where(~(equity <= 0).cummax(), 1.0)
    return _brake(drawdown, weights, limit, floor)


@_makes("overlay")
def drawdown_brake(limit: float, floor: float, *, lookback: int = YEAR, full_history: bool = False) -> Part:
    """Node overlay: scale 1 at no drawdown of the node's model equity, falling linearly to ``floor`` at a drawdown
    of ``limit`` (and ``floor`` beyond). The peak is the highest equity of the last ``lookback`` rows, or with
    ``full_history=True`` the running peak since the start (declared, so the short-history check skips it). Over a
    window, equity is rebuilt inside the window, so a loss of 100 % or more is a full drawdown while it is in the
    window; from the start, equity at or below 0 is a full drawdown from then on. ``limit`` > 0, 0 <= floor <= 1."""
    where = "drawdown_brake"
    limit, floor = _positive(where, "limit", limit), _number(where, "floor", floor, 0.0, 1.0)
    if full_history:
        return Part(fn=_drawdown_brake_full, params=(("floor", floor), ("limit", limit)),
                    full_history=True, name="drawdown_brake")
    return Part(fn=_drawdown_brake_rolling, params=(("floor", floor), ("limit", limit),
                                                    ("lookback", _whole(where, "lookback", lookback, 2))),
                warmup=lambda lookback: int(lookback), name="drawdown_brake")


# --- shared pieces -------------------------------------------------------------------------------------------------


def _half(n: int) -> int:
    """The least number of rows that is at least half of ``n``."""
    return (int(n) + 1) // 2


def _least(n: int) -> int:
    """Rows a rolling statistic over ``n`` rows needs: half the window, a third from 300 rows, at most 250."""
    n = int(n)
    return max(_half(n), 2) if n < 300 else min(n // 3, 250)


def _whole(where: str, name: str, value: Any, least: int = 1) -> int:
    whole = isinstance(value, (int, np.integer)) or (isinstance(value, (float, np.floating)) and float(value).is_integer())
    if isinstance(value, bool) or not whole or value < least:
        raise ValueError(f"{where}: {name} must be a whole number >= {least}, not {value!r}")
    return int(value)


def _number(where: str, name: str, value: Any, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
        raise ValueError(f"{where}: {name} must be a number, not {value!r}")
    if (low is not None and value < low) or (high is not None and value > high):
        bounds = " and ".join(text for text in (f">= {low}" if low is not None else "",
                                                f"<= {high}" if high is not None else "") if text)
        raise ValueError(f"{where}: {name} must be {bounds}, not {value!r}")
    return float(value)


def _positive(where: str, name: str, value: Any) -> float:
    number = _number(where, name, value, low=0.0)
    if number <= 0:
        raise ValueError(f"{where}: {name} must be > 0, not {value!r}")
    return number


def _prices(where: str, bars: Any, names: Any, *fields: str) -> list[pd.DataFrame]:
    """The price tables ``fields`` of the symbols ``names``; one the run's data lacks is an error naming it. In a
    look-ahead check's rerun on cut history such a symbol is not listed yet: its prices are missing, as they are on
    those rows of the full run."""
    names = [str(name) for name in names]
    missing = [name for name in names if name not in bars.C.columns]
    if missing and not FOLD.get().rerun:
        raise ValueError(f"{where}: the run's data has no prices for {missing[0]!r}")
    return [getattr(bars, field).reindex(columns=names).astype(float) for field in fields]


def _totals(slots: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close target, next open target) of the slots."""
    return slots["close_to_close"] + slots["overnight"], slots["close_to_close"] + slots["day"]


def _per_row(slots: Mapping[str, pd.DataFrame], scale: pd.Series) -> dict[str, pd.DataFrame]:
    return {name: weights.mul(scale, axis=0) for name, weights in slots.items()}


# --- node overlays ---------------------------------------------------------------------------------------------------

_REBALANCE = ("week_end", "month_end")


def _rebalance_rows(index: Any, when: str | int, calendar: str | None = None, late: list | None = None) -> np.ndarray:
    """Per row, the newest rebalance row up to it (-1: none yet). A rebalance row is the first one whose next session
    lies in a later period than the row before's: the period's last session, or the next row when that one is missing.
    Sessions are those of the exchange ``calendar``, known ahead; without one every weekday counts as one, because the
    data shows a holiday only afterwards. Only dates up to the row are read. ``late`` collects the rebalance dates that
    came after their period."""
    days = pd.DatetimeIndex(index).tz_localize(None).values.astype("datetime64[D]")
    if not len(days):
        return np.zeros(0, dtype=int)
    monday = np.datetime64("1970-01-05")  # periods count from a fixed day, so the dates do not move with the data's start
    if calendar:
        sessions = calendar_sessions(str(calendar), min(monday, days[0]), days[-1] + 40)
        following = sessions[np.minimum(np.searchsorted(sessions, days, side="right"), len(sessions) - 1)]
    else:
        following = np.busday_offset(days, 1, roll="backward")

    def period(dates: np.ndarray) -> np.ndarray:
        if when == "month_end":
            return dates.astype("datetime64[M]").astype(np.int64)
        if when == "week_end":
            return (dates - monday).astype(np.int64) // 7
        count = np.searchsorted(sessions, dates) - np.searchsorted(sessions, monday) if calendar else \
            np.busday_count(monday, dates)
        return count // int(when)

    ends = period(following)
    turns = np.r_[False, ends[1:] != ends[:-1]]
    if late is not None:
        late += list(days[turns & (period(days) == ends)])
    return np.maximum.accumulate(np.where(turns, np.arange(len(turns)), -1))


def _rebalance(weights: pd.DataFrame, returns: pd.Series, bars: Any, slot: str, when: str | int,
               node_share: float = 1.0) -> pd.DataFrame:
    rebalance(when)
    if weights.index.normalize().has_duplicates:
        raise ValueError("rebalance needs daily bars: its dates are days, and these bars have several rows a day")
    settings, late = FOLD.get(), []
    taken = _rebalance_rows(weights.index, when, settings.calendar, late)
    if late and not settings.calendar and not settings.rerun and settings.live is None:
        warnings.warn(f"rebalance({when!r}): {len(late)} rebalance date(s) had no prices, so the next day in the data took "
                      f"its place (the last one: {late[-1]}). Name the exchange to rebalance on its last session before a "
                      "holiday: options={'calendar': 'XNYS'}, or Calendar: XNYS in a script's Settings", UserWarning,
                      stacklevel=2)
    # a symbol without a bar on the rebalance row takes its weight at its last own bar, as it takes no part in that
    # row's decision; after DATA_ENDED_SESSIONS without one its position is closed
    wanted, rows = weights.to_numpy(dtype=float), np.arange(len(taken))[:, None]
    own = np.maximum.accumulate(np.where(bars.C.notna().to_numpy(), rows, -1), axis=0)[taken]
    held = np.where((taken[:, None] >= 0) & (own >= 0) & (taken[:, None] - own < DATA_ENDED_SESSIONS),
                    np.take_along_axis(wanted, np.maximum(own, 0), axis=0), 0.0)
    if slot in ("close_to_close", NEXT_OPEN):  # the shares bought on the rebalance row, at today's prices and account equity
        close = bars.C.ffill().to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = close / close[taken]
        value = held * np.where(np.isfinite(growth), growth, 1.0)
        equity = 1.0 + node_share * (value - held).sum(axis=1)
        held = np.divide(value, equity[:, None], out=np.zeros_like(value), where=equity[:, None] > 0)
    return pd.DataFrame(held, index=weights.index, columns=weights.columns)


def _rebalance_warmup(when: str | int) -> int:
    """The most rows between two rebalance rows and one before them (a market open every day included)."""
    if when == "month_end":
        return 33
    return 9 if when == "week_end" else max(int(when) * 7 // 5 + 2, int(when) + DATA_ENDED_SESSIONS - 2)


@_makes("overlay")
def rebalance(when: str | int) -> Part:
    """Node overlay: take the node's weights on rebalance dates only and hold them in between. ``when`` is
    ``"week_end"`` (the last session of the week), ``"month_end"`` (the last session of the month) or a whole number n
    (every n sessions, counted from a fixed day in 1970, so the dates do not move with the start of the data). The
    sessions are those of the run's ``calendar`` option (``"XNYS"`` for US stocks), holidays included. Without that
    option every weekday counts as a session, and when such a date turns out to be a holiday the next session takes its
    place, which can be in the next month; a warning says so. The weights taken are those decided at that date's close.
    Before the first one the node holds nothing.

    Held means the shares are kept: in a close_to_close or next_open node the weights then drift with the prices as an untouched
    position does when the rest of the account is cash, w_i * g_i / (1 + s * sum_j w_j * (g_j - 1)) with g the price over
    the price on the rebalance date and s the node's share of the account: its weight times those of the nodes above it
    that add their parts up (0 once a loss reaches 100 %). An overnight or day node trades at every open and close by
    nature: it repeats the weights."""
    if isinstance(when, str):
        if when not in _REBALANCE:
            raise ValueError(f"rebalance: when must be {', '.join(_REBALANCE)} or a whole number of days, not {when!r}")
    else:
        when = _whole("rebalance", "when", when)
    return Part(fn=_rebalance, params=(("when", when),), warmup=_rebalance_warmup, name="rebalance")


def _gross_cap(weights: pd.DataFrame, returns: pd.Series, bars: Any, limit: float) -> pd.DataFrame:
    gross_cap(limit)
    gross = weights.abs().sum(axis=1).to_numpy()
    scale = np.divide(float(limit), gross, out=np.ones(len(gross)), where=gross > float(limit))
    return weights.mul(scale, axis=0)


@_makes("overlay")
def gross_cap(limit: float) -> Part:
    """Node overlay: where the node's gross (sum of absolute weights) is above ``limit``, scale the row down to it.
    A capped sum is the default combiner followed by this overlay."""
    return Part(fn=_gross_cap, params=(("limit", _number("gross_cap", "limit", limit, low=0.0)),), name="gross_cap")


def _scale(weights: pd.DataFrame, returns: pd.Series, bars: Any, factor: float) -> pd.DataFrame:
    scale(factor)
    return weights * float(factor)


@_makes("overlay")
def scale(factor: float) -> Part:
    """Node overlay: the node's weights times ``factor``, at its place among the overlays (a node's size in the book is
    its weight, the parameter ``<node>__weight``)."""
    return Part(fn=_scale, params=(("factor", _number("scale", "factor", factor)),), name="scale")


_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _weekday_scale(weights: pd.DataFrame, returns: pd.Series, bars: Any,
                   factors: Mapping[str, float]) -> pd.DataFrame:
    weekday_scale(factors)
    by_day = np.ones(7)
    for day, factor in factors.items():
        by_day[_DAYS.index(str(day).strip().casefold())] = float(factor)
    return weights.mul(by_day[pd.DatetimeIndex(weights.index).day_of_week], axis=0)


@_makes("overlay")
def weekday_scale(factors: Mapping[str, float]) -> Part:
    """Node overlay: row t's weights times the factor of its weekday (decided at that day's close), e.g.
    ``{"Fri": 0.9}``; days are Mon to Sun, a day not named keeps factor 1."""
    if not isinstance(factors, Mapping):
        raise ValueError(f"weekday_scale: factors must be a mapping of day to factor, not {factors!r}")
    clean = {}
    for day, factor in factors.items():
        if str(day).strip().casefold() not in _DAYS:
            raise ValueError(f"weekday_scale: {day!r} is no day; the days are Mon, Tue, Wed, Thu, Fri, Sat, Sun")
        clean[str(day)] = _number("weekday_scale", f"the factor of {day}", factor)
    return Part(fn=_weekday_scale, params=(("factors", clean),), name="weekday_scale")


def _vol_ratio(weights: pd.DataFrame, returns: pd.Series, bars: Any, short: int, long: int, short_weight: float,
               min_scale: float, max_scale: float) -> pd.DataFrame:
    vol_ratio(short, long, short_weight, min_scale, max_scale)
    def vol(window: int) -> pd.Series:
        least = max(2, min(int(window) // 3, 250))
        return returns.rolling(int(window), min_periods=least).std().ffill()

    recent, usual = vol(short), vol(long)
    expected = float(short_weight) * recent + (1.0 - float(short_weight)) * usual
    ratio = (usual / expected).replace([np.inf, -np.inf], float(max_scale)).fillna(1.0)
    return weights.mul(ratio.clip(lower=float(min_scale), upper=float(max_scale)), axis=0)


@_makes("overlay")
def vol_ratio(short: int, long: int, short_weight: float = 0.5, min_scale: float = 0.5,
              max_scale: float = 1.5) -> Part:
    """Node overlay: scale = the long-run volatility of the node's model returns over the blended one,
    vol_long / (short_weight * vol_short + (1 - short_weight) * vol_long), between ``min_scale`` and ``max_scale``.
    It cuts the node when recent volatility is above its norm and adds when below. Each volatility is a rolling
    sample standard deviation that needs a third of its window (at least 2, at most 250 rows) and carries its last
    value over gaps; before both exist the scale is 1."""
    where = "vol_ratio"
    short, long = _whole(where, "short", short, 2), _whole(where, "long", long, 2)
    low = _number(where, "min_scale", min_scale, low=0.0)
    high = _number(where, "max_scale", max_scale, low=low)
    return Part(fn=_vol_ratio, params=(("long", long), ("max_scale", high), ("min_scale", low), ("short", short),
                                       ("short_weight", _number(where, "short_weight", short_weight, 0.0, 1.0))),
                warmup=lambda short, long: max(int(short), int(long)), name="vol_ratio")


def _dispersion_scale(weights: pd.DataFrame, returns: pd.Series, bars: Any, symbols: list[str], period: int,
                      threshold: float, strength: float, window: int) -> pd.DataFrame:
    dispersion_scale(symbols, period, threshold, strength, window)
    (close,) = _prices("dispersion_scale", bars, symbols, "C")
    spread = (close / close.shift(1) - 1.0).std(axis=1).rolling(int(period), min_periods=_half(period)).mean()
    rolling = spread.rolling(int(window), min_periods=max(2, int(window) // 5))
    z = (spread - rolling.mean()) / rolling.std()
    high = (z > float(threshold)).to_numpy()
    scale = np.ones(len(z))
    scale[high] = float(threshold) / (float(strength) * z.to_numpy()[high])
    return weights.mul(scale, axis=0)


@_makes("overlay")
def dispersion_scale(symbols: list[str], period: int = 21, threshold: float = 1.5, strength: float = 1.0,
                     window: int = 1250) -> Part:
    """Node overlay: cut the node when the assets ``symbols`` move apart more than usual.

    Dispersion = the cross-sectional standard deviation of their close-to-close returns, averaged over ``period``
    rows (at least half of them); z = its z-score over ``window`` rows (at least a fifth). Where z > ``threshold``
    the scale is threshold / (strength * z), else 1."""
    where = "dispersion_scale"
    if isinstance(symbols, str) or len(list(symbols)) < 2:
        raise ValueError(f"{where}: symbols must list at least two symbols, not {symbols!r}")
    return Part(fn=_dispersion_scale, params=(
        ("period", _whole(where, "period", period, 2)),
        ("strength", _number(where, "strength", strength, low=1e-12)),
        ("symbols", [str(symbol) for symbol in symbols]),
        ("threshold", _number(where, "threshold", threshold, low=1e-12)),
        ("window", _whole(where, "window", window, 2))),
        warmup=lambda period, window: int(period) + int(window) + 1, name="dispersion_scale")


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    before = close.shift(1)
    true_range = pd.concat([high - low, (high - before).abs(), (low - before).abs()], axis=1).max(axis=1)
    return true_range.rolling(int(window), min_periods=min(int(window), max(_half(window), 2))).mean()


def _atr_gate(weights: pd.DataFrame, returns: pd.Series, bars: Any, symbol: str, short: int, long: int,
              rules: list[list[float]]) -> pd.DataFrame:
    atr_gate(symbol, short, long, rules)
    prices = [frame[symbol] for frame in _prices("atr_gate", bars, [symbol], "H", "L", "C")]
    ratio = (_atr(*prices, short) / _atr(*prices, long)).to_numpy()
    with np.errstate(invalid="ignore"):
        steps = [np.where(ratio > float(level), float(factor), 1.0) for level, factor in rules]
    return weights.mul(np.mean(steps, axis=0), axis=0)


@_makes("overlay")
def atr_gate(symbol: str, short: int = 5, long: int = 60, rules: list[list[float]] = ((1.2, 0.5),)) -> Part:
    """Node overlay: cut the node when ``symbol``'s short-term range is high against its long-term range.

    ratio = ATR(short) / ATR(long) of the symbol (true range averaged over each window, at least half of it
    and at least 2 rows, or the whole window when it is shorter). Each
    rule ``[level, factor]`` gives factor where ratio > level, else 1; the scale is the mean over the rules (1 before
    the ratio exists)."""
    where = "atr_gate"
    clean = []
    for rule in rules:
        if isinstance(rule, str) or len(list(rule)) != 2:
            raise ValueError(f"{where}: each rule must be [level, factor], not {rule!r}")
        level, factor = rule
        clean.append([_number(where, "a rule's level", level, low=0.0), _number(where, "a rule's factor", factor)])
    if not clean:
        raise ValueError(f"{where}: rules must list at least one [level, factor]")
    return Part(fn=_atr_gate, params=(("long", _whole(where, "long", long, 1)), ("rules", clean),
                                      ("short", _whole(where, "short", short, 1)), ("symbol", str(symbol))),
                warmup=lambda short, long: max(int(short), int(long)) + 1, name="atr_gate")


# --- event overlays --------------------------------------------------------------------------------------------------


def _hedge(slots: Mapping[str, pd.DataFrame], bars: Any, symbol: str, lookback: int, threshold: float = 0.0,
           side: str = "both", vol_lookbacks: list[int] = (20, 500),
           vol_weights: list[float] = (1 / 3, 2 / 3)) -> dict[str, pd.DataFrame]:
    hedge(symbol, lookback, threshold, side, vol_lookbacks, vol_weights)
    if _prices("hedge", bars, [symbol], "C")[0].isna().all(axis=None):  # not listed yet: nothing to hedge with
        return to_slots(*_totals(slots)) if float(threshold) > 0 or side != "both" else dict(slots)
    close = bars.C.ffill()  # a missing bar is an unchanged price: a symbol held through it keeps its beta
    moves = close / close.shift(1) - 1.0
    hedge_moves = moves[symbol]
    window = int(lookback)
    variance = hedge_moves.rolling(window, min_periods=window).var()
    known = variance > 0
    beta = moves.rolling(window, min_periods=window).cov(hedge_moves).div(variance, axis=0)
    beta.loc[~known.to_numpy()] = 0.0
    beta = beta.fillna(0.0)
    beta[symbol] = known.astype(float)  # the hedge symbol's own beta is 1: an existing holding there nets out
    if float(threshold) == 0 and side == "both":  # full beta neutral is linear: each slot nets to 0 on its own
        result = {}
        for name, weights in slots.items():
            hedged = weights.copy()
            hedged[symbol] = hedged[symbol] - (weights * beta).sum(axis=1)
            result[name] = hedged
        return result
    if float(threshold) > 0:
        vol = sum(float(weight) * hedge_moves.rolling(int(n), min_periods=_least(n)).std()
                  for n, weight in zip(vol_lookbacks, vol_weights))
        band = (float(threshold) / vol).replace([np.inf, -np.inf], np.nan).to_numpy()
    else:
        band = np.zeros(len(beta))
    low = np.full(len(beta), -np.inf) if side == "long" else -band
    high = np.full(len(beta), np.inf) if side == "short" else band
    events = []
    for weights in _totals(slots):
        exposure = (weights * beta).sum(axis=1).to_numpy()
        excess = exposure - np.clip(exposure, low, high)
        hedged = weights.copy()
        hedged[symbol] = hedged[symbol] - np.nan_to_num(excess, nan=0.0)  # no band known yet: no hedge
        events.append(hedged)
    return to_slots(*events)


@_makes("event")
def hedge(symbol: str, lookback: int, threshold: float = 0.0, side: str = "both",
          vol_lookbacks: list[int] = (20, 500), vol_weights: list[float] = (1 / 3, 2 / 3)) -> Part:
    """Event overlay: trade ``symbol`` so each event's holding (the close target, the next open target) keeps its
    beta exposure B = sum_j w_j * beta_j within a band.

    beta_j = rolling covariance of symbol j's close-to-close returns with the hedge symbol's over ``lookback`` rows,
    divided by the hedge symbol's variance; the hedge symbol's own beta is 1 (an existing holding there counts);
    every beta is 0 until known; a missing bar after a symbol's first counts as an unchanged price. With ``threshold`` 0
    and ``side`` ``both`` (full beta neutral) each slot is hedged on its own, -sum_j w_j * beta_j on ``symbol``, so the
    other symbols keep their slots and both events net to beta 0. Otherwise the band is
    threshold / vol, vol = sum of ``vol_weights`` times the hedge symbol's return standard deviation over each of
    ``vol_lookbacks`` (so |B| * vol, the market-driven daily volatility of the holding, stays at most ``threshold``),
    and no hedge until vol is known. ``side``: ``both`` brings B back into the band from either side, ``long`` only
    hedges a long exposure above it (sells the hedge symbol), ``short`` only a short exposure below it (buys)."""
    where = "hedge"
    if side not in ("both", "long", "short"):
        raise ValueError(f"{where}: side must be both, long or short, not {side!r}")
    lookbacks = [_whole(where, "each of vol_lookbacks", n, 2) for n in vol_lookbacks]
    weights = [_number(where, "each of vol_weights", w, low=0.0) for w in vol_weights]
    if not lookbacks or len(lookbacks) != len(weights):
        raise ValueError(f"{where}: vol_lookbacks and vol_weights must have the same nonzero length")
    return Part(fn=_hedge, params=(("lookback", _whole(where, "lookback", lookback, 2)),
                                   ("side", side), ("symbol", str(symbol)),
                                   ("threshold", _number(where, "threshold", threshold, low=0.0)),
                                   ("vol_lookbacks", lookbacks), ("vol_weights", weights)),
                warmup=lambda lookback, threshold, vol_lookbacks: max([int(lookback)] + (
                    [int(n) for n in vol_lookbacks] if float(threshold) > 0 else [])) + 1, name="hedge")


def _interval_cap(slots: Mapping[str, pd.DataFrame], bars: Any, overnight: float, day: float,
                  margin: Mapping[str, float] | None = None, separate: bool = False) -> dict[str, pd.DataFrame]:
    interval_cap(overnight, day, margin, separate)
    columns = slots["close_to_close"].columns
    rate = pd.Series(dict(margin or {}), dtype=float).reindex(columns).fillna(1.0)
    held_overnight, held_day = _totals(slots)
    need_overnight = held_overnight.abs().mul(rate, axis=1).sum(axis=1)
    need_day = held_day.abs().mul(rate, axis=1).sum(axis=1)
    def room(cap: float, need: pd.Series) -> np.ndarray:  # a zero requirement is unconstrained
        need = need.to_numpy()
        return np.minimum(1.0, np.divide(float(cap), need, out=np.full(len(need), np.inf), where=need > 0))

    if separate:
        return to_slots(held_overnight.mul(room(overnight, need_overnight), axis=0),
                        held_day.mul(room(day, need_day), axis=0))
    scale = pd.Series(np.minimum(room(overnight, need_overnight), room(day, need_day)), index=need_day.index)
    return _per_row(slots, scale)


@_makes("event")
def interval_cap(overnight: float, day: float, margin: Mapping[str, float] | None = None,
                 separate: bool = False) -> Part:
    """Event overlay: cap the requirement of the overnight holding (close_to_close + overnight) at ``overnight``
    and of the day holding (close_to_close + day) at ``day``. Requirement = sum_j |w_j| * m_j, m_j from ``margin``
    (a per-symbol rate, default 1: gross). One common scale min(1, overnight / need, day / need) multiplies every
    slot; with ``separate=True`` each holding is scaled by its own min(1, cap / need) instead. An interval with no
    requirement does not constrain it. Run it after a hedge. A book that reads an ``at: open`` series needs
    ``separate=True``: the common scale would carry the next open's value into the close target."""
    where = "interval_cap"
    rates = None
    if margin:
        if not isinstance(margin, Mapping):
            raise ValueError(f"{where}: margin must be a mapping of symbol to rate, not {margin!r}")
        rates = {str(key): _number(where, f"the margin rate of {key}", value, low=0.0) for key, value in margin.items()}
    if not isinstance(separate, (bool, np.bool_)):
        raise ValueError(f"{where}: separate must be True or False, not {separate!r}")
    return Part(fn=_interval_cap, params=(("day", _number(where, "day", day, low=0.0)), ("margin", rates),
                                          ("overnight", _number(where, "overnight", overnight, low=0.0)),
                                          ("separate", bool(separate))), name="interval_cap")


def _symbol_caps(slots: Mapping[str, pd.DataFrame], bars: Any, long: float | None, short: float | None,
                 classes: Mapping[str, Mapping[str, Any]] | None) -> dict[str, pd.DataFrame]:
    symbol_caps(long, short, classes)
    columns = slots["close_to_close"].columns
    upper = pd.Series(np.inf if long is None else float(long), index=columns)
    lower = pd.Series(np.inf if short is None else float(short), index=columns)
    for item in (classes or {}).values():
        members = [symbol for symbol in item["symbols"] if symbol in columns]
        if item.get("long") is not None:
            upper[members] = float(item["long"])
        if item.get("short") is not None:
            lower[members] = float(item["short"])
    return to_slots(*(weights.clip(lower=-lower, upper=upper, axis=1) for weights in _totals(slots)))


@_makes("event")
def symbol_caps(long: float | None = None, short: float | None = None,
                classes: Mapping[str, Mapping[str, Any]] | None = None) -> Part:
    """Event overlay: per symbol, each event's target at most ``long`` long and ``short`` short (fractions of
    equity; None: no cap). ``classes`` gives other caps to named groups, ``{"etfs": {"symbols": [...], "long": 0.6,
    "short": 1.0}}``; a class leaving out ``long`` or ``short`` keeps the default there, and a symbol is in at most
    one class. Symbols the run's data lacks are ignored, so one class list serves several universes."""
    where = "symbol_caps"
    seen: dict[str, str] = {}
    clean: dict[str, dict[str, Any]] = {}
    for name, item in dict(classes or {}).items():
        if not isinstance(item, Mapping) or isinstance(item.get("symbols"), str) or "symbols" not in item:
            raise ValueError(f"{where}: class {name!r} must be a mapping with a list of symbols")
        unknown = sorted(set(item) - {"symbols", "long", "short"})
        if unknown:
            raise ValueError(f"{where}: class {name!r} has no field {unknown[0]!r} (symbols, long, short)")
        members = [str(symbol) for symbol in item["symbols"]]
        for symbol in members:
            if symbol in seen:
                raise ValueError(f"{where}: {symbol!r} is in classes {seen[symbol]!r} and {name!r}")
            seen[symbol] = str(name)
        clean[str(name)] = {"symbols": members, **{key: _number(where, f"{key} of class {name!r}", item[key], low=0.0)
                                                    for key in ("long", "short") if item.get(key) is not None}}
    return Part(fn=_symbol_caps, params=(
        ("classes", clean or None),
        ("long", None if long is None else _number(where, "long", long, low=0.0)),
        ("short", None if short is None else _number(where, "short", short, low=0.0))), name="symbol_caps")


def _pair_netting(slots: Mapping[str, pd.DataFrame], bars: Any, pairs: list[list[str]]) -> dict[str, pd.DataFrame]:
    pair_netting(pairs)
    present = [(first, second) for first, second in pairs
               if first in bars.C.columns and second in bars.C.columns]
    events = []
    for weights in _totals(slots):
        weights = weights.copy()
        for first, second in present:
            net = weights[first] - weights[second]
            weights[first] = net.clip(lower=0.0)
            weights[second] = (-net).clip(lower=0.0)
        events.append(weights)
    return to_slots(*events)


@_makes("event")
def pair_netting(pairs: list[list[str]]) -> Part:
    """Event overlay: for each pair ``[a, b]`` of opposite funds (a leveraged fund and its inverse), each event's
    target holds only the net, one for one: a = max(w_a - w_b, 0), b = max(w_b - w_a, 0). Pairs apply in order; a
    pair with a symbol the run's data lacks is skipped, so one list serves several universes."""
    where = "pair_netting"
    clean = []
    for pair in pairs:
        if isinstance(pair, str) or len(list(pair)) != 2 or str(pair[0]) == str(pair[1]):
            raise ValueError(f"{where}: each pair must be two different symbols [a, b], not {pair!r}")
        clean.append([str(pair[0]), str(pair[1])])
    if not clean:
        raise ValueError(f"{where}: pairs must list at least one pair")
    return Part(fn=_pair_netting, params=(("pairs", clean),), name="pair_netting")


def _min_change(slots: Mapping[str, pd.DataFrame], bars: Any, absolute: float | None,
                relative: float | None) -> dict[str, pd.DataFrame]:
    min_change(absolute, relative)
    out = {}
    for name, weights in slots.items():
        values = weights.to_numpy(dtype=float)
        result = values.copy()
        held = values[0] if len(values) else values
        for row in range(1, len(values)):
            change = np.abs(values[row] - held)
            moves = np.ones(values.shape[1], dtype=bool)
            if absolute is not None:
                moves &= change >= float(absolute)
            if relative is not None:
                moves &= change / np.where(np.abs(held) < 1e-10, 1e-10, np.abs(held)) >= float(relative)
            if moves.any():
                held = values[row]
            result[row] = held
        out[name] = pd.DataFrame(result, index=weights.index, columns=weights.columns)
    return out


@_makes("event")
def min_change(absolute: float | None = None, relative: float | None = None) -> Part:
    """Event overlay: per slot, keep the slot's last taken row of weights until some symbol's weight moves from it by
    at least ``absolute`` and by at least ``relative`` of its size (each test only when given); then take the whole
    new row. It starts at the first row, so it is ``full_history``."""
    where = "min_change"
    if absolute is None and relative is None:
        raise ValueError(f"{where}: give absolute, relative or both")
    return Part(fn=_min_change, params=(
        ("absolute", None if absolute is None else _number(where, "absolute", absolute, low=0.0)),
        ("relative", None if relative is None else _number(where, "relative", relative, low=0.0))),
        full_history=True, name="min_change")


def _event_window(slots: Mapping[str, pd.DataFrame], bars: Any, input: str, days_before: int, days_after: int,
                  scale: float, symbols: Mapping[str, float] | None) -> dict[str, pd.DataFrame]:
    event_window(input, days_before, days_after, scale, symbols)
    columns = slots["close_to_close"].columns
    dates = bars[input].reindex(index=slots["close_to_close"].index, columns=columns).to_numpy(dtype=float)
    known = np.isfinite(dates)
    rows = np.broadcast_to(pd.DatetimeIndex(slots["close_to_close"].index).values.astype("datetime64[D]")[:, None],
                           dates.shape)
    days = np.zeros(dates.shape)
    days[known] = np.busday_count(rows[known], dates[known].astype("int64").astype("datetime64[D]"))
    inside = known & (days <= int(days_before)) & (-days <= int(days_after))
    factor = pd.Series(float(scale), index=columns)
    for symbol, value in (symbols or {}).items():
        if symbol in factor.index:
            factor[symbol] = float(value)
    multiplier = np.where(inside, factor.to_numpy()[None, :], 1.0)
    return {name: weights * multiplier for name, weights in slots.items()}


@_makes("event")
def event_window(input: str, days_before: int = 2, days_after: int = 2, scale: float = 1.0,
                 symbols: Mapping[str, float] | None = None) -> Part:
    """Event overlay: cut weights near a dated event per symbol (an earnings report, say). The declared input
    ``input`` holds, per date and symbol, the date of the symbol's nearest event as known that day (days since
    1970-01-01; missing = none known). Where the row is at most ``days_before`` business days (Monday to Friday)
    before that date or at most ``days_after`` after it, the weight is multiplied by ``scale``, or by the symbol's
    own factor in ``symbols`` (``{"AAPL": 0.25}``)."""
    where = "event_window"
    factors = {str(key): _number(where, f"the factor of {key}", value) for key, value in dict(symbols or {}).items()}
    return Part(fn=_event_window, params=(
        ("days_after", _whole(where, "days_after", days_after, 0)),
        ("days_before", _whole(where, "days_before", days_before, 0)),
        ("input", str(input)), ("scale", _number(where, "scale", scale)), ("symbols", factors or None)),
        inputs=(str(input),), name="event_window")


def _stress_scale(slots: Mapping[str, pd.DataFrame], bars: Any, symbol: str, span: int, window: int,
                  center: float, low: float, high: float) -> dict[str, pd.DataFrame]:
    stress_scale(symbol, span, window, center, low, high)
    close = _prices("stress_scale", bars, [symbol], "C")[0][symbol]
    trend = close.ewm(span=int(span), adjust=False, min_periods=int(span)).mean()
    state = np.log(close / trend).rolling(int(window), min_periods=int(window)).rank(method="max", pct=True)
    center, low, high = float(center), float(low), float(high)
    above = 1.0 - (1.0 - low) / (1.0 - center) * (state - center) if center < 1 else state * 0.0 + 1.0
    below = 1.0 - (high - 1.0) / center * (state - center) if center > 0 else state * 0.0 + 1.0
    factor = pd.Series(np.where(state >= center, above, below), index=state.index).clip(low, high)
    return _per_row(slots, factor.where(state.notna(), 1.0))


@_makes("event")
def stress_scale(symbol: str, span: int = 63, window: int = 63, center: float = 0.5, low: float = 0.75,
                 high: float = 1.1) -> Part:
    """Event overlay: scale the whole book by how stressed ``symbol`` is (a volatility fund, say).

    state = the percentile rank (0 to 1) over ``window`` rows of log(close / EMA(close, span)); the scale falls
    linearly from 1 at ``center`` to ``low`` at state 1 and rises to ``high`` at state 0 (1 before the state exists).
    The EMA runs from the first row, so it is ``full_history``."""
    where = "stress_scale"
    low_ = _number(where, "low", low, 0.0, 1.0)
    return Part(fn=_stress_scale, params=(
        ("center", _number(where, "center", center, 0.0, 1.0)), ("high", _number(where, "high", high, low=1.0)),
        ("low", low_), ("span", _whole(where, "span", span, 1)), ("symbol", str(symbol)),
        ("window", _whole(where, "window", window, 1))), full_history=True, name="stress_scale")


def _drawdown_ladder(slots: Mapping[str, pd.DataFrame], bars: Any, legs: tuple[np.ndarray, np.ndarray], triggers: list[float], sizes: list[float],
                     buffer: float, start: str | None = None) -> dict[str, pd.DataFrame]:
    drawdown_ladder(triggers, sizes, buffer, start)
    index = pd.DatetimeIndex(slots["close_to_close"].index)
    first = 0 if start is None else int(index.searchsorted(pd.Timestamp(start, tz=index.tz)))
    equity = peak = 1.0
    level = 0
    factors = np.ones(len(index))

    def size(row: int, move: float) -> float:
        nonlocal equity, peak, level
        if row <= first:  # size 1 before the start; equity and peak start at 1 on its row
            return 1.0
        equity *= 1.0 + move
        peak = max(peak, equity)
        drawdown = 1.0 - equity / peak
        enter = sum(drawdown >= trigger - 1e-12 for trigger in triggers)
        leave = sum(drawdown >= trigger - float(buffer) - 1e-12 for trigger in triggers)
        level = min(max(level, enter), leave)
        factors[row] = 1.0 if level == 0 else float(sizes[level - 1])
        return factors[row]

    model_returns(legs, size)
    return _per_row(slots, pd.Series(factors, index=index))


@_makes("event")
def drawdown_ladder(triggers: list[float], sizes: list[float], buffer: float = 0.0, start: str | None = None) -> Part:
    """Event overlay: cut the whole book in steps as its model equity falls from its peak.

    The book's model return on row t is what its shares earn over the night and the day, at the size in force when they
    were decided (``model_returns``). Drawdown d from the running peak: at d >= triggers[i] the size drops to sizes[i]
    (the deepest trigger reached); it steps back up only once d is ``buffer`` below a trigger.
    ``triggers`` rise strictly in (0, 1), ``sizes`` fall strictly in (0, 1], 0 <= buffer < triggers[0]. Equity and
    peak start at the first row, or with ``start`` (a date, "2026-12-15") at the first row on or after it, with size 1
    before it: so a live book and backtests that begin on other dates agree from that date. It is ``full_history``."""
    where = "drawdown_ladder"
    if isinstance(triggers, str) or isinstance(sizes, str):
        raise ValueError(f"{where}: triggers and sizes must be lists of numbers")
    triggers = [_number(where, "each trigger", value) for value in triggers]
    sizes = [_number(where, "each size", value) for value in sizes]
    if not triggers or len(triggers) != len(sizes):
        raise ValueError(f"{where}: triggers and sizes must have the same nonzero length")
    if not all(0 < value < 1 for value in triggers) or any(a >= b for a, b in zip(triggers, triggers[1:])):
        raise ValueError(f"{where}: triggers must rise strictly and lie between 0 and 1, not {triggers}")
    if not all(0 < value <= 1 for value in sizes) or any(a <= b for a, b in zip(sizes, sizes[1:])):
        raise ValueError(f"{where}: sizes must fall strictly and lie in (0, 1], not {sizes}")
    buffer = _number(where, "buffer", buffer, low=0.0)
    if buffer >= triggers[0]:
        raise ValueError(f"{where}: buffer must be below the first trigger {triggers[0]}, not {buffer}")
    if start is not None:
        try:
            start = str(pd.Timestamp(str(start)).date())
        except (TypeError, ValueError):
            raise ValueError(f"{where}: start must be a date such as \"2026-12-15\", not {start!r}") from None
    return Part(fn=_drawdown_ladder, params=(("buffer", buffer), ("sizes", sizes), ("start", start),
                                             ("triggers", triggers)), full_history=True, name="drawdown_ladder")


#: The blocks that work on each row of weights alone, so on a row per decision too (``t.times``): run function and kind.
BY_ROW = {"weighted_sum": (weighted_sum, "combiner"), "priority": (_priority, "combiner"),
          "gross_cap": (_gross_cap, "overlay"), "scale": (_scale, "overlay"),
          "weekday_scale": (_weekday_scale, "overlay"), "symbol_caps": (_symbol_caps, "event"),
          "pair_netting": (_pair_netting, "event")}

__all__ = ["atr_gate", "dispersion_scale", "drawdown_brake", "drawdown_ladder", "event_window", "gross_cap", "hedge",
           "interval_cap", "inverse_vol", "min_change", "pair_netting", "priority", "rebalance", "scale", "stress_scale",
           "symbol_caps", "to_slots", "vol_ratio", "vol_target", "weekday_scale", "weighted_sum"]
