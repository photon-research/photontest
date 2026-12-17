"""Small numerical kernels whose semantics are explicitly RealTest-specific."""
from __future__ import annotations

from functools import lru_cache
import math

import numba as nb
import numpy as np

from photontest.own_bars import bar_rows


def realtest_ema_2d(
    values: np.ndarray, window: int, dtype=np.float32
) -> np.ndarray:
    """EMA seeded by the first full-window arithmetic mean."""
    x2d = np.asarray(values, dtype=np.float64)
    days, symbols = x2d.shape
    out = np.full((days, symbols), np.nan, dtype=np.float64)
    if window <= 1:
        return x2d.astype(dtype, copy=True)
    alpha = 2.0 / (float(window) + 1.0)
    for symbol in range(symbols):
        column = x2d[:, symbol]
        finite_indices = np.flatnonzero(np.isfinite(column))
        if finite_indices.size < window:
            continue
        seed_indices = finite_indices[:window]
        seed_at = int(seed_indices[-1])
        previous = float(np.mean(column[seed_indices]))
        out[seed_at, symbol] = previous
        for row in range(seed_at + 1, days):
            value = column[row]
            if not np.isfinite(value):
                out[row, symbol] = previous
                continue
            previous = alpha * float(value) + (1.0 - alpha) * previous
            out[row, symbol] = previous
    return out.astype(dtype, copy=False)


def realtest_obv_2d(
    close: np.ndarray, volume: np.ndarray, window: int, dtype=np.float32
) -> np.ndarray:
    """Windowed signed-volume ratio on RealTest's -100..100 scale."""
    close64 = np.asarray(close, dtype=np.float64)
    volume64 = np.asarray(volume, dtype=np.float64)
    days, symbols = close64.shape
    out = np.full((days, symbols), np.nan, dtype=np.float64)
    if window < 1:
        return out.astype(dtype, copy=False)
    direction = np.zeros_like(close64)
    direction[1:] = np.sign(close64[1:] - close64[:-1])
    valid = np.isfinite(close64) & np.isfinite(volume64)
    valid[1:] &= np.isfinite(close64[:-1])
    signed = np.where(valid, direction * volume64, 0.0)
    absolute = np.where(valid, volume64, 0.0)
    signed_roll = np.cumsum(signed, axis=0)
    absolute_roll = np.cumsum(absolute, axis=0)
    valid_roll = np.cumsum(valid.astype(np.int64), axis=0)
    if window < days:
        signed_roll[window:] -= signed_roll[:-window]
        absolute_roll[window:] -= absolute_roll[:-window]
        valid_roll[window:] -= valid_roll[:-window]
    ready = np.arange(days)[:, None] >= window - 1
    usable = ready & (valid_roll == window) & (absolute_roll > 0.0)
    np.divide(
        100.0 * signed_roll,
        absolute_roll,
        out=out,
        where=usable,
    )
    return out.astype(dtype, copy=False)


REALTEST_WINDOW_FUNCTIONS = frozenset(
    f"rt_{context}_{kind}" for context in ("inline", "stored")
    for kind in ("ema", "atr", "rsi", "rsif", "adx")
)


REALTEST_SERIES_FUNCTIONS = REALTEST_WINDOW_FUNCTIONS | frozenset({
    "rt_whentrue", "rt_sumsince", "rt_peak", "rt_peakbars", "rt_trough", "rt_troughbars",
    "rt_product", "rt_sequence", "rt_rank", "rt_percentrank", "rt_rankn",
    "rt_percentrankn", "rt_yint", "rt_sigspike", "rt_slope", "rt_linreg", "rt_stderr", "rt_hvol",
    "rt_skewness", "rt_counttrue", "rt_cross", "rt_ma", "rt_sum",
})


def realtest_series_2d(name, values, *params, dtype=np.float64, use_available_bars=False):
    """Native-confirmed causal transforms over already prepared numeric matrices."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    rows, columns = values.shape

    def integer(value, minimum=1):
        if value is None:
            raise ValueError(f"{name} requires a literal integer >= {minimum}")
        number = float(value)
        if not np.isfinite(number) or number != int(number) or number < minimum:
            raise ValueError(f"{name} requires a literal integer >= {minimum}")
        return int(number)

    if name in REALTEST_WINDOW_FUNCTIONS:
        period = integer(params[0])
        context, kind = name.split("_")[1:]
        high, low = params[1:3] if kind in {"atr", "adx"} else (None, None)
        # Optional trailing EMA precision (percent); absent means the default.
        base = 5 if kind in {"atr", "adx"} else 3
        precision = float(params[base]) if len(params) > base else DEFAULT_EMA_PRECISION_PCT
        return realtest_inline_2d(kind, values, period, high, low, physical=params[base - 2],
                                  stored=context == "stored", use_available_bars=bool(params[base - 1]),
                                  precision=precision, dtype=dtype)

    if name in {"rt_rankn", "rt_percentrankn"}:
        from photontest.engine.rt_funcs import rankn_2d, percentrankn_2d

        target, count = params[:2]
        count = integer(count)
        physical = params[2] if len(params) > 2 else None
        result = (rankn_2d(values, rank=target, window=count, physical=physical) if name == "rt_rankn"
                  else percentrankn_2d(values, pctl=target, window=count, physical=physical))
        return result.astype(dtype, copy=False)

    if name == "rt_sum":
        from photontest.indicators_v2 import _roll_sum_2d

        window = integer(params[0])
        physical = bar_rows(params[1]) if len(params) > 1 else np.isfinite(values)
        if physical.all():
            result = _roll_sum_2d(values, window, dtype, use_available_bars=use_available_bars)
            if not use_available_bars:
                result[:window - 1] = 0
            return result
        for column in range(columns):
            present = np.flatnonzero(physical[:, column])
            result = _roll_sum_2d(values[present, column, None], window, dtype,
                                  use_available_bars=use_available_bars)[:, 0]
            if not use_available_bars:
                result[:window - 1] = 0
            out[present, column] = result
        return out.astype(dtype, copy=False)

    if name == "rt_ma":
        from photontest.indicators_v2 import sma_2d

        window = integer(params[0])
        physical = bar_rows(params[1]) if len(params) > 1 else np.isfinite(values)

        def average_physical(bars):
            result = sma_2d(bars, window, use_available_bars=use_available_bars, dtype=dtype)
            if use_available_bars:
                # A missing expression value on a physical price bar remains
                # unavailable; partial startup does not skip values in a window.
                missing = np.cumsum(~np.isfinite(bars), axis=0)
                if window < len(bars):
                    missing[window:] -= missing[:-window].copy()
                result[missing > 0] = np.nan
            return result

        if physical.all():
            return average_physical(values)
        # Native MA counts each symbol's physical bars, independently of the
        # union calendar. Only UseAvailableBars opts into partial startup.
        for column in range(columns):
            present = np.flatnonzero(physical[:, column])
            out[present, column] = average_physical(values[present, column, None])[:, 0]
        return out.astype(dtype, copy=False)

    if name in {'rt_whentrue', 'rt_sumsince'}:
        data, count, occurrence = params
        count, occurrence = integer(count, 0), integer(occurrence)
        if name == 'rt_sumsince':
            out[:] = 0
        if name == 'rt_sumsince' and count == 0 and occurrence == 1:
            # Accumulate each segment once. Trigger values are excluded; a NaN
            # poisons only the current segment, and the next trigger resets it.
            total = np.zeros(columns)
            active = np.zeros(columns, dtype=bool)
            for row in range(rows):
                trigger = np.isfinite(values[row]) & (values[row] != 0)
                active |= trigger
                np.add(total, data[row], out=total, where=active & ~trigger)
                total[trigger] = 0
                out[row] = total
        else:
            for col in range(columns):
                matches = []
                for row in range(rows):
                    condition = values[row, col]
                    if np.isfinite(condition) and condition != 0:
                        matches.append(row)
                    if len(matches) >= occurrence:
                        selected = matches[-occurrence]
                        if count == 0 or selected >= row-count+1:
                            out[row, col] = (np.sum(data[selected+1:row+1, col])
                                             if name == 'rt_sumsince' else data[selected, col])
    elif name in {'rt_peak','rt_peakbars','rt_trough','rt_troughbars'}:
        reversal = float(params[0])
        if not np.isfinite(reversal) or reversal <= 0:
            raise ValueError(f"{name} requires a positive reversal")
        reversal = reversal / 100
        occurrence = integer(params[1]) if len(params)>1 else 1
        for col in range(columns):
            direction, extreme_at, extreme = 0, -1, np.nan
            peaks, troughs = [], []
            for row in range(rows):
                value = values[row, col]
                if not np.isfinite(value):
                    continue
                if extreme_at < 0:
                    extreme_at, extreme = row, value
                elif direction == 0:
                    if value != extreme:
                        direction = 1 if value > extreme else -1
                        extreme_at, extreme = row, value
                elif direction > 0:
                    if value >= extreme:
                        extreme_at, extreme = row, value
                    elif value <= extreme*(1-reversal):
                        peaks.append((extreme_at, extreme))
                        direction, extreme_at, extreme = -1, row, value
                else:
                    if value <= extreme:
                        extreme_at, extreme = row, value
                    elif value >= extreme*(1+reversal):
                        troughs.append((extreme_at, extreme))
                        direction, extreme_at, extreme = 1, row, value
                history = peaks if name in {'rt_peak','rt_peakbars'} else troughs
                if len(history) >= occurrence:
                    selected, price = history[-occurrence]
                    out[row,col] = row-selected if name.endswith('bars') else price
    elif name == 'rt_percentrank' and use_available_bars:
        # PercentRank(x, min(BarNum, n)): the window is each symbol's last min(BarNum, n)
        # physical bars (params[1] is C); one bar reads 1 (native g_pr_minbn, g_pr_avg).
        count, physical = integer(params[0]), bar_rows(params[1])
        for col in range(columns):
            present = np.flatnonzero(physical[:, col])
            series = values[present, col]
            for k, row in enumerate(present):
                window = series[max(0, k - count + 1):k + 1]
                if np.isfinite(window).all():
                    size = len(window)
                    rank = 1 + np.count_nonzero(window > window[-1])
                    out[row, col] = 1 if size == 1 else 100 * (size - rank) / (size - 1)
    elif name == 'rt_counttrue':
        count = integer(params[0], 0)
        truth = np.isfinite(values) & (values != 0)
        out[:] = np.cumsum(truth, axis=0)
        if count and count < rows:
            out[count:] -= out[:-count].copy()
    elif name == 'rt_cross':
        other = params[0]
        valid = np.isfinite(values[1:]) & np.isfinite(other[1:]) & np.isfinite(values[:-1]) & np.isfinite(other[:-1])
        out[1:] = np.where(valid, (values[1:] > other[1:]) & (values[:-1] <= other[:-1]), np.nan)
    elif name == 'rt_hvol':
        count, ppy = integer(params[0]), float(params[1])
        if not np.isfinite(ppy) or ppy <= 0:
            raise ValueError('RealTest HVOL requires a positive periods-per-year literal')
        returns = np.full_like(values,np.nan)
        valid = (values[1:] > 0) & (values[:-1] > 0)
        ratios = np.divide(values[1:],values[:-1],out=np.ones_like(values[1:]),where=valid)
        returns[1:] = np.where(valid,np.log(ratios),np.nan)
        for row in range(count,rows):
            window = returns[row-count+1:row+1]
            finite = np.isfinite(window).all(axis=0)
            out[row,finite] = np.std(window[:,finite],axis=0)*100*np.sqrt(ppy)
    else:
        if name == 'rt_sequence':
            count = integer(params[0])
            conditions = (values, *params[1:])
        elif name in {'rt_yint','rt_slope','rt_linreg','rt_stderr'}:
            count = integer(params[-1])
            independent = params[0] if len(params)==2 else None
        else:
            count = integer(params[0])
        if name == 'rt_sigspike':
            changes = np.full_like(values, np.nan)
            np.divide(100*(values[1:]-values[:-1]), values[:-1],
                      out=changes[1:], where=values[:-1]!=0)
        for row in range(count-1, rows):
            start = row-count+1
            for col in range(columns):
                window = values[start:row+1,col]
                if name == 'rt_sequence':
                    at = start-1
                    for condition in conditions:
                        found = np.flatnonzero(np.isfinite(condition[at+1:row+1,col]) & (condition[at+1:row+1,col] != 0))
                        if not found.size:
                            break
                        at += int(found[0])+1
                    else:
                        out[row,col] = 1
                        continue
                    out[row,col] = 0
                elif name == 'rt_sigspike':
                    if row < count+1:
                        continue
                    previous = changes[row-count:row,col]
                    if np.isfinite(previous).all():
                        sigma = np.std(previous)
                        out[row,col] = changes[row,col]/sigma if sigma != 0 else np.nan
                elif np.isfinite(window).all():
                    if name == 'rt_product':
                        out[row,col] = np.prod(window)
                    elif name == 'rt_skewness':
                        centered = window-np.mean(window)
                        variance = np.mean(centered**2)
                        out[row,col] = np.mean(centered**3)/variance**1.5 if variance > 0 else np.nan
                    elif name in {'rt_rank','rt_percentrank'}:
                        rank = 1+np.count_nonzero(window > window[-1])
                        out[row,col] = rank if name=='rt_rank' else (1 if count==1 else 100*(count-rank)/(count-1))
                    elif name in {'rt_yint','rt_slope','rt_linreg','rt_stderr'}:
                        x = np.arange(count) if independent is None else independent[start:row+1,col]
                        if np.isfinite(x).all():
                            centered = x-np.mean(x)
                            denominator = np.sum(centered**2)
                            if denominator != 0:
                                slope = np.sum(centered*(window-np.mean(window)))/denominator
                                intercept = np.mean(window)-slope*np.mean(x)
                                if name == 'rt_yint':
                                    out[row,col] = intercept
                                elif name == 'rt_slope':
                                    out[row,col] = slope
                                elif name == 'rt_linreg':
                                    out[row,col] = intercept+slope*x[-1]
                                elif count > 2:
                                    out[row,col] = np.sqrt(np.sum((window-(intercept+slope*x))**2)/(count-2))
    return out.astype(dtype, copy=False)


# Native controls tt_rules/a*: finite precision applies to inline calls, while
# stored Data items retain a whole-history recurrence. RealTest's "EMA precision"
# is 0.005 %; Settings EMAPrecision / rt_ema_precision_pct (a PhotonTest
# extension) change it, and 0 means no window (full-history recursion).
DEFAULT_EMA_PRECISION_PCT = 0.005


def _precision_window_size(period, equivalent, precision):
    """Finite-precision window length in bars (never shorter than the period)."""
    return max(period, round(math.log(precision / 100 * equivalent / 2) /
                             math.log1p(-2 / (equivalent + 1))))


@lru_cache(maxsize=None)
def _precision_weights(period, alpha, equivalent, zero_seed=False, precision=DEFAULT_EMA_PRECISION_PCT):
    if not precision:
        return None
    size = _precision_window_size(period, equivalent, precision)
    if zero_seed:
        # The zero-seeded (RSI) window always keeps at least one change; a coarse
        # precision such as 100 % with RSI(1) would otherwise leave no weights.
        size = max(size, 2)
        return alpha * (1 - alpha) ** np.arange(size - 2, -1, -1, dtype=np.float64)
    weights = alpha * (1 - alpha) ** np.arange(size - 1, -1, -1, dtype=np.float64)
    weights[:period] = (1 - alpha) ** (size - period) / period
    return weights


@nb.njit(cache=True)
def _seeded_smoothing(values, period, alpha):
    out = np.empty(len(values), dtype=np.float64)
    total = 0.0
    previous = 0.0
    for row in range(len(values)):
        if row < period:
            total += values[row]
            previous = total / (row + 1)
        else:
            previous += alpha * (values[row] - previous)
        out[row] = previous
    return out


def _finite_smoothing(values, period, alpha, equivalent, stored, precision):
    out = _seeded_smoothing(values, period, alpha)
    weights = None if stored or equivalent <= 1 else _precision_weights(
        period, alpha, equivalent, precision=precision)
    if weights is not None:
        size = len(weights)
        if len(values) >= size:
            out[size - 1:] = np.convolve(values, weights[::-1], mode='valid')
    return out


@nb.njit(cache=True)
def _adx_window(high, low, period, start, end):
    plus = 0.0
    minus = 0.0
    adx = 0.0
    for row in range(start + 1, end + 1):
        up = high[row] - high[row - 1]
        down = low[row - 1] - low[row]
        positive = up if up > down and up > 0 else 0.0
        negative = down if down > up and down > 0 else 0.0
        age = row - start
        if age <= period:
            plus += positive / period
            minus += negative / period
        else:
            plus += (positive - plus) / period
            minus += (negative - minus) / period
        if age >= period:
            total = plus + minus
            dx = 100 * abs(plus - minus) / total if total else 0.0
            if age < 2 * period:
                adx += dx / period
            else:
                adx += (dx - adx) / period
    return adx


@nb.njit(cache=True)
def _adx_precision_column(high, low, period, size, stored):
    out = np.full(len(high), np.nan)
    plus = 0.0
    minus = 0.0
    adx = 0.0
    for row in range(1, len(high)):
        up = high[row] - high[row - 1]
        down = low[row - 1] - low[row]
        positive = up if up > down and up > 0 else 0.0
        negative = down if down > up and down > 0 else 0.0
        if row <= period:
            plus += positive / period
            minus += negative / period
        else:
            plus += (positive - plus) / period
            minus += (negative - minus) / period
        if row >= period:
            total = plus + minus
            dx = 100 * abs(plus - minus) / total if total else 0.0
            if row < 2 * period:
                adx += dx / period
            else:
                adx += (dx - adx) / period
        if row >= 2 * period + 1:
            out[row] = (adx if stored or row < size else
                        _adx_window(high, low, period, row - size + 1, row))
    return out


def realtest_inline_2d(kind, values, period, high=None, low=None, *, physical=None,
                       stored=False, use_available_bars=False,
                       precision=DEFAULT_EMA_PRECISION_PCT, dtype=np.float64):
    """Native EMA family on each symbol's physical bars; see tt_rules/a/README.md.

    EMA, ATR and RSI use finite filters. ADX is nonlinear and resets its two
    Wilder stages over each precision window. No input-price rounding occurs here.
    ``precision`` is the EMA precision in percent; 0 disables the window.

    RSI is 100 when a window has gains and no losses (Wilder's definition;
    native RealTest returns 0 there, a RealTest bug). A window with no move
    at all stays 0, as native RealTest gives.
    """
    values = np.asarray(values, dtype=np.float64)
    physical = values if physical is None else np.asarray(physical)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for col in range(values.shape[1]):
        present = np.flatnonzero(np.isfinite(physical[:, col]))
        x = values[present, col]
        if kind == 'ema':
            finite = np.flatnonzero(np.isfinite(x))
            if not len(finite):
                continue
            # Nested EMA waits for the first value of its input, not bar 1.
            present, x = present[finite[0]:], x[finite[0]:]
            result = (x.copy() if period == 1 else
                      _finite_smoothing(x, period, 2 / (period + 1), period, stored, precision))
            if not use_available_bars:
                result[:period - 1] = np.nan
        elif kind == 'atr':
            if not len(x):
                continue
            h = np.asarray(high)[present, col].astype(np.float64)
            l = np.asarray(low)[present, col].astype(np.float64)
            tr = np.maximum(h - l, np.maximum(abs(h - np.r_[x[0], x[:-1]]),
                                             abs(l - np.r_[x[0], x[:-1]])))
            result = _finite_smoothing(tr, period, 1 / period, 2 * period, stored, precision)
            weights = None if stored else _precision_weights(period, 1 / period, 2 * period,
                                                             precision=precision)
            if weights is not None:
                size = len(weights)
                if len(x) >= size:
                    # A reset window cannot read its preceding close.
                    result[size - 1:] += weights[0] * (h[:len(x) - size + 1] -
                        l[:len(x) - size + 1] - tr[:len(x) - size + 1])
            if not use_available_bars:
                # ATR(n) needs n true ranges, and the first bar has no prior close (stored and inline alike)
                result[:max(1, period)] = np.nan
        elif kind in {'rsi', 'rsif'}:
            if kind == 'rsif' and stored:
                finite = np.flatnonzero(np.isfinite(x))
                if not len(finite):
                    continue
                # Stored RsiF seeds from its first usable expression value.
                # Inline RsiF keeps NaNs until its precision window clears.
                present, x = present[finite[0]:], x[finite[0]:]
            changes = np.diff(x, prepend=x[0]) if len(x) else x
            gain = np.maximum(changes, 0)
            loss = np.maximum(-changes, 0)
            # A zero initial state, not an arithmetic-mean seed.
            gain = _seeded_smoothing(gain, 1, 1 / period)
            loss = _seeded_smoothing(loss, 1, 1 / period)
            weights = None if stored or not len(x) else _precision_weights(
                period, 1 / period, 2 * period, zero_seed=True, precision=precision)
            if weights is not None:
                size = len(weights) + 1
                if len(x) >= size:
                    gain[size - 1:] = np.convolve(np.maximum(changes[1:], 0), weights[::-1], mode='valid')
                    loss[size - 1:] = np.convolve(np.maximum(-changes[1:], 0), weights[::-1], mode='valid')
            # Zero loss: 100 when there are gains; a flat window stays 0 (stored RsiF: 100).
            zero_loss = np.where(gain > 0, 100.0, 100.0 if kind == 'rsif' and stored else 0.0)
            result = np.divide(100 * gain, gain + loss, out=zero_loss, where=loss != 0)
            if kind == 'rsi':
                result[:period] = np.nan
            elif stored:
                result[:period - 1] = np.nan
        elif kind == 'adx':
            weights = _precision_weights(period, 1 / period, 3 * period, precision=precision)
            size = len(x) + 1 if weights is None else len(weights)
            result = _adx_precision_column(np.asarray(high)[present, col].astype(np.float64),
                np.asarray(low)[present, col].astype(np.float64), period, size, stored)
        else:
            raise ValueError(f'Unknown native EMA-family indicator: {kind}')
        out[present, col] = result
    return out.astype(dtype, copy=False)


__all__ = ["realtest_ema_2d", "realtest_obv_2d", "realtest_series_2d", "realtest_inline_2d"]
