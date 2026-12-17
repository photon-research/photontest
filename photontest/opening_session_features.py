from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from photontest.equity_session_model import build_equity_session_partitions, compute_equity_segment_bounds
from photontest.bar_context import build_bar_context_vectors
from photontest.timeframe import make_timeframe_config

OPENING_SESSION_FEATURE_NAMES: tuple[str, ...] = (
    "overnight_gap_pct",
    "prev_day_range_pct",
    "prev_day_close_location",
    "adv_20",
    "open_5m_return",
    "open_5m_dollar_vol",
    "open_15m_return",
    "same_clock_rvol_5m",
    "same_clock_rvol_15m",
    "or5_range_atr",
    "or15_range_atr",
)

_TIMEFRAME_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


class OpeningSessionFeatureError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpeningSessionFeaturePack:
    session_ids: np.ndarray
    bar_time: np.ndarray
    session_starts: np.ndarray
    session_ends: np.ndarray
    session_feature_values: dict[str, np.ndarray]
    feature_matrices: dict[str, np.ndarray]


def _session_bounds(session_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(session_id) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, session_id[1:] != session_id[:-1]])
    ends = np.r_[starts[1:], len(session_id)]
    return starts.astype(np.int64, copy=False), ends.astype(np.int64, copy=False)


def _window_nanmax(window: np.ndarray) -> np.ndarray:
    valid = np.isfinite(window)
    out = np.full(window.shape[1], np.nan, dtype=np.float64)
    if not np.any(valid):
        return out
    cols = np.any(valid, axis=0)
    if np.any(cols):
        masked = np.where(valid[:, cols], window[:, cols], -np.inf)
        out[cols] = masked.max(axis=0)
    return out


def _window_nanmin(window: np.ndarray) -> np.ndarray:
    valid = np.isfinite(window)
    out = np.full(window.shape[1], np.nan, dtype=np.float64)
    if not np.any(valid):
        return out
    cols = np.any(valid, axis=0)
    if np.any(cols):
        masked = np.where(valid[:, cols], window[:, cols], np.inf)
        out[cols] = masked.min(axis=0)
    return out


def _strict_prev_window_mean(values: np.ndarray, lookback: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if lookback <= 0 or values.shape[0] <= lookback:
        return out
    for row in range(lookback, values.shape[0]):
        window = values[row - lookback : row]
        cols = np.all(np.isfinite(window), axis=0)
        if np.any(cols):
            out[row, cols] = window[:, cols].mean(axis=0)
    return out


def _bars_required(target_minutes: int, base_minutes: int) -> int | None:
    if base_minutes <= 0 or target_minutes <= 0:
        return None
    if target_minutes % base_minutes != 0:
        return None
    return target_minutes // base_minutes


def _extract_required_ohlcv(matrices: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        open_mat = np.asarray(matrices["O"], dtype=np.float64)
        high_mat = np.asarray(matrices["H"], dtype=np.float64)
        low_mat = np.asarray(matrices["L"], dtype=np.float64)
        close_mat = np.asarray(matrices["C"], dtype=np.float64)
        volume_mat = np.asarray(matrices["V"], dtype=np.float64)
    except KeyError as exc:
        raise OpeningSessionFeatureError(
            f"opening-session helpers require OHLCV matrix '{exc.args[0]}'"
        ) from exc
    return open_mat, high_mat, low_mat, close_mat, volume_mat


def _feature_matrix(
    values: np.ndarray,
    available_from_rows: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    shape: tuple[int, int],
    *,
    dtype: np.dtype,
) -> np.ndarray:
    matrix = np.full(shape, np.nan, dtype=dtype)
    for session_idx, (_start, end) in enumerate(zip(starts, ends, strict=False)):
        start_row = int(available_from_rows[session_idx])
        if start_row < 0:
            continue
        matrix[start_row:int(end), :] = values[session_idx].astype(dtype, copy=False)
    return matrix


def _resolve_opening_windows(
    *,
    dates: pd.DatetimeIndex,
    timeframe: str,
    market: str,
    bars_per_session: int | None,
    session_boundary_time: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if str(market or "equity").strip().lower() == "equity":
        partitions = build_equity_session_partitions(dates)
        rth_starts, rth_ends = compute_equity_segment_bounds(
            partitions.rth_mask,
            partitions.trading_day_starts,
            partitions.trading_day_ends,
        )
        return (
            partitions.trading_day_ids,
            partitions.bar_time,
            partitions.trading_day_starts,
            partitions.trading_day_ends,
            rth_starts,
            rth_ends,
        )

    ctx = build_bar_context_vectors(
        dates,
        session_boundary_time=session_boundary_time,
        timeframe=timeframe,
        market=market,
        bars_per_session=bars_per_session,
    )
    session_id = np.asarray(ctx["SessionId"], dtype=np.int32)
    bar_time = np.asarray(ctx["BarTime"], dtype=np.int32)
    starts, ends = _session_bounds(session_id)
    return session_id, bar_time, starts, ends, starts.copy(), ends.copy()


def build_opening_session_feature_pack(
    *,
    all_dates: Any,
    matrices: Mapping[str, Any],
    timeframe: str,
    market: str = "equity",
    bars_per_session: int | None = None,
    session_boundary_time: str | None = None,
) -> OpeningSessionFeaturePack:
    tf_config = make_timeframe_config(timeframe=timeframe, market=market, bars_per_session=bars_per_session)
    if not tf_config.is_intraday:
        raise OpeningSessionFeatureError("opening-session helpers currently require intraday data")
    base_minutes = _TIMEFRAME_MINUTES.get(str(tf_config.timeframe).strip().lower())
    if base_minutes is None:
        raise OpeningSessionFeatureError(f"Unsupported intraday timeframe for opening-session helpers: {timeframe!r}")

    open_mat, high_mat, low_mat, close_mat, volume_mat = _extract_required_ohlcv(matrices)
    dates = pd.to_datetime(all_dates)
    if close_mat.shape[0] != len(dates):
        raise OpeningSessionFeatureError("opening-session helpers require matrices aligned with all_dates")

    session_id, bar_time, starts, ends, opening_starts, opening_ends = _resolve_opening_windows(
        dates=dates,
        timeframe=tf_config.timeframe,
        market=market,
        bars_per_session=bars_per_session,
        session_boundary_time=session_boundary_time,
    )
    session_count = len(starts)
    symbol_count = close_mat.shape[1]
    out_dtype = np.float32 if close_mat.dtype == np.float32 else np.float64

    session_open = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    session_high = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    session_low = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    session_close = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    session_dollar_vol = np.full((session_count, symbol_count), np.nan, dtype=np.float64)

    for session_idx, (start, end) in enumerate(zip(opening_starts, opening_ends, strict=False)):
        start_i = int(start)
        end_i = int(end)
        if start_i < 0 or end_i <= start_i:
            continue
        session_open[session_idx] = open_mat[start_i]
        session_close[session_idx] = close_mat[end_i - 1]
        session_high[session_idx] = _window_nanmax(high_mat[start_i:end_i])
        session_low[session_idx] = _window_nanmin(low_mat[start_i:end_i])
        session_dollar_vol[session_idx] = np.nansum(close_mat[start_i:end_i] * volume_mat[start_i:end_i], axis=0)

    overnight_gap = np.full_like(session_open, np.nan)
    prev_day_range_pct = np.full_like(session_open, np.nan)
    prev_day_close_location = np.full_like(session_open, np.nan)
    true_range = np.full_like(session_open, np.nan)

    if session_count:
        true_range[0] = session_high[0] - session_low[0]
    for session_idx in range(1, session_count):
        prev_close = session_close[session_idx - 1]
        prev_range = session_high[session_idx - 1] - session_low[session_idx - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            overnight_gap[session_idx] = np.where(
                np.isfinite(prev_close) & np.isfinite(session_open[session_idx]) & (prev_close != 0.0),
                (session_open[session_idx] / prev_close) - 1.0,
                np.nan,
            )
            prev_day_range_pct[session_idx] = np.where(
                np.isfinite(prev_close) & np.isfinite(prev_range) & (prev_close != 0.0),
                prev_range / prev_close,
                np.nan,
            )
            prev_day_close_location[session_idx] = np.where(
                np.isfinite(prev_range) & (prev_range > 0.0) & np.isfinite(prev_close),
                (prev_close - session_low[session_idx - 1]) / prev_range,
                np.where(np.isfinite(prev_close), 0.5, np.nan),
            )
        session_span = session_high[session_idx] - session_low[session_idx]
        true_range[session_idx] = np.maximum.reduce(
            [
                session_span,
                np.abs(session_high[session_idx] - prev_close),
                np.abs(session_low[session_idx] - prev_close),
            ]
        )

    adv20 = _strict_prev_window_mean(session_dollar_vol, 20)
    atr20 = _strict_prev_window_mean(true_range, 20)

    availability_rows: dict[str, np.ndarray] = {
        "overnight_gap_pct": opening_starts.copy(),
        "prev_day_range_pct": opening_starts.copy(),
        "prev_day_close_location": opening_starts.copy(),
        "adv_20": opening_starts.copy(),
    }
    opening_return: dict[int, np.ndarray] = {
        5: np.full_like(session_open, np.nan),
        15: np.full_like(session_open, np.nan),
    }
    opening_dollar_vol: dict[int, np.ndarray] = {
        5: np.full_like(session_open, np.nan),
        15: np.full_like(session_open, np.nan),
    }
    opening_range: dict[int, np.ndarray] = {
        5: np.full_like(session_open, np.nan),
        15: np.full_like(session_open, np.nan),
    }
    terminal_rows: dict[int, np.ndarray] = {
        5: np.full(session_count, -1, dtype=np.int64),
        15: np.full(session_count, -1, dtype=np.int64),
    }

    for target_minutes in (5, 15):
        bars_needed = _bars_required(target_minutes, int(base_minutes))
        if bars_needed is None:
            continue
        for session_idx, (start, end) in enumerate(zip(opening_starts, opening_ends, strict=False)):
            start_i = int(start)
            end_i = int(end)
            if start_i < 0 or end_i <= start_i:
                continue
            if (end_i - start_i) < bars_needed:
                continue
            terminal_idx = start_i + bars_needed - 1
            terminal_rows[target_minutes][session_idx] = terminal_idx
            close_at_terminal = close_mat[terminal_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                opening_return[target_minutes][session_idx] = np.where(
                    np.isfinite(session_open[session_idx]) & np.isfinite(close_at_terminal) & (session_open[session_idx] != 0.0),
                    (close_at_terminal / session_open[session_idx]) - 1.0,
                    np.nan,
                )
            opening_window = slice(start_i, start_i + bars_needed)
            opening_dollar_vol[target_minutes][session_idx] = np.nansum(
                close_mat[opening_window] * volume_mat[opening_window],
                axis=0,
            )
            opening_range[target_minutes][session_idx] = (
                _window_nanmax(high_mat[opening_window]) - _window_nanmin(low_mat[opening_window])
            )
        availability_rows[f"open_{target_minutes}m_return"] = terminal_rows[target_minutes]
        availability_rows[f"open_{target_minutes}m_dollar_vol"] = terminal_rows[target_minutes]
        availability_rows[f"same_clock_rvol_{target_minutes}m"] = terminal_rows[target_minutes]
        availability_rows[f"or{target_minutes}_range_atr"] = terminal_rows[target_minutes]

    with np.errstate(divide="ignore", invalid="ignore"):
        prior_open_5m_dollar = _strict_prev_window_mean(opening_dollar_vol[5], 20)
        prior_open_15m_dollar = _strict_prev_window_mean(opening_dollar_vol[15], 20)
        same_clock_rvol_5m = np.where(
            np.isfinite(prior_open_5m_dollar) & np.isfinite(opening_dollar_vol[5]) & (prior_open_5m_dollar != 0.0),
            opening_dollar_vol[5] / prior_open_5m_dollar,
            np.nan,
        )
        same_clock_rvol_15m = np.where(
            np.isfinite(prior_open_15m_dollar) & np.isfinite(opening_dollar_vol[15]) & (prior_open_15m_dollar != 0.0),
            opening_dollar_vol[15] / prior_open_15m_dollar,
            np.nan,
        )
        or5_range_atr = np.where(
            np.isfinite(atr20) & np.isfinite(opening_range[5]) & (atr20 != 0.0),
            opening_range[5] / atr20,
            np.nan,
        )
        or15_range_atr = np.where(
            np.isfinite(atr20) & np.isfinite(opening_range[15]) & (atr20 != 0.0),
            opening_range[15] / atr20,
            np.nan,
        )

    session_feature_values = {
        "overnight_gap_pct": overnight_gap,
        "prev_day_range_pct": prev_day_range_pct,
        "prev_day_close_location": prev_day_close_location,
        "adv_20": adv20,
        "open_5m_return": opening_return[5],
        "open_5m_dollar_vol": opening_dollar_vol[5],
        "open_15m_return": opening_return[15],
        "open_15m_dollar_vol": opening_dollar_vol[15],
        "same_clock_rvol_5m": same_clock_rvol_5m,
        "same_clock_rvol_15m": same_clock_rvol_15m,
        "or5_range_atr": or5_range_atr,
        "or15_range_atr": or15_range_atr,
    }
    feature_matrices = {
        name: _feature_matrix(
            values,
            availability_rows[name],
            starts,
            ends,
            close_mat.shape,
            dtype=np.dtype(out_dtype),
        )
        for name, values in session_feature_values.items()
    }
    return OpeningSessionFeaturePack(
        session_ids=session_id,
        bar_time=bar_time,
        session_starts=starts,
        session_ends=ends,
        session_feature_values=session_feature_values,
        feature_matrices=feature_matrices,
    )


__all__ = [
    "OPENING_SESSION_FEATURE_NAMES",
    "OpeningSessionFeatureError",
    "OpeningSessionFeaturePack",
    "build_opening_session_feature_pack",
]