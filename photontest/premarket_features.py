from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from photontest.equity_session_model import (
    build_equity_session_partitions,
    compute_equity_segment_bounds,
    resolve_equity_freeze_rows,
)
from photontest.timeframe import make_timeframe_config

PREMARKET_FREEZE_TIME = "09:29"
PREMARKET_FEATURE_NAMES: tuple[str, ...] = (
    "premarket_open",
    "premarket_high",
    "premarket_low",
    "premarket_close",
    "premarket_volume",
    "premarket_dollar_vol",
    "premarket_vwap",
    "premarket_gap_pct",
    "premarket_dollar_vol_vs_adv",
    "premarket_range_atr",
    "premarket_vwap_distance",
    "premarket_close_location",
)


class PremarketFeatureError(RuntimeError):
    pass


@dataclass(frozen=True)
class PremarketFeaturePack:
    session_ids: np.ndarray
    bar_time: np.ndarray
    session_starts: np.ndarray
    session_ends: np.ndarray
    freeze_rows: np.ndarray
    session_feature_values: dict[str, np.ndarray]
    feature_matrices: dict[str, np.ndarray]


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


def _extract_required_ohlcv(matrices: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        open_mat = np.asarray(matrices["O"], dtype=np.float64)
        high_mat = np.asarray(matrices["H"], dtype=np.float64)
        low_mat = np.asarray(matrices["L"], dtype=np.float64)
        close_mat = np.asarray(matrices["C"], dtype=np.float64)
        volume_mat = np.asarray(matrices["V"], dtype=np.float64)
    except KeyError as exc:
        raise PremarketFeatureError(
            f"premarket helpers require OHLCV matrix '{exc.args[0]}'"
        ) from exc
    return open_mat, high_mat, low_mat, close_mat, volume_mat


def _feature_matrix(
    values: np.ndarray,
    freeze_rows: np.ndarray,
    session_ends: np.ndarray,
    shape: tuple[int, int],
    *,
    dtype: np.dtype,
) -> np.ndarray:
    matrix = np.full(shape, np.nan, dtype=dtype)
    for session_idx, end in enumerate(session_ends):
        freeze_row = int(freeze_rows[session_idx])
        if freeze_row < 0:
            continue
        matrix[freeze_row:int(end), :] = values[session_idx].astype(dtype, copy=False)
    return matrix


def build_premarket_feature_pack(
    *,
    all_dates: Any,
    matrices: Mapping[str, Any],
    timeframe: str,
    market: str = "equity",
    bars_per_session: int | None = None,
    freeze_time: str = PREMARKET_FREEZE_TIME,
) -> PremarketFeaturePack:
    tf_config = make_timeframe_config(timeframe=timeframe, market=market, bars_per_session=bars_per_session)
    if not tf_config.is_intraday:
        raise PremarketFeatureError("premarket helpers currently require intraday data")
    if str(market or "equity").strip().lower() != "equity":
        raise PremarketFeatureError("premarket helpers currently require equity market session semantics")

    open_mat, high_mat, low_mat, close_mat, volume_mat = _extract_required_ohlcv(matrices)
    dates = pd.to_datetime(all_dates)
    if close_mat.shape[0] != len(dates):
        raise PremarketFeatureError("premarket helpers require matrices aligned with all_dates")

    partitions = build_equity_session_partitions(dates)
    session_ids = partitions.trading_day_ids
    bar_time = partitions.bar_time
    starts = partitions.trading_day_starts
    ends = partitions.trading_day_ends
    freeze_rows = resolve_equity_freeze_rows(partitions, freeze_time=freeze_time)
    premarket_starts, _premarket_ends = compute_equity_segment_bounds(partitions.premarket_mask, starts, ends)
    rth_starts, rth_ends = compute_equity_segment_bounds(partitions.rth_mask, starts, ends)
    session_count = len(starts)
    symbol_count = close_mat.shape[1]
    out_dtype = np.float32 if close_mat.dtype == np.float32 else np.float64

    rth_close = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    rth_high = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    rth_low = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    rth_dollar_vol = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    for session_idx, (start, end) in enumerate(zip(rth_starts, rth_ends, strict=False)):
        start_i = int(start)
        end_i = int(end)
        if start_i < 0 or end_i <= start_i:
            continue
        rth_close[session_idx] = close_mat[end_i - 1]
        rth_high[session_idx] = _window_nanmax(high_mat[start_i:end_i])
        rth_low[session_idx] = _window_nanmin(low_mat[start_i:end_i])
        rth_dollar_vol[session_idx] = np.nansum(close_mat[start_i:end_i] * volume_mat[start_i:end_i], axis=0)

    true_range = np.full_like(rth_close, np.nan)
    if session_count:
        true_range[0] = rth_high[0] - rth_low[0]
    for session_idx in range(1, session_count):
        prev_close = rth_close[session_idx - 1]
        session_span = rth_high[session_idx] - rth_low[session_idx]
        true_range[session_idx] = np.maximum.reduce(
            [
                session_span,
                np.abs(rth_high[session_idx] - prev_close),
                np.abs(rth_low[session_idx] - prev_close),
            ]
        )

    adv20 = _strict_prev_window_mean(rth_dollar_vol, 20)
    atr20 = _strict_prev_window_mean(true_range, 20)

    feature_values = {
        name: np.full((session_count, symbol_count), np.nan, dtype=np.float64)
        for name in PREMARKET_FEATURE_NAMES
    }
    for session_idx, (session_start, freeze_row) in enumerate(zip(premarket_starts, freeze_rows, strict=False)):
        start_i = int(session_start)
        freeze_i = int(freeze_row)
        if start_i < 0 or freeze_i < start_i:
            continue
        window = slice(start_i, freeze_i + 1)
        feature_values["premarket_open"][session_idx] = open_mat[start_i]
        feature_values["premarket_high"][session_idx] = _window_nanmax(high_mat[window])
        feature_values["premarket_low"][session_idx] = _window_nanmin(low_mat[window])
        feature_values["premarket_close"][session_idx] = close_mat[freeze_i]
        feature_values["premarket_volume"][session_idx] = np.nansum(volume_mat[window], axis=0)
        feature_values["premarket_dollar_vol"][session_idx] = np.nansum(close_mat[window] * volume_mat[window], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            feature_values["premarket_vwap"][session_idx] = np.where(
                feature_values["premarket_volume"][session_idx] != 0.0,
                feature_values["premarket_dollar_vol"][session_idx] / feature_values["premarket_volume"][session_idx],
                np.nan,
            )

        prev_close = rth_close[session_idx - 1] if session_idx > 0 else np.full(symbol_count, np.nan, dtype=np.float64)
        premarket_range = feature_values["premarket_high"][session_idx] - feature_values["premarket_low"][session_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            feature_values["premarket_gap_pct"][session_idx] = np.where(
                np.isfinite(prev_close) & np.isfinite(feature_values["premarket_close"][session_idx]) & (prev_close != 0.0),
                (feature_values["premarket_close"][session_idx] / prev_close) - 1.0,
                np.nan,
            )
            feature_values["premarket_dollar_vol_vs_adv"][session_idx] = np.where(
                np.isfinite(adv20[session_idx]) & np.isfinite(feature_values["premarket_dollar_vol"][session_idx]) & (adv20[session_idx] != 0.0),
                feature_values["premarket_dollar_vol"][session_idx] / adv20[session_idx],
                np.nan,
            )
            feature_values["premarket_range_atr"][session_idx] = np.where(
                np.isfinite(atr20[session_idx]) & np.isfinite(premarket_range) & (atr20[session_idx] != 0.0),
                premarket_range / atr20[session_idx],
                np.nan,
            )
            feature_values["premarket_vwap_distance"][session_idx] = np.where(
                np.isfinite(feature_values["premarket_vwap"][session_idx])
                & np.isfinite(feature_values["premarket_close"][session_idx])
                & (feature_values["premarket_vwap"][session_idx] != 0.0),
                (feature_values["premarket_close"][session_idx] / feature_values["premarket_vwap"][session_idx]) - 1.0,
                np.nan,
            )
            feature_values["premarket_close_location"][session_idx] = np.where(
                np.isfinite(premarket_range) & (premarket_range > 0.0) & np.isfinite(feature_values["premarket_close"][session_idx]),
                (feature_values["premarket_close"][session_idx] - feature_values["premarket_low"][session_idx]) / premarket_range,
                np.where(np.isfinite(feature_values["premarket_close"][session_idx]), 0.5, np.nan),
            )

    feature_matrices = {
        name: _feature_matrix(
            values,
            freeze_rows,
            ends,
            close_mat.shape,
            dtype=np.dtype(out_dtype),
        )
        for name, values in feature_values.items()
    }
    return PremarketFeaturePack(
        session_ids=session_ids,
        bar_time=bar_time,
        session_starts=starts,
        session_ends=ends,
        freeze_rows=freeze_rows,
        session_feature_values=feature_values,
        feature_matrices=feature_matrices,
    )


__all__ = [
    "PREMARKET_FEATURE_NAMES",
    "PREMARKET_FREEZE_TIME",
    "PremarketFeatureError",
    "PremarketFeaturePack",
    "build_premarket_feature_pack",
]