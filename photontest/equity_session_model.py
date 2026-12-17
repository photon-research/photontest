from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _parse_clock_minutes(value: str, *, field_name: str) -> int:
    raw = str(value or "").strip()
    if not raw or ":" not in raw:
        raise ValueError(f"{field_name} must use HH:MM format")
    hour_text, minute_text = raw.split(":", 1)
    hour = int(hour_text)
    minute = int(minute_text)
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError(f"{field_name} must be between 00:00 and 23:59")
    return hour * 60 + minute


def _to_datetime_index(all_dates: Any) -> pd.DatetimeIndex:
    idx = pd.to_datetime(all_dates, errors="coerce")
    dt = pd.DatetimeIndex(idx)
    if dt.isna().any():
        raise ValueError("all_dates contains invalid datetime entries.")
    return dt


def _session_bounds(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(values) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    ends = np.r_[starts[1:], len(values)]
    return starts.astype(np.int64, copy=False), ends.astype(np.int64, copy=False)


@dataclass(frozen=True)
class EquitySessionPartitions:
    trading_day_ids: np.ndarray
    bar_time: np.ndarray
    trading_day_starts: np.ndarray
    trading_day_ends: np.ndarray
    premarket_mask: np.ndarray
    rth_mask: np.ndarray
    postmarket_mask: np.ndarray
    premarket_open_code: int
    rth_open_code: int
    rth_close_code: int


def build_equity_session_partitions(
    all_dates: Any,
    *,
    premarket_open_time: str = "04:00",
    rth_open_time: str = "09:30",
    rth_close_time: str = "16:00",
) -> EquitySessionPartitions:
    dt = _to_datetime_index(all_dates)
    premarket_open_minutes = _parse_clock_minutes(premarket_open_time, field_name="premarket_open_time")
    rth_open_minutes = _parse_clock_minutes(rth_open_time, field_name="rth_open_time")
    rth_close_minutes = _parse_clock_minutes(rth_close_time, field_name="rth_close_time")
    if not (premarket_open_minutes < rth_open_minutes <= rth_close_minutes):
        raise ValueError("equity session times must satisfy premarket_open < rth_open <= rth_close")

    if len(dt) == 0:
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_i64 = np.zeros(0, dtype=np.int64)
        empty_bool = np.zeros(0, dtype=bool)
        return EquitySessionPartitions(
            trading_day_ids=empty_i32,
            bar_time=empty_i32,
            trading_day_starts=empty_i64,
            trading_day_ends=empty_i64,
            premarket_mask=empty_bool,
            rth_mask=empty_bool,
            postmarket_mask=empty_bool,
            premarket_open_code=(premarket_open_minutes // 60) * 100 + (premarket_open_minutes % 60),
            rth_open_code=(rth_open_minutes // 60) * 100 + (rth_open_minutes % 60),
            rth_close_code=(rth_close_minutes // 60) * 100 + (rth_close_minutes % 60),
        )

    minute_of_day = dt.hour.to_numpy(dtype=np.int32) * 60 + dt.minute.to_numpy(dtype=np.int32)
    bar_time = (dt.hour.to_numpy(dtype=np.int32) * 100 + dt.minute.to_numpy(dtype=np.int32)).astype(np.int32)
    trading_day_ids = dt.strftime("%Y%m%d").astype(np.int32).to_numpy()
    trading_day_starts, trading_day_ends = _session_bounds(trading_day_ids)
    premarket_mask = (minute_of_day >= premarket_open_minutes) & (minute_of_day < rth_open_minutes)
    rth_mask = (minute_of_day >= rth_open_minutes) & (minute_of_day <= rth_close_minutes)
    postmarket_mask = minute_of_day > rth_close_minutes
    return EquitySessionPartitions(
        trading_day_ids=trading_day_ids,
        bar_time=bar_time,
        trading_day_starts=trading_day_starts,
        trading_day_ends=trading_day_ends,
        premarket_mask=premarket_mask,
        rth_mask=rth_mask,
        postmarket_mask=postmarket_mask,
        premarket_open_code=(premarket_open_minutes // 60) * 100 + (premarket_open_minutes % 60),
        rth_open_code=(rth_open_minutes // 60) * 100 + (rth_open_minutes % 60),
        rth_close_code=(rth_close_minutes // 60) * 100 + (rth_close_minutes % 60),
    )


def compute_equity_segment_bounds(
    mask: np.ndarray,
    trading_day_starts: np.ndarray,
    trading_day_ends: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    starts = np.full(len(trading_day_starts), -1, dtype=np.int64)
    ends = np.full(len(trading_day_starts), -1, dtype=np.int64)
    for idx, (day_start, day_end) in enumerate(zip(trading_day_starts, trading_day_ends, strict=False)):
        rel = np.flatnonzero(mask[int(day_start):int(day_end)])
        if rel.size == 0:
            continue
        starts[idx] = int(day_start) + int(rel[0])
        ends[idx] = int(day_start) + int(rel[-1]) + 1
    return starts, ends


def resolve_equity_freeze_rows(partitions: EquitySessionPartitions, *, freeze_time: str) -> np.ndarray:
    freeze_minutes = _parse_clock_minutes(freeze_time, field_name="freeze_time")
    freeze_code = (freeze_minutes // 60) * 100 + (freeze_minutes % 60)
    freeze_rows = np.full(len(partitions.trading_day_starts), -1, dtype=np.int64)
    rth_open_minutes = ((partitions.rth_open_code // 100) * 60) + (partitions.rth_open_code % 100)
    use_equivalent_preopen = freeze_minutes < rth_open_minutes
    for idx, (day_start, day_end) in enumerate(zip(partitions.trading_day_starts, partitions.trading_day_ends, strict=False)):
        window = slice(int(day_start), int(day_end))
        window_bar_time = partitions.bar_time[window]
        if use_equivalent_preopen:
            rel = np.flatnonzero(partitions.premarket_mask[window] & (window_bar_time <= freeze_code))
            if rel.size:
                freeze_rows[idx] = int(day_start) + int(rel[-1])
            continue
        rel = np.flatnonzero(window_bar_time == freeze_code)
        if rel.size:
            freeze_rows[idx] = int(day_start) + int(rel[0])
    return freeze_rows


__all__ = [
    "EquitySessionPartitions",
    "build_equity_session_partitions",
    "compute_equity_segment_bounds",
    "resolve_equity_freeze_rows",
]