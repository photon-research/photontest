"""Deterministic, redistributable market-shaped data for product examples.

The series are synthetic teaching fixtures, not samples of real market performance.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


SYMBOLS = ("SPY", "QQQ", "IWM")


def _bind_demo_account_contract(frame: pd.DataFrame) -> pd.DataFrame:
    frame.attrs["account_model"] = "usd_cash_equities"
    frame.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1} for symbol in SYMBOLS
    }
    return frame


def _identity(frame: pd.DataFrame, *, query: dict) -> dict:
    hashed = pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    return {
        "provider": "photontest_public_demo",
        "provider_version": 2,
        "query": query,
        "content_sha256": hashlib.sha256(hashed).hexdigest(),
        "synthetic": True,
        "redistributable": True,
        "performance_claim": "none",
        "coverage": {
            "start": str(frame.index.get_level_values("date").min()),
            "end": str(frame.index.get_level_values("date").max()),
        },
        "price_basis": "synthetic_unadjusted_ohlcv",
        "corporate_action_policy": "not_applicable_synthetic",
        "availability": "bundled_generator_offline",
        "realtime_status": "not_realtime",
        "current_day_policy": "not_applicable_synthetic",
        "limitations": [
            "illustrative market-shaped values only",
            "not point-in-time market history",
            "not evidence of strategy performance or RealTest parity",
        ],
    }


def _ohlcv(close: np.ndarray, *, phase: float) -> pd.DataFrame:
    open_ = close + 0.12 * np.sin(np.arange(len(close)) * 0.71 + phase)
    spread = 0.35 + 0.05 * np.cos(np.arange(len(close)) * 0.29 + phase)
    return pd.DataFrame(
        {
            "O": open_,
            "H": np.maximum(open_, close) + spread,
            "L": np.minimum(open_, close) - spread,
            "C": close,
            "V": 800_000.0
            + 50_000.0 * (1.0 + np.sin(np.arange(len(close)) * 0.17 + phase)),
        }
    )


def daily_demo(start: str, end: str) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    frames = []
    for number, symbol in enumerate(SYMBOLS):
        step = np.arange(len(dates), dtype=float)
        close = 80.0 + 15.0 * number + 0.08 * step + 2.5 * np.sin(
            step * (0.08 + 0.01 * number) + number
        )
        close += np.random.default_rng(42 + number).normal(0.0, 1.0, len(dates))
        frame = _ohlcv(close, phase=float(number))
        frame["date"] = dates
        frame["symbol"] = symbol
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True).set_index(["date", "symbol"]).sort_index()
    result.attrs["data_identity"] = _identity(
        result,
        query={"dataset": "daily_multi_symbol", "start": start, "end": end},
    )
    result.attrs["timeframe"] = "1d"
    return _bind_demo_account_contract(result)


def intraday_demo(start: str, end: str) -> pd.DataFrame:
    sessions = pd.bdate_range(start, end)
    frames = []
    for number, symbol in enumerate(SYMBOLS):
        symbol_frames = []
        for session_number, session in enumerate(sessions):
            timestamps = pd.date_range(
                f"{session.date()} 09:30",
                periods=78,
                freq="5min",
                tz="America/New_York",
            )
            step = np.arange(len(timestamps), dtype=float)
            close = (
                80.0
                + 15.0 * number
                + 0.15 * session_number
                + 0.01 * step
                + 0.35 * np.sin(step * 0.19 + number)
            )
            frame = _ohlcv(close, phase=float(number + session_number))
            frame["date"] = timestamps
            frame["symbol"] = symbol
            symbol_frames.append(frame)
        frames.append(pd.concat(symbol_frames, ignore_index=True))
    result = pd.concat(frames, ignore_index=True).set_index(["date", "symbol"]).sort_index()
    timestamps = result.index.get_level_values("date")
    result.attrs["session_labels"] = pd.Series(
        timestamps.strftime("%Y-%m-%d"), index=result.index, name="economic_session"
    )
    result.attrs["session_policy"] = {
        "kind": "equity_rth",
        "market": "us_equities",
        "timezone": "America/New_York",
        "boundary": "09:30",
    }
    result.attrs["session_boundary_time"] = "09:30"
    result.attrs["bar_completion_policy"] = "completed_bars_only"
    result.attrs["data_identity"] = _identity(
        result,
        query={
            "dataset": "intraday_equity_rth",
            "start": start,
            "end": end,
            "timeframe": "5m",
        },
    )
    result.attrs["timeframe"] = "5m"
    return _bind_demo_account_contract(result)
