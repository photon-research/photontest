"""Deterministic fixtures for Photon engine bootstrap tests.

Invariants / gotchas:
- Always seed RNG locally (no global `np.random.seed`).
- Default output is stable across runs and platforms (within numpy/pandas).
- Keep these fixtures lightweight; they are imported by fast unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Sequence

import numpy as np
import pandas as pd


def make_ohlcv(
    *,
    n_bars: int = 20,
    symbols: Sequence[str] = ("AAA",),
    seed: int = 123,
    start: str = "2020-01-01",
    freq: str = "D",
) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    dates = pd.date_range(start=start, periods=int(n_bars), freq=freq)
    frames = []
    for sym in symbols:
        steps = rng.normal(loc=0.0, scale=0.01, size=len(dates))
        close = 100.0 * np.exp(np.cumsum(steps))
        open_ = np.r_[close[0], close[:-1]]
        spread = np.abs(rng.normal(loc=0.0, scale=0.0025, size=len(dates)))
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        vol = rng.integers(low=100, high=10_000, size=len(dates), endpoint=False).astype(float)
        df = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
            },
            index=dates,
        )
        df.index.name = "timestamp"
        df["symbol"] = str(sym)
        frames.append(df.reset_index().set_index(["timestamp", "symbol"]))
    out = pd.concat(frames).sort_index()
    return out


def make_cache(df: pd.DataFrame | None = None, **kwargs: Any) -> Any:
    """Best-effort cache builder; falls back to returning the DataFrame."""
    df = make_ohlcv(**kwargs) if df is None else df
    try:
        from photontest.shared_cache import SharedDataCache
        df2 = df
        if isinstance(df2.index, pd.MultiIndex) and df2.index.nlevels >= 2:
            df2 = df2.copy()
            df2.index = df2.index.set_names(["date", "symbol"])
        cols = {c: str(c).lower() for c in df2.columns}
        if set(cols.values()) >= {"open", "high", "low", "close", "volume"}:
            rename = {}
            for k, v in cols.items():
                if v == "open":
                    rename[k] = "O"
                elif v == "high":
                    rename[k] = "H"
                elif v == "low":
                    rename[k] = "L"
                elif v == "close":
                    rename[k] = "C"
                elif v == "volume":
                    rename[k] = "V"
            df2 = df2.rename(columns=rename)
        if hasattr(SharedDataCache, "from_dataframe"):
            return SharedDataCache.from_dataframe(df2)  # type: ignore[misc]
        if hasattr(SharedDataCache, "from_df"):
            return SharedDataCache.from_df(df2)  # type: ignore[misc]
        return SharedDataCache(df2)  # type: ignore[call-arg]
    except Exception:
        return df


def make_matrices(df: pd.DataFrame) -> Dict[str, Any]:
    """Convert OHLCV MultiIndex frame into simple matrices (date x symbol)."""
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels < 2:
        raise ValueError("make_matrices expects a MultiIndex (timestamp, symbol) DataFrame")
    closes = df["close"].unstack()
    mats = {
        "symbols": list(closes.columns),
        "bar_dates": list(pd.to_datetime(closes.index)),
        "open": df["open"].unstack().to_numpy(dtype=float),
        "high": df["high"].unstack().to_numpy(dtype=float),
        "low": df["low"].unstack().to_numpy(dtype=float),
        "close": closes.to_numpy(dtype=float),
        "volume": df["volume"].unstack().to_numpy(dtype=float),
    }
    return mats


@dataclass(frozen=True, slots=True)
class FakePortfolio:
    symbols: Sequence[str]
    timeframe: str = "1d"


@dataclass(frozen=True, slots=True)
class FakeState:
    prices: pd.DataFrame
    options: Dict[str, Any]


def make_fake_state(*, n_bars: int = 20, symbols: Sequence[str] = ("AAA",), seed: int = 123) -> FakeState:
    prices = make_ohlcv(n_bars=n_bars, symbols=symbols, seed=seed)
    return FakeState(prices=prices, options={})

