"""P4-E1: sector / industry / fundamentals — PIT normalization + as-of forward-fill.

Pure data logic (no engine edits, no external fetch here). Sparse fundamentals (sector, industry,
market_cap, ...) reported on specific dates are forward-filled onto a daily (date, symbol) grid
POINT-IN-TIME: a value reported on date D is visible from D onward and NEVER before it (no
look-ahead, INV-4). The resulting (date, symbol) frame merges with OHLCV and is auto-encoded by
SharedDataCache (numeric kept; categorical -> sorted codes), per the PRE-1 extras plumbing.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


def normalize_fundamentals(df: pd.DataFrame, *, value_columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Validate + canonicalize a raw fundamentals table (needs date, symbol + >=1 value column).
    Drops rows with an unparseable/missing date or symbol; de-dups, keeping the LAST row per
    (date,symbol) (a later correction supersedes); sorts by date,symbol. Never raises on bad rows."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["date", "symbol"])
    if "date" not in df.columns or "symbol" not in df.columns:
        raise ValueError("fundamentals require 'date' and 'symbol' columns")
    vcols = list(value_columns) if value_columns is not None else [c for c in df.columns if c not in ("date", "symbol")]
    work = df[["date", "symbol", *vcols]].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["symbol"] = work["symbol"].astype(str)
    work = work[work["date"].notna() & (work["symbol"] != "")]
    work = work.sort_values(["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    return work.reset_index(drop=True)


def build_pit_fundamentals(df: pd.DataFrame, dates, symbols, *,
                           value_columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """As-of forward-fill the (sparse) fundamentals onto the full (date, symbol) grid, PIT-safe.

    Returns a MultiIndex (date, symbol) DataFrame of the value columns (NaN before a symbol's first
    report — never back-filled), ready to join with the OHLCV frame for SharedDataCache.from_df."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    symbols = list(symbols)
    clean = normalize_fundamentals(df, value_columns=value_columns)
    vcols = [c for c in clean.columns if c not in ("date", "symbol")]
    full_idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    out = pd.DataFrame(index=full_idx, columns=vcols)
    if clean.empty or not vcols:
        return out
    for sym in symbols:
        sub = clean[clean["symbol"] == sym]
        if sub.empty:
            continue
        # one row per report date, indexed by date, reindexed to the grid then forward-filled (as-of)
        per = sub.set_index("date")[vcols]
        per = per[~per.index.duplicated(keep="last")].sort_index()
        # reindex to the union so forward-fill carries reports landing between grid dates, then to grid
        union = per.index.union(dates)
        filled = per.reindex(union).ffill().reindex(dates)
        for c in vcols:
            out.loc[(slice(None), sym), c] = filled[c].to_numpy()
    return out
