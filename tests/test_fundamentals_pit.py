"""P4-E1: fundamentals PIT normalization + as-of forward-fill (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.fundamentals import normalize_fundamentals, build_pit_fundamentals


def test_normalize_dedups_keeping_last_and_drops_bad():
    df = pd.DataFrame([
        {"date": "2024-01-01", "symbol": "AAA", "sector": "Tech", "market_cap": 100.0},
        {"date": "2024-01-01", "symbol": "AAA", "sector": "Tech", "market_cap": 110.0},  # correction -> keep
        {"date": "bad", "symbol": "AAA", "sector": "Tech", "market_cap": 1.0},           # bad date -> drop
        {"date": "2024-01-02", "symbol": "", "sector": "Tech", "market_cap": 1.0},        # empty symbol -> drop
    ])
    clean = normalize_fundamentals(df)
    assert len(clean) == 1 and clean.iloc[0]["market_cap"] == 110.0


def test_normalize_requires_date_symbol():
    with pytest.raises(ValueError):
        normalize_fundamentals(pd.DataFrame([{"date": "2024-01-01", "sector": "Tech"}]))


def test_pit_forward_fill_no_lookahead():
    # market_cap reported on 2024-01-03 must be NaN BEFORE that date and present on/after it.
    df = pd.DataFrame([
        {"date": "2024-01-03", "symbol": "AAA", "sector": "Tech", "market_cap": 500.0},
        {"date": "2024-01-05", "symbol": "AAA", "sector": "Tech", "market_cap": 600.0},  # update
    ])
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    pit = build_pit_fundamentals(df, dates, ["AAA"])
    mc = pit.xs("AAA", level="symbol")["market_cap"]
    assert pd.isna(mc.loc[dates[0]]) and pd.isna(mc.loc[dates[1]])  # before first report => NaN (no back-fill)
    assert mc.loc[dates[2]] == 500.0 and mc.loc[dates[3]] == 500.0  # forward-filled
    assert mc.loc[dates[4]] == 600.0 and mc.loc[dates[5]] == 600.0  # update carries forward
    sec = pit.xs("AAA", level="symbol")["sector"]
    assert sec.loc[dates[2]] == "Tech"  # categorical forward-fills too


def test_pit_per_symbol_independent_and_offgrid_ignored():
    df = pd.DataFrame([
        {"date": "2024-01-02", "symbol": "AAA", "market_cap": 100.0},
        {"date": "2024-01-02", "symbol": "BBB", "market_cap": 200.0},
        {"date": "2024-01-02", "symbol": "ZZZ", "market_cap": 999.0},  # off-grid symbol
    ])
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    pit = build_pit_fundamentals(df, dates, ["AAA", "BBB"])
    assert pit.xs("AAA", level="symbol")["market_cap"].loc[dates[1]] == 100.0
    assert pit.xs("BBB", level="symbol")["market_cap"].loc[dates[1]] == 200.0
    assert pd.isna(pit.xs("AAA", level="symbol")["market_cap"].loc[dates[0]])  # before report


def test_pit_empty_returns_grid_shaped_frame():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    pit = build_pit_fundamentals(pd.DataFrame(), dates, ["AAA"], value_columns=["market_cap"])
    assert len(pit) == 2  # full grid, all-NaN
