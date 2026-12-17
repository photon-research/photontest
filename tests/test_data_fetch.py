"""P4 (Part A): external data fetchers — fully OFFLINE (fake ticker factory, no network).

Verifies each yfinance-shaped fetcher returns a table in the exact shape its matching normalize_*
expects, that the fetch -> normalize -> build -> feature_provider round-trip works, and that a
per-symbol failure is recorded (fail-safe) without aborting the batch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.fetch import (
    YFinanceCorpActions,
    YFinanceEvents,
    YFinanceFundamentals,
)


# ---- fake yfinance ticker ------------------------------------------------

class _FakeTicker:
    def __init__(self, *, info=None, earnings=None, splits=None, dividends=None, raise_on=False):
        self._info = info or {}
        self._earnings = earnings
        self.splits = splits if splits is not None else pd.Series(dtype=float)
        self.dividends = dividends if dividends is not None else pd.Series(dtype=float)
        self._raise = raise_on

    @property
    def info(self):
        if self._raise:
            raise RuntimeError("provider down")
        return self._info

    def get_earnings_dates(self):
        if self._raise:
            raise RuntimeError("provider down")
        return self._earnings


def _factory(mapping):
    return lambda sym: mapping[sym]


# ---- fundamentals --------------------------------------------------------

def test_fundamentals_shape_and_roundtrip():
    from photontest.data_sources.fundamentals import build_pit_fundamentals, normalize_fundamentals
    tickers = {
        "AAA": _FakeTicker(info={"sector": "Tech", "industry": "Software", "marketCap": 1.5e9}),
        "BBB": _FakeTicker(info={"sector": "Energy", "marketCap": 8e8}),
    }
    df, report = YFinanceFundamentals(_factory(tickers)).fetch(["AAA", "BBB"])
    assert set(["date", "symbol", "sector", "industry", "market_cap"]).issubset(df.columns)
    assert report.fetched == ["AAA", "BBB"]
    clean = normalize_fundamentals(df)
    # The snapshot is stamped at the fetch date, so it is visible from today on only.
    dates = pd.date_range(end=df["date"].iloc[0], periods=5, freq="D")
    out = build_pit_fundamentals(clean, dates, ["AAA", "BBB"])      # must not raise; PIT frame
    assert ("market_cap" in out.columns) and ("sector" in out.columns)
    assert out["market_cap"].notna().sum() == 2


def test_fundamentals_failsafe_records_failure():
    tickers = {"AAA": _FakeTicker(info={"sector": "Tech"}), "BAD": _FakeTicker(raise_on=True)}
    df, report = YFinanceFundamentals(_factory(tickers)).fetch(["AAA", "BAD"])
    assert "AAA" in report.fetched and "BAD" in report.failed
    assert "provider down" in report.errors["BAD"]
    assert list(df["symbol"]) == ["AAA"]      # the good symbol still came through


# ---- events --------------------------------------------------------------

def test_events_shape_and_filter():
    from photontest.data_sources.events import build_earnings_flags
    earn = pd.DataFrame(index=pd.DatetimeIndex(["2024-01-03", "2024-02-10", "2023-12-01"]))
    tickers = {"AAA": _FakeTicker(earnings=earn)}
    df, report = YFinanceEvents(_factory(tickers)).fetch(["AAA"], start="2024-01-01", end="2024-01-31")
    assert list(df.columns) == ["earnings_date", "symbol"]
    assert len(df) == 1 and pd.Timestamp(df.iloc[0]["earnings_date"]) == pd.Timestamp("2024-01-03")
    # build_earnings_flags normalizes internally => pass the raw (earnings_date, symbol) fetch output.
    flags = build_earnings_flags(df, pd.date_range("2024-01-01", periods=5, freq="D"), ["AAA"])
    assert flags["has_earnings_today"].sum() == 1.0


# ---- corporate actions ---------------------------------------------------

def test_corp_actions_long_form_and_roundtrip():
    from photontest.data_sources.corporate_actions import build_action_matrices, normalize_corporate_actions
    splits = pd.Series({pd.Timestamp("2024-01-04"): 2.0})
    divs = pd.Series({pd.Timestamp("2024-01-06"): 0.5})
    tickers = {"AAA": _FakeTicker(splits=splits, dividends=divs)}
    df, report = YFinanceCorpActions(_factory(tickers)).fetch(["AAA"], start="2024-01-01", end="2024-01-31")
    assert list(df.columns) == ["date", "symbol", "action_type", "value"]
    assert set(df["action_type"]) == {"split", "dividend"}
    clean, rep = normalize_corporate_actions(df)
    mats = build_action_matrices(clean, pd.date_range("2024-01-01", periods=8, freq="D"), ["AAA"])
    assert mats["split_ratio"][3, 0] == 2.0 and mats["dividend"][5, 0] == 0.5


def test_corp_actions_empty_symbol_recorded_empty():
    tickers = {"AAA": _FakeTicker()}   # no splits/divs
    df, report = YFinanceCorpActions(_factory(tickers)).fetch(["AAA"])
    assert df.empty and report.empty == ["AAA"]


# ---- full fetch -> enrich -> cache --------------------------------------

def test_fetch_to_enriched_cache_end_to_end():
    from photontest.data_sources.feature_provider import build_enriched_cache
    # OHLCV frame
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    idx = [(d, "AAA") for d in dates]
    ohlcv = pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1e6},
                         index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"]))
    earn = pd.DataFrame(index=pd.DatetimeIndex(["2024-01-04"]))
    ev_df, _ = YFinanceEvents(_factory({"AAA": _FakeTicker(earnings=earn)})).fetch(
        ["AAA"], start="2024-01-01", end="2024-01-31")
    cache = build_enriched_cache(ohlcv, events=ev_df, dtype="float64")
    flag = cache.get_matrix("has_earnings_today")
    assert flag is not None and flag[3, 0] == 1.0      # 2024-01-04 is index 3
