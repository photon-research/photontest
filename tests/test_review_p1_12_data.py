"""Review P1-12: the data layer is point in time and does not drop inputs silently."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.fetch import YFinanceCorpActions, YFinanceEvents, YFinanceFundamentals


class _Ticker:
    def __init__(self, *, info=None, earnings=None, splits=None, dividends=None):
        self.info = info or {}
        self._earnings = earnings
        self.splits = splits if splits is not None else pd.Series(dtype=float)
        self.dividends = dividends if dividends is not None else pd.Series(dtype=float)

    def get_earnings_dates(self):
        return self._earnings


def _factory(mapping):
    return lambda symbol: mapping[symbol]


def _ny(*stamps):
    return pd.DatetimeIndex(stamps).tz_localize("America/New_York")


def test_fundamentals_snapshot_not_visible_before_fetch_date():
    from photontest.data_sources.feature_provider import enrich_ohlcv_df

    df, _ = YFinanceFundamentals(_factory({"AAA": _Ticker(info={"marketCap": 2e12})})).fetch(["AAA"])
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    assert list(df["date"]) == [today]
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    ohlcv = pd.DataFrame(
        {"O": 1.0, "H": 1.0, "L": 1.0, "C": 1.0, "V": 1.0},
        index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]),
    )
    out = enrich_ohlcv_df(ohlcv, fundamentals=df)
    assert out["market_cap"].isna().all()


def test_earnings_flag_fires_on_daily_bar():
    from photontest.data_sources.events import build_earnings_flags

    # yfinance reports an after-close release as 16:30 New York time.
    earnings = pd.DataFrame(index=_ny("2024-01-04 16:30", "2024-01-09 07:00"))
    events, _ = YFinanceEvents(_factory({"AAA": _Ticker(earnings=earnings)})).fetch(
        ["AAA"], start="2024-01-01", end="2024-01-31"
    )
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    flags = build_earnings_flags(events, dates, ["AAA"])["has_earnings_today"]
    assert np.flatnonzero(flags[:, 0]).tolist() == [3, 8]


def test_earnings_flag_on_tz_aware_intraday_grid_marks_the_session():
    from photontest.data_sources.events import build_earnings_flags

    grid = pd.DatetimeIndex(
        ["2024-01-04 14:30", "2024-01-04 20:00", "2024-01-05 14:30"], tz="UTC"
    )
    events = pd.DataFrame({"earnings_date": [pd.Timestamp("2024-01-04")], "symbol": ["AAA"]})
    flags = build_earnings_flags(events, grid, ["AAA"])["has_earnings_today"]
    assert flags[:, 0].tolist() == [1.0, 1.0, 0.0]


def test_split_on_hourly_tz_grid_applied():
    from photontest.data_sources.corporate_actions import build_action_matrices, normalize_corporate_actions

    grid = pd.DatetimeIndex(
        ["2024-01-03 14:30", "2024-01-03 15:30", "2024-01-04 14:30", "2024-01-04 15:30"], tz="UTC"
    )
    raw = pd.DataFrame([
        {"date": "2024-01-04", "symbol": "AAA", "action_type": "split", "value": 4.0},
        {"date": "2024-01-04", "symbol": "AAA", "action_type": "dividend", "value": 0.5},
    ])
    clean, _ = normalize_corporate_actions(raw)
    mats = build_action_matrices(clean, grid, ["AAA"])
    assert mats["split_ratio"][:, 0].tolist() == [1.0, 1.0, 4.0, 1.0]
    assert mats["dividend"][:, 0].tolist() == [0.0, 0.0, 0.5, 0.0]


def test_in_range_action_without_a_bar_is_reported():
    from photontest.data_sources.corporate_actions import build_action_matrices, normalize_corporate_actions

    grid = pd.DatetimeIndex(["2024-01-02", "2024-01-04"])
    raw = pd.DataFrame([
        {"date": "2024-01-03", "symbol": "AAA", "action_type": "split", "value": 2.0},
        {"date": "2099-01-01", "symbol": "AAA", "action_type": "split", "value": 2.0},
    ])
    clean, _ = normalize_corporate_actions(raw)
    with pytest.warns(UserWarning, match="1 corporate action"):
        build_action_matrices(clean, grid, ["AAA"])


def test_feature_table_failure_raises(tmp_path):
    from photontest.data_sources.feature_provider import resolve_feature_tables

    with pytest.raises(FileNotFoundError):
        resolve_feature_tables({"corporate_actions": {"source": f"csv:{tmp_path / 'missing.csv'}"}}, ["AAA"])
    with pytest.raises(ValueError, match="unknown source"):
        resolve_feature_tables({"events": {"source": "nowhere"}}, ["AAA"])


def test_yfinance_symbol_failure_raises(monkeypatch):
    from photontest.data_sources import fetch
    from photontest.data_sources.feature_provider import resolve_feature_tables

    class _Down:
        @property
        def info(self):
            raise RuntimeError("provider down")

    monkeypatch.setattr(fetch, "_default_ticker_factory", lambda: (lambda symbol: _Down()))
    with pytest.raises(ValueError, match="AAA.*provider down"):
        resolve_feature_tables({"fundamentals": {"source": "yfinance"}}, ["AAA"])


def test_dividend_unadjusted_by_later_split():
    # AAPL shape: a 7:1 split in 2014 and a 4:1 split in 2020; Yahoo divides older
    # dividends by both (2.65 paid in 2012 shows as 0.0946).
    splits = pd.Series([7.0, 4.0], index=_ny("2014-06-09", "2020-08-31"))
    dividends = pd.Series([2.65 / 28, 0.47 / 4, 0.24], index=_ny("2012-08-09", "2015-02-05", "2021-02-05"))
    df, _ = YFinanceCorpActions(_factory({"AAPL": _Ticker(splits=splits, dividends=dividends)})).fetch(
        ["AAPL"], start="2012-01-01", end="2016-01-01"
    )
    divs = df[df["action_type"] == "dividend"].set_index("date")["value"]
    assert divs[pd.Timestamp("2012-08-09")] == pytest.approx(2.65)
    assert divs[pd.Timestamp("2015-02-05")] == pytest.approx(0.47)
    assert len(divs) == 2


def test_binance_yesterday_is_utc_at_0030_prague(monkeypatch, tmp_path):
    from photontest.data_sources import binance_vision
    from photontest.utils import paths

    instant = datetime(2026, 11, 4, 23, 30, tzinfo=timezone.utc)  # 00:30 on 5 Nov in Prague

    class _Date(date):
        @classmethod
        def today(cls):
            return instant.astimezone(ZoneInfo("Europe/Prague")).date()

    class _DateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return instant.astimezone(ZoneInfo("Europe/Prague")).replace(tzinfo=None)
            return instant.astimezone(tz)

    monkeypatch.setattr(binance_vision, "date", _Date)
    monkeypatch.setattr(binance_vision, "datetime", _DateTime)
    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    try:
        report = binance_vision.BinanceVisionProvider(market="um").ensure_synced(
            "2026-10-01", "2026-11-05", symbols=[]
        )
    finally:
        paths.clear_data_dir_cache()
    # 4 Nov UTC is still trading, so the last complete day is 3 Nov.
    assert "End date clamped to 2026-11-03 (today is incomplete)" in report.warnings


def test_lock_not_stolen_from_live_holder(tmp_path):
    from photontest.utils.lockfile import LockTimeout, file_lock

    target = tmp_path / "sync"
    holder = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import sys, time
            from photontest.utils.lockfile import file_lock
            with file_lock({str(target)!r}):
                print("held", flush=True)
                time.sleep(30)
        """)],
        stdout=subprocess.PIPE, text=True, env={**os.environ},
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        lock_path = tmp_path / "sync.lock"
        old = lock_path.stat().st_mtime - 3600
        os.utime(lock_path, (old, old))  # an hour-old lock that is still held
        with pytest.raises(LockTimeout):
            with file_lock(target, timeout=0.5):
                pass
    finally:
        holder.kill()
        holder.wait()
    with file_lock(target, timeout=2):  # released when the holder died
        pass


def test_bundled_dataset_meta_names_its_selection(tmp_path):
    from photontest.data_sources import bundled_binancevision

    seed = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02"] * 2,
        "symbol": ["AAAUSDT", "AAAUSDT", "BBBUSDT", "BBBUSDT"],
        "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": [1.0, 1.0, 2.0, 2.0],
    })
    path = tmp_path / "seed.csv"
    seed.to_csv(path, index=False)
    meta = bundled_binancevision.build_bundled_from_seed_csv(
        seed_csv_path=path, out_path=tmp_path / "bundle.parquet", top_n=1
    )
    assert meta["selection"]["selection_date"] == "2024-01-02"
    assert "demo" in meta["selection"]["note"]
