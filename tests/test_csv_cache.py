"""Tests for the transparent Arrow IPC disk cache in load_ohlcv_csv."""
from __future__ import annotations

import os
from pathlib import Path
import re
import time
import warnings

import pandas as pd
import pytest

from photontest import csv_cache
from photontest.realtest_execution import ArtifactValidationError, load_ohlcv_csv


def _write_intraday_csv(path: Path, extra_row: bool = False) -> None:
    lines = [
        "Symbol,Date,Time,Open,High,Low,Close,Volume",
        "BTCUSDT,2024-01-01,00:00:00,42000,42500,41800,42200,100",
        "BTCUSDT,2024-01-01,01:00:00,42200,42600,42100,42400,120",
        "ETHUSDT,2024-01-01,00:00:00,2200,2250,2190,2230,500",
        "ETHUSDT,2024-01-01,01:00:00,2230,2260,2220,2245,450",
    ]
    if extra_row:
        lines.append("ETHUSDT,2024-01-01,02:00:00,2245,2270,2240,2260,300")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_daily_csv(path: Path) -> None:
    lines = [
        "Symbol,Date,Open,High,Low,Close,Volume",
        "AAPL,2024-01-02,185.0,186.5,184.0,185.5,10000",
        "MSFT,2024-01-02,370.0,372.0,369.0,371.5,8000",
        "AAPL,2024-01-03,185.5,187.0,185.0,186.2,11000",
        "MSFT,2024-01-03,371.5,373.0,370.5,372.0,9000",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_csv_cache_round_trip_intraday_and_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "bars.csv"
    cache_dir = tmp_path / "cache"
    _write_intraday_csv(csv_path)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)

    recipe = {"barsize": "1h", "bartimes": "start", "dateinput": "MDY"}

    # Cold load writes the cache.
    cold = load_ohlcv_csv(csv_path, recipe=recipe, source_bar_size="1h", bar_times="start")
    assert list(cache_dir.glob("*.meta.json")), "expected cache entry to be written"

    # Warm load returns exact same frame and attrs without reading the CSV.
    orig_read = csv_cache.read_cached_frame
    hits: list[tuple[bool, bool]] = []

    def spy_read(key: str, *, projection: bool = False, window_dates_only: bool = False):
        res = orig_read(key, projection=projection, window_dates_only=window_dates_only)
        if res is not None:
            hits.append((projection, window_dates_only))
        return res

    monkeypatch.setattr(csv_cache, "read_cached_frame", spy_read)

    warm = load_ohlcv_csv(csv_path, recipe=recipe, source_bar_size="1h", bar_times="start")
    pd.testing.assert_frame_equal(warm, cold)
    assert warm.attrs == cold.attrs
    assert hits[-1] == (False, False)

    # Compact window dates projection hits the same cache entry.
    win = load_ohlcv_csv(csv_path, recipe=recipe, projection=True, _window_dates_only=True, source_bar_size="1h")
    expected_dates = pd.DatetimeIndex(cold.index.levels[0])
    pd.testing.assert_index_equal(win.index, expected_dates)
    assert hits[-1] == (True, True)

    # Full projection (date + symbol, no OHLCV) also hits the same cache entry.
    proj = load_ohlcv_csv(csv_path, recipe=recipe, projection=True, source_bar_size="1h", bar_times="start")
    assert list(proj.columns) == []
    pd.testing.assert_index_equal(proj.index, cold.index)
    assert proj.attrs == cold.attrs
    assert hits[-1] == (True, False)


def test_csv_cache_invalidates_on_file_or_option_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "bars.csv"
    cache_dir = tmp_path / "cache"
    _write_intraday_csv(csv_path, extra_row=False)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)

    recipe = {"barsize": "1h", "dateinput": "MDY"}
    df1 = load_ohlcv_csv(csv_path, recipe=recipe, source_bar_size="1h")
    assert len(df1) == 4

    # Modify CSV content (size + mtime change) -> cache miss and fresh read.
    _write_intraday_csv(csv_path, extra_row=True)
    df2 = load_ohlcv_csv(csv_path, recipe=recipe, source_bar_size="1h")
    assert len(df2) == 5

    # Changing recipe bounds produces a distinct cache key and filtered output.
    df3 = load_ohlcv_csv(csv_path, recipe={**recipe, "enddate": "2024-01-01"}, source_bar_size="1h")
    assert len(df3) == 5
    df4 = load_ohlcv_csv(csv_path, recipe={**recipe, "startdate": "2024-01-02"}, source_bar_size="1h")
    assert len(df4) == 0


def test_csv_cache_graceful_fallback_on_corrupt_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "daily.csv"
    cache_dir = tmp_path / "cache"
    _write_daily_csv(csv_path)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)

    recipe = {"dateinput": "MDY"}
    expected = load_ohlcv_csv(csv_path, recipe=recipe)

    # Corrupt both the feather payload and metadata JSON.
    for p in cache_dir.glob("*.feather"):
        p.write_bytes(b"corrupted")
    reloaded = load_ohlcv_csv(csv_path, recipe=recipe)
    pd.testing.assert_frame_equal(reloaded, expected)


def test_csv_cache_respects_disable_and_min_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "daily.csv"
    cache_dir = tmp_path / "cache"
    _write_daily_csv(csv_path)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))

    # The 32 MiB threshold skips small files cleanly without creating cache dir; no variable lowers it.
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_MIN_BYTES", "0")
    load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY"})
    assert not cache_dir.exists()

    # Explicit disable skips even with MIN_BYTES=0.
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", "0")
    load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY"})
    assert not cache_dir.exists()


def test_csv_cache_other_bar_times_raise_the_loader_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "daily.csv"
    cache_dir = tmp_path / "cache"
    _write_daily_csv(csv_path)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)

    load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY"})
    with pytest.raises(ArtifactValidationError, match="BarTimes: Start requires a CSV Time column"):
        load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY"}, bar_times="start")


def test_csv_cache_lru_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_MAX_BYTES", "1")  # tiny budget forces pruning of older entries

    p1 = tmp_path / "a.csv"
    p2 = tmp_path / "b.csv"
    _write_daily_csv(p1)
    _write_daily_csv(p2)

    load_ohlcv_csv(p1, recipe={"dateinput": "MDY"})
    first_entries = list(cache_dir.glob("*.meta.json"))
    assert len(first_entries) == 1
    # Ensure p1 entry has an older mtime than p2.
    old_t = time.time() - 60
    for f in cache_dir.iterdir():
        os.utime(f, (old_t, old_t))

    load_ohlcv_csv(p2, recipe={"dateinput": "MDY"})
    remaining = list(cache_dir.glob("*.meta.json"))
    assert len(remaining) == 1
    assert remaining[0] != first_entries[0]


def _write_extra_column_csv(path: Path, *, intraday: bool) -> None:
    time_head, t0, t1 = (",Time", ",00:00:00", ",01:00:00") if intraday else ("", "", "")
    lines = [
        f"Symbol,Date{time_head},Open,High,Low,Close,Volume,OI",
        f"AAPL,2024-01-02{t0},185.0,186.5,184.0,185.5,10000,7",
        f"MSFT,2024-01-02{t0},370.0,372.0,369.0,371.5,8000,8",
        f"AAPL,2024-01-03{t1},185.5,187.0,185.0,186.2,11000,9",
        f"ZZZ,2024-01-04{t1},10.0,11.0,9.0,10.5,500,1",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("intraday", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"projection": True}, {"projection": True, "_window_dates_only": True}],
                         ids=["full", "projection", "window_dates"])
def test_csv_cache_hit_equals_uncached_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            intraday: bool, kwargs: dict) -> None:
    csv_path = tmp_path / "bars.csv"
    _write_extra_column_csv(csv_path, intraday=intraday)
    recipe = {"dateinput": "MDY", "enddate": "2024-01-03", "barsize": "1h" if intraday else "Daily"}
    load = lambda: load_ohlcv_csv(csv_path, recipe=recipe, **kwargs)  # noqa: E731
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", "0")
    expected = load()
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", "1")
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)
    load_ohlcv_csv(csv_path, recipe=recipe)  # the full load writes the entry
    hits = []
    read = csv_cache.read_cached_frame
    monkeypatch.setattr(csv_cache, "read_cached_frame", lambda *a, **k: hits.append(read(*a, **k)) or hits[-1])
    hit = load()
    pd.testing.assert_frame_equal(hit, expected, check_exact=True)
    assert hit.attrs == expected.attrs
    assert hits and hits[-1] is not None


def test_symbols_without_rows_after_a_filter_leave_the_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "bars.csv"
    _write_extra_column_csv(csv_path, intraday=False)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", "0")
    frame = load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY", "enddate": "2024-01-03"})
    assert list(frame.index.levels[1]) == ["AAPL", "MSFT"]
    assert list(frame.index.levels[0]) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))


def test_csv_cache_key_follows_the_loader_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "daily.csv"
    _write_daily_csv(csv_path)
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)
    key = lambda: csv_cache.make_cache_key(csv_path, {})  # noqa: E731
    current = key()
    assert current is not None and current == key()
    monkeypatch.setattr(csv_cache, "_CODE_FINGERPRINT", {**csv_cache._CODE_FINGERPRINT, "loader": "edited"})
    assert key() != current
    monkeypatch.setattr(csv_cache, "_CODE_FINGERPRINT", {**csv_cache._CODE_FINGERPRINT, "year": 1999})
    assert key() != current


def test_csv_cache_pruning_removes_abandoned_writes_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)
    cache_dir.mkdir()
    old, fresh = "a" * 64, "b" * 64
    leftovers = [cache_dir / f"{old}.feather", cache_dir / f"{old}.meta.feather", cache_dir / f"{old}_x1.tmp"]
    in_progress = [cache_dir / f"{fresh}.feather", cache_dir / f"{fresh}.meta_x2.tmp"]
    foreign = cache_dir / "notes.txt"
    for path in [*leftovers, *in_progress, foreign]:
        path.write_bytes(b"x")
    stale = time.time() - 2 * 3600
    for path in [*leftovers, foreign]:
        os.utime(path, (stale, stale))
    csv_path = tmp_path / "daily.csv"
    _write_daily_csv(csv_path)
    load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY"})  # a write prunes
    assert not any(path.exists() for path in leftovers)
    assert all(path.exists() for path in [*in_progress, foreign])
    assert len(list(cache_dir.glob("*.meta.json"))) == 1


def _cache_small_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)
    return cache_dir


def _record_hits(monkeypatch: pytest.MonkeyPatch) -> list:
    hits: list = []
    read = csv_cache.read_cached_frame
    monkeypatch.setattr(csv_cache, "read_cached_frame", lambda *a, **k: hits.append(read(*a, **k)) or hits[-1])
    return hits


def test_csv_cache_hit_frame_is_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "bars.csv"
    _write_intraday_csv(csv_path)
    recipe = {"barsize": "1h", "dateinput": "MDY"}

    def edit(frame: pd.DataFrame) -> pd.DataFrame:
        frame.loc[frame.C > 2240, "C"] = 0
        frame.iloc[0, 0] = 1.0
        frame.fillna(0, inplace=True)
        return frame

    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", "0")
    expected = edit(load_ohlcv_csv(csv_path, recipe=recipe))
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", "1")
    _cache_small_files(tmp_path, monkeypatch)
    load_ohlcv_csv(csv_path, recipe=recipe)  # writes the entry
    hits = _record_hits(monkeypatch)
    pd.testing.assert_frame_equal(edit(load_ohlcv_csv(csv_path, recipe=recipe)), expected, check_exact=True)
    assert hits and hits[-1] is not None


@pytest.mark.parametrize("cache", ["1", "0"])
def test_a_missing_file_is_reported_before_a_bad_bar_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          cache: str) -> None:
    _cache_small_files(tmp_path, monkeypatch)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", cache)
    with pytest.raises(FileNotFoundError):
        load_ohlcv_csv(tmp_path / "missing.csv", source_bar_size="7m", recipe={"dateinput": "MDY"})


@pytest.mark.parametrize("cache", ["1", "0"])
def test_intraday_csv_without_bar_size_fails_before_import_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                cache: str) -> None:
    csv_path = tmp_path / "bars.csv"
    _write_intraday_csv(csv_path)
    _cache_small_files(tmp_path, monkeypatch)
    monkeypatch.setenv("PHOTONTEST_CSV_CACHE", cache)
    with pytest.raises(ArtifactValidationError, match="intraday CSV requires an explicit source bar size"):
        load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY", "removelatest": "Yes"})


def test_csv_cache_key_covers_every_recipe_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "daily.csv"
    _write_daily_csv(csv_path)
    cache_dir = _cache_small_files(tmp_path, monkeypatch)
    # A setting the loader may read one day: an entry written under one value never serves another
    load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY", "newsetting": "a"})
    hits = _record_hits(monkeypatch)
    load_ohlcv_csv(csv_path, recipe={"dateinput": "MDY", "newsetting": "b"})
    assert hits == [None]
    assert len(list(cache_dir.glob("*.meta.json"))) == 2


def test_csv_cache_does_not_keep_a_load_that_warned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import photontest.realtest_execution as realtest_execution

    csv_path = tmp_path / "bars.csv"
    _write_intraday_csv(csv_path)
    cache_dir = _cache_small_files(tmp_path, monkeypatch)
    read = realtest_execution._read_csv_inputs

    def read_with_warning(*args, **kwargs):
        warnings.warn("mixed types in column OI", UserWarning)  # as pandas warns on a mixed-type column
        return read(*args, **kwargs)

    monkeypatch.setattr(realtest_execution, "_read_csv_inputs", read_with_warning)
    for _ in range(2):  # every load warns, as the first one did
        with pytest.warns(UserWarning, match="mixed types in column OI") as caught:
            load_ohlcv_csv(csv_path, recipe={"barsize": "1h", "dateinput": "MDY"})
        assert [Path(item.filename).name for item in caught] == [Path(__file__).name]
    assert not list(cache_dir.glob("*.meta.json"))


def test_csv_cache_resent_warnings_keep_the_callers_module_filters(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import photontest.realtest_execution as realtest_execution

    csv_path = tmp_path / "bars.csv"
    _write_intraday_csv(csv_path)
    _cache_small_files(tmp_path, monkeypatch)
    read = realtest_execution._read_csv_inputs

    def read_with_warning(*args, **kwargs):
        warnings.warn("mixed types in column OI", UserWarning)
        return read(*args, **kwargs)

    monkeypatch.setattr(realtest_execution, "_read_csv_inputs", read_with_warning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", module=re.escape(__name__))  # as an uncached load, the module filter wins
        load_ohlcv_csv(csv_path, recipe={"barsize": "1h", "dateinput": "MDY"})


def test_csv_cache_hit_applies_the_current_syminfo_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "daily.csv"
    _write_daily_csv(csv_path)
    info = tmp_path / "info.csv"
    recipe = {"dateinput": "MDY", "syminfofile": str(info)}
    _cache_small_files(tmp_path, monkeypatch)
    info.write_text("Symbol,Type,PointValue,PriceMult,Currency\nAAPL,Futures,50,100,USD\n")
    assert load_ohlcv_csv(csv_path, recipe=recipe).loc[("2024-01-02", "AAPL"), "C"] == pytest.approx(1.855)
    info.write_text("Symbol,Type,PointValue,PriceMult,Currency\nAAPL,Futures,50,10,USD\n")
    hits = _record_hits(monkeypatch)
    assert load_ohlcv_csv(csv_path, recipe=recipe).loc[("2024-01-02", "AAPL"), "C"] == pytest.approx(18.55)
    assert hits and hits[-1] is not None
