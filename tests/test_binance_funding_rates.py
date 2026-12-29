import json

import pytest
import pandas as pd
from datetime import date


def _write_manifest(path, market: str, symbols: list[str]) -> None:
    from photontest.utils.atomic_io import atomic_write_json
    atomic_write_json(path, {"schema_version": 1, "market": market, "symbols": symbols, "symbol_ranges": {}, "last_sync_at": None})


def test_load_daily_funding_rates_aggregates_sum_per_day(tmp_path, monkeypatch):
    from photontest.utils import paths
    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    from photontest.data_sources.binance_funding_rates import _manifest_path, _symbol_path, load_daily_funding_rates
    from photontest.utils.atomic_io import atomic_write_parquet

    sym = "BTCUSDT"
    _write_manifest(_manifest_path("um"), "um", [sym])
    idx = pd.to_datetime(["2024-01-01 00:00:00Z", "2024-01-01 08:00:00Z", "2024-01-02 00:00:00Z"], utc=True)
    df = pd.DataFrame({"funding_rate": [0.001, 0.002, -0.001], "mark_price": [42000, 42100, 41900]}, index=idx)
    atomic_write_parquet(_symbol_path("um", sym), df)

    out = load_daily_funding_rates(market="um", start_date="2024-01-01", end_date="2024-01-02", symbols=[sym])
    assert list(out.columns) == ["funding_rate"]
    assert out.loc[(date(2024, 1, 1), sym), "funding_rate"] == pytest.approx(0.003)
    assert out.loc[(date(2024, 1, 2), sym), "funding_rate"] == pytest.approx(-0.001)

    paths.clear_data_dir_cache()


def test_binancevision_load_can_join_funding_rates(tmp_path, monkeypatch):
    from photontest.utils import paths
    paths.clear_data_dir_cache()


def test_funding_api_exception_is_a_failed_symbol_result(tmp_path, monkeypatch):
    from photontest.utils import paths
    from photontest.data_sources import binance_funding_rates as funding

    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    class Exchange:
        markets = {"BTC/USDT:USDT": {"type": "swap", "active": True}}

        def load_markets(self):
            return self.markets

        def fetch_funding_rate_history(self, *args, **kwargs):
            raise RuntimeError("funding endpoint unavailable")

    class Ccxt:
        @staticmethod
        def binance(config):
            return Exchange()

    monkeypatch.setattr(funding, "_require_ccxt", lambda: Ccxt)

    report = funding.ensure_funding_synced(
        market="um",
        start_date="2024-01-01",
        end_date="2024-01-02",
        symbols=["BTCUSDT"],
    )

    assert report.status == "failed"
    assert report.success is False
    assert report.symbols_failed == 1
    assert "funding endpoint unavailable" in report.errors[0]
    paths.clear_data_dir_cache()


def test_funding_loader_refuses_partial_requested_universe(tmp_path, monkeypatch):
    from photontest.utils import paths
    from photontest.data_sources.binance_funding_rates import (
        _manifest_path,
        _symbol_path,
        load_daily_funding_rates,
    )
    from photontest.utils.atomic_io import atomic_write_parquet

    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    _write_manifest(_manifest_path("um"), "um", ["BTCUSDT", "ETHUSDT"])
    atomic_write_parquet(
        _symbol_path("um", "BTCUSDT"),
        pd.DataFrame(
            {"funding_rate": [0.001], "mark_price": [42000]},
            index=pd.to_datetime(["2024-01-01 00:00:00Z"], utc=True),
        ),
    )

    with pytest.raises(ValueError, match="partial.*ETHUSDT"):
        load_daily_funding_rates(
            market="um",
            start_date="2024-01-01",
            end_date="2024-01-01",
            symbols=["BTCUSDT", "ETHUSDT"],
        )
    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    from photontest.data_sources.binance_vision import BinanceVisionProvider
    from photontest.data_sources.binance_funding_rates import _manifest_path as fr_manifest_path, _symbol_path as fr_symbol_path
    from photontest.utils.atomic_io import atomic_write_json, atomic_write_parquet
    from photontest.utils.paths import get_cache_dir

    sym = "BTCUSDT"

    # Create minimal OHLCV cache
    root = get_cache_dir("binance_vision/um/1d")
    atomic_write_json(root / "manifest.json", {
        "schema_version": 1,
        "market": "um",
        "interval": "1d",
        "symbols": [sym],
        "symbol_ranges": {sym: {"start": "2024-01-01", "end": "2024-01-02"}},
        "last_sync_at": None,
    })
    ohlcv = pd.DataFrame(
        {"O": [1.0, 2.0], "H": [1.5, 2.5], "L": [0.8, 1.8], "C": [1.2, 2.2], "V": [10.0, 20.0], "QV": [12.0, 44.0]},
        index=[date(2024, 1, 1), date(2024, 1, 2)],
    )
    atomic_write_parquet(root / "symbols" / f"{sym}.parquet", ohlcv)

    # Funding cache
    _write_manifest(fr_manifest_path("um"), "um", [sym])
    fidx = pd.to_datetime(["2024-01-01 00:00:00Z", "2024-01-02 00:00:00Z"], utc=True)
    fraw = pd.DataFrame({"funding_rate": [0.01, -0.02], "mark_price": [1.0, 2.0]}, index=fidx)
    atomic_write_parquet(fr_symbol_path("um", sym), fraw)

    provider = BinanceVisionProvider(market="um")
    out = provider.load(start_date="2024-01-01", end_date="2024-01-02", symbols=[sym], include_funding_rates=True)
    assert "funding_rate" in out.columns
    assert out.loc[(date(2024, 1, 1), sym), "funding_rate"] == pytest.approx(0.01)
    assert out.loc[(date(2024, 1, 2), sym), "funding_rate"] == pytest.approx(-0.02)

    paths.clear_data_dir_cache()


def test_intraday_provider_load_places_raw_settlements_on_their_bars(tmp_path, monkeypatch):
    """5m loads take each settlement from the raw events (per bar), not daily sums."""
    from photontest.utils import paths

    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    from photontest.data_sources.binance_vision import BinanceVisionProvider
    from photontest.data_sources.binance_funding_rates import _manifest_path as fr_manifest_path, _symbol_path as fr_symbol_path
    from photontest.utils.atomic_io import atomic_write_json, atomic_write_parquet
    from photontest.utils.paths import get_cache_dir

    sym = "BTCUSDT"
    root = get_cache_dir("binance_vision/um/5m")
    atomic_write_json(root / "manifest.json", {
        "schema_version": 1, "market": "um", "interval": "5m", "symbols": [sym],
        "symbol_ranges": {sym: {"start": "2024-01-01", "end": "2024-01-01"}}, "last_sync_at": None,
    })
    stamps = pd.date_range("2024-01-01 07:45", "2024-01-01 08:20", freq="5min", tz="UTC", name="timestamp")
    stamps = stamps.delete(5)  # the 08:10 bar is missing
    ohlcv = pd.DataFrame({"O": 1.0, "H": 1.5, "L": 0.8, "C": 1.2, "V": 10.0, "QV": 12.0}, index=stamps)
    atomic_write_parquet(root / "symbols" / f"{sym}.parquet", ohlcv)
    _write_manifest(fr_manifest_path("um"), "um", [sym])
    events = pd.DataFrame({"funding_rate": [0.001, 0.002, 0.004]},
                          index=pd.to_datetime(["2024-01-01 08:00Z", "2024-01-01 08:15Z", "2024-01-01 08:12Z"], utc=True))
    atomic_write_parquet(fr_symbol_path("um", sym), events)

    out = BinanceVisionProvider(market="um", interval="5m").load(
        start_date="2024-01-01", end_date="2024-01-01", symbols=[sym], include_funding_rates=True)
    rates = out.xs(sym, level="symbol")["funding_rate"]
    # Start-labelled bars: 07:55 holds 08:00, 08:10 (missing) would hold 08:12 + 08:15 -> dropped.
    assert rates.to_dict() == {t: (0.001 if t.strftime("%H:%M") == "07:55" else 0.0) for t in rates.index}
    paths.clear_data_dir_cache()



def test_optional_funding_load_leaves_missing_cache_absent(tmp_path, monkeypatch):
    from photontest.data_sources import binance_funding_rates as funding
    from photontest.utils.paths import clear_data_dir_cache

    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    clear_data_dir_cache()
    try:
        rates = funding.load_daily_funding_rates(start_date="2024-01-01", end_date="2024-01-02",
                                                symbols=["BTCUSDT"], _allow_missing=True)
        assert rates.empty
        assert not (tmp_path / "binance_vision").exists()
    finally:
        clear_data_dir_cache()


@pytest.mark.parametrize("market,cached,missing", [
    ("um", {"BTCUSDT", "ETHUSDT"}, []),
    ("um", {"BTCUSDT"}, ["ETHUSDT"]),
    ("um", set(), ["BTCUSDT", "ETHUSDT"]),
    ("spot", {"BTCUSDT"}, []),
])
def test_python_backtest_uses_cached_binance_um_funding_by_default(tmp_path, monkeypatch, market, cached, missing):
    import warnings

    import photontest as pt
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec
    from photontest.data_sources import binance_funding_rates, binance_vision
    from photontest.shared_cache import SharedDataCache

    symbols = ["BTCUSDT", "ETHUSDT"]
    dates = pd.date_range("2024-01-01", periods=6).date
    monkeypatch.setattr(binance_vision, "_get_symbol_path", lambda market, symbol, interval: tmp_path / f"{symbol}.parquet")
    monkeypatch.setattr(binance_vision.BinanceVisionProvider, "_load_manifest", lambda self: {"symbols": symbols})
    monkeypatch.setattr(binance_funding_rates, "_manifest_path", lambda market: tmp_path / "funding.json")
    monkeypatch.setattr(binance_funding_rates, "_symbol_path", lambda market, symbol: tmp_path / f"{symbol}-funding.parquet")
    for symbol in symbols:
        pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 10000.}, index=dates).to_parquet(tmp_path / f"{symbol}.parquet")
        if symbol in cached:
            pd.DataFrame({"funding_rate": .01}, index=pd.to_datetime(dates, utc=True)).to_parquet(tmp_path / f"{symbol}-funding.parquet")

    spec = RunSpec(portfolio_name="Hold", data_source=f"binancevision:{market}",
                   start_date=str(dates[0]), end_date=str(dates[-1]), initial_capital=10000.)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        frame = load_data(spec)
    funding_warnings = [str(w.message) for w in recorded if "funding" in str(w.message).lower()]
    assert len(funding_warnings) == bool(missing)
    if missing:
        assert str(len(missing)) in funding_warnings[0]
        assert all(symbol in funding_warnings[0] for symbol in missing)

    def run(data, **options):
        strategy = pt.AdvancedStrategy(name="Hold", side="long", entry_setup="True", exit_rule="False",
                                       max_positions=2, qty_type="shares", quantity=1)
        result = pt.run_backtest_advanced_fast(strategy, data, initial_capital=10000.,
                                               options={"core": "rust_only", "liquidate_on_end": True, **options})
        assert result["core_path"] == "rust"
        return result

    result = run(frame)
    off = run(frame, accrue_funding=False)
    assert len(result["trades"]) == len(off["trades"]) == 2
    charged_symbols = len(cached) if market == "um" else 0
    assert off["final_equity"] - result["final_equity"] == pytest.approx(5. * charged_symbols)
    if charged_symbols:
        assert run(SharedDataCache.from_df(frame))["final_equity"] == pytest.approx(result["final_equity"])
    elif market == "um":
        with pytest.raises(ValueError, match="accrue_funding=True requires a 'funding_rate' column"):
            run(frame, accrue_funding=True)

    spec.engine_options = {"include_funding_rates": False}
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        excluded = load_data(spec)
    assert not [w for w in recorded if "funding" in str(w.message).lower()]
    assert "funding_rate" not in excluded
    assert run(excluded)["final_equity"] == pytest.approx(off["final_equity"])

    if missing:
        spec.engine_options = {"include_funding_rates": True}
        with pytest.raises(ValueError, match="funding.*ETHUSDT"):
            load_data(spec)


def test_default_funding_load_skips_an_unreadable_cache_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    from photontest.data_sources.binance_funding_rates import _symbol_path, load_daily_funding_rates

    path = _symbol_path("um", "BTCUSDT")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not parquet")
    empty = load_daily_funding_rates(start_date="2024-01-01", end_date="2024-01-02", symbols=["BTCUSDT"],
                                     _allow_missing=True)
    assert empty.empty
    with pytest.raises(Exception):
        load_daily_funding_rates(start_date="2024-01-01", end_date="2024-01-02", symbols=["BTCUSDT"])


@pytest.mark.parametrize("interval", ["1d", "5m"])
@pytest.mark.parametrize("asked", [None, True])
def test_funding_that_covers_part_of_the_bars_is_named_with_its_dates(tmp_path, monkeypatch, interval, asked):
    import warnings

    from photontest.data_sources import binance_funding_rates as funding, binance_vision

    monkeypatch.setattr(binance_vision, "_get_symbol_path", lambda market, symbol, interval: tmp_path / f"{symbol}.parquet")
    monkeypatch.setattr(funding, "_manifest_path", lambda market: tmp_path / "funding.json")
    monkeypatch.setattr(funding, "_symbol_path", lambda market, symbol: tmp_path / f"{symbol}-funding.parquet")
    bars = pd.date_range("2024-01-01", "2024-01-20", freq="D" if interval == "1d" else "5min", tz="UTC")
    ranges = {"AAAUSDT": ("2023-12-31", "2024-01-20 16:00"), "BBBUSDT": ("2024-01-01", "2024-01-09 16:00"),
              "CCCUSDT": ("2024-01-05", "2024-01-20 16:00")}
    for symbol, (first, last) in ranges.items():
        events = pd.date_range(first, last, freq="8h", tz="UTC")
        pd.DataFrame({"funding_rate": 0.0001}, index=events).to_parquet(tmp_path / f"{symbol}-funding.parquet")
        pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1., "QV": 1.},
                     index=bars.date if interval == "1d" else bars).to_parquet(tmp_path / f"{symbol}.parquet")
    _write_manifest(tmp_path / "funding.json", "um", sorted(ranges))
    manifest = json.loads((tmp_path / "funding.json").read_text())
    manifest["symbol_ranges"] = {symbol: {"start": pd.Timestamp(first, tz="UTC").isoformat(), "end": pd.Timestamp(last, tz="UTC").isoformat()}
                                 for symbol, (first, last) in ranges.items()}
    (tmp_path / "funding.json").write_text(json.dumps(manifest))

    def said(start, end):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            binance_vision.BinanceVisionProvider(market="um", interval=interval).load(
                start, end, symbols=sorted(ranges), include_funding_rates=asked)
        return [str(item.message) for item in caught if "funding" in str(item.message)]

    message, = said("2024-01-01", "2024-01-20")
    assert "BBBUSDT after 2024-01-09" in message and "CCCUSDT before 2024-01-05" in message and "AAAUSDT" not in message
    assert not said("2024-01-05", "2024-01-09")
