"""Tests for portfolio-config-driven adapter pipeline (Stage 1)."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available"
)


def test_portfolio_config_writes_current_schema_and_rejects_future() -> None:
    from photontest.config_schema import ConfigError, PORTFOLIO_SCHEMA_VERSION

    payload = PortfolioConfig(
        name="Versioned",
        strategies=[StrategyConfig(name="S")],
    ).to_dict()
    assert payload["schema_version"] == PORTFOLIO_SCHEMA_VERSION
    assert PortfolioConfig.from_dict(payload).name == "Versioned"

    payload["schema_version"] = "photontest.portfolio.v999"
    with pytest.raises(ConfigError, match="Unsupported portfolio schema version"):
        PortfolioConfig.from_dict(payload)


class TestBuildStrategyFromConfig:
    def test_basic_conversion(self):
        """StrategyConfig → PortfolioStrategy."""
        from photontest.app_services.adapters.photontest_adapter import build_strategy_from_config
        cfg = StrategyConfig(
            name="TestMomentum",
            side="long",
            entry_setup="C > ma_20",
            exit_rule="C < ma_10",
            setup_score="roc_5",
            max_positions=5,
            qty_type="percent",
            quantity=0.2,
            slippage="0.001 * fill_price",
            indicators=["ma", "roc"],
        )
        strat = build_strategy_from_config(cfg)
        assert strat.name == "TestMomentum"
        assert strat.max_positions == 5
        assert strat.entry_setup == "C > ma_20"
        assert strat.exit_rule == "C < ma_10"
        assert strat.setup_score == "roc_5"

    def test_none_optional_fields(self):
        """Handle None optional fields gracefully."""
        from photontest.app_services.adapters.photontest_adapter import build_strategy_from_config
        cfg = StrategyConfig(name="Minimal", entry_setup="C > ma_10", exit_rule="C < ma_10")
        strat = build_strategy_from_config(cfg)
        assert strat.name == "Minimal"

    def test_runtime_sizing_and_partial_exit_fields_round_trip(self):
        from photontest.app_services.adapters.photontest_adapter import (
            build_strategy_from_config,
        )

        cfg = StrategyConfig(
            name="RuntimeFields",
            exit_qty="0.5",
            exit_limit_qty="0.25",
            exit_stop_qty="1",
            entry_score="roc_20",
            qty_final="min(10, fill_shares)",
        )
        payload = PortfolioConfig(name="P", strategies=[cfg]).to_dict()
        restored = PortfolioConfig.from_dict(payload).strategies[0]
        strategy = build_strategy_from_config(restored)

        assert strategy.exit_qty == "0.5"
        assert strategy.exit_limit_qty == "0.25"
        assert strategy.exit_stop_qty == "1"
        assert strategy.entry_score == "roc_20"
        assert strategy.qty_final == "min(10, fill_shares)"


class TestValidatePortfolioConfig:
    def test_valid_config(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(
            name="TestPortfolio",
            strategies=[StrategyConfig(
                name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20",
                max_positions=3, quantity=0.25
            )]
        )
        result = validate_portfolio_config(cfg)
        assert result["valid"] is True
        assert result["errors"] == []

    def test_default_validation_uses_modern_photon_semantics(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(
            name="AdvancedOrders",
            strategies=[StrategyConfig(
                name="S1",
                entry_setup="C > highest_H_20[1]",
                exit_rule="bars_held >= 5",
                entry_stop="highest_H_20[1]",
                exit_stop="fill_price - 2 * ATR(7)",
                quantity_expr="0.25",
                max_positions=2,
                quantity=0.25,
            )]
        )

        result = validate_portfolio_config(cfg)

        assert result["valid"] is True
        assert not any("requires engine" in e for e in result["errors"])

    def test_empty_strategies(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(name="Empty", strategies=[])
        result = validate_portfolio_config(cfg)
        assert result["valid"] is False
        assert any("no strategies" in e for e in result["errors"])

    def test_empty_entry_setup(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(
            name="BadEntry",
            strategies=[StrategyConfig(name="S1", entry_setup="", exit_rule="C < ma_20")]
        )
        result = validate_portfolio_config(cfg)
        assert result["valid"] is False
        assert any("entry_setup is empty" in e for e in result["errors"])

    @pytest.mark.parametrize("max_positions, valid", [(0, True), (-1, False)])
    def test_nonnegative_max_positions(self, max_positions, valid):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(
            name="BadPos",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20", max_positions=max_positions)]
        )
        result = validate_portfolio_config(cfg)
        assert result["valid"] is valid

    def test_warns_on_unsupported_indicator_period(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(
            name="BadATR",
            strategies=[StrategyConfig(
                name="S1",
                entry_setup="atr_2 > 0",
                exit_rule="C < ma_20",
                max_positions=1,
                quantity=0.5,
                indicators=["atr", "ma"],
            )]
        )
        # The legacy engine value can still appear on stored artifacts, but
        # validation now rejects it outright.
        result = validate_portfolio_config(cfg, engine="portfolio_deprecated")
        assert result["valid"] is False
        assert any("has been retired" in e for e in result["errors"])

    def test_warns_on_unknown_identifier(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        cfg = PortfolioConfig(
            name="UnknownVar",
            strategies=[StrategyConfig(
                name="S1",
                entry_setup="rsi_2x < 15",
                exit_rule="C > C[1]",
                max_positions=1,
                quantity=0.5,
                indicators=["rsi"],
            )]
        )
        result = validate_portfolio_config(cfg)
        assert any(("Unknown identifier" in w and "rsi_2x" in w) for w in result["warnings"])


class TestLoadPortfolioConfig:
    def test_demo_lookup(self):
        """Demo portfolios should be found via PortfolioStore."""
        from photontest.app_services.adapters.photontest_adapter import load_portfolio_config
        spec = RunSpec(
            "MomentumDemo",
            "demo_etf",
            "2024-01-01",
            "2024-03-01",
            engine_options={"demo_portfolio": True},
        )
        cfg = load_portfolio_config(spec)
        assert cfg is not None
        assert cfg.name == "MomentumDemo"

    def test_frozen_snapshot_priority(self):
        """Frozen snapshot in engine_options takes priority."""
        from photontest.app_services.adapters.photontest_adapter import load_portfolio_config
        frozen = PortfolioConfig(
            name="Frozen",
            strategies=[StrategyConfig(name="X", entry_setup="C > ma_5", exit_rule="C < ma_5")],
            engine_options={
                "instrument_metadata_by_symbol": {
                    "SPY": {"price_currency": "USD", "point_value": 1}
                }
            },
        )
        spec = RunSpec(
            "Anything", "demo_etf", "2024-01-01", "2024-03-01",
            engine_options={"portfolio_config_json": frozen.to_json()}
        )
        cfg = load_portfolio_config(spec)
        assert cfg is not None
        assert cfg.name == "Frozen"
        assert cfg.strategies[0].entry_setup == "C > ma_5"


class TestSymbolFiltering:
    def test_include_filter(self):
        """symbols_include should keep only specified symbols."""
        from photontest.app_services.adapters.photontest_adapter import _filter_symbols
        idx = pd.MultiIndex.from_tuples([
            ("2024-01-01", "AAA"), ("2024-01-01", "BBB"), ("2024-01-01", "CCC")
        ], names=["date", "symbol"])
        df = pd.DataFrame({"C": [1, 2, 3]}, index=idx)
        filtered = _filter_symbols(df, include=["AAA", "CCC"])
        symbols = filtered.index.get_level_values("symbol").unique().tolist()
        assert symbols == ["AAA", "CCC"]

    def test_exclude_filter(self):
        """symbols_exclude should remove specified symbols."""
        from photontest.app_services.adapters.photontest_adapter import _filter_symbols
        idx = pd.MultiIndex.from_tuples([
            ("2024-01-01", "AAA"), ("2024-01-01", "BBB"), ("2024-01-01", "CCC")
        ], names=["date", "symbol"])
        df = pd.DataFrame({"C": [1, 2, 3]}, index=idx)
        filtered = _filter_symbols(df, exclude=["BBB"])
        symbols = filtered.index.get_level_values("symbol").unique().tolist()
        assert symbols == ["AAA", "CCC"]


class TestLoadDataSources:
    def test_load_data_accepts_shipped_pit_ohlcv_aliases(self):
        """The documented PIT fixture should load through the string data-source route."""
        from photontest.app_services.adapters.photontest_adapter import load_data

        dataset = Path("examples/data/pit_equities_membership/dataset.csv").resolve()
        spec = RunSpec("PIT", str(dataset), "2020-01-01", "2020-01-05", engine_options={})

        df = load_data(spec)

        assert isinstance(df.index, pd.MultiIndex)
        assert df.index.names == ["date", "symbol"]
        assert {"O", "H", "L", "C", "V"}.issubset(df.columns)
        assert "is_in_universe" in df.columns

    def test_load_data_single_symbol_csv(self, tmp_path):
        """load_data should support single-symbol CSVs (no symbol column)."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        csv_path = tmp_path / "single.csv"
        pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "open": [100, 101],
            "high": [102, 103],
            "low": [99, 100],
            "close": [101, 102],
            "volume": [1000, 1100],
        }).to_csv(csv_path, index=False)
        spec = RunSpec("P", str(csv_path), "2024-01-01", "2024-01-02", engine_options={})
        df = load_data(spec)
        assert hasattr(df.index, "get_level_values")
        assert df.index.names == ["date", "symbol"]
        assert set(["O", "H", "L", "C"]).issubset(set(df.columns))

    def test_load_data_parquet(self, tmp_path):
        """load_data should support Parquet files with date+symbol columns."""
        pytest.importorskip("pyarrow")
        from photontest.app_services.adapters.photontest_adapter import load_data
        pq_path = tmp_path / "data.parquet"
        pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "symbol": ["AAA", "BBB", "AAA", "BBB"],
            "open": [1, 2, 3, 4],
            "high": [1.1, 2.1, 3.1, 4.1],
            "low": [0.9, 1.9, 2.9, 3.9],
            "close": [1.05, 2.05, 3.05, 4.05],
            "volume": [10, 20, 30, 40],
        }).to_parquet(pq_path, index=False)
        spec = RunSpec("P", str(pq_path), "2024-01-01", "2024-01-02", engine_options={})
        df = load_data(spec)
        assert hasattr(df.index, "get_level_values")
        assert df.index.names == ["date", "symbol"]
        assert set(["O", "H", "L", "C"]).issubset(set(df.columns))

    def test_load_data_yfinance_includes_a_date_only_end_day(self, monkeypatch):
        """Yahoo's end is exclusive; a date-only end date asks for the next day."""
        import photontest
        from photontest.app_services.adapters.photontest_adapter import load_data

        calls = []

        def exclusive_end_yahoo(symbols, *, start=None, end=None, **_kwargs):
            calls.append((start, end))
            dates = pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="D")
            index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
            return pd.DataFrame({"O": 1.0, "H": 1.0, "L": 1.0, "C": 1.0, "V": 1.0}, index=index)

        monkeypatch.setattr(photontest, "load_yfinance_multiple", exclusive_end_yahoo)
        spec = RunSpec("P", "yfinance:SPY", "2024-01-01", "2024-01-05", engine_options={})
        df = load_data(spec)
        assert calls == [("2024-01-01", "2024-01-06")]
        assert df.index.get_level_values("date").max() == pd.Timestamp("2024-01-05")

    def test_load_data_yfinance_end_today_does_not_ask_past_today(self, monkeypatch):
        """A run ending today must not load today's unfinished candle."""
        import photontest
        from photontest.app_services.adapters.photontest_adapter import load_data

        calls = []
        today = pd.Timestamp.today().strftime("%Y-%m-%d")

        def exclusive_end_yahoo(symbols, *, start=None, end=None, **_kwargs):
            calls.append((start, end))
            dates = pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="D")
            index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
            return pd.DataFrame({"O": 1.0, "H": 1.0, "L": 1.0, "C": 1.0, "V": 1.0}, index=index)

        monkeypatch.setattr(photontest, "load_yfinance_multiple", exclusive_end_yahoo)
        start = (pd.Timestamp(today) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        load_data(RunSpec("P", "yfinance:SPY", start, today, engine_options={}))
        assert calls == [(start, today)]

    def test_filter_removes_all_raises(self):
        """If filtering removes all symbols, raise ValueError."""
        from photontest.app_services.adapters.photontest_adapter import _filter_symbols
        idx = pd.MultiIndex.from_tuples([
            ("2024-01-01", "AAA")
        ], names=["date", "symbol"])
        df = pd.DataFrame({"C": [1]}, index=idx)
        with pytest.raises(ValueError, match="removed all symbols"):
            _filter_symbols(df, include=["ZZZ"])

    def test_load_data_flexdata_source_symbols(self, monkeypatch):
        """load_data should route flexdata:SYMS through photontest.load_flexdata."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        captured = {}
        idx = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-01"), "AAPL"), (pd.Timestamp("2024-01-02"), "AAPL")],
            names=["date", "symbol"],
        )
        mock_df = pd.DataFrame(
            {"O": [1.0, 1.1], "H": [1.2, 1.3], "L": [0.9, 1.0], "C": [1.1, 1.2], "V": [100, 110]},
            index=idx,
        )
        def _mock_load_flexdata(symbols=None, **kwargs):
            captured["symbols"] = symbols
            captured.update(kwargs)
            return mock_df
        monkeypatch.setattr("photontest.load_flexdata", _mock_load_flexdata)
        spec = RunSpec(
            "P",
            "flexdata:AAPL,MSFT",
            "2024-01-01",
            "2024-01-02",
            engine_options={"flexdata_timeframe": "1d", "flexdata_realtime": False},
        )
        df = load_data(spec)
        assert list(captured["symbols"]) == ["AAPL", "MSFT"]
        assert captured["timeframe"] == "1d"
        assert captured["realtime"] is False
        assert not df.empty
        assert df.index.names == ["date", "symbol"]

    def test_load_data_flexdata_requires_symbols_or_universe_kwargs(self):
        """Bare flexdata source should fail without symbols or universe kwargs."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        spec = RunSpec("P", "flexdata", "2024-01-01", "2024-01-02", engine_options={})
        with pytest.raises(ValueError, match="flexdata source requires symbols"):
            load_data(spec)

    def test_load_data_flexdata_universe_routes_to_fd_get(self, monkeypatch):
        """engine_options.flexdata_universe should route through load_flexdata(universe=...)."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        captured = {}
        idx = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-01"), "AAPL"), (pd.Timestamp("2024-01-02"), "AAPL")],
            names=["date", "symbol"],
        )
        mock_df = pd.DataFrame(
            {"O": [1.0, 1.1], "H": [1.2, 1.3], "L": [0.9, 1.0], "C": [1.1, 1.2], "V": [100, 110]},
            index=idx,
        )
        def _mock_load_flexdata(symbols=None, **kwargs):
            captured["symbols"] = symbols
            captured.update(kwargs)
            return mock_df
        monkeypatch.setattr("photontest.load_flexdata", _mock_load_flexdata)
        spec = RunSpec(
            "P",
            "flexdata",
            "2024-01-01",
            "2024-01-02",
            engine_options={
                "flexdata_universe": "sp500",
                "flexdata_kwargs": {"sync": False, "membership": "filter"},
                "flexdata_timeframe": "1d",
                "flexdata_realtime": False,
            },
        )
        df = load_data(spec)
        assert captured["symbols"] in (None, [])
        assert captured["universe"] == "sp500"
        assert captured["sync"] is False
        assert captured["membership"] == "filter"
        assert df.index.names == ["date", "symbol"]

    def test_load_data_flexdata_symbols_include_string(self, monkeypatch):
        """symbols_include provided as comma string should be parsed as symbols."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        captured = {}
        idx = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-01"), "AAPL"), (pd.Timestamp("2024-01-02"), "AAPL")],
            names=["date", "symbol"],
        )
        mock_df = pd.DataFrame(
            {"O": [1.0, 1.1], "H": [1.2, 1.3], "L": [0.9, 1.0], "C": [1.1, 1.2], "V": [100, 110]},
            index=idx,
        )
        def _mock_load_flexdata(symbols=None, **kwargs):
            captured["symbols"] = symbols
            return mock_df
        monkeypatch.setattr("photontest.load_flexdata", _mock_load_flexdata)
        spec = RunSpec(
            "P",
            "flexdata",
            "2024-01-01",
            "2024-01-02",
            engine_options={"symbols_include": "AAPL, MSFT"},
        )
        load_data(spec)
        assert captured["symbols"] == ["AAPL", "MSFT"]

    def test_load_data_flexdata_kwargs_none_is_treated_as_empty_dict(self, monkeypatch):
        """Adapter should treat engine_options.flexdata_kwargs=None as {} (robustness)."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        captured = {}
        idx = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-01"), "AAPL"), (pd.Timestamp("2024-01-02"), "AAPL")],
            names=["date", "symbol"],
        )
        mock_df = pd.DataFrame(
            {"O": [1.0, 1.1], "H": [1.2, 1.3], "L": [0.9, 1.0], "C": [1.1, 1.2], "V": [100, 110]},
            index=idx,
        )
        def _mock_load_flexdata(symbols=None, **kwargs):
            captured["symbols"] = symbols
            captured.update(kwargs)
            return mock_df
        monkeypatch.setattr("photontest.load_flexdata", _mock_load_flexdata)
        spec = RunSpec(
            "P",
            "flexdata",
            "2024-01-01",
            "2024-01-02",
            engine_options={"symbols_include": ["AAPL"], "flexdata_kwargs": None, "flexdata_realtime": False},
        )
        df = load_data(spec)
        assert captured["symbols"] == ["AAPL"]
        assert df.index.names == ["date", "symbol"]

    def test_load_data_flexdata_universe_rejects_symbols_include(self, monkeypatch):
        """Do not silently ignore symbols_include when flexdata_universe is provided."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        monkeypatch.setattr("photontest.load_flexdata", lambda *a, **kw: pd.DataFrame())
        spec = RunSpec(
            "P",
            "flexdata",
            "2024-01-01",
            "2024-01-02",
            engine_options={"symbols_include": ["AAPL"], "flexdata_universe": "sp500"},
        )
        with pytest.raises(ValueError, match="Provide either symbols.*OR a flexdata universe"):
            load_data(spec)

    def test_load_data_flexdata_intraday_keeps_full_end_day(self, monkeypatch):
        """Date-only end_date should keep intraday bars throughout that day."""
        from photontest.app_services.adapters.photontest_adapter import load_data
        idx = pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-01 12:00:00"), "AAPL"),
                (pd.Timestamp("2024-01-02 15:30:00"), "AAPL"),
                (pd.Timestamp("2024-01-03 09:30:00"), "AAPL"),
            ],
            names=["date", "symbol"],
        )
        mock_df = pd.DataFrame(
            {"O": [1.0, 1.1, 1.2], "H": [1.2, 1.3, 1.4], "L": [0.9, 1.0, 1.1], "C": [1.1, 1.2, 1.3], "V": [100, 110, 120]},
            index=idx,
        )
        monkeypatch.setattr("photontest.load_flexdata", lambda *a, **kw: mock_df)
        spec = RunSpec(
            "P",
            "flexdata:AAPL",
            "2024-01-01",
            "2024-01-02",
            engine_options={"flexdata_timeframe": "1h", "flexdata_realtime": False},
        )
        df = load_data(spec)
        dates = df.index.get_level_values("date")
        assert pd.Timestamp("2024-01-02 15:30:00") in set(dates)
        assert pd.Timestamp("2024-01-03 09:30:00") not in set(dates)


class TestRunBacktestWithConfig:
    @pytest.mark.slow
    @pytest.mark.filterwarnings("ignore:.*photontest\\.engine_portfolio is deprecated.*:DeprecationWarning")
    def test_real_strategy_path(self):
        """With use_portfolio_config=True, real strategies are used."""
        from photontest import prepare_multiindex_data
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        # Synthetic data
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        dfs = []
        for sym in ["A", "B"]:
            np.random.seed(hash(sym) % 2**32)
            price = 100 + np.cumsum(np.random.randn(60) * 2)
            df = pd.DataFrame({
                "date": dates, "O": price * 0.99, "H": price * 1.01,
                "L": price * 0.98, "C": price, "V": np.random.randint(1000, 10000, 60), "symbol": sym
            }).set_index("date")
            dfs.append(df)
        data = prepare_multiindex_data(dfs)
        data.attrs["instrument_metadata_by_symbol"] = {
            symbol: {"price_currency": "USD", "point_value": 1}
            for symbol in ("A", "B")
        }
        cfg = PortfolioConfig(
            name="TestReal",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_10", exit_rule="C < ma_10", max_positions=2)]
        )
        spec = RunSpec("TestReal", "synthetic", "2024-01-01", "2024-02-28", engine_options={"use_portfolio_config": True})
        events = []
        results = run_backtest(spec, data, lambda e: events.append(e), cfg)
        assert "final_equity" in results
        # Confirm [REAL] was logged
        log_msgs = [str(e) for e in events]
        assert any("[REAL]" in m for m in log_msgs)

    @pytest.mark.slow
    def test_real_strategy_snapshot_path_uses_advanced_fast(self):
        """GUI-style run spec (snapshot) should run advanced_fast and avoid demo fallback."""
        from photontest import prepare_multiindex_data
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
        # Synthetic data
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        dfs = []
        for sym in ["A", "B"]:
            np.random.seed(hash(sym) % 2**32)
            price = 100 + np.cumsum(np.random.randn(60) * 2)
            df = pd.DataFrame({
                "date": dates, "O": price * 0.99, "H": price * 1.01,
                "L": price * 0.98, "C": price, "V": np.random.randint(1000, 10000, 60), "symbol": sym
            }).set_index("date")
            dfs.append(df)
        data = prepare_multiindex_data(dfs)
        data.attrs["instrument_metadata_by_symbol"] = {
            symbol: {"price_currency": "USD", "point_value": 1}
            for symbol in ("A", "B")
        }
        cfg = PortfolioConfig(
            name="SnapshotReal",
            data_source="synthetic",
            start_date="2024-01-01",
            end_date="2024-02-28",
            initial_capital=100000.0,
            strategies=[StrategyConfig(name="UniqueStrategyXYZ", entry_setup="C > ma_10", exit_rule="C < ma_10", max_positions=2)],
        )
        spec, _, errors = build_run_spec_from_portfolio(cfg)
        assert not errors
        assert spec.engine_options.get("engine") == "photon"
        assert spec.engine_options.get("use_portfolio_config") is True
        assert "portfolio_config_json" in spec.engine_options

    @pytest.mark.slow
    def test_demo_fallback(self):
        """Without use_portfolio_config, demo strategies are used."""
        from photontest import prepare_multiindex_data
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        dfs = []
        for sym in ["A", "B"]:
            np.random.seed(hash(sym) % 2**32)
            price = 100 + np.cumsum(np.random.randn(60) * 2)
            df = pd.DataFrame({
                "date": dates, "O": price * 0.99, "H": price * 1.01,
                "L": price * 0.98, "C": price, "V": np.random.randint(1000, 10000, 60), "symbol": sym
            }).set_index("date")
            dfs.append(df)
        data = prepare_multiindex_data(dfs)
        data.attrs["instrument_metadata_by_symbol"] = {
            symbol: {"price_currency": "USD", "point_value": 1}
            for symbol in ("A", "B")
        }
        spec = RunSpec(
            "MomentumDemo",
            "synthetic",
            "2024-01-01",
            "2024-02-28",
            engine_options={"demo_portfolio": True},
        )
        events = []
        results = run_backtest(spec, data, lambda e: events.append(e), None)
        log_msgs = [str(e) for e in events]
        assert any("[DEMO]" in m for m in log_msgs)


class TestPortfolioConfigEngineOptions:
    """Tests for engine_options field in PortfolioConfig."""
    
    def test_default_engine_options_empty(self):
        """New portfolio has empty engine_options by default."""
        cfg = PortfolioConfig(name="Test")
        assert cfg.engine_options == {}
    
    def test_roundtrip_preserves_engine_options(self):
        """to_dict/from_dict roundtrip preserves engine_options."""
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={"engine": "advanced_fast", "allocator_mode": "realtest", "shared_cash": False},
        )
        d = cfg.to_dict()
        cfg2 = PortfolioConfig.from_dict(d)
        assert cfg2.engine_options == {"engine": "advanced_fast", "allocator_mode": "realtest", "shared_cash": False}
    
    def test_json_roundtrip_preserves_engine_options(self):
        """JSON roundtrip preserves engine_options."""
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={"engine": "advanced_fast", "shared_cash": True},
        )
        json_str = cfg.to_json()
        cfg2 = PortfolioConfig.from_json(json_str)
        assert cfg2.engine_options == {"engine": "advanced_fast", "shared_cash": True}
    
    def test_from_dict_missing_engine_options(self):
        """from_dict handles missing engine_options (backward compat)."""
        d = {"name": "Legacy", "strategies": [{"name": "S1", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}]}
        cfg = PortfolioConfig.from_dict(d)
        assert cfg.engine_options == {}

    def test_validate_portfolio_accepts_library_symbols_in_strategy_fields(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config

        cfg = PortfolioConfig(
            name="LibraryCfg",
            library={
                "trend_gate": "C > MA(C, 20)",
                "risk_unit": "ATR(14)",
            },
            strategies=[
                StrategyConfig(
                    name="S1",
                    entry_setup="trend_gate",
                    exit_rule="C < MA(C, 20)",
                    quantity_expr="risk_unit / 100",
                )
            ],
        )

        result = validate_portfolio_config(cfg, engine="photon")

        assert not any("Unknown identifier 'trend_gate'" in warning for warning in result["warnings"])
        assert not any("Unknown identifier 'risk_unit'" in warning for warning in result["warnings"])


class TestStrategyConfigAdvancedOrders:
    """Tests for limit/stop order fields in StrategyConfig (Phase 10)."""
    
    def test_default_order_fields_none(self):
        """New strategy has all order fields as None by default."""
        cfg = StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")
        assert cfg.entry_limit is None
        assert cfg.entry_stop is None
        assert cfg.exit_limit is None
        assert cfg.exit_stop is None
        assert cfg.quantity_expr is None
    
    def test_has_advanced_orders_false_by_default(self):
        """has_advanced_orders returns False for basic strategy."""
        cfg = StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")
        assert cfg.has_advanced_orders() is False
    
    def test_has_advanced_orders_with_entry_limit(self):
        """has_advanced_orders returns True with entry_limit."""
        cfg = StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20",
                            entry_limit="C * 0.99")
        assert cfg.has_advanced_orders() is True
    
    def test_has_advanced_orders_with_exit_stop(self):
        """has_advanced_orders returns True with exit_stop."""
        cfg = StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20",
                            exit_stop="fill_price * 0.95")
        assert cfg.has_advanced_orders() is True
    
    def test_roundtrip_preserves_order_fields(self):
        """to_dict/from_dict roundtrip preserves order fields."""
        cfg = StrategyConfig(
            name="LimitStrategy",
            entry_setup="rsi_14 < 30",
            exit_rule="bars_held >= 5",
            entry_limit="C * 0.99",
            exit_stop="fill_price * 0.95",
            exit_limit="fill_price * 1.10",
            quantity_expr="atr_14 / 100",
        )
        d = cfg.to_dict()
        cfg2 = StrategyConfig.from_dict(d)
        assert cfg2.entry_limit == "C * 0.99"
        assert cfg2.exit_stop == "fill_price * 0.95"
        assert cfg2.exit_limit == "fill_price * 1.10"
        assert cfg2.quantity_expr == "atr_14 / 100"
        assert cfg2.entry_stop is None  # Not set
    
    def test_json_roundtrip_preserves_order_fields(self):
        """JSON roundtrip preserves order fields via portfolio."""
        strat = StrategyConfig(
            name="LimitStrategy",
            entry_setup="C > ma_20",
            exit_rule="C < ma_20",
            entry_limit="L",  # Buy at today's low
            exit_stop="fill_price * 0.92",  # 8% stop loss
        )
        portfolio = PortfolioConfig(name="LimitPortfolio", strategies=[strat])
        json_str = portfolio.to_json()
        portfolio2 = PortfolioConfig.from_json(json_str)
        strat2 = portfolio2.strategies[0]
        assert strat2.entry_limit == "L"
        assert strat2.exit_stop == "fill_price * 0.92"
    
    def test_from_dict_missing_order_fields_backward_compat(self):
        """from_dict handles missing order fields (backward compat)."""
        d = {"name": "Legacy", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}
        cfg = StrategyConfig.from_dict(d)
        assert cfg.entry_limit is None
        assert cfg.exit_stop is None
        assert cfg.has_advanced_orders() is False


class TestAdvancedOrderPipeline:
    """Tests for order fields in the run pipeline (Phase 10D)."""
    
    def test_build_advanced_strategy_includes_order_fields(self):
        """build_advanced_strategy_from_config should pass order fields."""
        from photontest.app_services.adapters.photontest_adapter import build_advanced_strategy_from_config
        
        strat_cfg = StrategyConfig(
            name="LimitStrat",
            entry_setup="rsi_14 < 30",
            exit_rule="bars_held >= 5",
            entry_limit="C * 0.99",
            exit_stop="fill_price * 0.92",
            quantity_expr="atr_14 / 100",
        )
        
        adv_strat = build_advanced_strategy_from_config(strat_cfg)
        
        assert adv_strat.entry_limit == "C * 0.99"
        assert adv_strat.exit_stop == "fill_price * 0.92"
        assert adv_strat.quantity_expr == "atr_14 / 100"
        assert adv_strat.entry_stop is None  # Not set
        assert adv_strat.exit_limit is None  # Not set
    
    def test_build_advanced_strategy_none_order_fields(self):
        """build_advanced_strategy_from_config handles None order fields."""
        from photontest.app_services.adapters.photontest_adapter import build_advanced_strategy_from_config
        
        strat_cfg = StrategyConfig(
            name="BasicStrat",
            entry_setup="C > ma_20",
            exit_rule="C < ma_20",
        )
        
        adv_strat = build_advanced_strategy_from_config(strat_cfg)
        
        assert adv_strat.entry_limit is None
        assert adv_strat.entry_stop is None
        assert adv_strat.exit_limit is None
        assert adv_strat.exit_stop is None
        assert adv_strat.quantity_expr is None


class TestAdvancedOrderValidation:
    """Tests for validation of advanced order fields (Phase 10B)."""
    
    def test_limit_orders_require_advanced_engine(self):
        """Retired engine requests should fail closed before order-type compatibility matters."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        
        strat = StrategyConfig(
            name="LimitStrat",
            entry_setup="rsi_14 < 30",
            exit_rule="bars_held >= 5",
            entry_limit="C * 0.99",  # Limit order
        )
        cfg = PortfolioConfig(name="LimitTest", strategies=[strat])
        
        # Retired engine should error immediately.
        result = validate_portfolio_config(cfg, engine="portfolio_deprecated")
        assert not result["valid"]
        assert any("has been retired" in e for e in result["errors"])
        
        # Advanced engine should not error
        result = validate_portfolio_config(cfg, engine="advanced_fast")
        # Should not have the engine compatibility error
        assert not any("advanced_fast" in e for e in result.get("errors", []))
    
    def test_both_entry_limit_and_stop_warns(self):
        """Having both entry_limit and entry_stop should warn."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        
        strat = StrategyConfig(
            name="BothEntryTypes",
            entry_setup="C > ma_20",
            exit_rule="C < ma_20",
            entry_limit="L",
            entry_stop="H + 0.01",
        )
        cfg = PortfolioConfig(name="BothTest", strategies=[strat])
        
        result = validate_portfolio_config(cfg, engine="advanced_fast")
        assert any("both entry_limit and entry_stop" in w for w in result.get("warnings", []))
    
    def test_exit_stop_valid_on_advanced_engine(self):
        """Exit stop (stop loss) should be valid on advanced engine."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        
        strat = StrategyConfig(
            name="StopLoss",
            entry_setup="C > ma_20",
            exit_rule="bars_held >= 20",
            exit_stop="fill_price * 0.92",  # 8% stop loss
        )
        cfg = PortfolioConfig(name="StopTest", strategies=[strat])
        
        result = validate_portfolio_config(cfg, engine="advanced_fast")
        # Should not have engine-related errors
        assert not any("advanced_fast" in e for e in result.get("errors", []))

    def test_quantity_expr_requires_advanced_engine(self):
        """Retired engine requests should fail closed even when quantity_expr is present."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        strat = StrategyConfig(
            name="QtyExpr",
            entry_setup="C > ma_20",
            exit_rule="C < ma_20",
            quantity_expr="atr_14 / 100",
        )
        cfg = PortfolioConfig(name="QtyExprTest", strategies=[strat])
        result = validate_portfolio_config(cfg, engine="portfolio_deprecated")
        assert not result["valid"]
        assert any("has been retired" in e for e in result.get("errors", []))

    def test_multi_strategy_legacy_engine_requires_migration(self):
        """The retired legacy engine must fail closed instead of silently truncating."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config

        cfg = PortfolioConfig(
            name="LegacyMulti",
            strategies=[
                StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20"),
                StrategyConfig(name="S2", entry_setup="rsi_14 < 30", exit_rule="rsi_14 > 70"),
            ],
        )

        result = validate_portfolio_config(cfg, engine="portfolio_deprecated")

        assert result["valid"] is False
        assert any("has been retired" in e for e in result["errors"])

    def test_invalid_engine_option_fails_validation(self):
        """Invalid configured engine values should fail fast during validation."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config

        cfg = PortfolioConfig(
            name="BadEngine",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={"engine": "definitely_not_real"},
        )

        result = validate_portfolio_config(cfg)

        assert result["valid"] is False
        assert any("engine_options:" in e and "definitely_not_real" in e for e in result["errors"])
    
    def test_no_advanced_orders_no_extra_validation(self):
        """Basic strategies still fail when a retired engine is requested."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        
        strat = StrategyConfig(
            name="Basic",
            entry_setup="C > ma_20",
            exit_rule="C < ma_20",
        )
        cfg = PortfolioConfig(name="BasicTest", strategies=[strat])
        
        result = validate_portfolio_config(cfg, engine="portfolio_deprecated")
        assert result["valid"] is False
        assert any("has been retired" in e for e in result["errors"])

    def test_live_safe_validation_rejects_backtest_only_untiltrue(self):
        """Live-safe validation should reject backtest-only helpers even if generic syntax is valid."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config

        strat = StrategyConfig(
            name="LiveUnsafe",
            entry_setup="UntilTrue(C > MA(C, 20), 20) < 5",
            exit_rule="C < MA(C, 20)",
        )
        cfg = PortfolioConfig(name="LiveUnsafeTest", strategies=[strat])

        generic = validate_portfolio_config(cfg, engine="photon")
        live = validate_portfolio_config(cfg, engine="photon", live_safe=True)

        assert generic["valid"] is False
        assert any("only in exit_rule" in e for e in generic["errors"])
        assert live["valid"] is False
        assert any("only in exit_rule" in e for e in live["errors"])

    def test_live_safe_validation_rejects_position_state_inside_symbol_extern(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config

        strat = StrategyConfig(
            name="LiveSymbolExternUnsafe",
            entry_setup="C > 0",
            exit_rule="Extern(BTCUSDT, S.M2M > 0)",
        )
        cfg = PortfolioConfig(name="LiveSymbolExternUnsafeTest", strategies=[strat])

        live = validate_portfolio_config(cfg, engine="photon", live_safe=True)

        assert live["valid"] is False
        assert any("referenced-symbol market-data snapshot" in error for error in live["errors"])

    def test_live_safe_validation_accepts_promoted_runtime_identifiers(self):
        """Live-safe validation should accept promoted exit/runtime identifiers."""
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config

        strat = StrategyConfig(
            name="LiveRuntimeUnsafe",
            entry_setup="C > 0",
            exit_rule="S.DDDlr > 0",
        )
        cfg = PortfolioConfig(name="LiveRuntimeUnsafeTest", strategies=[strat])

        live = validate_portfolio_config(cfg, engine="photon", live_safe=True)

        assert live["valid"] is True
        assert not any("not promoted on the live single-deployment exit_rule path" in e for e in live["errors"])



class TestAgentParityOrderFields:
    """Tests for agent parity with order fields (Phase 10F)."""
    
    def test_agent_session_validates_order_fields(self):
        """AgentSession.validate_portfolio should handle order fields."""
        from photontest_agent import AgentSession
        
        strat = StrategyConfig(
            name="LimitStrat",
            entry_setup="rsi_14 < 30",
            exit_rule="bars_held >= 5",
            entry_limit="C * 0.99",
            exit_stop="fill_price * 0.92",
        )
        cfg = PortfolioConfig(name="AgentLimitTest", strategies=[strat])
        
        session = AgentSession()
        result = session.validate_portfolio(cfg)
        
        # Should be valid when using advanced_fast (the default for agent)
        assert result["valid"]
    
    def test_agent_session_save_load_roundtrip_order_fields(self):
        """AgentSession save/get should preserve order fields."""
        from photontest_agent import AgentSession
        import tempfile
        import os
        
        strat = StrategyConfig(
            name="LimitStrat",
            entry_setup="rsi_14 < 30",
            exit_rule="bars_held >= 5",
            entry_limit="L",
            exit_limit="fill_price * 1.10",
            exit_stop="fill_price * 0.90",
        )
        cfg = PortfolioConfig(name="AgentRoundtripTest", strategies=[strat])
        
        session = AgentSession()
        
        # Save via session
        path = session.save_portfolio(cfg)
        assert path
        
        # Load back
        loaded = session.get_portfolio("AgentRoundtripTest")
        assert loaded is not None
        assert loaded.strategies[0].entry_limit == "L"
        assert loaded.strategies[0].exit_limit == "fill_price * 1.10"
        assert loaded.strategies[0].exit_stop == "fill_price * 0.90"
        
        # Cleanup
        try:
            os.unlink(path)
        except Exception:
            pass
