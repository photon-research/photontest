"""Tests for the app_services photontest adapter (formerly under photontest_gui)."""
import json
import pytest
from pathlib import Path
import numpy as np
import pandas as pd
from photontest.data import prepare_multiindex_data
from photontest.app_services.domain.models import RunSpec, ResultModel
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

# Skip if photontest not available or network issues
pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available"
)


class TestPhotontestAdapter:
    def test_result_diagnostics_pass_through_conversion_and_persistence(self):
        from photontest.app_services.adapters.photontest_adapter import (
            convert_to_result_model,
            normalize_engine_results,
        )

        attribution = {
            "dates": ["2025-01-01"],
            "portfolio_pnl": [1.0],
            "by_strategy": {"Alpha": [0.8]},
            "by_side": {"long": [0.8]},
            "by_stats_group": {"Group": [0.8]},
            "account_residual": [0.2],
            "contributions": {"portfolio": [0.00001]},
        }
        refusals = [{
            "date": "2025-01-01", "strategy": "Alpha", "symbol": "SPY",
            "reason_code": "cap", "cap_name": "MaxPositions", "cap_owner": "Group",
            "cap_owner_type": "stats_group",
        }]
        authority = {
            "strategy_name": "PORTFOLIO",
            "equity_curve": [100000.0],
            "pnl_attribution": attribution,
            "refused_entries": refusals,
        }
        strategy = type("Strategy", (), {"name": "Alpha", "is_tracker": False})()
        normalized = normalize_engine_results(
            [authority, {"strategy_name": "Alpha", "equity_curve": [100000.0]}],
            RunSpec("Portfolio", "dummy", "2025-01-01", "2025-01-01"),
            None,
            [strategy],
            {},
        )

        assert normalized["pnl_attribution"] is attribution
        assert normalized["refused_entries"] is refusals
        single = normalize_engine_results(
            {"strategy_name": "Alpha", "equity_curve": [100000.0],
             "pnl_attribution": attribution, "refused_entries": refusals},
            RunSpec("Alpha", "dummy", "2025-01-01", "2025-01-01"), None,
            [strategy], {},
        )
        assert single["pnl_attribution"] is attribution
        assert single["refused_entries"] is refusals
        model = convert_to_result_model(
            "diagnostics", RunSpec("Portfolio", "dummy", "2025-01-01", "2025-01-01"),
            normalized, {}, lambda _event: None,
        )
        restored = ResultModel.from_persisted_json(model.to_persisted_json())
        assert restored.pnl_attribution == attribution
        assert restored.refused_entries == refusals

    def test_create_demo_strategy(self):
        """Test demo strategy creation."""
        from photontest.app_services.adapters.photontest_adapter import create_demo_strategy
        strategy = create_demo_strategy("MomentumDemo")
        assert strategy.name == "MomentumDemo"
        assert strategy.side == "long"
        assert strategy.max_positions == 3
    
    def test_create_mean_reversion_strategy(self):
        from photontest.app_services.adapters.photontest_adapter import create_demo_strategy
        strategy = create_demo_strategy("MeanReversionDemo")
        assert strategy.name == "MeanReversionDemo"
        assert "rsi_14" in strategy.entry_setup
    
    def test_create_default_strategy(self):
        from photontest.app_services.adapters.photontest_adapter import create_demo_strategy
        strategy = create_demo_strategy("CustomName")
        assert strategy.name == "CustomName"
    
    def test_leftover_cash_keeps_its_profit_and_gets_no_ratio_or_drawdown(self):
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model
        from photontest.app_services.domain.models import RunSpec

        spec = RunSpec(portfolio_name="Test", data_source="demo", start_date="2020-01-01", end_date="2020-01-03",
                       initial_capital=100.0, engine_options={})
        rows = [{"strategy_name": "Trend", "initial_capital": 100.0, "equity_curve": [100.0, 110.0, 120.0]},
                {"strategy_name": "UNALLOCATED_CASH", "initial_capital": 0.0, "equity_curve": [0.0, -2.0, -3.0]}]
        model = convert_to_result_model("cash", spec, {
            "equity_curve": [100.0, 108.0, 117.0], "dates": ["2020-01-01", "2020-01-02", "2020-01-03"], "trades": [],
            "_raw_strategy_results": rows,
            "_strategy_curves": {f"Strategy: {row['strategy_name']} [alloc]": row["equity_curve"] for row in rows},
        }, {})
        assert model.strategy_metrics[-1] == {"name": "UNALLOCATED_CASH", "NetProfit": -3.0}
        assert set(model.drawdowns) == set(model.equity_curves) == {"Combined", "Strategy: Trend [alloc]"}
        assert model.leftover_cash == [0.0, -2.0, -3.0]
        assert model.equity_reconciliation["max_abs_residual"] == 0.0

    def test_convert_to_result_model(self):
        """Test result conversion."""
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model
        import numpy as np
        from datetime import datetime
        # Mock results
        results = {
            'final_equity': 110000,
            'equity_curve': np.array([100000, 105000, 110000]),
            'trades': [
                {'symbol': 'SPY', 'pnl': 5000, 'entry_price': 100, 'exit_price': 105},
                {'symbol': 'QQQ', 'pnl': 5000, 'entry_price': 200, 'exit_price': 210},
            ],
            'position_history': [0, 1, 2, 1, 0],
            'order_history': [
                {'date': datetime(2024, 1, 2), 'symbol': 'SPY', 'order_type': 'limit', 'price': np.float64(99.5), 'status': 'filled'},
                'note',
            ],
        }
        metrics = {'CAGR': 0.10, 'Sharpe': 1.5, 'MaxDD': -0.05}
        spec = RunSpec("Test", "dummy", "2024-01-01", "2024-03-01")
        # Mock emit
        events = []
        def mock_emit(e): events.append(e)
        result = convert_to_result_model("test123", spec, results, metrics, mock_emit)
        assert isinstance(result, ResultModel)
        assert result.run_id == "test123"
        assert result.portfolio_metrics['CAGR'] == 0.10
        assert len(result.equity_curves['Combined']) == 3
        assert len(result.trades) == 2
        assert result.positions_count is not None
        assert result.order_history is not None
        assert result.order_history[0]["symbol"] == "SPY"
        assert result.order_history[0]["price"] == 99.5
        assert result.order_history[0]["date"] == "2024-01-02"
        assert result.order_history[1]["event"] == "note"

    def test_convert_to_result_model_serializes_metric_states_without_json_infinity(self):
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

        spec = RunSpec("Test", "dummy", "2024-01-01", "2024-01-02")
        result = convert_to_result_model(
            "metric-state",
            spec,
            {
                "equity_curve": [100000.0, 100100.0],
                "trades": [{"pnl": 100.0}],
            },
            {"ProfitFactor": float("inf"), "Sharpe": float("nan"), "Trades": 1},
            lambda _e: None,
        )

        assert result.portfolio_metrics == {
            "ProfitFactor": None,
            "Sharpe": None,
            "Trades": 1,
        }
        assert result.metric_states == {
            "ProfitFactor": {"status": "positive_infinity"},
            "Sharpe": {"status": "unavailable", "reason": "non_finite"},
        }
        payload = result.to_persisted_json()
        assert "Infinity" not in payload and "NaN" not in payload
        assert ResultModel.from_persisted_json(payload).metric_states == result.metric_states

    def test_convert_to_result_model_marks_profit_factor_without_trades_unavailable(self):
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

        spec = RunSpec("Test", "dummy", "2024-01-01", "2024-01-02")
        result = convert_to_result_model(
            "no-trades",
            spec,
            {"equity_curve": [100000.0, 100000.0], "trades": []},
            {"ProfitFactor": 0.0, "Trades": 0},
            lambda _e: None,
        )

        assert result.portfolio_metrics["ProfitFactor"] is None
        assert result.metric_states == {
            "ProfitFactor": {"status": "unavailable", "reason": "no_trades"}
        }

    def test_convert_to_result_model_multi_strategy_metrics(self):
        """Per-strategy metrics are computed from raw strategy results."""
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

        results = {
            "final_equity": 112000,
            "equity_curve": np.array([100000, 104000, 108000, 112000]),
            "trades": [
                {"symbol": "SPY", "strategy": "Momentum", "pnl": 4000, "bars_held": 2, "entry_date": 0, "exit_date": 1},
                {"symbol": "QQQ", "strategy": "MeanRev", "pnl": 3000, "bars_held": 1, "entry_date": 1, "exit_date": 2},
                {"symbol": "IWM", "strategy": "Momentum", "pnl": 5000, "bars_held": 1, "entry_date": 2, "exit_date": 3},
            ],
            "position_history": [0, 1, 1, 0],
            "bar_dates": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "timeframe": "1d",
            "trading_days_per_year": 252,
            "_raw_strategy_results": [
                {
                    "strategy_name": "Momentum",
                    "equity_curve_alloc": np.array([50000, 52000, 54500, 59000]),
                    "initial_capital": 50000,
                    "position_history": [0, 1, 1, 0],
                },
                {
                    "strategy_name": "MeanRev",
                    "equity_curve_alloc": np.array([50000, 50000, 53000, 53000]),
                    "initial_capital": 50000,
                    "position_history": [0, 0, 1, 0],
                },
            ],
        }
        metrics = {"CAGR": 0.12, "Sharpe": 1.1, "MaxDD": -0.04}
        spec = RunSpec("Portfolio", "dummy", "2024-01-01", "2024-01-04")

        result = convert_to_result_model("multi123", spec, results, metrics, lambda _e: None)

        assert {m["name"] for m in result.strategy_metrics} == {"Momentum", "MeanRev"}
        for metric_row in result.strategy_metrics:
            assert "Trades" in metric_row
            assert "CAGR" in metric_row
            assert "Sharpe" in metric_row
            assert "MaxDD" in metric_row
            assert "PctWins" in metric_row
            assert "Win Rate" in metric_row
            assert "ProfitFactor" in metric_row
            assert "Profit Factor" in metric_row
            assert "NetProfit" in metric_row
            assert "Total P&L" in metric_row

    def test_convert_to_result_model_numpy_exposure_and_winner_counts(self):
        """Exposure numpy arrays must not crash convert_to_result_model (truthiness bug)."""
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

        results = {
            "final_equity": 105000,
            "equity_curve": np.array([100000, 102000, 105000]),
            "trades": [
                {"symbol": "SPY", "strategy": "S1", "pnl": 3000, "bars_held": 1, "entry_date": 0, "exit_date": 1},
                {"symbol": "QQQ", "strategy": "S1", "pnl": -1000, "bars_held": 1, "entry_date": 1, "exit_date": 2},
                {"symbol": "IWM", "strategy": "S1", "pnl": 3000, "bars_held": 2, "entry_date": 0, "exit_date": 2},
            ],
            "position_history": [0, 2, 1],
            "dates": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "gross_exposure_frac": np.array([0.0, 0.4, 0.2]),
            "net_exposure_frac": np.array([0.0, 0.4, 0.2]),
            "_raw_strategy_results": [
                {
                    "strategy_name": "S1",
                    "equity_curve_alloc": np.array([100000, 102000, 105000]),
                    "initial_capital": 100000,
                    "position_history": [0, 2, 1],
                },
            ],
        }
        metrics = {"CAGR": 0.05, "Sharpe": 0.9, "MaxDD": -0.02}
        spec = RunSpec("P", "dummy", "2024-01-01", "2024-01-03")

        result = convert_to_result_model("exp123", spec, results, metrics, lambda _e: None)

        # Exposure must be converted to list (not crash on numpy truthiness)
        assert result.exposure is not None
        assert "Combined" in result.exposure
        assert isinstance(result.exposure["Combined"], list)
        assert result.exposure["Combined"] == [0.0, 0.4, 0.2]
        assert "Combined_net" in result.exposure

        # Winner/Loser counts populated in per-strategy metrics
        s1 = result.strategy_metrics[0]
        assert s1["name"] == "S1"
        assert s1["Winners"] == 2
        assert s1["Losers"] == 1
        assert s1["AvgBarsHeld"] == pytest.approx(4 / 3)
        assert s1["Avg Bars Held"] == pytest.approx(4 / 3)

    def test_convert_to_result_model_compacts_selector_summaries(self):
        """GUI result payloads should expose compact selector summaries, not raw artifact blobs only."""
        from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

        results = {
            "final_equity": 103000,
            "equity_curve": np.array([100000, 101000, 103000]),
            "trades": [],
            "dates": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "_raw_strategy_results": [
                {
                    "strategy_name": "SelectorMomentum",
                    "equity_curve_alloc": np.array([100000, 101000, 103000]),
                    "initial_capital": 100000,
                    "selector_scope_id": "strategy::selector_momentum__0",
                    "selector_snapshot": {
                        "scope_id": "strategy::selector_momentum__0",
                        "freeze_time": "09:29",
                        "artifact_count": np.int64(2),
                        "selection_hash": "abc123",
                        "feature_provider_identity": {
                            "providers": ["daily"],
                            "enabled": np.bool_(True),
                        },
                        "artifacts": [
                            {"symbol": "AAA", "selected_today": True},
                            {"symbol": "BBB", "selected_today": False},
                        ],
                    },
                }
            ],
        }
        spec = RunSpec("SelectorPortfolio", "dummy", "2024-01-01", "2024-01-03")

        result = convert_to_result_model("selector123", spec, results, {}, lambda _e: None)

        assert result.selector_summaries is not None
        assert result.selector_summaries == [
            {
                "strategy_name": "SelectorMomentum",
                "selector_scope_id": "strategy::selector_momentum__0",
                "selector_snapshot": {
                    "scope_id": "strategy::selector_momentum__0",
                    "freeze_time": "09:29",
                    "artifact_count": 2,
                    "selection_hash": "abc123",
                    "feature_provider_identity": {
                        "providers": ["daily"],
                        "enabled": True,
                    },
                    "artifacts_available": True,
                },
            }
        ]

    def test_advanced_adapter_forwards_library_data_block_options(self, monkeypatch):
        from photontest.advanced_strategy import AdvancedStrategy
        import photontest.engine_advanced_fast as eng
        from photontest.app_services.adapters.photontest_adapter import _run_backtest_advanced_fast
        from tests.engine_fixtures import make_ohlcv

        captured = {}

        def fake_run_backtest_advanced_fast(strategies, data, initial_capital, options):
            captured["strategies"] = strategies
            captured["initial_capital"] = initial_capital
            captured["options"] = dict(options)
            return {
                "equity_curve": [100000.0, 100500.0],
                "trades": [],
                "final_equity": 100500.0,
                "position_history": [0, 0],
            }

        monkeypatch.setattr(eng, "run_backtest_advanced_fast", fake_run_backtest_advanced_fast)

        strategy = AdvancedStrategy(
            name="lib_mode",
            side="long",
            entry_setup="C > 0",
            exit_rule="0",
            max_positions=1,
            qty_type="percent",
            quantity=0.5,
        )
        spec = RunSpec(
            "LibMode",
            "synthetic",
            "2024-01-01",
            "2024-01-06",
            engine_options={
                "engine": "advanced_fast",
                "use_library_data_block": True,
                "rt_use_available_bars": False,
                "parameters": {"vp": 30},
                "library": {"vol": "ATR(vp)"},
            },
        )

        result = _run_backtest_advanced_fast(
            spec,
            make_ohlcv(n_bars=6, symbols=("AAA", "BBB"), seed=17),
            lambda _event: None,
            None,
            [strategy],
            None,
        )

        assert result["final_equity"] == 100500.0
        assert captured["initial_capital"] == spec.initial_capital
        assert captured["options"]["engine"] == "advanced_fast"
        assert captured["options"]["use_library_data_block"] is True
        assert captured["options"]["rt_use_available_bars"] is False
        assert captured["options"]["parameters"] == {"vp": 30}
        assert captured["options"]["library"] == {"vol": "ATR(vp)"}

    def test_advanced_adapter_defaults_engine_to_photon_and_filters_adapter_keys(self, monkeypatch):
        from photontest.advanced_strategy import AdvancedStrategy
        import photontest.engine_advanced_fast as eng
        from photontest.app_services.adapters.photontest_adapter import _run_backtest_advanced_fast
        from tests.engine_fixtures import make_ohlcv

        captured = {}

        def fake_run_backtest_advanced_fast(strategies, data, initial_capital, options):
            captured["options"] = dict(options)
            return {
                "equity_curve": [100000.0, 100500.0],
                "trades": [],
                "final_equity": 100500.0,
                "position_history": [0, 0],
            }

        monkeypatch.setattr(eng, "run_backtest_advanced_fast", fake_run_backtest_advanced_fast)

        strategy = AdvancedStrategy(
            name="default_photon",
            side="long",
            entry_setup="C > 0",
            exit_rule="0",
            max_positions=1,
            qty_type="percent",
            quantity=0.5,
        )
        spec = RunSpec(
            "DefaultPhoton",
            "synthetic",
            "2024-01-01",
            "2024-01-06",
            engine_options={
                "benchmark_source": "yfinance:SPY",
                "portfolio_config_json": "{}",
            },
        )

        _run_backtest_advanced_fast(
            spec,
            make_ohlcv(n_bars=6, symbols=("AAA",), seed=17),
            lambda _event: None,
            None,
            [strategy],
            None,
        )

        assert captured["options"]["engine"] == "photon"
        assert "benchmark_source" not in captured["options"]
        assert "portfolio_config_json" not in captured["options"]

    def test_advanced_adapter_forces_return_portfolio_for_multi_strategy(self, monkeypatch):
        from photontest.advanced_strategy import AdvancedStrategy
        import photontest.engine_advanced_fast as eng
        from photontest.app_services.adapters.photontest_adapter import _run_backtest_advanced_fast
        from tests.engine_fixtures import make_ohlcv

        captured = {}

        def fake_run_backtest_advanced_fast(strategies, data, initial_capital, options):
            captured["options"] = dict(options)
            return []

        monkeypatch.setattr(eng, "run_backtest_advanced_fast", fake_run_backtest_advanced_fast)

        strategies = [
            AdvancedStrategy(name="s1", side="long", entry_setup="1", exit_rule="0", max_positions=1, qty_type="percent", quantity=0.5),
            AdvancedStrategy(name="s2", side="long", entry_setup="1", exit_rule="0", max_positions=1, qty_type="percent", quantity=0.5),
        ]
        spec = RunSpec(
            "Multi",
            "synthetic",
            "2024-01-01",
            "2024-01-06",
            engine_options={"engine": "advanced_fast", "return_portfolio": False},
        )

        _run_backtest_advanced_fast(
            spec,
            make_ohlcv(n_bars=6, symbols=("AAA", "BBB"), seed=17),
            lambda _event: None,
            None,
            strategies,
            None,
        )

        assert captured["options"]["engine"] == "advanced_fast"
        assert captured["options"]["return_portfolio"] is True


def _routing_test_data() -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    frame = pd.DataFrame(
        {
            "date": dates,
            "O": [100.0, 101.0],
            "H": [101.0, 102.0],
            "L": [99.0, 100.0],
            "C": [100.5, 101.5],
            "V": [1000, 1000],
            "symbol": ["AAA", "AAA"],
        }
    ).set_index("date")
    data = prepare_multiindex_data([frame])
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1}
    }
    return data


@pytest.mark.parametrize("engine", ["photon", "advanced_fast", ""])
def test_modern_engines_route_to_advanced_fast(monkeypatch, engine):
    from photontest.app_services.adapters import photontest_adapter as adapter

    called = {"advanced": 0, "deprecated": 0}

    def stub_advanced(spec, data, emit_progress, portfolio_config, strategies, probe):
        called["advanced"] += 1
        return {"engine": spec.engine_options.get("engine") if spec.engine_options else None}

    def stub_deprecated(*args, **kwargs):
        called["deprecated"] += 1
        return {"deprecated": True}

    monkeypatch.setattr(adapter, "_run_backtest_advanced_fast", stub_advanced)
    # Retired adapter versions removed this helper; keep the assertion contract
    # by patching it only when absent without failing test setup.
    monkeypatch.setattr(adapter, "_run_backtest_deprecated", stub_deprecated, raising=False)

    cfg = PortfolioConfig(
        name="P",
        strategies=[StrategyConfig(name="S1", entry_setup="1", exit_rule="0", max_positions=1)],
    )
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={"engine": engine, "use_portfolio_config": True},
    )

    adapter.run_backtest(spec, _routing_test_data(), portfolio_config=cfg)

    assert called == {"advanced": 1, "deprecated": 0}


def test_registered_python_strategy_builds_from_same_portfolio_contract():
    from photontest import PythonStrategy
    from photontest.app_services.adapters.photontest_adapter import build_protocol_strategy_from_config

    strategy = build_protocol_strategy_from_config(
        StrategyConfig(
            name="Local MA",
            strategy_type="python",
            python_strategy_id="photontest.example.moving_average",
            python_parameters={"lookback": 12},
            side="long",
            max_positions=2,
            quantity=0.3,
        )
    )

    assert isinstance(strategy, PythonStrategy)
    assert strategy.name == "Local MA"
    assert strategy.parameters == {"lookback": 12}
    assert strategy.max_positions == 2
    assert strategy.quantity == 0.3


def test_unregistered_python_strategy_fails_closed():
    from photontest.python_strategy import PythonStrategyContractError
    from photontest.app_services.adapters.photontest_adapter import build_protocol_strategy_from_config

    with pytest.raises(PythonStrategyContractError, match="not registered"):
        build_protocol_strategy_from_config(
            StrategyConfig(
                name="Unknown",
                strategy_type="python",
                python_strategy_id="private.missing",
            )
        )


def test_loaded_data_provenance_captures_exact_provider_query_and_content() -> None:
    from photontest.app_services.adapters.photontest_adapter import build_loaded_data_provenance

    spec = RunSpec(
        "P", "flexdata:AAPL", "2024-01-01", "2024-01-02",
        engine_options={
            "flexdata_timeframe": "60m",
            "flexdata_market": "equities",
            "flexdata_kwargs": {"sync": False},
        },
    )
    data = _routing_test_data()
    identity = build_loaded_data_provenance(spec, data)

    assert identity["provider"] == "flexdata"
    assert identity["query"]["timeframe"] == "60m"
    assert identity["cache_policy"] == {
        "sync": False, "realtime": False, "returned_content_hashed": True,
    }
    assert identity["row_count"] == 2
    assert len(identity["content_sha256"]) == 64
    assert identity == build_loaded_data_provenance(spec, data.copy())


def test_loaded_data_provenance_hashes_but_never_persists_provider_secrets() -> None:
    from photontest.app_services.adapters.photontest_adapter import build_loaded_data_provenance

    def identity(secret: str) -> dict:
        spec = RunSpec(
            "P",
            "flexdata:AAPL",
            "2024-01-01",
            "2024-01-02",
            engine_options={
                "flexdata_kwargs": {
                    "api_key": secret,
                    "nested": {"authorization": f"Bearer {secret}"},
                    "clientSecret": secret,
                    "accessToken": secret,
                    "access_key": secret,
                    "Access-Key": secret,
                    "sync": False,
                }
            },
        )
        return build_loaded_data_provenance(spec, _routing_test_data())

    first = identity("secret-one")
    second = identity("secret-two")
    serialized = json.dumps(first)

    assert "secret-one" not in serialized
    assert "Bearer" not in serialized
    assert first["query"]["provider_kwargs"]["api_key"] == "[redacted]"
    assert first["query_sha256"] != second["query_sha256"]


def test_converted_result_persists_the_run_input_manifest() -> None:
    from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

    manifest = {
        "schema_version": "photontest.run-input-manifest.v2",
        "manifest_sha256": "a" * 64,
    }
    spec = RunSpec(
        "P",
        "demo_etf",
        "2024-01-01",
        "2024-01-02",
        data_provenance={"loaded_data": {}, "input_manifest": manifest},
    )
    result = convert_to_result_model(
        "run-1",
        spec,
        {
            "equity_curve": [1000.0, 1001.0],
            "dates": ["2024-01-01", "2024-01-02"],
            "trades": [],
        },
        {"Final Equity": 1001.0},
    )

    assert result.input_manifest == manifest
    assert result.to_persisted_dict()["payload"]["input_manifest"] == manifest


@pytest.mark.parametrize("multi_strategy", [False, True])
def test_managed_result_preserves_data_endings_and_warnings_roundtrip(
    monkeypatch, multi_strategy
) -> None:
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.app_services.adapters.photontest_adapter import (
        _run_backtest_advanced_fast,
        convert_to_result_model,
    )
    import photontest.engine_advanced_fast as engine

    ending = {
        "symbol": "AAA",
        "last_date": "2024-01-02",
        "known_delisting": False,
    }
    engine_warnings = ["data ended early, not a known delisting"]
    warning_details = [
        {"stage": "data", "handler": "symbol_data_end", "symbol": "AAA"}
    ]
    base = {
        "equity_curve": [100_000.0, 100_100.0],
        "final_equity": 100_100.0,
        "trades": [],
        "position_history": [0, 0],
        "symbol_data_endings": [ending],
        "engine_warnings": engine_warnings,
        "engine_warning_details": warning_details,
        "build_warnings": engine_warnings,
        "build_warning_details": warning_details,
    }

    def fake_run(strategies, data, initial_capital, options):
        if not multi_strategy:
            return dict(base)
        return [
            {**base, "strategy_name": "PORTFOLIO"},
            {**base, "strategy_name": strategies[0].name},
            {**base, "strategy_name": strategies[1].name},
        ]

    monkeypatch.setattr(engine, "run_backtest_advanced_fast", fake_run)
    from tests.engine_fixtures import make_ohlcv

    strategies = [
        AdvancedStrategy(
            name=f"S{index}", side="long", entry_setup="C > 0", exit_rule="0",
            max_positions=1, qty_type="percent", quantity=0.5,
        )
        for index in range(2 if multi_strategy else 1)
    ]
    spec = RunSpec("P", "synthetic", "2024-01-01", "2024-01-06")
    normalized = _run_backtest_advanced_fast(
        spec, make_ohlcv(n_bars=6, symbols=("AAA",), seed=17),
        lambda _event: None, None, strategies, None,
    )
    result = convert_to_result_model(
        "run-1", spec, normalized, {"Final Equity": 100_100.0}
    )
    restored = type(result).from_persisted_json(result.to_persisted_json())

    assert restored.symbol_data_endings == [ending]
    assert restored.engine_warnings == engine_warnings
    assert restored.engine_warning_details == warning_details
    assert restored.build_warnings == engine_warnings
    assert restored.build_warning_details == warning_details


def test_converted_result_persists_resolved_portfolio_identity() -> None:
    from photontest.app_services.adapters.photontest_adapter import convert_to_result_model

    identity = {
        "source": "inline_snapshot",
        "config_hash": "b" * 64,
        "canonical_json": '{"name":"P"}',
    }
    spec = RunSpec(
        "P",
        "demo_etf",
        "2024-01-01",
        "2024-01-02",
        data_provenance={"resolved_portfolio": identity},
    )
    result = convert_to_result_model(
        "run-1",
        spec,
        {
            "equity_curve": [1000.0, 1001.0],
            "dates": ["2024-01-01", "2024-01-02"],
            "trades": [],
        },
        {"Final Equity": 1001.0},
    )

    assert result.resolved_portfolio == identity
    assert result.to_persisted_dict()["payload"]["resolved_portfolio"] == identity


def test_invalid_requested_portfolio_snapshot_never_falls_back_to_demo() -> None:
    from photontest.app_services.adapters import photontest_adapter as adapter

    spec = RunSpec(
        "MomentumDemo",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={
            "use_portfolio_config": True,
            "portfolio_config_json": "{not valid json",
        },
    )

    with pytest.raises(ValueError, match="portfolio_config_json"):
        adapter.run_backtest(spec, _routing_test_data())


def test_feature_table_resolution_failure_fails_the_run(tmp_path) -> None:
    from photontest.app_services.adapters import photontest_adapter as adapter

    spec = RunSpec(
        "P",
        "demo_etf",
        "2024-01-01",
        "2024-01-05",
        engine_options={
            "feature_tables": {"corporate_actions": {"source": f"csv:{tmp_path / 'missing.csv'}"}}
        },
    )

    with pytest.raises(ValueError, match="feature_tables resolution failed.*missing.csv"):
        adapter.load_data(spec)


@pytest.mark.parametrize("engine_options", [
    {"demo_portfolio": True},
    {"engine": "", "demo_portfolio": True},
])
def test_default_engine_routes_to_advanced_fast_without_explicit_engine(monkeypatch, engine_options):
    from photontest.app_services.adapters import photontest_adapter as adapter

    called = {"advanced": 0}

    def stub_advanced(spec, data, emit_progress, portfolio_config, strategies, probe):
        called["advanced"] += 1
        return {"ok": True}

    monkeypatch.setattr(adapter, "_run_backtest_advanced_fast", stub_advanced)

    spec = RunSpec(
        "MomentumDemo",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options=engine_options,
    )

    adapter.run_backtest(spec, _routing_test_data())

    assert called == {"advanced": 1}


def test_portfolio_deprecated_is_rejected_before_runtime_dispatch(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter

    called = {"advanced": 0}

    def stub_advanced(*args, **kwargs):
        called["advanced"] += 1
        return {"ok": False}

    monkeypatch.setattr(adapter, "_run_backtest_advanced_fast", stub_advanced)

    cfg = PortfolioConfig(
        name="P",
        strategies=[StrategyConfig(name="S1", entry_setup="1", exit_rule="0", max_positions=1)],
    )
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={"engine": "portfolio_deprecated", "use_portfolio_config": True},
    )

    import pytest

    with pytest.raises(ValueError, match="engine='portfolio_deprecated' has been retired"):
        adapter.run_backtest(spec, _routing_test_data(), portfolio_config=cfg)

    assert called == {"advanced": 0}


def test_portfolio_deprecated_rejects_multi_strategy_portfolios(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter

    called = {"advanced": 0}

    def stub_advanced(*args, **kwargs):
        called["advanced"] += 1
        return {"ok": False}

    monkeypatch.setattr(adapter, "_run_backtest_advanced_fast", stub_advanced)

    cfg = PortfolioConfig(
        name="LegacyMulti",
        strategies=[
            StrategyConfig(name="S1", entry_setup="1", exit_rule="0", max_positions=1),
            StrategyConfig(name="S2", entry_setup="1", exit_rule="0", max_positions=1),
        ],
    )
    spec = RunSpec(
        "LegacyMulti",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={"engine": "portfolio_deprecated", "use_portfolio_config": True},
    )

    import pytest

    with pytest.raises(ValueError, match="engine='portfolio_deprecated' has been retired"):
        adapter.run_backtest(spec, _routing_test_data(), portfolio_config=cfg)

    assert called == {"advanced": 0}


def test_multi_strategy_normalization_handles_numpy_curves_and_combines_positions(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter

    def stub_run_backtest_advanced_fast(strategies, data, initial_capital, options):
        return [
            {
                "strategy_name": "Momentum",
                "trades": [{"symbol": "AAA", "pnl": 10}],
                "equity_curve_alloc": np.array([50000.0, 51000.0, 52000.0]),
                "portfolio_equity": np.array([100000.0, 101500.0, 103000.0]),
                "position_history": [0, 1, 1],
                "gross_exposure_frac": np.array([0.0, 0.5, 0.5]),
                "net_exposure_frac": np.array([0.0, 0.5, 0.5]),
                "long_exposure_frac": np.array([0.0, 0.5, 0.5]),
                "short_exposure_frac": np.array([0.0, 0.0, 0.0]),
                "portfolio_gross_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "portfolio_net_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "portfolio_long_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "portfolio_short_exposure_frac": np.array([0.0, 0.0, 0.0]),
                "final_equity": 52000.0,
                "initial_capital": 50000.0,
            },
            {
                "strategy_name": "MeanRev",
                "trades": [{"symbol": "BBB", "pnl": 20}],
                "equity_curve_alloc": np.array([50000.0, 50500.0, 51000.0]),
                "portfolio_equity": np.array([100000.0, 101500.0, 103000.0]),
                "position_history": [0, 0, 1],
                "gross_exposure_frac": np.array([0.0, 0.5, 0.5]),
                "net_exposure_frac": np.array([0.0, 0.5, 0.5]),
                "long_exposure_frac": np.array([0.0, 0.5, 0.5]),
                "short_exposure_frac": np.array([0.0, 0.0, 0.0]),
                "portfolio_gross_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "portfolio_net_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "portfolio_long_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "portfolio_short_exposure_frac": np.array([0.0, 0.0, 0.0]),
                "final_equity": 51000.0,
                "initial_capital": 50000.0,
            },
            {
                "strategy_name": "PORTFOLIO",
                "equity_curve": np.array([100000.0, 101500.0, 103000.0]),
                "gross_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "net_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "long_exposure_frac": np.array([0.0, 1.0, 1.0]),
                "short_exposure_frac": np.array([0.0, 0.0, 0.0]),
                "final_equity": 103000.0,
            },
        ]

    import photontest.engine_advanced_fast as eng
    monkeypatch.setattr(eng, "run_backtest_advanced_fast", stub_run_backtest_advanced_fast)

    data = _routing_test_data()
    cfg = PortfolioConfig(
        name="P",
        strategies=[
            StrategyConfig(name="Momentum", entry_setup="1", exit_rule="0", max_positions=1),
            StrategyConfig(name="MeanRev", entry_setup="1", exit_rule="0", max_positions=1),
        ],
    )
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={"engine": "PHOTON", "use_portfolio_config": True},
    )

    results = adapter.run_backtest(spec, data, portfolio_config=cfg)

    assert results["equity_curve"] == [100000.0, 101500.0, 103000.0]
    assert results["position_history"] == [0, 1, 2]
    assert "Strategy: Momentum [alloc]" in results["_strategy_curves"]
    assert "Strategy: MeanRev [alloc]" in results["_strategy_curves"]


def test_multi_strategy_normalization_derives_combined_from_alloc_curves_when_portfolio_curve_missing(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter

    def stub_run_backtest_advanced_fast(strategies, data, initial_capital, options):
        return [
            {
                "strategy_name": "Momentum",
                "trades": [],
                "equity_curve": np.array([100000.0, 101000.0, 102000.0]),
                "equity_curve_alloc": np.array([50000.0, 51000.0, 52000.0]),
                "position_history": [0, 1, 1],
                "final_equity": 102000.0,
                "initial_capital": 50000.0,
            },
            {
                "strategy_name": "MeanRev",
                "trades": [],
                "equity_curve": np.array([100000.0, 100500.0, 101000.0]),
                "equity_curve_alloc": np.array([50000.0, 50500.0, 51000.0]),
                "position_history": [0, 0, 1],
                "final_equity": 101000.0,
                "initial_capital": 50000.0,
            },
        ]

    import photontest.engine_advanced_fast as eng
    monkeypatch.setattr(eng, "run_backtest_advanced_fast", stub_run_backtest_advanced_fast)

    data = _routing_test_data()
    cfg = PortfolioConfig(
        name="P",
        strategies=[
            StrategyConfig(name="Momentum", entry_setup="1", exit_rule="0", max_positions=1),
            StrategyConfig(name="MeanRev", entry_setup="1", exit_rule="0", max_positions=1),
        ],
    )
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={"engine": "PHOTON", "use_portfolio_config": True},
    )

    results = adapter.run_backtest(spec, data, portfolio_config=cfg)

    assert results["equity_curve"] == [100000.0, 101500.0, 103000.0]


def test_multi_strategy_normalization_refuses_unlabeled_account_curve_copies(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter

    def malformed_results(strategies, data, initial_capital, options):
        return [
            {
                "strategy_name": name,
                "trades": [],
                "equity_curve": [100000.0, 101000.0],
                "position_history": [0, 1],
                "final_equity": 101000.0,
                "initial_capital": 100000.0,
            }
            for name in ("One", "Two")
        ]

    import photontest.engine_advanced_fast as engine
    monkeypatch.setattr(engine, "run_backtest_advanced_fast", malformed_results)
    config = PortfolioConfig(
        name="P",
        strategies=[StrategyConfig(name="One"), StrategyConfig(name="Two")],
    )
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={"engine": "photon", "use_portfolio_config": True},
    )

    with pytest.raises(ValueError, match="Ambiguous multi-strategy equity"):
        adapter.run_backtest(spec, _routing_test_data(), portfolio_config=config)


def test_intraday_result_metadata_and_timestamps_survive_adapter_and_persistence(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter

    dates = pd.date_range("2024-01-02 09:30", periods=2, freq="5min", tz="America/New_York")
    temporal = {
        "schema_version": "photontest.temporal-result-contract.v1",
        "bar_count": 2,
    }
    account = {
        "schema_version": "photontest.account-summary.v1",
        "closure_residual": 0.0,
    }

    def intraday_result(strategies, data, initial_capital, options):
        return {
            "strategy_name": "One",
            "trades": [
                {
                    "symbol": "AAA",
                    "entry_date": dates[0],
                    "exit_date": dates[1],
                    "pnl": 100.0,
                }
            ],
            "equity_curve": [100000.0, 100100.0],
            "position_history": [0, 0],
            "final_equity": 100100.0,
            "initial_capital": 100000.0,
            "bar_dates": list(dates),
            "is_intraday": True,
            "timeframe": "5m",
            "bars_per_session": 78,
            "trading_days_per_year": 252,
            "session_labels": [20240102, 20240102],
            "session_policy": {"kind": "economic_session"},
            "temporal_contract": temporal,
            "result_schema_version": "photontest.result.v2",
            "account_summary": account,
        }

    import photontest.engine_advanced_fast as engine
    monkeypatch.setattr(engine, "run_backtest_advanced_fast", intraday_result)
    config = PortfolioConfig(name="P", strategies=[StrategyConfig(name="One")])
    spec = RunSpec(
        "P", "synthetic", "2024-01-02", "2024-01-02",
        engine_options={"engine": "photon", "use_portfolio_config": True},
    )

    normalized = adapter.run_backtest(spec, _routing_test_data(), portfolio_config=config)
    model = adapter.convert_to_result_model("run-1", spec, normalized, {})

    assert normalized["dates"][0].endswith("-05:00")
    assert "T09:30:00" in normalized["dates"][0]
    assert model.temporal_contract == temporal
    assert model.account_summary == account
    assert "T09:30:00" in model.trades[0]["entry_date"]
    assert model.trades[0]["entry_date"].endswith("-05:00")
    assert model.session_labels == [20240102, 20240102]
    assert model.to_persisted_dict()["payload"]["session_policy"] == {
        "kind": "economic_session"
    }


class TestAdapterIntegration:
    """Integration tests that actually run backtests (slower)."""
    
    @pytest.mark.slow
    def test_full_backtest_with_synthetic_data(self):
        """Test full backtest with synthetic data (no network)."""
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta
        from photontest import prepare_multiindex_data
        from photontest.app_services.adapters.photontest_adapter import run_backtest, create_demo_strategy
        # Create synthetic data
        dates = pd.date_range('2024-01-01', periods=60, freq='D')
        symbols = ['SYM1', 'SYM2', 'SYM3']
        dfs = []
        for sym in symbols:
            np.random.seed(hash(sym) % 2**32)
            price = 100 + np.cumsum(np.random.randn(60) * 2)
            df = pd.DataFrame({
                'date': dates,
                'O': price * 0.99,
                'H': price * 1.01,
                'L': price * 0.98,
                'C': price,
                'V': np.random.randint(1000, 10000, 60),
                'symbol': sym,
            })
            df.set_index('date', inplace=True)
            dfs.append(df)
        data = prepare_multiindex_data(dfs)
        data.attrs["instrument_metadata_by_symbol"] = {
            symbol: {"price_currency": "USD", "point_value": 1}
            for symbol in symbols
        }
        # Run backtest
        spec = RunSpec(
            "MomentumDemo",
            "synthetic",
            "2024-01-01",
            "2024-02-29",
            engine_options={"demo_portfolio": True},
        )
        events = []
        results = run_backtest(spec, data, emit_progress=lambda e: events.append(e))
        assert 'final_equity' in results
        assert 'trades' in results
        assert 'equity_curve' in results


@pytest.mark.parametrize("external_owner", [False, True])
def test_managed_input_is_released_after_engine_before_metrics(monkeypatch, external_owner):
    import copy
    import weakref
    from types import SimpleNamespace
    from photontest.app_services.adapters import photontest_adapter as adapter

    config = PortfolioConfig(name="lifetime", strategies=[StrategyConfig(
        name="inactive", entry_setup="False")])
    spec = RunSpec("lifetime", "local.csv", "2024-01-02", "2024-01-04", engine_options={
        "use_portfolio_config": True, "portfolio_config_json": config.to_json(),
        "instrument_metadata_by_symbol": {"A": {"price_currency": "USD", "point_value": 1}},
    })
    original_options = copy.deepcopy(spec.engine_options)
    refs, owners, seen = [], [], {}
    def load(*args, **kwargs):
        frame = pd.DataFrame({k: [100., 101., 102.] for k in "OHLCV"},
                             index=pd.MultiIndex.from_product(
                                 [pd.date_range("2024-01-02", periods=3), ["A"]],
                                 names=["date", "symbol"]))
        frame.attrs.update(timeframe="1d", source="lifetime fixture")
        refs.append(weakref.ref(frame))
        if external_owner:
            owners.append(frame)
            seen["copy"] = frame.copy(deep=True)
            seen["attrs"] = copy.deepcopy(frame.attrs)
        return frame
    def run(runtime, data, emit, portfolio):
        assert refs[0]() is data
        seen["manifest"] = copy.deepcopy(runtime.data_provenance["input_manifest"])
        seen["identity"] = copy.deepcopy(runtime.data_provenance["run_identity"])
        return {}
    def metrics(*args):
        assert (refs[0]() is not None) == external_owner
        assert spec.data_provenance["input_manifest"] == seen["manifest"]
        assert spec.data_provenance["run_identity"] == seen["identity"]
        return {}
    def convert(run_id, saved_spec, results, metrics, emit):
        assert saved_spec.data_provenance["input_manifest"] == seen["manifest"]
        return SimpleNamespace(equity_dates=[])
    monkeypatch.setattr(adapter, "load_data", load)
    monkeypatch.setattr(adapter, "run_backtest", run)
    monkeypatch.setattr(adapter, "calculate_metrics_safe", metrics)
    monkeypatch.setattr(adapter, "convert_to_result_model", convert)
    adapter.run_full_backtest("lifetime-run", spec)
    assert spec.engine_options == {**original_options, "core": "rust"}
    assert seen["manifest"] and seen["identity"]["data_bound_hash"]
    assert spec.data_provenance["loaded_data"]["content_sha256"]
    if external_owner:
        pd.testing.assert_frame_equal(owners[0], seen["copy"], check_exact=True)
        assert owners[0].attrs == seen["attrs"]
        assert owners[0].loc[(pd.Timestamp("2024-01-03"), "A"), "C"] == 101.
