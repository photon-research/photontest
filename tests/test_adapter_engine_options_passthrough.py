import pandas as pd
import pytest
from photontest.data import prepare_multiindex_data
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.adapters.photontest_adapter import run_backtest


def test_python_strategy_runtime_retains_its_dtype():
    from photontest.app_services.adapters.photontest_adapter import _build_engine_call_options
    from photontest.python_strategy import PythonStrategy

    spec = RunSpec("P", "synthetic", "2024-01-01", "2024-01-02",
                   engine_options={"dtype": "float64"})
    options = _build_engine_call_options(spec, None, [PythonStrategy()])
    assert options["dtype"] == "float64"


def _two_bar_data() -> pd.DataFrame:
    dts = pd.to_datetime(["2024-01-01", "2024-01-02"])
    df = pd.DataFrame(
        {
            "date": dts,
            "O": [10.0, 100.0],
            "H": [12.0, 210.0],
            "L": [9.0, 90.0],
            "C": [20.0, 200.0],
            "V": [1000, 1000],
            "symbol": ["AAA", "AAA"],
        }
    ).set_index("date")
    data = prepare_multiindex_data([df])
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1}
    }
    return data


def test_advanced_fast_engine_options_are_passed_through(monkeypatch):
    captured = {}

    def stub_run_backtest_advanced_fast(strategies, data, initial_capital, options):
        captured["options"] = dict(options or {})
        # Minimal structure adapter expects for single-strategy path
        return {
            "equity_curve": [initial_capital, initial_capital],
            "final_equity": float(initial_capital),
            "trades": [],
            "position_history": [0, 0],
            "equity_curve_alloc": [initial_capital, initial_capital],
        }

    import photontest.engine_advanced_fast as eng
    monkeypatch.setattr(eng, "run_backtest_advanced_fast", stub_run_backtest_advanced_fast)

    data = _two_bar_data()
    cfg = PortfolioConfig(name="P", strategies=[StrategyConfig(name="S", entry_setup="1", exit_rule="0", max_positions=1)])
    cfg.parameters = {"LibraryThreshold": 10, "RunOverride": 20}
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={
            "engine": "advanced_fast",
            "use_portfolio_config": True,
            "portfolio_config_json": "{}",
            "shared_cash": False,
            "allocator_mode": "realtest",
            "shared_indicators": False,
            "tweq_enabled": False,
            "price_on_market": "close",
            "dtype": "float64",
            "parallel_indicators": True,
            "max_workers": 2,
            "use_arrays_single": True,
            "use_arrays_multi": False,
            "use_library_data_block": True,
            "analysis_start": "2024-01-01",
            "use_prev_bar_for_entries": False,
            "entry_require_flat_prev_close": True,
            "slippage_bps": 12.5,
            "entry_fee_rate": 0.001,
            "fee_model": "percent",
            "liquidate_on_end": True,
            "allow_opposite_same_sym": True,
            "exit_time": "15:55",
            "session_boundary_time": "16:00",
            "benchmark_source": "yfinance:SPY",
            "flexdata_universe": "sp500",
            "flexdata_timeframe": "1h",
            "parameters": {"RunOverride": 30},
            "symbols_include": ["AAA"],
            "track_excursions": True,
        },
    )

    res = run_backtest(spec, data, portfolio_config=cfg)
    assert "equity_curve" in res
    opts = captured["options"]
    assert opts["engine"] == "advanced_fast"
    assert opts["flexdata_timeframe"] == "1h"
    assert opts["parameters"] == {"LibraryThreshold": 10, "RunOverride": 30}
    # Always-set keys
    assert opts["shared_cash"] is False
    assert opts["allocator_mode"] == "realtest"
    assert opts["shared_indicators"] is False
    assert opts["tweq_enabled"] is False
    # Pass-through keys (must not be dropped)
    assert opts["price_on_market"] == "close"
    assert "dtype" not in opts
    assert opts["parallel_indicators"] is True
    assert opts["max_workers"] == 2
    assert opts["use_arrays_single"] is True
    assert opts["use_arrays_multi"] is False
    assert opts["use_library_data_block"] is True
    assert "use_legacy_helpers" not in opts
    assert opts["analysis_start"] == "2024-01-01"
    assert opts["use_prev_bar_for_entries"] is False
    assert opts["entry_require_flat_prev_close"] is True
    assert opts["slippage_bps"] == 12.5
    assert opts["entry_fee_rate"] == 0.001
    assert opts["fee_model"] == "percent"
    assert opts["liquidate_on_end"] is True
    assert opts["allow_opposite_same_sym"] is True
    assert opts["exit_time"] == "15:55"
    assert opts["session_boundary_time"] == "16:00"
    assert "benchmark_source" not in opts
    assert "portfolio_config_json" not in opts
    assert "use_portfolio_config" not in opts
    assert "flexdata_universe" not in opts
    assert "symbols_include" not in opts
    assert opts["track_excursions"] is True


@pytest.mark.parametrize("metadata_source", ["attrs", "options"])
@pytest.mark.parametrize("realized_delist", [False, True])
def test_advanced_adapter_keeps_configured_delisting_evidence_with_realized_economics(
    monkeypatch, realized_delist, metadata_source
):
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.app_services.adapters.photontest_adapter import _run_backtest_advanced_fast

    captured = {}

    def stub_run_backtest_advanced_fast(strategies, data, initial_capital, options):
        captured["options"] = dict(options)
        return {
            "equity_curve": [initial_capital, initial_capital],
            "final_equity": float(initial_capital),
            "trades": [],
            "position_history": [0, 0],
        }

    import photontest.engine_advanced_fast as eng
    monkeypatch.setattr(eng, "run_backtest_advanced_fast", stub_run_backtest_advanced_fast)

    data = _two_bar_data()
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 10}
    }
    expected_date = "2024-01-02"
    expected_source = "portfolio.csv"
    if realized_delist:
        data.attrs["instrument_metadata_by_symbol"]["AAA"].update(
            delist_date="2024-01-01", delisting_source="realized.csv"
        )
        expected_date = "2024-01-01"
        expected_source = "realized.csv"
    run_options = {}
    if metadata_source == "options":
        realized_record = data.attrs.pop("instrument_metadata_by_symbol")["AAA"]
        run_options["instrument_metadata_by_symbol"] = {"AAA": realized_record}
    config = PortfolioConfig(
        name="P",
        strategies=[StrategyConfig(name="S", entry_setup="1", exit_rule="0")],
        engine_options={
            "instrument_metadata_by_symbol": {
                "AAA": {
                    "price_currency": "USD",
                    "point_value": 1,
                    "delist_date": "2024-01-02",
                    "delisting_source": "portfolio.csv",
                },
                "BBB": {
                    "price_currency": "USD",
                    "point_value": 1,
                    "delist_date": "2024-01-02",
                    "delisting_source": "portfolio.csv",
                },
            }
        },
    )
    spec = RunSpec(
        "P", "synthetic", "2024-01-01", "2024-01-02",
        engine_options=run_options,
    )
    strategy = AdvancedStrategy(
        name="S", side="long", entry_setup="1", exit_rule="0",
        max_positions=1, qty_type="percent", quantity=0.5,
    )

    _run_backtest_advanced_fast(spec, data, lambda _event: None, config, [strategy], None)

    metadata = captured["options"]["instrument_metadata_by_symbol"]["AAA"]
    assert metadata["price_currency"] == "USD"
    assert metadata["point_value"] == 10
    assert metadata["delist_date"] == expected_date
    assert metadata["delisting_source"] == expected_source
    assert "BBB" not in captured["options"]["instrument_metadata_by_symbol"]


def test_omitted_engine_defaults_to_photon_without_forwarding_adapter_only_keys(monkeypatch):
    captured = {}

    def stub_run_backtest_advanced_fast(strategies, data, initial_capital, options):
        captured["options"] = dict(options or {})
        return {
            "equity_curve": [initial_capital, initial_capital],
            "final_equity": float(initial_capital),
            "trades": [],
            "position_history": [0, 0],
            "equity_curve_alloc": [initial_capital, initial_capital],
        }

    import photontest.engine_advanced_fast as eng
    monkeypatch.setattr(eng, "run_backtest_advanced_fast", stub_run_backtest_advanced_fast)

    data = _two_bar_data()
    cfg = PortfolioConfig(name="P", strategies=[StrategyConfig(name="S", entry_setup="1", exit_rule="0", max_positions=1)])
    spec = RunSpec(
        "P",
        "synthetic",
        "2024-01-01",
        "2024-01-02",
        engine_options={
            "use_portfolio_config": True,
            "benchmark_source": "yfinance:SPY",
            "portfolio_config_json": "{}",
            "shared_cash": True,
        },
    )

    run_backtest(spec, data, portfolio_config=cfg)

    opts = captured["options"]
    assert opts["engine"] == "photon"
    assert opts["shared_cash"] is True
    assert "benchmark_source" not in opts
    assert "portfolio_config_json" not in opts
    assert "use_portfolio_config" not in opts
