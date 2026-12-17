from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from photontest import PythonParameter, PythonStrategy
from photontest.python_strategy import PythonStrategyContractError
from photontest.python_strategy_registry import PythonStrategyRegistry
from photontest.target_planning import TargetContext


class _ContractStrategy(PythonStrategy):
    strategy_id = "tests.contract"
    strategy_version = "2"
    required_timeframes = ("1d", "60m")
    warmup_bars = 20
    parameter_schema = {
        "lookback": PythonParameter(int, 20, minimum=2, maximum=200),
        "seed": PythonParameter(int, 7, minimum=0),
    }

    def compile_entries(self, cache):
        return np.zeros_like(cache.C, dtype=bool)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


def _protocol_data(periods: int = 6):
    from photontest.data import prepare_multiindex_data

    dates = pd.date_range("2024-01-01", periods=periods, freq="h")
    frame = pd.DataFrame(
        {
            "date": dates,
            "O": 100.0,
            "H": 101.0,
            "L": 99.0,
            "C": 100.0,
            "V": 1_000.0,
            "symbol": "AAA",
        }
    ).set_index("date")
    data = prepare_multiindex_data([frame])
    data.attrs["account_model"] = "usd_cash_equities"
    data.attrs["python_worker_boundary"] = "diagnostic_in_process"
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1}
    }
    return data


def test_registry_validates_parameters_and_exposes_reproducible_contract() -> None:
    registry = PythonStrategyRegistry()
    registry.register(_ContractStrategy)

    strategy = registry.create("tests.contract", {"lookback": 10})
    assert strategy.parameters == {"lookback": 10, "seed": 7}
    contract = registry.describe("tests.contract")
    assert contract["content_sha256"] == _ContractStrategy.code_identity()
    assert contract["execution_boundary"] == "canonical_engine_order_account_lifecycle"
    assert contract["trust"] == "trusted_local_unsandboxed"
    assert contract["schema"] == "photontest.python-execution-contract.v1"
    assert contract["warmup_scope"] == "per_symbol"
    assert contract["required_fields"] == ["O", "H", "L", "C", "V"]
    assert registry.catalog() == [contract]

    with pytest.raises(PythonStrategyContractError, match="lookback"):
        registry.create("tests.contract", {"lookback": 1})
    with pytest.raises(PythonStrategyContractError, match="unknown"):
        registry.create("tests.contract", {"typo": 1})


def test_registered_target_strategy_reuses_registry_identity_and_one_mapping_hook() -> None:
    class TargetAllocator(PythonStrategy):
        strategy_id = "tests.target-allocator"
        position_mode = "target"
        qty_type = "weight"
        entry_time = "next_open"
        exit_time = "next_open"

        def compile_targets(self, context):
            return {symbol: 0.25 for symbol in context.managed_symbols}

    registry = PythonStrategyRegistry()
    registry.register(TargetAllocator)
    strategy = registry.create("tests.target-allocator")
    context = TargetContext(
        decision_id="decision-1",
        managed_symbols=("AAPL", "MSFT"),
        prices={"AAPL": 100.0, "MSFT": 200.0},
        allocation=100_000.0,
        attributed_positions={"AAPL": 0.0, "MSFT": 0.0},
        previous_targets={},
    )

    assert strategy.compile_targets(context) == {"AAPL": 0.25, "MSFT": 0.25}
    contract = registry.describe("tests.target-allocator")
    assert contract["position_mode"] == "target"
    assert contract["target_hook"] == "compile_targets"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_float_parameter_rejects_non_finite_values(value: float) -> None:
    parameter = PythonParameter(float, 1.0, minimum=0.0, maximum=2.0)

    with pytest.raises(PythonStrategyContractError, match="finite"):
        parameter.validate("threshold", value)


def test_checkpoint_round_trip_and_identity_guards() -> None:
    original = _ContractStrategy(lookback=15, seed=11)
    original.set_state({"last_bar": 42, "rolling": [1.0, 2.0]})
    checkpoint = original.checkpoint()

    restored = _ContractStrategy(lookback=15, seed=11)
    restored.restore_checkpoint(checkpoint)
    assert restored.get_state() == original.get_state()
    assert restored.checkpoint() == checkpoint

    future = copy.deepcopy(checkpoint)
    future["state_version"] = 99
    with pytest.raises(PythonStrategyContractError, match="newer"):
        restored.restore_checkpoint(future)

    wrong_code = copy.deepcopy(checkpoint)
    wrong_code["content_sha256"] = "0" * 64
    with pytest.raises(PythonStrategyContractError, match="content_sha256"):
        restored.restore_checkpoint(wrong_code)


def test_checkpoint_rejects_non_serializable_or_non_finite_state() -> None:
    strategy = _ContractStrategy()
    strategy.set_state({"bad": object()})
    with pytest.raises(PythonStrategyContractError, match="not JSON serializable"):
        strategy.checkpoint()

    strategy.set_state({"bad": float("nan")})
    with pytest.raises(PythonStrategyContractError, match="not JSON serializable"):
        strategy.checkpoint()


def test_registry_rejects_missing_or_duplicate_identity() -> None:
    class MissingId(PythonStrategy):
        pass

    registry = PythonStrategyRegistry()
    with pytest.raises(PythonStrategyContractError, match="strategy_id"):
        registry.register(MissingId)
    registry.register(_ContractStrategy)

    class Duplicate(_ContractStrategy):
        pass

    with pytest.raises(PythonStrategyContractError, match="already registered"):
        registry.register(Duplicate)


def test_registered_strategy_saved_portfolio_run_is_deterministic() -> None:
    from photontest.app_services.adapters.photontest_adapter import run_backtest
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.data import prepare_multiindex_data

    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    # The registered example declares a 20-bar warmup. Keep the actionable rise
    # after that boundary so this fixture tests both enforcement and execution.
    prices = np.r_[np.linspace(115, 95, 20), np.linspace(96, 115, 10)]
    frame = pd.DataFrame({
        "date": dates, "O": prices, "H": prices + 1, "L": prices - 1,
        "C": prices, "V": 1_000, "symbol": "AAA",
    }).set_index("date")
    data = prepare_multiindex_data([frame])
    portfolio = PortfolioConfig(
        name="Registered Python",
        engine_options={
            "instrument_metadata_by_symbol": {
                "AAA": {"price_currency": "USD", "point_value": 1}
            },
        },
        strategies=[StrategyConfig(
            name="Local MA",
            strategy_type="python",
            python_strategy_id="photontest.example.moving_average",
            python_parameters={"lookback": 5},
            max_positions=1,
        )],
    )
    spec = RunSpec(
        "Registered Python", "synthetic", "2024-01-01", "2024-03-01",
        engine_options={"use_portfolio_config": True, "liquidate_on_end": True},
    )

    first = run_backtest(spec, data, portfolio_config=portfolio)
    second = run_backtest(spec, data, portfolio_config=portfolio)

    assert first["trades"]
    assert first["trades"] == second["trades"]
    assert first["equity_curve"] == second["equity_curve"]


def test_protocol_intraday_result_uses_canonical_session_and_temporal_contract() -> None:
    from photontest.data import prepare_multiindex_data
    from photontest.engine.python_portfolio import run_backtest_protocol

    dates = pd.DatetimeIndex(
        [
            "2024-01-02 18:00", "2024-01-02 23:00", "2024-01-03 01:00",
            "2024-01-03 18:00", "2024-01-03 23:00", "2024-01-04 01:00",
        ],
        tz="America/Chicago",
    )
    frame = pd.DataFrame(
        {
            "date": dates,
            "O": 100.0,
            "H": 101.0,
            "L": 99.0,
            "C": 100.0,
            "V": 1000.0,
            "symbol": "AAA",
        }
    ).set_index("date")
    result = run_backtest_protocol(
        _ContractStrategy(),
        prepare_multiindex_data([frame]),
        options={
            "timeframe": "1h",
            "market": "futures",
            "account_model": "usd_futures_margin",
            "point_value": 50.0,
            "instrument_metadata_by_symbol": {
                "AAA": {"price_currency": "USD", "point_value": 50}
            },
            "bars_per_session": 3,
            "session_boundary_time": "18:00",
        },
    )

    assert result["session_labels"] == [
        20240102, 20240102, 20240102, 20240103, 20240103, 20240103
    ]
    assert result["session_policy"]["timezone"] == "America/Chicago"
    assert result["temporal_contract"]["session_label_count"] == 6
    assert result["equity_curve_role"] == "account"
    assert result["account_summary"]["closure_residual"] == 0.0


def test_runtime_rejects_incompatible_python_timeframe_before_compile() -> None:
    from photontest.engine.python_portfolio import run_backtest_protocol

    with pytest.raises(PythonStrategyContractError, match="does not support timeframe '12h'"):
        run_backtest_protocol(
            _ContractStrategy(),
            _protocol_data(),
            options={"timeframe": "12h", "bars_per_session": 2},
        )


def test_warmup_blocks_on_entry_callbacks_and_reports_insufficient_history() -> None:
    from photontest.engine.python_portfolio import run_backtest_protocol

    class WarmupCallback(PythonStrategy):
        strategy_id = "tests.warmup-callback"
        required_timeframes = ("1h",)
        warmup_bars = 20

        def __init__(self):
            super().__init__()
            self.calls = 0

        def on_entry(self, _ctx):
            self.calls += 1
            return True

        def compile_entries(self, cache):
            return np.ones_like(cache.C, dtype=bool)

        def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return False

    strategy = WarmupCallback()
    result = run_backtest_protocol(
        strategy,
        _protocol_data(6),
        options={"timeframe": "1h", "bars_per_session": 6},
    )
    assert strategy.calls == 0
    assert result["trades"] == []
    assert result["execution_status"] == "insufficient_warmup"
    assert result["python_execution_contracts"][0]["eligible_symbol_bars"] == 0


def test_runtime_rejects_missing_declared_field() -> None:
    from photontest.engine.python_portfolio import run_backtest_protocol

    class MissingField(PythonStrategy):
        strategy_id = "tests.missing-field"
        required_timeframes = ("1h",)
        required_fields = ("C", "vendor_alpha")

        def compile_entries(self, cache):
            return np.zeros_like(cache.C, dtype=bool)

        def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return False

    with pytest.raises(PythonStrategyContractError, match="vendor_alpha"):
        run_backtest_protocol(
            MissingField(),
            _protocol_data(),
            options={"timeframe": "1h", "bars_per_session": 6},
        )


@pytest.mark.parametrize('field,value', [
    ('decision_timeframe','1d'), ('session','RTH'), ('daily_setup','C > 0'),
    ('entry_order_tif','day'), ('exit_stop_tif','day'), ('exit_limit_tif','day'),
])
def test_python_protocol_rejects_unsupported_clock_fields(field, value):
    from photontest.engine.python_portfolio import run_backtest_protocol
    strategy = _ContractStrategy()
    setattr(strategy, field, value)
    with pytest.raises(PythonStrategyContractError, match='clock|Day order'):
        run_backtest_protocol(strategy, _protocol_data(), options={'timeframe':'1h'})


def test_python_protocol_equivalent_clock_does_not_change_execution():
    from photontest.engine.python_portfolio import run_backtest_protocol
    original = _ContractStrategy()
    explicit = _ContractStrategy()
    explicit.decision_timeframe = 'Hourly'
    baseline = run_backtest_protocol(original, _protocol_data(), options={'timeframe':'1h'})
    result = run_backtest_protocol(explicit, _protocol_data(), options={'timeframe':'1h'})
    assert result['equity_curve'] == baseline['equity_curve']
    assert result['trades'] == baseline['trades']


@pytest.mark.parametrize('options', [
    {'tf_data':{'1d':'flexdata'}},
    {'data_definitions':{'DailyC':{'expression':'C','bar_size':'1d'}}},
])
def test_python_protocol_rejects_supplied_data_clocks(options):
    from photontest.engine.python_portfolio import run_backtest_protocol
    with pytest.raises(PythonStrategyContractError, match='Data clocks'):
        run_backtest_protocol(_ContractStrategy(), _protocol_data(), options={'timeframe':'1h',**options})
