"""Tests for Phase 3: Strategy Protocol, DSLStrategyAdapter, PythonStrategy.

Covers:
- Protocol conformance (isinstance checks via runtime_checkable)
- DSLStrategyAdapter: identity delegation
- PythonStrategy: defaults, required methods, subclass behavior
- Config fields: strategy_type, python_class
- Example strategies: instantiation and basic compilation
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.shared_cache import SharedDataCache


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_cache() -> SharedDataCache:
    """Minimal SharedDataCache with 3 symbols and 30 bars."""
    D, N = 30, 3
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2024-01-01", periods=D, freq="B")
    symbols = ["AAPL", "MSFT", "GOOG"]

    O = rng.uniform(90, 110, (D, N)).astype(np.float32)
    H = O + rng.uniform(0, 5, (D, N)).astype(np.float32)
    L = O - rng.uniform(0, 5, (D, N)).astype(np.float32)
    C = rng.uniform(90, 110, (D, N)).astype(np.float32)
    V = rng.uniform(1e4, 1e6, (D, N)).astype(np.float32)

    ma_20 = np.full((D, N), 100.0, dtype=np.float32)
    rsi_14 = rng.uniform(20, 80, (D, N)).astype(np.float32)
    atr_14 = rng.uniform(1, 5, (D, N)).astype(np.float32)
    roc_5 = rng.uniform(-5, 5, (D, N)).astype(np.float32)

    return SharedDataCache(
        O=O, H=H, L=L, C=C, V=V,
        all_dates=dates,
        symbols=symbols,
        date_to_row={d: i for i, d in enumerate(dates)},
        symbol_to_col={s: i for i, s in enumerate(symbols)},
        extra_matrices={
            "ma_20": ma_20, "rsi_14": rsi_14, "atr_14": atr_14, "roc_5": roc_5,
        },
    )


def _make_advanced_strategy(**overrides):
    from photontest.advanced_strategy import AdvancedStrategy

    defaults = dict(
        name="test_dsl",
        side="long",
        entry_setup="C > ma_20",
        exit_rule="C < ma_20",
        max_positions=3,
        qty_type="percent",
        quantity=0.2,
    )
    defaults.update(overrides)
    return AdvancedStrategy(**defaults)


# ---------------------------------------------------------------------------
# Protocol conformance tests
# ---------------------------------------------------------------------------


class TestProtocolConformance:
    def test_dsl_adapter_is_a_wrapper_not_a_protocol_strategy(self):
        """DSL strategies run on compiled V3; the adapter has no compile/evaluate methods."""
        from photontest.strategy_protocol import StrategyProtocol
        from photontest.dsl_strategy_adapter import DSLStrategyAdapter

        adapter = DSLStrategyAdapter(_make_advanced_strategy())
        assert not isinstance(adapter, StrategyProtocol)

    def test_python_strategy_subclass_satisfies_protocol(self, simple_cache):
        from photontest.strategy_protocol import StrategyProtocol
        from photontest.python_strategy import PythonStrategy

        class MyStrat(PythonStrategy):
            name = "test"

            def compile_entries(self, cache):
                return np.zeros_like(cache.C, dtype=bool)

            def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
                return False

        strat = MyStrat()
        assert isinstance(strat, StrategyProtocol)

    def test_bare_python_strategy_base_satisfies_protocol(self):
        """Even the base class satisfies protocol (methods exist, just raise)."""
        from photontest.strategy_protocol import StrategyProtocol
        from photontest.python_strategy import PythonStrategy

        base = PythonStrategy()
        assert isinstance(base, StrategyProtocol)

    def test_arbitrary_class_does_not_satisfy_protocol(self):
        from photontest.strategy_protocol import StrategyProtocol

        class NotAStrategy:
            pass

        assert not isinstance(NotAStrategy(), StrategyProtocol)


# ---------------------------------------------------------------------------
# DSLStrategyAdapter tests
# ---------------------------------------------------------------------------


class TestDSLStrategyAdapter:
    def test_identity_delegation(self):
        from photontest.dsl_strategy_adapter import DSLStrategyAdapter

        strat = _make_advanced_strategy(name="my_strat", side="short")
        adapter = DSLStrategyAdapter(strat)
        assert adapter.name == "my_strat"
        assert adapter.side == "short"
        assert adapter.max_positions == 3
        assert adapter.qty_type == "percent"
        assert adapter.quantity == 0.2

    def test_group_property(self):
        from photontest.dsl_strategy_adapter import DSLStrategyAdapter

        adapter = DSLStrategyAdapter(_make_advanced_strategy())
        assert adapter.group is None

    def test_max_setups_property(self):
        from photontest.dsl_strategy_adapter import DSLStrategyAdapter

        adapter = DSLStrategyAdapter(_make_advanced_strategy())
        assert adapter.max_setups is None


# ---------------------------------------------------------------------------
# PythonStrategy tests
# ---------------------------------------------------------------------------


class TestPythonStrategy:
    def test_required_methods_raise(self, simple_cache):
        from photontest.python_strategy import PythonStrategy

        base = PythonStrategy()
        with pytest.raises(NotImplementedError):
            base.compile_entries(simple_cache)
        with pytest.raises(NotImplementedError):
            base.evaluate_exit(0, 0, 100.0, 1, {})

    def test_defaults(self):
        from photontest.python_strategy import PythonStrategy

        base = PythonStrategy()
        assert base.side == "long"
        assert base.max_positions == 5
        assert base.qty_type == "percent"
        assert base.quantity == 0.2
        assert base.group is None
        assert base.max_setups is None

    def test_compile_scores_default(self, simple_cache):
        from photontest.python_strategy import PythonStrategy

        class Minimal(PythonStrategy):
            name = "minimal"

            def compile_entries(self, cache):
                return np.zeros_like(cache.C, dtype=bool)

            def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
                return False

        strat = Minimal()
        scores = strat.compile_scores(simple_cache)
        assert scores.shape == (30, 3)
        assert np.all(scores == 1.0)

    def test_compile_entry_limits_default_none(self, simple_cache):
        from photontest.python_strategy import PythonStrategy

        strat = PythonStrategy()
        assert strat.compile_entry_limits(simple_cache) is None
        assert strat.compile_entry_stops(simple_cache) is None

    def test_evaluate_defaults_none(self):
        from photontest.python_strategy import PythonStrategy

        strat = PythonStrategy()
        arrays = {"C": np.zeros(10)}
        assert strat.evaluate_exit_stop(0, 0, 100.0, 1, arrays) is None
        assert strat.evaluate_exit_limit(0, 0, 100.0, 1, arrays) is None
        assert strat.evaluate_quantity(0, 0, arrays) is None
        assert strat.evaluate_slippage(0, 0, 100.0, 1, arrays) is None

    def test_subclass_with_custom_scoring(self, simple_cache):
        from photontest.python_strategy import PythonStrategy

        class CustomScore(PythonStrategy):
            name = "custom_score"

            def compile_entries(self, cache):
                return cache.C > 100.0

            def compile_scores(self, cache):
                return cache.C - 100.0

            def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
                return bars_held >= 3

        strat = CustomScore()
        entries = strat.compile_entries(simple_cache)
        scores = strat.compile_scores(simple_cache)
        assert entries.shape == (30, 3)
        assert scores.shape == (30, 3)
        assert strat.evaluate_exit(5, 0, 100.0, 3, {}) is True
        assert strat.evaluate_exit(5, 0, 100.0, 2, {}) is False

    def test_instance_attribute_override(self):
        from photontest.python_strategy import PythonStrategy

        class MyStrat(PythonStrategy):
            def compile_entries(self, cache):
                return np.zeros_like(cache.C, dtype=bool)

            def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
                return False

        strat = MyStrat()
        strat.name = "custom_name"
        strat.max_positions = 10
        strat.side = "short"
        assert strat.name == "custom_name"
        assert strat.max_positions == 10
        assert strat.side == "short"


# ---------------------------------------------------------------------------
# Config fields tests
# ---------------------------------------------------------------------------


class TestConfigFields:
    def test_strategy_type_default(self):
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        cfg = StrategyConfig(name="test")
        assert cfg.strategy_type == "dsl"
        assert cfg.python_class is None

    def test_strategy_type_python(self):
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        cfg = StrategyConfig(
            name="test",
            strategy_type="python",
            python_class="examples.python_strategies.momentum_python.MomentumPython",
        )
        assert cfg.strategy_type == "python"
        assert cfg.python_class == "examples.python_strategies.momentum_python.MomentumPython"

    def test_strategy_type_roundtrip(self):
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        cfg = StrategyConfig(
            name="test",
            strategy_type="python",
            python_class="my.module.MyStrat",
        )
        d = cfg.to_dict()
        cfg2 = StrategyConfig.from_dict(d)
        assert cfg2.strategy_type == "python"
        assert cfg2.python_class == "my.module.MyStrat"

    def test_strategy_type_backwards_compat(self):
        """Old configs without strategy_type should default to 'dsl'."""
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        d = {"name": "old_strat", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}
        cfg = StrategyConfig.from_dict(d)
        assert cfg.strategy_type == "dsl"
        assert cfg.python_class is None


# ---------------------------------------------------------------------------
# Example strategy tests
# ---------------------------------------------------------------------------


class TestExampleStrategies:
    def test_momentum_python_instantiates(self):
        from examples.python_strategies.momentum_python import MomentumPython

        strat = MomentumPython()
        assert strat.name == "momentum_python"
        assert strat.side == "long"
        assert strat.max_positions == 5

    def test_momentum_python_compile_entries(self, simple_cache):
        from examples.python_strategies.momentum_python import MomentumPython

        strat = MomentumPython()
        entries = strat.compile_entries(simple_cache)
        assert entries.shape == (30, 3)
        assert entries.dtype == bool
        # Row 0 should always be False (no previous bar)
        assert not entries[0].any()

    def test_momentum_python_compile_scores(self, simple_cache):
        from examples.python_strategies.momentum_python import MomentumPython

        strat = MomentumPython()
        scores = strat.compile_scores(simple_cache)
        assert scores.shape == (30, 3)
        # Row 0 should be -inf
        assert np.all(np.isneginf(scores[0]))

    def test_momentum_python_evaluate_exit(self):
        from examples.python_strategies.momentum_python import MomentumPython

        strat = MomentumPython()
        arrays = {
            "C": np.array([100.0, 101.0, 99.0, 98.0] * 3, dtype=np.float32),
            "ma_20": np.array([100.0, 100.0, 100.0, 100.0] * 3, dtype=np.float32),
        }
        # bars_held=10 → exit
        assert strat.evaluate_exit(2, 0, 100.0, 10, arrays) is True
        # bars_held=1, C=99 < ma_20=100 → exit
        assert strat.evaluate_exit(2, 0, 100.0, 1, arrays) is True
        # bars_held=1, C=101 > ma_20=100 → hold
        assert strat.evaluate_exit(1, 0, 100.0, 1, arrays) is False

    def test_momentum_python_satisfies_protocol(self):
        from photontest.strategy_protocol import StrategyProtocol
        from examples.python_strategies.momentum_python import MomentumPython

        assert isinstance(MomentumPython(), StrategyProtocol)

    def test_mean_reversion_python_instantiates(self):
        from examples.python_strategies.mean_reversion_python import MeanReversionPython

        strat = MeanReversionPython()
        assert strat.name == "mean_reversion_python"
        assert strat.max_positions == 3

    def test_mean_reversion_python_compile_entries(self, simple_cache):
        from examples.python_strategies.mean_reversion_python import MeanReversionPython

        strat = MeanReversionPython()
        entries = strat.compile_entries(simple_cache)
        assert entries.shape == (30, 3)
        assert entries.dtype == bool

    def test_mean_reversion_python_exit_stop(self):
        from examples.python_strategies.mean_reversion_python import MeanReversionPython

        strat = MeanReversionPython()
        stop = strat.evaluate_exit_stop(5, 0, 100.0, 1, {})
        assert stop is not None
        assert abs(stop - 92.0) < 0.01  # 8% stop loss

    def test_mean_reversion_python_evaluate_exit(self):
        from examples.python_strategies.mean_reversion_python import MeanReversionPython

        strat = MeanReversionPython()
        arrays = {"rsi_14": np.array([25.0, 65.0, 40.0, 70.0], dtype=np.float32)}
        # bars_held=5 → exit
        assert strat.evaluate_exit(0, 0, 100.0, 5, arrays) is True
        # RSI=65 > 60 → exit
        assert strat.evaluate_exit(1, 0, 100.0, 1, arrays) is True
        # RSI=40, bars_held=1 → hold
        assert strat.evaluate_exit(2, 0, 100.0, 1, arrays) is False

    def test_mean_reversion_python_satisfies_protocol(self):
        from photontest.strategy_protocol import StrategyProtocol
        from examples.python_strategies.mean_reversion_python import MeanReversionPython

        assert isinstance(MeanReversionPython(), StrategyProtocol)
