"""The explicit clock survives authoring without silently changing execution."""
from __future__ import annotations

import pytest
import pandas as pd

from photontest import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import build_strategy_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.services.run_resolution import resolve_run_identity
from photontest.config_schema import validate_portfolio_dict
from photontest.engine.compiler import compile_portfolio
from photontest.engine.expression_preparation import prepare_expressions
from photontest.pts_parser import parse_pts
from tests.engine_fixtures import make_cache


def test_omitted_decision_clock_does_not_change_saved_defaults():
    config = StrategyConfig(name="old")
    assert "decision_timeframe" not in config.to_dict()
    restored = StrategyConfig.from_dict(config.to_dict())
    assert restored.to_dict() == config.to_dict()
    assert restored.bar_size is None and "bar_size" not in config.to_dict()  # L4.3: unset = the data's timeframe


def test_explicit_clock_roundtrip_reaches_native_strategy():
    config = StrategyConfig(name="hour", decision_timeframe="Hourly")
    payload = PortfolioConfig(name="clocks", strategies=[config]).to_dict()
    normalized, notes = validate_portfolio_dict(payload)
    assert not [note for note in notes if note.level == "error"]
    restored = PortfolioConfig.from_dict(normalized)
    strategy = build_strategy_from_config(restored.strategies[0])
    assert strategy.decision_timeframe == "1h"
    assert strategy.bar_size is None  # L4.3: unset (daily is now a Daily clock)
    assert restored.to_dict()["strategies"][0]["decision_timeframe"] == "1h"


def test_clock_changes_run_identity_but_absent_default_does_not():
    spec = RunSpec("clocks", "data", "2024-01-01", "2024-02-01")
    configs = [PortfolioConfig(name="clocks", strategies=[StrategyConfig(
        name="one", decision_timeframe=value
    )]) for value in (None, "Hourly", "1h", "1d")]
    identities = [resolve_run_identity(spec, explicit=config).run_hash for config in configs]
    assert identities[1] == identities[2]
    assert len({identities[0], identities[1], identities[3]}) == 3
    payload = configs[0].to_dict()
    payload["strategies"][0]["decision_timeframe"] = None
    assert resolve_run_identity(spec, explicit=PortfolioConfig.from_dict(payload)).run_hash == identities[0]


def test_conflicting_saved_clock_has_field_diagnostic():
    payload = {"name": "clocks", "strategies": [{
        "name": "bad", "bar_size": "weekly", "decision_timeframe": "1h",
        "side": "long", "entry_setup": "0", "exit_rule": "0",
    }]}
    _, notes = validate_portfolio_dict(payload)
    assert any(note.level == "error" and note.path == "bad.decision_timeframe"
               for note in notes)


def test_python_config_cannot_silently_drop_declarative_clock():
    with pytest.raises(ValueError, match="V3 declarative"):
        StrategyConfig(name="python", strategy_type="python", decision_timeframe="1h")
    payload = {"name": "clocks", "strategies": [{
        "name": "python", "strategy_type": "python", "decision_timeframe": "1h",
    }]}
    _, notes = validate_portfolio_dict(payload)
    assert any(note.level == "error" and note.path == "python.decision_timeframe"
               for note in notes)


def test_pts_preserves_explicit_clock():
    payload, notes = parse_pts("""Portfolio: clocks
Strategy: hour
    Side: Long
    EntrySetup: C > 0
    ExitRule: 0
    DecisionTimeframe: 1h
""")
    assert not [note for note in notes if note.level == "error"]
    assert payload["strategies"][0]["decision_timeframe"] == "1h"


def test_direct_compilation_cannot_ignore_explicit_clock():
    strategy = AdvancedStrategy(name="hour", side="long", entry_setup="0",
                                exit_rule="0", decision_timeframe="1h")
    cache = make_cache(n_bars=10, symbols=("AAA",), seed=7)
    with pytest.raises(ValueError, match="clock plan"):
        compile_portfolio([strategy], {key: getattr(cache, key) for key in "OHLCV"},
                          initial_capital=10000, options={})


def test_explicit_clock_is_not_executed_before_scheduled_preparation_exists():
    strategy = AdvancedStrategy(name="hour", side="long", entry_setup="0",
                                exit_rule="0", decision_timeframe="1h")
    cache = make_cache(n_bars=10, symbols=("AAA",), seed=7)
    with pytest.raises(ValueError, match="scheduled.*preparation"):
        prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
