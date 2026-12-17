"""make_build_fn(param_targets=...) routes a key to a strategy var or an engine option."""
from __future__ import annotations

import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.research import portfolio_adapter as PA


def _portfolio():
    return PortfolioConfig(
        name="t",
        strategies=[StrategyConfig(
            name="trend", side="long",
            entry_setup="C > MA(C, lookback)", exit_rule="bars_held >= 999",
            max_positions=1, qty_type="percent", quantity=0.5,
            indicators=["ma"], vars={"lookback": "20"},
        )],
        initial_capital=100_000.0, engine_options={},
    )


def test_strategy_var_override_reaches_built_strategy():
    build = PA.make_build_fn(_portfolio(), param_targets={"strategy.trend.lookback": "strategy_var"})
    strategies, opts = build({"strategy.trend.lookback": 50})
    assert getattr(strategies[0], "vars", {})["lookback"] == "50"   # overridden, str-coerced
    assert "strategy.trend.lookback" not in opts                     # NOT leaked into engine options


def test_wildcard_strategy_var_applies_to_all_strategies():
    cfg = _portfolio()
    cfg.strategies.append(StrategyConfig(
        name="trend2", side="long", entry_setup="C > MA(C, lookback)",
        exit_rule="bars_held >= 999", max_positions=1, qty_type="percent",
        quantity=0.5, indicators=["ma"], vars={"lookback": "20"}))
    build = PA.make_build_fn(cfg, param_targets={"strategy.*.lookback": "strategy_var"})
    strategies, _ = build({"strategy.*.lookback": 5})
    assert all(getattr(s, "vars", {})["lookback"] == "5" for s in strategies)


def test_engine_target_unchanged_path():
    build = PA.make_build_fn(_portfolio(), param_targets={"engine.slippage_bps": "engine_option"})
    _strategies, opts = build({"engine.slippage_bps": 10.0})
    assert opts["slippage_bps"] == 10.0


def test_bare_engine_key_still_works_back_compat():
    # no param_targets => every key is an engine option (today's behaviour preserved)
    build = PA.make_build_fn(_portfolio())
    _s, opts = build({"slippage_bps": 7.0})
    assert opts["slippage_bps"] == 7.0


def test_unknown_strategy_id_raises():
    build = PA.make_build_fn(_portfolio(), param_targets={"strategy.nope.lookback": "strategy_var"})
    with pytest.raises(ValueError, match="no strategy named 'nope'"):
        build({"strategy.nope.lookback": 5})
