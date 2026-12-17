"""validate_param_space understands engine./strategy. targets and validates strategy vars."""
from __future__ import annotations

import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.research.portfolio_adapter import validate_param_space


def _portfolio():
    return PortfolioConfig(
        name="t",
        strategies=[StrategyConfig(
            name="trend", side="long", entry_setup="C > MA(C, lookback)",
            exit_rule="bars_held >= 999", max_positions=1, qty_type="percent",
            quantity=0.5, indicators=["ma"], vars={"lookback": "20"})],
        initial_capital=100_000.0, engine_options={})


def test_engine_prefixed_key_validates():
    assert validate_param_space({"engine.slippage_bps": [0, 10]}) == []


def test_bare_engine_key_back_compat():
    assert validate_param_space({"slippage_bps": [0, 10]}) == []


def test_strategy_var_validates_against_declared_vars():
    assert validate_param_space(
        {"strategy.trend.lookback": [10, 20, 50]}, portfolio_config=_portfolio()) == []


def test_strategy_var_requires_portfolio():
    with pytest.raises(ValueError, match="portfolio_config is required"):
        validate_param_space({"strategy.trend.lookback": [10, 20]})


def test_unknown_strategy_var_rejected():
    with pytest.raises(ValueError, match="does not declare var 'nope'"):
        validate_param_space({"strategy.trend.nope": [1, 2]}, portfolio_config=_portfolio())


def test_unknown_engine_key_still_rejected():
    with pytest.raises(ValueError, match="not a Photon engine option"):
        validate_param_space({"engine.max_positions": [5]})
