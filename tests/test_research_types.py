"""Shared research dataclasses: param-target routing + IS/OOS metric grouping."""
from __future__ import annotations

import pytest

from photontest.research.types import ParamTarget, parse_param_target, IsOosMetrics


def test_parse_engine_target():
    t = parse_param_target("engine.max_positions")
    assert t == ParamTarget(kind="engine_option", strategy="*", name="max_positions")


def test_parse_strategy_target_named_and_wildcard():
    assert parse_param_target("strategy.trend.lookback") == \
        ParamTarget(kind="strategy_var", strategy="trend", name="lookback")
    assert parse_param_target("strategy.*.atr_mult") == \
        ParamTarget(kind="strategy_var", strategy="*", name="atr_mult")


def test_bare_key_defaults_to_engine_option():
    # back-compat: an unprefixed key is an engine option (the only kind that existed pre-P0)
    assert parse_param_target("slippage_bps") == \
        ParamTarget(kind="engine_option", strategy="*", name="slippage_bps")


def test_parse_rejects_unknown_prefix():
    with pytest.raises(ValueError, match="unknown param-target prefix"):
        parse_param_target("portfolio.foo")


def test_is_oos_metrics_groups_by_metric():
    m = IsOosMetrics.from_results({"Sharpe": 1.2, "MAR": 0.8}, {"Sharpe": 0.4, "MAR": 0.1})
    assert m.grouped() == {"Sharpe": {"is": 1.2, "oos": 0.4}, "MAR": {"is": 0.8, "oos": 0.1}}
