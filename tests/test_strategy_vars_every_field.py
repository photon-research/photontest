"""Strategy ``vars`` apply to every expression field, once, on every run path.

Regression: vars were substituted only in some fields and only at compile time,
so an indicator or runtime field written with a var failed with ``Unknown
variable`` on the default daily path, in live, and in the validator.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import photontest as pt
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
from photontest.engine.run import run_backtest
from photontest.research.portfolio_adapter import validate_param_space
from photontest.vars_substitute import apply_strategy_vars
from tests.engine_fixtures import make_ohlcv


def _fingerprint(result: dict) -> tuple[str, bytes]:
    return (
        json.dumps(result["trades"], sort_keys=True, default=str),
        np.asarray(result["equity_curve"], dtype=np.float64).tobytes(),
    )


def _strategy(bar_size: str = "daily", **fields) -> pt.AdvancedStrategy:
    base = dict(
        name="s", side="long", entry_setup="C > O", exit_rule="bars_held >= 2",
        max_positions=2, qty_type="shares", quantity=5, bar_size=bar_size,
    )
    base.update(fields)
    return pt.AdvancedStrategy(**base)


def _run_pair(fields, variables, literal, *, bar_size="daily", n_bars=120, options=None):
    df = make_ohlcv(n_bars=n_bars, symbols=("AAA", "BBB", "CCC"), seed=7, freq="B")
    with_vars = _strategy(bar_size, **fields)
    with_vars.vars = dict(variables)
    runs = [
        run_backtest(strategy, df, options=dict(options or {}))
        for strategy in (with_vars, _strategy(bar_size, **literal))
    ]
    return runs


@pytest.mark.parametrize(
    ("fields", "variables", "literal"),
    [
        ({"entry_setup": "ROC(C, n) > 0"}, {"n": "20"}, {"entry_setup": "ROC(C, 20) > 0"}),
        ({"entry_setup": "C > MA(C, lookback)"}, {"lookback": "20"}, {"entry_setup": "C > MA(C, 20)"}),
        ({"exit_rule": "C < MA(C, n)"}, {"n": "15"}, {"exit_rule": "C < MA(C, 15)"}),
    ],
)
def test_var_inside_an_indicator_call_matches_the_literal_on_the_daily_path(
    fields, variables, literal
):
    with_vars, plain = _run_pair(fields, variables, literal)
    assert with_vars["trades"]
    assert _fingerprint(with_vars) == _fingerprint(plain)


_FIELD_CASES = {
    "entry_score": ({"entry_score": "kk * ROC(C, 5)"}, {"entry_score": "3 * ROC(C, 5)"}),
    "strategy_score": ({"strategy_score": "kk * C"}, {"strategy_score": "3 * C"}),
    "qty_final": ({"qty_final": "kk"}, {"qty_final": "3"}),
    "entry_skip": ({"entry_skip": "C > kk * 1000"}, {"entry_skip": "C > 3 * 1000"}),
    "exit_qty": ({"exit_qty": "kk"}, {"exit_qty": "3"}),
    "exit_stop_qty": (
        {"exit_stop": "C * 0.9", "exit_stop_qty": "kk"},
        {"exit_stop": "C * 0.9", "exit_stop_qty": "3"},
    ),
    "exit_limit_qty": (
        {"exit_limit": "C * 1.1", "exit_limit_qty": "kk"},
        {"exit_limit": "C * 1.1", "exit_limit_qty": "3"},
    ),
}


@pytest.mark.parametrize(
    ("field", "bar_size"),
    [
        (field, bar_size)
        for field in sorted(_FIELD_CASES)
        for bar_size in ("daily", "weekly")
        # The weekly market-order clock slice has no stop or limit exits.
        if not (bar_size == "weekly" and field in {"exit_stop_qty", "exit_limit_qty"})
    ],
)
def test_var_in_each_formerly_unsubstituted_field_matches_the_literal(field, bar_size):
    fields, literal = _FIELD_CASES[field]
    with_vars, plain = _run_pair(
        fields, {"kk": "3"}, literal, bar_size=bar_size, n_bars=300,
    )
    assert with_vars["trades"]
    assert _fingerprint(with_vars) == _fingerprint(plain)


@pytest.mark.parametrize("bar_size", ["daily", "weekly"])
def test_vars_are_single_pass_on_every_clock(bar_size):
    # aa -> hh must not be substituted again into 0; hh is then the parameter.
    options = {"parameters": {"hh": 1_000_000}}
    with_vars, plain = _run_pair(
        {"entry_setup": "C > aa"}, {"aa": "hh", "hh": "0"}, {"entry_setup": "C > hh"},
        bar_size=bar_size, n_bars=300, options=options,
    )
    assert with_vars["trades"] == []
    assert _fingerprint(with_vars) == _fingerprint(plain)


@pytest.mark.parametrize("bar_size", ["daily", "weekly"])
def test_a_chained_var_name_left_unknown_fails_clearly_on_every_clock(bar_size):
    # Single pass leaves bb in the text; an unknown name must fail, not read as true.
    with pytest.raises(Exception, match="Unknown variable 'bb'"):
        _run_pair(
            {"entry_setup": "C > aa"}, {"aa": "bb", "bb": "0"}, {"entry_setup": "C > 0"},
            bar_size=bar_size, n_bars=300,
        )


def test_apply_strategy_vars_is_a_one_time_copy():
    strategy = _strategy(entry_score="kk * C", daily_setup="C > kk")
    strategy.vars = {"kk": "3"}
    strategy._selector_contract = {"scope_id": "x", "score": "kk * V"}
    untouched = _strategy()

    applied = apply_strategy_vars([strategy, untouched])

    assert applied[0] is not strategy and applied[1] is untouched
    assert (applied[0].entry_score, applied[0].daily_setup) == ("3 * C", "C > 3")
    assert applied[0]._selector_contract["score"] == "3 * V"
    assert applied[0].vars is None and strategy.vars == {"kk": "3"}
    assert apply_strategy_vars(applied) is applied
    assert apply_strategy_vars([{"entry_skip": "kk", "vars": {"kk": "1"}}]) == [
        {"entry_skip": "1", "vars": None}
    ]


def _config(**fields) -> PortfolioConfig:
    base = dict(
        name="trend", side="long", entry_setup="C > MA(C, lookback)",
        exit_rule="bars_held >= 5", max_positions=1, qty_type="percent",
        quantity=0.5, indicators=["ma"], vars={"lookback": "20"},
    )
    base.update(fields)
    return PortfolioConfig(
        name="t", strategies=[StrategyConfig(**base)],
        initial_capital=100_000.0, engine_options={},
    )


def test_validator_reads_var_substituted_text():
    report = validate_portfolio_config(_config(entry_score="lookback * C", exit_limit="C * lookback"))
    assert report["valid"], report["errors"]
    assert not [w for w in report["warnings"] if "lookback" in w], report["warnings"]


def test_research_accepts_a_var_used_only_in_entry_score():
    config = _config(entry_setup="C > O", entry_score="lookback * C")
    assert validate_param_space({"strategy.trend.lookback": [10, 20]}, portfolio_config=config) == []
