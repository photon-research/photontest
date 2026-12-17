"""An indicator used in only one strategy expression field is still precomputed.

Regression: indicator collection scanned a short fixed field list, so an
indicator used only in e.g. ``entry_score`` was never precomputed and compile
failed with ``Unknown variable 'roc_2'``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS
from photontest.engine.run import run_backtest
from photontest.expr_analysis import collect_indicator_requests
from tests.engine_fixtures import make_ohlcv

_BASE = dict(
    name="s",
    side="long",
    exit_rule="BarsHeld >= 3",
    max_positions=2,
    qty_type="percent",
    quantity=0.3,
)
# Same entries as "C > O"; the never-true clause only makes entry_setup request roc_2.
_ANCHORED_SETUP = "(C > O) | (ROC(C, 2) > 1e9)"
_COMMISSION = {"fee_model": "commission"}


def _fingerprint(result: dict) -> tuple[str, bytes]:
    return (
        json.dumps(result["trades"], sort_keys=True, default=str),
        np.asarray(result["equity_curve"], dtype=np.float64).tobytes(),
    )


@pytest.mark.parametrize("field", STRATEGY_EXPRESSION_FIELDS)
def test_every_expression_field_requests_its_indicators(field):
    requests = collect_indicator_requests([SimpleNamespace(**{field: "ROC(C, 7)"})])
    assert requests["roc"] == {7}


# entry_skip/commission/slippage rows without runtime identifiers exercise the static
# flatten path; both the call syntax and the roc_2 shorthand must work there.
@pytest.mark.parametrize(
    ("field", "expression", "options"),
    [
        ("entry_score", "-ROC(C, 2)", {}),
        ("entry_skip", "ROC(C, 2) > 0.5", {}),
        ("entry_skip", "roc_2 > 0.5", {}),
        ("quantity_expr", "0.15 + 0.15 * (ROC(C, 2) > 0)", {}),
        ("qty_final", "10 * (1 + (ROC(C, 2) > 0))", {}),
        ("qty_round", "1 + 9 * (ROC(C, 2) > 0)", {}),
        ("price_round", "0.01 + 0.99 * (ROC(C, 2) > 0)", {}),
        ("commission", "Shares * (ROC(C, 2) > 0)", _COMMISSION),
        ("commission", "5 * (ROC(C, 2) > 0)", _COMMISSION),
        ("commission", "5 * (roc_2 > 0)", _COMMISSION),
        # A next-open fill's Slippage reads completed bars only (P7-L M1).
        ("slippage", "0.5 * (ROC(C, 2)[1] > 0)", {}),
        ("slippage", "0.5 * (roc_2[1] > 0)", {}),
        ("exit_qty", "0.5 + 0.5 * (ROC(C, 2) > 0)", {}),
        ("category", "ROC(C, 2) > 0", {}),
    ],
)
def test_indicator_used_only_in_one_field_matches_the_anchored_run(field, expression, options):
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)
    extra = {field: expression}
    if field == "category":
        extra["max_same_cat"] = 1

    def run(entry_setup, **fields):
        strategy = AdvancedStrategy(**_BASE, entry_setup=entry_setup, **fields)
        return run_backtest(strategy, df, 10_000.0, dict(options))

    plain = run("C > O")
    only = run("C > O", **extra)
    anchored = run(_ANCHORED_SETUP, **extra)

    assert _fingerprint(only) == _fingerprint(anchored)
    assert _fingerprint(only) != _fingerprint(plain), f"{field} had no effect"


@pytest.mark.parametrize(
    ("field", "expression", "options"),
    [
        ("slippage", "0.5 * {name}[1]", {}),  # completed bars only (P7-L M1)
        ("slippage", "0.5 * {name}[1] + 0.1 * (ROC(C, 2)[1] > 0)", {}),
        ("commission", "100 * {name}", _COMMISSION),
        ("entry_skip", "{name} > 0.012", {}),
    ],
)
def test_static_formula_keeps_library_item_named_like_indicator_shorthand(field, expression, options):
    # Lowering indicator calls must not rename a library item called atr14 to the atr_14 indicator.
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)

    def run(name=None):
        fields = {} if name is None else {field: expression.format(name=name)}
        run_options = dict(options, library={} if name is None else {name: "ATR(14) / C"})
        strategy = AdvancedStrategy(**_BASE, entry_setup="C > O", **fields)
        return run_backtest(strategy, df, 10_000.0, run_options)

    shorthand = run("atr14")
    assert _fingerprint(shorthand) == _fingerprint(run("myatr"))
    assert _fingerprint(shorthand) != _fingerprint(run()), f"{field} had no effect"


@pytest.mark.parametrize(("function", "family"), [("Beta", "beta_base"), ("Correl", "correl_base")])
def test_entry_score_rolling_pair_indicator_is_precomputed(function, family):
    expression = f"{function}(C, O, 5)"
    requests = collect_indicator_requests([SimpleNamespace(entry_score=expression)])
    assert requests[family] == {("C", "O"): {5}}

    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)

    def run(**fields):
        strategy = AdvancedStrategy(**_BASE, entry_setup="C > O", **fields)
        return run_backtest(strategy, df, 10_000.0, {})

    scored = run(entry_score=expression)
    assert scored["trades"]
    assert _fingerprint(scored) != _fingerprint(run())


def test_clock_prepared_entry_score_keeps_evaluating_pair_functions():
    # Weekly clock preparation evaluates Beta itself; entry_score must reach it unrewritten.
    df = make_ohlcv(n_bars=160, symbols=("A", "B", "C", "D"), freq="B")

    def run(**fields):
        strategy = AdvancedStrategy(**_BASE, entry_setup="C > O", bar_size="weekly", **fields)
        return run_backtest(strategy, df, 10_000.0, {})

    plain = run()
    scored = run(entry_score="Beta(C, O, 5)")

    assert scored["trades"]
    assert _fingerprint(scored) != _fingerprint(plain)
