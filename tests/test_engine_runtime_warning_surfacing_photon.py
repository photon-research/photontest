"""Photon V3 runtime expression-eval failures must never be silent.

Failures in money-path expressions (quantity, slippage, setup_skip, exit levels)
are routed through the runtime warning sink and must:
1. surface in result["build_warnings"] / result["build_warning_details"] on the
   standard run path, and
2. raise under engine_options={"strict_exceptions": True}.
"""
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_df() -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=8, freq="D")
    rows = []
    for i, date in enumerate(dates):
        close = 10.0 + i
        rows.append((date, "AAA", close - 0.1, close + 0.4, close - 0.4, close, 1000.0))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def _make_strategy(**overrides) -> AdvancedStrategy:
    params = dict(
        name="runtime_warn_case",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )
    params.update(overrides)
    return AdvancedStrategy(**params)


# "equity" is a runtime-only variable, forcing the dynamic FlatExpr AST path
# (a pure market-data expression like 1/(C-C) compiles to a static matrix instead).
_NON_FINITE_RUNTIME_EXPR = "pow(equity - equity - 1, 0.5)"  # NaN; x/0 is 0 (divide_values)


def test_non_finite_quantity_expr_surfaces_in_build_warnings():
    strategy = _make_strategy(quantity_expr=_NON_FINITE_RUNTIME_EXPR)

    result = run_backtest_advanced_fast(
        strategy,
        _make_df(),
        initial_capital=10_000.0,
        options={"engine": "photon"},
    )

    details = result.get("build_warning_details") or []
    runtime_details = [d for d in details if d.get("stage") == "runtime"]
    assert runtime_details, (
        "Photon runtime expression failure must be surfaced in "
        f"build_warning_details; got stages={[d.get('stage') for d in details]}"
    )
    assert any(
        "non-finite" in str(d.get("message", "")).lower()
        or d.get("exception_type") == "NonFiniteResult"
        for d in runtime_details
    )
    summaries = result.get("build_warnings") or []
    assert any("runtime" in s for s in summaries)


def test_non_finite_quantity_expr_raises_under_strict_exceptions():
    strategy = _make_strategy(quantity_expr=_NON_FINITE_RUNTIME_EXPR)

    with pytest.raises(RuntimeError, match="non-finite"):
        run_backtest_advanced_fast(
            strategy,
            _make_df(),
            initial_capital=10_000.0,
            options={"engine": "photon", "strict_exceptions": True},
        )


def test_clean_strategy_has_no_runtime_warnings():
    strategy = _make_strategy()

    result = run_backtest_advanced_fast(
        strategy,
        _make_df(),
        initial_capital=10_000.0,
        options={"engine": "photon"},
    )

    details = result.get("build_warning_details") or []
    assert [d for d in details if d.get("stage") == "runtime"] == []
