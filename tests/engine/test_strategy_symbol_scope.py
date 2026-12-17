"""Regression coverage for per-strategy symbol eligibility scopes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from examples.strategy_library.intraday.selector_first_event_day_short_fade import (
    ENGINE_OPTIONS as SPARSE_ENGINE_OPTIONS,
)
from examples.strategy_library.intraday.selector_first_event_day_short_fade import (
    build_demo_data as build_sparse_demo_data,
)
from examples.strategy_library.intraday.selector_first_event_day_short_fade import (
    create_strategy as create_sparse_strategy,
)
from photontest import AdvancedStrategy
from photontest.engine.analysis import analyze_portfolio
from photontest.engine.compiler import compile_portfolio
from photontest.engine.run import run_backtest


RUN_OPTIONS = {
    "exit_time": "this_close",
    "liquidate_on_end": True,
}


def _frame(symbols: tuple[str, ...] = ("A", "B", "C", "D")) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=9, freq="D")
    rows: list[dict[str, float | str | pd.Timestamp]] = []
    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            close = 10.0 + 10.0 * symbol_index + float(date_index)
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": close - 0.25,
                    "H": close + 0.5,
                    "L": close - 0.5,
                    "C": close,
                    "V": 1_000.0 + 10.0 * symbol_index,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"])


def _strategy(
    name: str,
    *,
    symbols: list[str] | None = None,
    entry_setup: str = "C > 0",
    max_positions: int = 4,
    entry_limit: str | None = None,
) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 2",
        entry_limit=entry_limit,
        setup_score="1",
        max_positions=max_positions,
        qty_type="shares",
        quantity=1.0,
        symbols=symbols,
    )


def _trade_signature(trade: dict) -> tuple[str, int, int, float]:
    return (
        str(trade["symbol"]),
        int(trade["entry_date"]),
        int(trade["exit_date"]),
        float(trade["shares"]),
    )


def _result_by_name(results: list[dict]) -> dict[str, dict]:
    return {str(result["strategy_name"]): result for result in results}


def test_symbol_local_scope_matches_narrow_cache() -> None:
    wide = _frame()
    narrow = wide.loc[(slice(None), ["A", "B"]), :]

    scoped = run_backtest(
        _strategy("local", symbols=["A", "B"], max_positions=2),
        wide,
        initial_capital=100_000.0,
        options=RUN_OPTIONS,
    )
    unscoped = run_backtest(
        _strategy("local", max_positions=2),
        narrow,
        initial_capital=100_000.0,
        options=RUN_OPTIONS,
    )

    assert [_trade_signature(trade) for trade in scoped["trades"]] == [
        _trade_signature(trade) for trade in unscoped["trades"]
    ]
    assert scoped["final_equity"] == unscoped["final_equity"]


def test_mixed_portfolio_scopes_only_the_declared_strategy() -> None:
    results = run_backtest(
        [
            _strategy("S1", symbols=["A"], max_positions=1),
            _strategy("S2", max_positions=3),
        ],
        _frame(("A", "B", "C")),
        initial_capital=100_000.0,
        options=RUN_OPTIONS,
    )
    by_name = _result_by_name(results)

    assert {trade["symbol"] for trade in by_name["S1"]["trades"]} == {"A"}
    assert {trade["symbol"] for trade in by_name["S2"]["trades"]} >= {"B", "C"}


def test_cross_sectional_rank_keeps_full_universe_but_trades_only_in_scope() -> None:
    """The scope controls eligibility; #rank still sees every cache symbol."""
    result = run_backtest(
        _strategy(
            "ranked",
            symbols=["B", "C"],
            entry_setup="#rank(C) == 2",
            max_positions=2,
        ),
        _frame(("A", "B", "C")),
        initial_capital=100_000.0,
        options=RUN_OPTIONS,
    )

    assert result["trades"]
    assert {trade["symbol"] for trade in result["trades"]} == {"B"}


def test_missing_symbol_warns_once_and_is_ignored() -> None:
    result = run_backtest(
        _strategy("missing", symbols=["A", "ZZZ_MISSING"], max_positions=2),
        _frame(("A", "B")),
        initial_capital=100_000.0,
        options=RUN_OPTIONS,
    )
    warnings = [
        detail
        for detail in result.get("engine_warning_details", [])
        if detail.get("handler") == "strategy_symbols_scope"
    ]

    assert {trade["symbol"] for trade in result["trades"]} == {"A"}
    assert len(warnings) == 1
    assert warnings[0]["fallback_action"] == "missing_symbols_ignored"
    assert "ZZZ_MISSING" in warnings[0]["message"]


def test_scope_survives_analysis_rewrite() -> None:
    strategy = _strategy(
        "rewritten",
        symbols=["B"],
        entry_setup="#rank(C) == 2",
        max_positions=1,
    )
    rewritten = analyze_portfolio([strategy]).strategies_rewritten[0]

    assert rewritten.symbols == ["B"]
    result = run_backtest(
        strategy,
        _frame(("A", "B", "C")),
        initial_capital=100_000.0,
        options=RUN_OPTIONS,
    )
    assert result["trades"]
    assert {trade["symbol"] for trade in result["trades"]} == {"B"}


def test_pending_entry_cannot_fill_masked_symbol() -> None:
    dates = pd.date_range("2024-02-01", periods=6, freq="D")
    lows = {
        "A": [19.0, 10.0, 10.0, 8.0, 10.0, 10.0],
        "B": [19.0, 8.0, 8.0, 8.0, 8.0, 8.0],
    }
    rows = []
    for date_index, date in enumerate(dates):
        for symbol in ("A", "B"):
            close = 20.0 if date_index == 0 else 10.0
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": close,
                    "H": close + 1.0,
                    "L": lows[symbol][date_index],
                    "C": close,
                    "V": 1_000.0,
                }
            )
    data = pd.DataFrame(rows).set_index(["date", "symbol"])
    options = {
        "entry_order_days": 4,
        "block_same_bar_reentry": False,
        "exit_time": "this_close",
        "liquidate_on_end": True,
    }

    result = run_backtest(
        _strategy(
            "pending",
            symbols=["A"],
            entry_setup="C > 15",
            max_positions=1,
            entry_limit="9",
        ),
        data,
        initial_capital=100_000.0,
        options=options,
    )

    assert result["trades"]
    assert {trade["symbol"] for trade in result["trades"]} == {"A"}
    assert {int(trade["entry_date"]) for trade in result["trades"]} == {3}


def test_session_subcompile_does_not_emit_missing_member_warning() -> None:
    data = build_sparse_demo_data(symbols=["ALPHA", "BETA"])
    strategy = create_sparse_strategy(["ALPHA", "BETA"])
    # R1: flat-by-session contract requires same-close exits.
    result = run_backtest(
        strategy,
        data,
        options={
            **SPARSE_ENGINE_OPTIONS,
            "exit_time": "this_close",
        },
    )

    assert not [
        detail
        for detail in result.get("engine_warning_details", [])
        if detail.get("handler") == "strategy_symbols_scope"
    ]


def test_symbol_scope_normalization() -> None:
    assert _strategy("tuple", symbols=("A", 7)).symbols == ["A", "7"]
    assert _strategy("empty", symbols=[]).symbols is None
    assert _strategy("scalar", symbols="A").symbols == ["A"]


def test_scoped_compile_without_column_names_fails_closed() -> None:
    shape = (3, 2)
    matrices = {
        "O": np.ones(shape),
        "H": np.ones(shape),
        "L": np.ones(shape),
        "C": np.ones(shape),
        "V": np.ones(shape),
        "is_in_universe": np.ones(shape, dtype=bool),
    }

    with pytest.raises(ValueError, match="no_names.*no symbol column names"):
        compile_portfolio(
            [_strategy("no_names", symbols=["A"])],
            matrices,
            options={},
            initial_capital=100_000.0,
        )
