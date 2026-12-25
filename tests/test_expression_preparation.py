from __future__ import annotations

import mmap
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.engine.expression_preparation import _clock_output_matrix, prepare_expressions
from photontest.engine.compiler import compile_portfolio
from photontest.dsl_field_contract import (
    FIELD_CONTRACTS,
    get_preparable_expression_fields,
)
from photontest.expr_ast import FuncCall, String
from photontest.expr_parser import parse_expression
from photontest.app_services.services.expression_validator import ExpressionValidator
from photontest.expr_eval import RowContext, eval_row
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.shared_cache import SharedDataCache


@pytest.mark.skipif(os.name != "posix", reason="large clock outputs use unnamed files on POSIX")
def test_large_clock_output_owns_unnamed_file_after_handle_closes(tmp_path):
    before = set(tmp_path.iterdir())
    output = _clock_output_matrix((3, 2), tmp_path)
    output[:] = [[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]]
    assert isinstance(output.base, mmap.mmap)
    np.testing.assert_allclose(output[:, 0], [1.0, 2.0, 4.0])
    assert set(tmp_path.iterdir()) == before


def _cache() -> SharedDataCache:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "symbol": ["AAA", "BBB"] * len(dates),
            "O": 100.0,
            "H": 101.0,
            "L": 99.0,
            "C": 100.0,
            "V": 1_000.0,
        }
    ).set_index(["date", "symbol"])
    return SharedDataCache.from_df(frame)


def test_prepare_expressions_no_work_fast_path_is_immutable_and_empty() -> None:
    strategy = SimpleNamespace(entry_setup="C > 0")
    prepared = prepare_expressions(
        [strategy],
        {"trend": "C > MA(C, 2)"},
        _cache(),
        options={"timeframe": "1d", "market": "equity"},
    )

    assert prepared.strategies == (strategy,)
    assert dict(prepared.library) == {"trend": "C > MA(C, 2)"}
    assert dict(prepared.generated_matrices) == {}
    assert prepared.diagnostics == ()
    assert prepared.resource_statistics.generated_matrix_count == 0
    assert prepared.resource_statistics.generated_matrix_bytes == 0
    assert prepared.resource_statistics.prepared_request_count == 0
    assert prepared.strategy_clock_plan is None

    with pytest.raises(TypeError):
        prepared.library["other"] = "C"
    with pytest.raises(TypeError):
        prepared.generated_matrices["other"] = np.ones((4, 2))


def test_prepare_expressions_routes_mtf_once_with_read_only_diagnostics() -> None:
    strategy = SimpleNamespace(
        entry_setup="daily(C, 1) > 0",
        exit_rule="daily(C, 1) > 0",
    )

    first = prepare_expressions(
        [strategy],
        {"daily_close": "daily(C, 1)"},
        _cache(),
        options={"timeframe": "1d", "market": "equity"},
    )
    second = prepare_expressions(
        [strategy],
        {"daily_close": "daily(C, 1)"},
        _cache(),
        options={"timeframe": "1d", "market": "equity"},
    )

    assert len(first.generated_matrices) == 1
    generated_name, matrix = next(iter(first.generated_matrices.items()))
    assert generated_name.startswith("__tf_1d_")
    assert matrix.shape == (4, 2)
    assert matrix.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        matrix[0, 0] = 1.0

    rewritten = first.strategies[0]
    assert generated_name in rewritten.entry_setup
    assert generated_name in rewritten.exit_rule
    assert generated_name in first.library["daily_close"]
    assert first.resource_statistics.prepared_request_count == 1
    assert first.resource_statistics.generated_matrix_count == 1
    assert first.resource_statistics.generated_matrix_bytes == matrix.nbytes
    assert first.diagnostics == second.diagnostics


def test_preparable_fields_come_from_field_contract_with_explicit_exclusions() -> None:
    fields = get_preparable_expression_fields()

    assert fields == (
        "entry_setup",
        "daily_setup",
        "exit_rule",
        "setup_score",
        "category",
        "setup_skip",
        "entry_limit",
        "entry_stop",
        "exit_limit",
        "exit_stop",
        "limit_extra",
        "quantity_expr",
        "qty_round",
        "price_round",
        "slippage",
        "open_slip",
        "close_slip",
        "limit_slip",
        "stop_slip",
        "max_setups",
        "commission",
        "futures_margin",
        "reduce",
        "roll_cost",
        "entry_score",
        "strategy_score",
        "qty_final",
        "entry_skip",
        "exit_qty",
        "exit_stop_qty",
        "exit_limit_qty",
        "entry_trade_value",
        "exit_trade_value",
    )
    assert set(fields).issubset(FIELD_CONTRACTS)


def _extern_cache() -> SimpleNamespace:
    nan = np.nan
    close = np.array([[10.0, 100.0], [11.0, nan], [12.0, 102.0], [13.0, 103.0]])
    return SimpleNamespace(
        O=close.copy(),
        H=close.copy(),
        L=close.copy(),
        C=close,
        V=np.ones_like(close),
        symbols=["LOCAL", "SPY"],
        all_dates=np.array(
            ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"],
            dtype="datetime64[D]",
        ),
        extra_matrices={},
    )


def test_parser_normalizes_dollar_symbol_to_static_symbol_ast() -> None:
    ast = parse_expression("Extern($SPY, C > C[1])")
    assert ast == FuncCall("extern", (String("SPY"), parse_expression("C > C[1]")))


def test_extern_is_deduplicated_and_missing_foreign_date_stays_nan() -> None:
    strategy = SimpleNamespace(
        name="demo",
        entry_setup="Extern($SPY, C > C[1])",
        setup_score='Extern("SPY", C > C[1])',
        entry_limit="Extern(SPY, C)",
    )
    prepared = prepare_expressions(
        [strategy], {}, _extern_cache(), options={"timeframe": "1d"}
    )

    assert prepared.resource_statistics.prepared_request_count == 2
    assert prepared.resource_statistics.generated_matrix_count == 2
    setup_name = prepared.strategies[0].entry_setup
    assert setup_name == prepared.strategies[0].setup_score
    setup = prepared.generated_matrices[setup_name]
    price = prepared.generated_matrices[prepared.strategies[0].entry_limit]
    assert setup.shape == (4, 2) and setup.flags.writeable is False
    assert np.shares_memory(setup[:, 0], setup[:, 1])
    np.testing.assert_allclose(
        # B4: row 2 compares with SPY's last real bar (row 0); the row without a bar stays missing
        setup[:, 0], [np.nan, np.nan, True, True], equal_nan=True
    )
    np.testing.assert_allclose(
        price[:, 0], [100.0, np.nan, 102.0, 103.0], equal_nan=True
    )
    assert any(
        "missing_dates=1" in diagnostic.message for diagnostic in prepared.diagnostics
    )


def test_extern_library_alias_and_direct_expression_deduplicate() -> None:
    strategy = SimpleNamespace(
        name="demo",
        entry_setup="Extern($SPY, foreign_trend)",
        setup_score="Extern($SPY, C > C[1])",
    )
    prepared = prepare_expressions(
        [strategy],
        {"foreign_trend": "C > C[1]"},
        _extern_cache(),
        options={"timeframe": "1d"},
    )
    assert prepared.resource_statistics.prepared_request_count == 1
    assert prepared.strategies[0].entry_setup == prepared.strategies[0].setup_score


def test_extern_uses_normal_indicator_lowering_and_computation() -> None:
    strategy = SimpleNamespace(
        name="indicator",
        entry_setup="Extern($SPY, MA(C, 2))",
        setup_score="Extern($SPY, ma_2)",
    )
    prepared = prepare_expressions([strategy], {}, _extern_cache(), options={"timeframe": "1d"})
    assert prepared.resource_statistics.prepared_request_count == 1
    matrix = prepared.generated_matrices[prepared.strategies[0].entry_setup]
    np.testing.assert_allclose(matrix[:, 0], [100.0, np.nan, 102.0, 102.5], equal_nan=True)


def test_extern_supports_generic_rolling_sum_of_a_pure_expression() -> None:
    strategy = SimpleNamespace(
        name="rolling-sum",
        entry_setup="Extern($SPY, Sum(abs(C - C[1]), lookback)) > threshold",
    )
    prepared = prepare_expressions(
        [strategy],
        {"lookback": 2, "threshold": 0.0},
        _extern_cache(),
        options={"timeframe": "1d"},
    )

    matrix = next(iter(prepared.generated_matrices.values()))
    # B4: the change into row 2 is measured from SPY's last real bar
    np.testing.assert_allclose(matrix[:, 0], [np.nan, np.nan, 2.0, 3.0], equal_nan=True)


def test_extern_field_coverage_is_derived_from_canonical_registry() -> None:
    expression = "Extern($SPY, C)"
    values = {field: expression for field in get_preparable_expression_fields()}
    strategy = SimpleNamespace(
        name="all-fields",
        _selector_contract={
            "universe": expression,
            "eligible": expression,
            "score": expression,
        },
        **values,
    )
    prepared = prepare_expressions(
        [strategy], {}, _extern_cache(), options={"timeframe": "1d"}
    )
    rewritten = prepared.strategies[0]
    # EntrySkip and StrategyScore keep base-clock runtime evaluation when they
    # read no clock binding, so their static Extern uses the ordinary Extern path.
    runtime_fields = {"daily_setup", "entry_skip", "strategy_score"}
    names = {getattr(rewritten, field) for field in get_preparable_expression_fields() if field not in runtime_fields}
    names.update(rewritten._selector_contract.values())
    assert len(names) == 1
    assert rewritten.daily_setup == next(iter(names)) + "_prior_session"
    assert rewritten.entry_skip == rewritten.strategy_score
    assert rewritten.entry_skip.startswith("__extern_")
    np.testing.assert_array_equal(
        prepared.generated_matrices[rewritten.entry_skip],
        prepared.generated_matrices[next(iter(names))],
    )
    assert prepared.resource_statistics.prepared_request_count == 2


def test_regime_throttle_recipe_prepares_before_core_compilation() -> None:
    strategy = AdvancedStrategy(
        name="regime-throttle",
        side="long",
        entry_setup="C > 0",
        exit_rule="False",
        setup_score="1",
        setup_skip="Extern(SPY, C < MA(C, 200))",
        quantity_expr="0.10 * (1 - 0.5 * Extern(SPY, C < MA(C, 200)))",
        qty_type="percent",
        quantity=0.10,
        max_positions=1,
    )
    cache = _extern_cache()

    prepared = prepare_expressions(
        [strategy], {}, cache, options={"timeframe": "1d"}
    )
    rewritten = prepared.strategies[0]
    assert "Extern" not in rewritten.setup_skip
    assert "Extern" not in rewritten.quantity_expr

    matrices = {
        name: getattr(cache, name) for name in ("O", "H", "L", "C", "V")
    }
    matrices["is_in_universe"] = np.isfinite(cache.C)
    matrices.update(prepared.generated_matrices)
    compiled = compile_portfolio(
        [rewritten],
        matrices,
        options={},
        initial_capital=10_000.0,
    )

    assert len(compiled.strategies) == 1


def test_expression_validator_accepts_all_static_symbol_spellings() -> None:
    validator = ExpressionValidator(field_name="entry_setup")
    for expression in (
        "Extern($SPY, C > C[1])",
        'Extern("BRK-B", C > C[1])',
        "Extern(SPY, C > C[1])",
    ):
        result = validator.validate(expression)
        assert result.valid, result.errors
        assert not any(
            "Unknown identifier" in warning.message for warning in result.warnings
        )
    live_result = ExpressionValidator(
        field_name="entry_setup", live_safe=True
    ).validate("Extern($SPY, C > C[1])")
    assert not live_result.valid
    assert any("research-only" in error.message for error in live_result.errors)


def test_extern_matched_calendar_arithmetic_matches_existing_row_oracle() -> None:
    cache = _extern_cache()
    cache.C[1, 1] = 101.0
    strategy = SimpleNamespace(name="oracle", entry_setup="Extern(SPY, C - C[1])")
    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    actual = prepared.generated_matrices[prepared.strategies[0].entry_setup][:, 0]

    ast = parse_expression("Extern(SPY, C - C[1])")
    all_data = {name: getattr(cache, name) for name in ("O", "H", "L", "C", "V")}
    expected = []
    for bar in range(4):
        row = {name: matrix[bar] for name, matrix in all_data.items()}
        context = RowContext(data=row, bar=bar, all_data=all_data, symbols=cache.symbols)
        expected.append(np.asarray(eval_row(ast, context))[0])
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_missing_foreign_order_price_cannot_create_a_fill() -> None:
    rows = [
        ("2026-01-02", "LOCAL", 10.0),
        ("2026-01-02", "SPY", 100.0),
        ("2026-01-05", "LOCAL", 11.0),
        # SPY deliberately has no 2026-01-05 row.
        ("2026-01-06", "LOCAL", 12.0),
        ("2026-01-06", "SPY", 102.0),
    ]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "C"])
    for column in ("O", "H", "L"):
        frame[column] = frame["C"]
    frame["V"] = 1_000.0
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index(["date", "symbol"])[["O", "H", "L", "C", "V"]]
    strategy = AdvancedStrategy(
        name="missing-price",
        side="long",
        symbols=["LOCAL"],
        entry_setup="C == 11",
        entry_limit="Extern($SPY, C)",
        exit_rule="false",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    result = run_backtest(
        strategy,
        frame,
        options={"liquidate_on_end": True},
    )
    assert result["trades"] == []


@pytest.mark.parametrize(
    "expr, reason",
    [
        ("Extern($MISSING, C)", "MISSING is not in the data, which holds "),
        ("Extern($SPY, Extern($LOCAL, C))", "nested Extern"),
        ("Extern($SPY, #rank(C))", "cross-sectional"),
        ("Extern($SPY, fill_price)", "runtime/state identifier"),
        ("Extern($SPY, Daily(C))", "timeframe special form"),
        ("Extern(@shorts, C)", "strategy reference"),
    ],
)
def test_extern_forbidden_forms_fail_during_preparation(expr: str, reason: str) -> None:
    strategy = SimpleNamespace(name="demo", entry_setup=expr)
    with pytest.raises(ValueError, match=reason):
        prepare_expressions(
            [strategy], {}, _extern_cache(), options={"timeframe": "1d"}
        )


@pytest.mark.parametrize("expression", [
    "C > 0", "C > 0 and V > 0", "not C", "(C > 0)[1]",
    "True", "False", "0", "-3", "16777216", "If(C > 0, 3, 0)",
])
def test_clock_storage_narrows_only_proven_boolean_or_small_integer_expressions(expression):
    from photontest.engine.expression_preparation import _clock_storage_dtype

    assert _clock_storage_dtype(parse_expression(expression)) == np.float32


@pytest.mark.parametrize("expression", [
    "C", "1.5", "16777217", "C + 1", "Round(C)", "#Rank(C)",
    "If(C > 0, C, 0)", "MA(C > 0, 2)",
])
def test_clock_storage_keeps_unknown_numeric_expressions_wide(expression):
    from photontest.engine.expression_preparation import _clock_storage_dtype

    assert _clock_storage_dtype(parse_expression(expression)) == np.float64
