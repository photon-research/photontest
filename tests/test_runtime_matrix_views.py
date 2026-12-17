import numpy as np
import numpy.testing as npt
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import (
    _sorted_2d_matrix_names,
    build_matrix_index,
    classify_setup_skip_eval_mode,
    compile_expression,
    compile_portfolio,
)
from photontest.engine.driver import _build_matrix_stack, _required_matrix_ids
from photontest.engine.exits import eval_flatexpr_batch_symbols, eval_flatexpr_scalar
from photontest.engine.types import SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT


def _eval_scalar(flat, matrix_stack, *, bar, symbol, formula_bar=-1, bars_held=0):
    return eval_flatexpr_scalar(
        flat.node_ops,
        flat.node_values,
        flat.node_children,
        flat.node_matrix_ids,
        bar,
        symbol,
        bars_held,
        np.nan,
        matrix_stack,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        10_000.0,
        10_000.0,
        0.0,
        formula_bar=formula_bar,
    )


def _eval_batch(flat, matrix_stack, *, bar, symbols, formula_bar=-1, bars_held=0):
    return eval_flatexpr_batch_symbols(
        flat.node_ops,
        flat.node_values,
        flat.node_children,
        flat.node_matrix_ids,
        bar,
        symbols,
        bars_held,
        np.nan,
        matrix_stack,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        10_000.0,
        10_000.0,
        0.0,
        formula_bar=formula_bar,
    )


def test_matrix_stack_uses_read_only_views_and_preserves_sources():
    base = np.arange(48.0).reshape(4, 12)
    broadcast_source = np.arange(4.0)[:, None]
    matrices = {
        "bool": np.asarray(base[:, :6] % 2 == 0, dtype=np.bool_),
        "c": np.array(base[:, :6], dtype=np.float64, order="C"),
        "f": np.array(base[:, :6], dtype=np.float64, order="F"),
        "float32": np.asarray(base[:, :6], dtype=np.float32),
        "int": np.asarray(base[:, :6], dtype=np.int32),
        "readonly": np.array(base[:, :6], dtype=np.float64),
        "strided": base[:, ::2],
        "broadcast": np.broadcast_to(broadcast_source, (4, 6)),
    }
    matrices["readonly"].flags.writeable = False
    before = {name: value.copy() for name, value in matrices.items()}
    before_writeable = {name: value.flags.writeable for name, value in matrices.items()}

    names, matrix_stack, _ = _build_matrix_stack(matrices)

    assert names == sorted(matrices)
    for matrix_id, name in enumerate(names):
        source = matrices[name]
        view = matrix_stack[matrix_id]
        assert view.dtype == np.float64
        assert not view.flags.writeable
        npt.assert_array_equal(view, source)
        npt.assert_array_equal(source, before[name])
        assert source.flags.writeable is before_writeable[name]
        if source.dtype == np.float64:
            assert np.shares_memory(view, source)
        else:
            assert not np.shares_memory(view, source)


def test_matrix_stack_materializes_only_required_global_slots():
    matrices = {
        "A_float32_unused": np.ones((3, 2), dtype=np.float32),
        "B_float64_used": np.arange(6.0).reshape(3, 2),
        "C_int_used": np.arange(6, dtype=np.int32).reshape(3, 2),
        "D_bool_unused": np.ones((3, 2), dtype=np.bool_),
    }
    index = build_matrix_index(matrices)

    names, matrix_stack, _ = _build_matrix_stack(
        matrices,
        {index["B_float64_used"], index["C_int_used"]},
    )

    assert names == [
        "A_float32_unused",
        "B_float64_used",
        "C_int_used",
        "D_bool_unused",
    ]
    assert matrix_stack[index["A_float32_unused"]].shape == (0, 0)
    assert matrix_stack[index["D_bool_unused"]].shape == (0, 0)
    assert (
        matrix_stack[index["A_float32_unused"]].ctypes.data
        == matrix_stack[index["D_bool_unused"]].ctypes.data
    )
    assert np.shares_memory(
        matrix_stack[index["B_float64_used"]], matrices["B_float64_used"]
    )
    npt.assert_array_equal(
        matrix_stack[index["C_int_used"]], matrices["C_int_used"]
    )
    assert matrix_stack[index["C_int_used"]].dtype == np.float64


def test_matrix_stack_preserves_same_shape_validation_when_slots_are_unused():
    matrices = {
        "A": np.ones((3, 2), dtype=np.float64),
        "B": np.ones((2, 2), dtype=np.float64),
    }

    with pytest.raises(ValueError, match="all input arrays must have the same shape"):
        _build_matrix_stack(matrices, {0})


def test_typed_views_match_dense_stack_for_scalar_batch_offsets_and_nan():
    matrices = {
        "C": np.asarray(
            [[1.0, 2.0], [3.0, 4.0], [5.0, np.nan]], dtype=np.float64
        ),
    }
    compiled = compile_expression(
        "C + C[1] + BarsHeld",
        runtime_vars={"barsheld"},
        matrices=matrices,
    )
    assert compiled.ast is not None
    names, matrix_views, _ = _build_matrix_stack(matrices)
    dense_stack = np.stack(
        [np.asarray(matrices[name], dtype=np.float64) for name in names], axis=0
    )

    for formula_bar in (-1, 1, 2):
        dense_batch = _eval_batch(
            compiled.ast,
            dense_stack,
            bar=2,
            symbols=2,
            formula_bar=formula_bar,
            bars_held=7,
        )
        view_batch = _eval_batch(
            compiled.ast,
            matrix_views,
            bar=2,
            symbols=2,
            formula_bar=formula_bar,
            bars_held=7,
        )
        npt.assert_array_equal(view_batch, dense_batch)
        for symbol in range(2):
            dense_scalar = _eval_scalar(
                compiled.ast,
                dense_stack,
                bar=2,
                symbol=symbol,
                formula_bar=formula_bar,
                bars_held=7,
            )
            view_scalar = _eval_scalar(
                compiled.ast,
                matrix_views,
                bar=2,
                symbol=symbol,
                formula_bar=formula_bar,
                bars_held=7,
            )
            npt.assert_equal(view_scalar, dense_scalar)

    assert np.isnan(
        _eval_scalar(compiled.ast, matrix_views, bar=0, symbol=0, bars_held=7)
    )


def test_empty_stack_supports_constant_and_runtime_only_expressions():
    compiled = compile_expression(
        "BarsHeld + 1",
        runtime_vars={"barsheld"},
        matrices={},
    )
    assert compiled.ast is not None
    names, matrix_views, _ = _build_matrix_stack({})

    assert names == []
    assert len(matrix_views) == 0
    assert _eval_scalar(
        compiled.ast, matrix_views, bar=0, symbol=0, bars_held=4
    ) == 5.0


def test_object_matrix_does_not_shift_compiler_classifier_or_runtime_ids():
    matrices = {
        "A_object": np.full((2, 2), "ignored", dtype=object),
        "B_numeric": np.asarray([[2.0, 2.0], [3.0, 3.0]]),
        "C_numeric": np.asarray([[10.0, 20.0], [30.0, 40.0]]),
    }
    index = build_matrix_index(matrices)
    compiled = compile_expression(
        "B_numeric + BarsHeld",
        runtime_vars={"barsheld"},
        matrices=matrices,
    )
    assert compiled.ast is not None
    names, matrix_views, _ = _build_matrix_stack(matrices)

    assert names == _sorted_2d_matrix_names(matrices) == ["B_numeric", "C_numeric"]
    assert index["B_numeric"] == 0
    assert classify_setup_skip_eval_mode(
        compiled.ast, matrices
    ) == SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT
    assert _eval_scalar(
        compiled.ast, matrix_views, bar=1, symbol=1, bars_held=4
    ) == 7.0


def test_required_matrix_ids_include_all_compiled_strategy_flatexpr_fields():
    matrices = {
        key: np.full((3, 2), value, dtype=np.float64)
        for key, value in {"O": 10, "H": 11, "L": 9, "C": 10, "V": 100}.items()
    }
    runtime_fields = (
        "max_setups_ast",
        "quantity_ast",
        "setup_skip_ast",
        "exit_limit_ast",
        "exit_stop_ast",
        "exit_rule_ast",
        "slippage_ast",
        "commission_ast",
        "entry_skip_ast",
        "exit_qty_ast",
        "exit_stop_qty_ast",
        "exit_limit_qty_ast",
        "strategy_score_ast",
        "entry_score_ast",
        "qty_final_ast",
    )
    for matrix_id, _ in enumerate(runtime_fields):
        matrices[f"runtime_{matrix_id:02d}"] = np.full(
            (3, 2), matrix_id, dtype=np.float64
        )
    strategy = AdvancedStrategy(
        name="runtime-matrix-id",
        side="long",
        entry_setup="true",
        setup_score="1",
        exit_rule="false",
        max_positions=1,
        qty_type="shares",
        quantity=1,
        qty_final="C + NetExp",
    )
    portfolio = compile_portfolio(
        [strategy], matrices, options={}, initial_capital=10_000.0
    )

    compiled_strategy = portfolio.strategies[0]
    matrix_index = build_matrix_index(matrices)
    expected_ids = set()
    for matrix_id, field_name in enumerate(runtime_fields):
        matrix_name = f"runtime_{matrix_id:02d}"
        flat = compile_expression(
            f"{matrix_name} + BarsHeld",
            runtime_vars={"barsheld"},
            matrices=matrices,
        ).ast
        assert flat is not None
        setattr(compiled_strategy, field_name, flat)
        expected_ids.add(matrix_index[matrix_name])

    assert _required_matrix_ids(portfolio.strategies) == expected_ids
