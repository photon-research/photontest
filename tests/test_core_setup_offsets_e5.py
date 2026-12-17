"""Entry-setup rank operands retain scalar semantics when lowered to core matrices."""
import functools

import numpy as np
import pytest

from photontest.engine.core.harness import run_parity
from photontest.normalize import normalize_expression
from tests.engine_corpus import SETUP_OFFSET_FAMILIES, setup_offset_case


@pytest.mark.parametrize('family', SETUP_OFFSET_FAMILIES)
@pytest.mark.parametrize('seed', range(11))
def test_entry_setup_rank_offset_selects_core_and_is_bit_identical(seed, family):
    report = run_parity(functools.partial(setup_offset_case, seed, family),
                        rewind_splits=2 if seed % 5 == 0 else 0)
    assert report.mismatch is None, report.mismatch


def test_entry_setup_rank_offset_preserves_float64_scalar_input():
    from photontest.engine.core.exprs import ExprTable, MODE_ENTRY_SETUP, OP_OFFSET, compile_expression
    from photontest.engine.compiler import lower_indicator_calls
    from photontest.expr_parser import parse_expression
    from photontest.expr_ast import Offset, FuncCall, walk
    from photontest.expr_eval import BarContext, eval_scalar

    a = np.array([[np.nan], [1.0000001], [1.0000002], [1.0000003], [np.inf], [2.]], np.float32)
    b = np.array([[0.], [0.00000001], [0.00000002], [0.00000003], [0.], [1.]], np.float32)
    ast = lower_indicator_calls(parse_expression(normalize_expression(
        'PercentRankN(50, A-B, 2)[1]', source='realtest')))
    table = ExprTable({'A': a, 'B': b, 'C': a}, len(a), 1, {}, {}, np.zeros((0, 1), bool), 1)
    code, _, _ = compile_expression(ast, table, MODE_ENTRY_SETUP)
    assert OP_OFFSET in code[::2]
    rank = next(node.expr for node in walk(ast) if isinstance(node, Offset)
                and isinstance(node.expr, FuncCall))
    arrays = {key: value[:, 0] for key, value in table.mats.items()}
    expected = [eval_scalar(rank, BarContext(data={key: float(value[t]) for key, value in arrays.items()},
        data_arrays=arrays, bar=t)) for t in range(len(a))]
    np.testing.assert_array_equal(table.vals[-1][:, 0], expected)


def test_gate_triage_entry_setup_rank_offset_uses_physical_bars():
    from photontest.engine.core.exprs import ExprTable, MODE_ENTRY_SETUP, OP_OFFSET, compile_expression
    from photontest.engine.compiler import lower_indicator_calls
    from photontest.expr_parser import parse_expression
    from photontest.expr_ast import Offset, FuncCall, walk
    from photontest.expr_eval import BarContext, eval_scalar

    # Missing physical bars are skipped even if A is finite; an operand NaN on
    # a physical bar invalidates its whole three-bar window.
    a = np.array([10., 4., 99., 8., np.nan, 12., 2., 6.])[:, None]
    close = np.ones_like(a)
    close[2] = np.nan
    ast = lower_indicator_calls(parse_expression(normalize_expression(
        'PercentRankN(50, A, 3)[1]', source='realtest')))
    table = ExprTable({'A': a, 'C': close},
                      len(a), 1, {}, {}, np.zeros((0, 1), bool), 1)
    code, _, _ = compile_expression(ast, table, MODE_ENTRY_SETUP)
    assert OP_OFFSET in code[::2]
    expected = [np.nan, np.nan, np.nan, 8., np.nan, np.nan, np.nan, 6.]
    np.testing.assert_array_equal(table.vals[-1][:, 0], expected)
    rank = next(node.expr for node in walk(ast) if isinstance(node, Offset)
                and isinstance(node.expr, FuncCall))
    arrays = {'A': a[:, 0], 'C': close[:, 0]}
    scalar = [eval_scalar(rank, BarContext(data={}, data_arrays=arrays, bar=t))
              for t in range(len(a))]
    np.testing.assert_array_equal(table.vals[-1][:, 0], scalar)
