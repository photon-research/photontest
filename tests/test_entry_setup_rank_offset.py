"""A rank with an offset in an entry setup counts the symbol's own bars."""
import numpy as np

from photontest.engine.compiler import lower_indicator_calls
from photontest.expr_ast import FuncCall, Offset, walk
from photontest.expr_eval import BarContext, eval_scalar
from photontest.expr_parser import parse_expression
from photontest.normalize import normalize_expression


def test_missing_bars_are_skipped_and_a_missing_operand_ends_its_window():
    # Missing physical bars are skipped even if A is finite; an operand NaN on
    # a physical bar invalidates its whole three-bar window.
    a = np.array([10., 4., 99., 8., np.nan, 12., 2., 6.])
    close = np.ones_like(a)
    close[2] = np.nan
    ast = lower_indicator_calls(parse_expression(normalize_expression("PercentRankN(50, A, 3)[1]", source="realtest")))
    rank = next(node.expr for node in walk(ast) if isinstance(node, Offset) and isinstance(node.expr, FuncCall))
    values = [eval_scalar(rank, BarContext(data={}, data_arrays={"A": a, "C": close}, bar=t)) for t in range(len(a))]
    np.testing.assert_array_equal(values, [np.nan, np.nan, np.nan, 8., np.nan, np.nan, np.nan, 6.])
