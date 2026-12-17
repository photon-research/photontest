"""The flat-check shortcut must not treat missing cells as true (late review of CMP-05)."""
import numpy as np

from photontest.engine.compiler import _reduce_uniform_true_entry_or
from photontest.expr_ast import Number
from photontest.expr_parser import parse_expression

EXPR = "AllowOpposite or Extern(@shorts, Shares == 0)"


def test_all_true_alternative_removes_the_flat_check():
    out = _reduce_uniform_true_entry_or(parse_expression(EXPR), {"AllowOpposite": np.ones((3, 2))})
    assert isinstance(out, Number) and out.value == 1.0


def test_missing_or_mixed_alternative_keeps_the_flat_check():
    for values in (np.full((3, 2), np.nan), np.array([[1.0, np.nan], [1.0, 1.0], [1.0, 1.0]])):
        out = _reduce_uniform_true_entry_or(parse_expression(EXPR), {"AllowOpposite": values})
        assert not isinstance(out, Number)
