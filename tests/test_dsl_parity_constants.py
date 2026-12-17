"""Tests for shared expression-system constants.

These guard the low-level naming/schema invariants used by the parser,
expression evaluator, and library resolver. They are intentionally small and
direct so Step 1 regressions fail close to the source of the problem.
"""

from __future__ import annotations

from photontest import expr_constants
from photontest.engine import library
from photontest import expr_eval, expr_parser


def test_constants_not_duplicated():
    assert library._OHLCV_BASES is expr_constants.OHLCV_BASES
    assert library._SPECIAL_NAMES is expr_constants.SPECIAL_NAME_SET
    assert expr_eval._OHLCV_BASES is expr_constants.OHLCV_BASES
    assert expr_parser._OHLCV is expr_constants.OHLCV_MAP


def test_ohlcv_map_invariant():
    assert set(expr_constants.OHLCV_MAP.keys()) == {name.lower() for name in expr_constants.OHLCV_BASES}


def test_parser_normalizes_lowercase_ohlcv_names():
    assert expr_parser.normalize_name("c") == "C"
    assert expr_parser.normalize_name("v") == "V"


def test_topo_sort_still_ignores_special_names_as_dependencies():
    order, self_refs = library.topo_sort_library({
        "x": "if(true, C, nan)",
        "y": "x + 1",
    })
    assert order == ["x", "y"]
    assert self_refs == set()