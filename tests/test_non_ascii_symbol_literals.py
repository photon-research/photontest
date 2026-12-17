"""Q14: `$` symbol literals with non-ASCII names go through the quoted symbol-literal form.

Both normalization entry points (RealTest import and the shared expression syntax) must accept them.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.engine.expression_preparation import prepare_expressions
from photontest.expr_ast import FuncCall, String
from photontest.expr_parser import parse_expression
from photontest.normalize import normalize_expression
from photontest.realtest_normalize import normalize_expression_syntax
from photontest.shared_cache import SharedDataCache

CJK = "币安人生USDT"


def _rts(expression):
    return normalize_expression(expression, source="realtest")


@pytest.mark.parametrize("symbol", [CJK, "BTC币", "ÄPFEL"])
def test_realtest_entry_point_routes_non_ascii_symbol_to_literal(symbol):
    expected = parse_expression(f'Extern("{symbol}", C > C[1])')
    assert parse_expression(_rts(f"Extern(${symbol}, C > C[1])")) == expected
    assert _rts(f"Symbol = ${symbol}") == f"(__rts_symbol == __rts_symbol_literal_{symbol.encode().hex()})"


@pytest.mark.parametrize("symbol", [CJK, "BTC币", "ÄPFEL"])
def test_shared_entry_point_routes_non_ascii_symbol_to_quoted_literal(symbol):
    assert normalize_expression_syntax(f"Extern(${symbol}, C)") == f'Extern("{symbol}", C)'
    assert parse_expression(f"Extern(${symbol}, C)") == FuncCall("extern", (String(symbol), parse_expression("C")))


def test_ascii_symbol_literals_unchanged():
    assert normalize_expression_syntax("Extern($BTCUSDT, C)") == "Extern(BTCUSDT, C)"
    assert normalize_expression_syntax("Extern($1INCH, C)") == 'Extern("1INCH", C)'


def test_non_ascii_extern_prepares_foreign_series():
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    frame = pd.DataFrame({
        "date": np.repeat(dates, 2),
        "symbol": ["AAA", CJK] * 3,
        "C": [10.0, 1.0, 11.0, 2.0, 12.0, 3.0],
        "O": 1.0, "H": 20.0, "L": 0.5,
        "V": 1.0,
    }).set_index(["date", "symbol"])
    for text in (f"Extern(${CJK}, C)", _rts(f"Extern(${CJK}, C)")):
        strategy = SimpleNamespace(name="cjk", entry_limit=text)
        prepared = prepare_expressions([strategy], {}, SharedDataCache.from_df(frame), options={"timeframe": "1d"})
        matrix = prepared.generated_matrices[prepared.strategies[0].entry_limit]
        np.testing.assert_allclose(matrix[:, 0], [1.0, 2.0, 3.0])
