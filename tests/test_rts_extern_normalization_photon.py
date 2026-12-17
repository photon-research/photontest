"""Imported RTS symbol literals retain their distinct numeric/static meanings."""
from __future__ import annotations

from photontest.normalize import normalize_expression
from photontest.expr_parser import parse_expression


def norm(expression):
    return normalize_expression(expression, source="realtest")


def test_strips_dollar_in_extern_symbol():
    assert parse_expression(norm("Extern($BTCUSDT, C > C[1])")) == parse_expression('Extern("BTCUSDT", C > C[1])')


def test_strips_dollar_in_symbol_comparison():
    assert norm("Symbol = $BTCUSDT") == "(__rts_symbol == __rts_symbol_literal_42544355534454)"


def test_strips_multiple_dollar_symbols():
    assert parse_expression(norm("Extern($BTCUSDT, C) + Extern($ETHUSDT, C)")) == parse_expression('Extern("BTCUSDT", C) + Extern("ETHUSDT", C)')


def test_no_dollar_is_unchanged():
    assert norm("above_average and C > 0") == "above_average and C > 0"


def test_dollar_normalization_is_idempotent():
    once = norm("Extern($BTCUSDT, C)")
    assert norm(once) == once
