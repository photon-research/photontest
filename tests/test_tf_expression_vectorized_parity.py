"""Producer-clock matrix evaluation must match the existing row semantics."""

import numpy as np
import pandas as pd
import pytest

from photontest.engine import library
from photontest import expr_eval
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import evaluate_tf_expressions
from photontest.shared_cache import SharedDataCache


def test_prebuilt_producer_cache_keeps_expression_extras_separate():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    panel = pd.DataFrame(
        {"O": [10.0, 11.0, 12.0, 13.0], "H": [11.0, 12.0, 13.0, 14.0],
         "L": [9.0, 10.0, 11.0, 12.0], "C": [10.0, 11.0, 12.0, 13.0],
         "V": [100.0] * 4},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
    )
    base = SharedDataCache.from_df(panel, dtype="float64")
    expression = {"value": parse_expression("C + Extra")}
    for extra in (np.arange(4.0)[:, None], np.arange(4.0, 8.0)[:, None]):
        kwargs = {"dtype": "float64", "extra_matrices": {"Extra": extra}, "strict": True}
        expected = evaluate_tf_expressions(panel, expression, ["A"], **kwargs)
        reused = evaluate_tf_expressions(
            panel, expression, ["A"], prebuilt_cache=base, **kwargs
        )
        np.testing.assert_array_equal(reused["value"], expected["value"], strict=True)
    assert base.extra_matrices is None


def test_static_producer_expressions_match_row_path(monkeypatch):
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    rows = []
    for row, date in enumerate(dates):
        for symbol, base in (("A", 10.0), ("B", 10.0), ("C", 20.0)):
            if symbol == "C" and row < 2:
                continue
            close = base + row
            rows.append((date, symbol, close - 1, close + 1, close - 2, close, 100 + row))
    panel = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    expressions = {
        "rank": parse_expression("#rank(MA(V*C, 2))"),
        "breadth": parse_expression("#sum(if(C > O, 1, 0))"),
        "condition": parse_expression("if(BarNum > 2, C / O, nan)"),
        "lagged": parse_expression("C[1] + 1"),
        "lagged_condition": parse_expression("(C > O)[1]"),
    }
    symbols = ["C", "B", "A"]  # also exercise final column reordering
    original = library.eval_vectorized_static_ast
    attempted = []

    def observe(ast, *args, **kwargs):
        attempted.append(ast)
        return original(ast, *args, **kwargs)

    monkeypatch.setattr(library, "eval_vectorized_static_ast", observe)
    fast = evaluate_tf_expressions(
        panel, expressions, symbols, dtype="float64", strict=True, rank_mode="default"
    )
    # L5 vectorizes numeric offsets; boolean offsets retain the row boundary.
    assert len(attempted) == 4
    assert expressions["lagged"] in attempted
    assert expressions["lagged_condition"] not in attempted

    monkeypatch.setattr(library, "eval_vectorized_static_ast", lambda *args, **kwargs: None)
    row = evaluate_tf_expressions(
        panel, expressions, symbols, dtype="float64", strict=True, rank_mode="default"
    )
    for key in expressions:
        np.testing.assert_array_equal(fast[key], row[key], strict=True)


def test_producer_row_postprocess_materializes_derived_series_once(monkeypatch):
    data = {
        "C": np.asarray([[1.0], [2.0], [3.0], [4.0], [5.0]]),
        "V": np.full((5, 1), 10.0),
    }
    expression = parse_expression("MA(V*C, 2) + C[1]")
    calls = 0
    original = expr_eval._eval_expr_over_all_bars

    def count_materializations(expr, ctx):
        nonlocal calls
        calls += 1
        return original(expr, ctx)

    monkeypatch.setattr(expr_eval, "_eval_expr_over_all_bars", count_materializations)
    full_series_cache = {}
    result = np.asarray([
        expr_eval.eval_row(
            expression,
            expr_eval.RowContext(
                data={key: value[row] for key, value in data.items()},
                bar=row, all_data=data, dtype=np.dtype("float64"),
                full_series_cache=full_series_cache,
            ),
        )[0]
        for row in range(5)
    ])

    np.testing.assert_array_equal(result, [np.nan, 16.0, 27.0, 38.0, 49.0])
    assert calls == 1


def test_row_bound_cross_aggregate_does_not_reuse_full_series(monkeypatch):
    data = {"C": np.asarray([[1.0], [2.0], [3.0]])}
    expression = parse_expression("MA(#sum(C), 2)")
    calls = 0
    original = expr_eval._eval_expr_over_all_bars

    def count_materializations(expr, ctx):
        nonlocal calls
        calls += 1
        return original(expr, ctx)

    monkeypatch.setattr(expr_eval, "_eval_expr_over_all_bars", count_materializations)
    shared_cache = {}
    for row in range(3):
        expr_eval.eval_row(
            expression,
            expr_eval.RowContext(
                data={"C": data["C"][row]}, bar=row, all_data=data,
                dtype=np.dtype("float64"), full_series_cache=shared_cache,
                cross_agg_handler=lambda _func, _args, value=float(data["C"][row, 0]): np.asarray([value]),
            ),
        )

    assert calls == 3
    assert not shared_cache


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("RSI", "rsi_14"), ("volume_ratio", "V / ma_volume_20"), ("LOW_5", "lowest_5"), ("HIGH_20", "highest_20"),
     ("VolRank_50", "vol_rank_50"), ("bb_upper_20", "bbtop_20_2.0"), ("bb_middle_20", "bbmid_20_2.0"),
     ("bb_lower_20", "bbbot_20_2.0")],
)
def test_producer_indicator_alias_matches_its_family(alias, canonical):
    """A bare name collect_indicator_requests maps onto a family reads that family's matrix (the oracle was
    the SharedIndicatorCache default set; the names now come from the one indicator library)."""
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    close = np.arange(100.0, 160.0)
    panel = pd.DataFrame(
        {"O": close, "H": close + 1, "L": close - 1, "C": close,
         "V": np.arange(100.0, 160.0)},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
    )
    actual = evaluate_tf_expressions(panel, {"x": parse_expression(f"MA(C, 3) + {alias}")}, ["A"],
                                     dtype="float64", strict=True)["x"]
    expected = evaluate_tf_expressions(panel, {"x": parse_expression(f"MA(C, 3) + {canonical}")}, ["A"],
                                       dtype="float64", strict=True)["x"]

    assert np.isfinite(actual[-1, 0])
    np.testing.assert_array_equal(actual, expected)
