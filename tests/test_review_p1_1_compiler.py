"""Stack review 2026-11-03, batch P1-1: the compiler fails closed.

CMP-00 a mixed-case Extern(Lead) blocks its follower; an unknown name is an error.
CMP-01 PositionSum/OrderSum filter or symbol arguments raise where only a count exists.
CMP-02/03 an invalid StatsGroup value raises instead of removing every cap.
CMP-04 static cost formulas with Avg, Sqrt, clamp or nz run.
CMP-06 an invalid MaxSetups expression raises instead of removing the limit.
CMP-08/10 Extern never becomes a FlatExpr constant; its error names every allowed field.
CMP-11 matrix names that differ only by case and hold different arrays raise.
X-PERF-02 Avg() takes the vectorized path, with the per-bar loop's numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

import photontest as pt
import photontest.engine.compiler as compiler
from photontest.engine.compiler import (
    _assert_supported_extern_contract,
    build_matrix_index,
    compile_static,
    flatten_expr,
    normalize_compile_ast,
)
from photontest.engine.run import run_backtest
from photontest.expr_parser import parse_expression
from tests.engine_fixtures import make_ohlcv

DF = make_ohlcv(n_bars=80, symbols=("AAA", "BBB", "CCC"), seed=7)


def _st(name: str, entry: str = "C > O", exit_rule: str = "bars_held >= 2", **kw):
    return pt.AdvancedStrategy(name=name, side="long", entry_setup=entry, exit_rule=exit_rule,
                               max_positions=3, qty_type="shares", quantity=1, **kw)


def test_mixed_case_extern_blocks_follower() -> None:
    results = run_backtest([_st("Lead"), _st("follow", "Extern(Lead) & C > 0")], DF, options={})
    assert [len(r["trades"]) for r in results] == [69, 0, 69]


def test_unknown_extern_name_is_compile_error() -> None:
    with pytest.raises(ValueError, match="nobody"):
        run_backtest([_st("lead"), _st("follow", "Extern(Nobody) & C > 0")], DF, options={})


def test_positionsum_filter_in_exit_reads_the_book() -> None:
    # A value / filter PositionSum or OrderSum in an ExitRule reads the book at the formula bar's close
    # (strategy_numbers.reads_book); it no longer collapses or raises.
    run_backtest(_st("a", exit_rule="PositionSum(side < 0, symbol) > 0 or bars_held >= 50"), DF, options={})
    run_backtest(_st("a", exit_rule="OrderSum(side < 0) > 0 or bars_held >= 50"), DF, options={})
    bare = run_backtest(_st("a", exit_rule="PositionSum() > 0 or bars_held >= 50"), DF, options={})
    count = run_backtest(_st("a", exit_rule="PosCount > 0 or bars_held >= 50"), DF, options={})
    assert len(bare["trades"]) == len(count["trades"])


def _grouped(groups: dict):
    return run_backtest([_st("a", "C > 0", "bars_held >= 3"), _st("b", "C > 0", "bars_held >= 3")], DF,
                        options={"stats_groups": groups, "selector_mode": "realtest", "allocator_mode": "realtest"})


def test_bad_statsgroup_value_raises() -> None:
    with pytest.raises(ValueError, match="min_net_exposure"):
        _grouped({"g": {"strategies": ["a", "b"], "max_positions": 1,
                        "min_net_exposure": 0.5, "max_net_exposure": 0.2}})


# A text MaxPositions is a formula since 2026-11-17 (FORMULA_GROUP_CAPS); a misspelled name fails when it is read.
@pytest.mark.parametrize("cap, value", [("max_positions", -1),
                                        ("max_same_symbol", "two"), ("max_same_symbol", 1.5)])
def test_non_numeric_cap_raises(cap, value) -> None:
    with pytest.raises(ValueError, match=f"'g'.*{cap}"):
        _grouped({"g": {"strategies": ["a", "b"], cap: value}})


@pytest.mark.parametrize("expression", ["Foo + 1", "PosCnt + 1"])
def test_invalid_max_setups_raises(expression) -> None:
    with pytest.raises(ValueError, match="max_setups"):
        run_backtest(_st("a", "C > 0", "bars_held >= 3", max_setups=expression), DF, options={})


@pytest.mark.parametrize("formula, equivalent", [
    # The formulas read the completed bar ([1]): a next-open fill cannot read its own bar's close (P7-L M1).
    ("0.01 * Sqrt(C[1])", "0.01 * pow(C[1], 0.5)"),
    ("clamp(C[1] * 0.001, 0.01, 0.05)", "rt_min(rt_max(C[1] * 0.001, 0.01), 0.05)"),
    ("nz(C[1], 0) * 0.0001", "0.0001 * C[1]"),
    ("0.001 * Avg(C, 20)[1]", None),
])
def test_static_slippage_with_avg_runs(formula, equivalent) -> None:
    def run(slippage):
        strategy = _st("s", exit_rule="bars_held >= 1", **({} if slippage is None else {"slippage": slippage}))
        return run_backtest(strategy, DF, options={})

    result = run(formula)
    assert len(result["trades"]) > 0
    if equivalent is None:
        assert result["final_equity"] < run(None)["final_equity"]
    else:
        assert result["final_equity"] == pytest.approx(run(equivalent)["final_equity"], rel=1e-12)


def test_case_colliding_matrix_names_raise() -> None:
    a, b = np.zeros((2, 2)), np.ones((2, 2))
    for matrices in ({"MyData": a, "MYDATA": b}, {"MyData": a, "mydata": b}):
        index = build_matrix_index(matrices)
        with pytest.raises(ValueError, match="ambiguous"):
            flatten_expr(parse_expression("MyData > 0"), index)
        with pytest.raises(ValueError, match="ambiguous"):
            flatten_expr(parse_expression("MyData[1] > 0"), index)
    flatten_expr(parse_expression("C > 0"), build_matrix_index({"C": a, "MyData": a, "MYDATA": b}))
    assert build_matrix_index({"CanTrade": a, "cantrade": a})["cantrade"] == 1


def test_extern_never_flattens_to_a_constant() -> None:
    with pytest.raises(ValueError, match="Extern"):
        flatten_expr(parse_expression("Extern(lead) > 0"), {})


def test_extern_error_lists_every_allowed_field() -> None:
    with pytest.raises(ValueError) as error:
        _assert_supported_extern_contract(parse_expression("Extern(lead)"), "slippage")
    for field in ("max_setups", "futures_margin", "roll_cost", "exit_rule", "exit_limit", "exit_stop"):
        assert field in str(error.value)


def test_python_api_avg_uses_vector_path(monkeypatch) -> None:
    rng = np.random.default_rng(1)
    close = 100 + rng.standard_normal((300, 4)).cumsum(0)
    close[:7, 1] = np.nan  # late listing
    close[150:153, 2] = np.nan  # gap
    matrices = {"C": close, "O": close, "H": close, "L": close, "V": np.ones_like(close)}
    ast = normalize_compile_ast(parse_expression("Avg(C, 20)"))
    per_bar = compile_static(ast, matrices)

    def no_loop(*args, **kwargs):
        raise AssertionError("per-bar loop used")

    monkeypatch.setattr(compiler, "eval_row", no_loop)
    np.testing.assert_allclose(compile_static(ast, matrices), per_bar, rtol=1e-12, equal_nan=True)


def test_static_formula_falls_back_only_when_the_vector_path_refuses(monkeypatch) -> None:
    import photontest.engine.library as library
    from photontest.expr_eval import ExpressionError

    matrices = {"C": np.arange(12.0).reshape(6, 2)}
    ast = parse_expression("C * 2")

    def refuses(*args, **kwargs):
        raise ExpressionError("shape not vectorizable")

    monkeypatch.setattr(library, "eval_vectorized_static_ast", refuses)
    np.testing.assert_array_equal(compile_static(ast, matrices), matrices["C"] * 2)

    def broken(*args, **kwargs):
        raise KeyError("bug in the vector path")

    monkeypatch.setattr(library, "eval_vectorized_static_ast", broken)
    with pytest.raises(KeyError, match="bug in the vector path"):
        compile_static(ast, matrices)
