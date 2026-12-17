from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import codes
from photontest.engine.compiler import compile_expression, compile_portfolio, flatten_expr, lower_indicator_calls
from photontest.engine.types import (
    SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT,
    SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT,
)
from photontest.expr_ast import FuncCall, Number, Offset, Variable, walk
from photontest.expr_parser import parse_expression
from photontest.expr_eval import ExpressionError


def _mats_c(d: int = 4, n: int = 2) -> dict[str, np.ndarray]:
    c = np.arange(d * n, dtype=np.float64).reshape(d, n) + 1.0
    o = c - 1.0
    return {"C": c, "O": o}


def test_static_expression_compiles_to_matrix():
    mats = _mats_c(d=3, n=2)
    ast = parse_expression("C > O")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "matrix"
    assert out.matrix is not None
    assert out.matrix.shape == (3, 2)
    assert out.matrix.dtype == bool
    assert out.matrix.all()


def test_static_categorical_metadata_comparison_compiles_to_matrix():
    mats = _mats_c(d=2, n=2)
    mats["sector"] = np.array(
        [["Technology", "Energy"], ["Energy", "Technology"]], dtype=object
    )

    out = compile_expression(
        parse_expression('?Sector == "Technology"'),
        runtime_vars={"bars_held", "fill_price"},
        matrices=mats,
    )

    assert out.kind == "matrix"
    np.testing.assert_array_equal(out.matrix, [[True, False], [False, True]])


def test_static_expression_preserves_constant_positive_offsets():
    mats = _mats_c(d=4, n=2)
    ast = parse_expression("C > C[1]")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "matrix"
    assert out.matrix is not None
    expected = np.array(  # the first bar compares with a missing C[1]: missing
        [
            [np.nan, np.nan],
            [True, True],
            [True, True],
            [True, True],
        ],
    )
    np.testing.assert_array_equal(out.matrix, expected)


def test_dynamic_expression_compiles_to_flatexpr():
    mats = _mats_c(d=3, n=2)
    ast = parse_expression("bars_held >= 3")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "ast"
    assert out.ast is not None
    assert out.ast.node_ops.dtype == np.int8
    assert codes.OP_RUNTIME_BARS_HELD in set(out.ast.node_ops.tolist())


def test_compile_expression_supports_scalar_helper_functions_in_matrix_mode():
    mats = _mats_c(d=3, n=2)
    mats["H"] = mats["C"] + 1.0

    cdf_comp = compile_expression(parse_expression("CDF(C - O)"), runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert cdf_comp.kind == "matrix"
    np.testing.assert_allclose(cdf_comp.matrix, np.full((3, 2), 0.84134475), rtol=1e-6, atol=1e-6)

    icdf_comp = compile_expression(parse_expression("ICDF(0.95)"), runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert icdf_comp.kind == "matrix"
    np.testing.assert_allclose(icdf_comp.matrix, np.full((3, 2), 1.64485363), rtol=1e-6, atol=1e-6)

    minn_comp = compile_expression(parse_expression("MinN(2, C, O, H)"), runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert minn_comp.kind == "matrix"
    np.testing.assert_allclose(minn_comp.matrix, mats["C"], rtol=1e-6, atol=1e-6)


def test_lower_indicator_calls_ma_rsi():
    ast = parse_expression("MA(C, 20) + RSI(14)")
    lowered = lower_indicator_calls(ast)
    assert not any(isinstance(n, FuncCall) for n in walk(lowered))
    names = [n.name for n in walk(lowered) if isinstance(n, Variable)]
    assert "ma_20" in names
    assert "rsi_14" in names


def test_lower_indicator_calls_normalizes_hhv_dynamic_alias_to_highest():
    ast = parse_expression("HHV(C, bars_held + 1)")
    lowered = lower_indicator_calls(ast)
    funcs = [n for n in walk(lowered) if isinstance(n, FuncCall)]
    assert len(funcs) == 1
    assert funcs[0].name == "highest"


def test_lower_indicator_calls_beta_base_pair():
    ast = parse_expression("Beta(C, O, 20)")
    lowered = lower_indicator_calls(ast)
    assert isinstance(lowered, Variable)
    assert lowered.name == "beta_C_O_20"


def test_lower_indicator_calls_spearman_base_pair():
    ast = parse_expression("Spearman(C, O, 20)")
    lowered = lower_indicator_calls(ast)
    assert isinstance(lowered, Variable)
    assert lowered.name == "spearman_C_O_20"


def test_lower_indicator_calls_skewness_base_series():
    ast = parse_expression("Skewness(C, 20)")
    lowered = lower_indicator_calls(ast)
    assert isinstance(lowered, Variable)
    assert lowered.name == "skewness_C_20"


def test_lower_indicator_calls_kurtosis_base_series():
    ast = parse_expression("Kurtosis(C, 20)")
    lowered = lower_indicator_calls(ast)
    assert isinstance(lowered, Variable)
    assert lowered.name == "kurtosis_C_20"


def test_lower_indicator_calls_sumsq_base_series():
    ast = parse_expression("SumSQ(C, 20)")
    lowered = lower_indicator_calls(ast)
    assert isinstance(lowered, Variable)
    assert lowered.name == "sumsq_C_20"


def test_lower_indicator_calls_rsquared_base_series():
    ast = parse_expression("RSquared(C, 20)")
    lowered = lower_indicator_calls(ast)
    assert isinstance(lowered, Variable)
    assert lowered.name == "rsquared_C_20"


def test_lower_indicator_calls_stderr_base_forms():
    ast_series = parse_expression("StdErr(C, 20)")
    lowered_series = lower_indicator_calls(ast_series)
    assert isinstance(lowered_series, Variable)
    assert lowered_series.name == "stderr_C_20"

    ast_pair = parse_expression("StdErr(C, O, 20)")
    lowered_pair = lower_indicator_calls(ast_pair)
    assert isinstance(lowered_pair, Variable)
    assert lowered_pair.name == "stderr_C_O_20"


def test_compile_expression_rewrites_clamp_to_supported_flatexpr_ops():
    mats = _mats_c(d=3, n=2)
    ast = parse_expression("clamp(bars_held, 1, 5)")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "ast"
    assert out.ast is not None


def test_compile_expression_rewrites_nz_to_supported_flatexpr_ops():
    mats = _mats_c(d=3, n=2)
    ast = parse_expression("nz(bars_held, 0)")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "ast"
    assert out.ast is not None


def test_compile_expression_supports_power_operator_in_flatexpr():
    mats = _mats_c(d=3, n=2)
    ast = parse_expression("bars_held ** 2")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "ast"
    assert out.ast is not None
    assert codes.OP_POW in set(out.ast.node_ops.tolist())


def test_compile_expression_supports_floor_division_operator_in_flatexpr():
    mats = _mats_c(d=3, n=2)
    ast = parse_expression("bars_held // 2")
    out = compile_expression(ast, runtime_vars={"bars_held", "fill_price"}, matrices=mats)
    assert out.kind == "ast"
    assert out.ast is not None
    assert codes.OP_FLOORDIV in set(out.ast.node_ops.tolist())


def test_compile_portfolio_shifts_entry_signals_when_use_prev_bar_for_entries_true():
    mats = {"C": np.ones((3, 1), dtype=np.float64)}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.5
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": True}, initial_capital=1000.0)
    sig = p.strategies[0].entry_signals
    assert sig.shape == (3, 1)
    assert sig.dtype == bool
    assert bool(sig[0, 0]) is False
    assert bool(sig[1, 0]) is True
    assert bool(sig[2, 0]) is True


def test_identical_static_exit_stops_share_compiled_matrix():
    mats = _mats_c(d=4, n=2)

    class _S:
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 10
        entry_setup = "O >= 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"
        exit_stop = "C * 0.9"
        entry_score = "-C"
        entry_time = "this_close"

        def __init__(self, name):
            self.name = name

    portfolio = compile_portfolio(
        [_S("first"), _S("second")], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1000.0,
    )
    first, second = portfolio.strategies
    assert first.exit_stop_matrix is second.exit_stop_matrix
    np.testing.assert_array_equal(first.exit_stop_matrix, mats["C"] * 0.9)
    np.testing.assert_array_equal(first.entry_score_matrix, -mats["C"])
    np.testing.assert_array_equal(second.entry_score_matrix, -mats["C"])


def test_compile_portfolio_expression_error_names_strategy_field_and_suggestion():
    mats = {"C": np.ones((3, 1), dtype=np.float64)}

    class _S:
        name = "MeanReversion"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.5
        entry_setup = "C > MAA(C, 3)"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"

    with pytest.raises(ExpressionError) as excinfo:
        compile_portfolio(
            [_S()], mats,
            options={},
            initial_capital=1_000.0,
        )

    message = str(excinfo.value)
    assert "MeanReversion" in message
    assert "entry_setup" in message
    assert "MA" in message


def test_compile_portfolio_resolves_omitted_entry_time_to_next_open_in_realtest_mode():
    mats = {"C": np.ones((3, 1), dtype=np.float64)}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.5
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        entry_time = None
        exit_rule = "bars_held >= 2"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest"},
        initial_capital=1000.0,
    )
    strat = p.strategies[0]
    assert strat.entry_time == "next_open"
    assert bool(strat.entry_signals[0, 0]) is False
    assert bool(strat.entry_signals[1, 0]) is True


def test_compile_portfolio_resolves_omitted_entry_time_to_intraday_for_price_orders_in_realtest_mode():
    mats = {
        "C": np.ones((3, 1), dtype=np.float64),
        "limit_px": np.full((3, 1), 10.0, dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = "limit_px"
        entry_stop = None
        entry_time = None
        exit_rule = "0"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest"},
        initial_capital=1000.0,
    )
    strat = p.strategies[0]
    assert strat.entry_time == "intraday"
    assert bool(strat.entry_signals[0, 0]) is False
    assert bool(strat.entry_signals[1, 0]) is True


def test_compile_portfolio_masks_rt_entry_stop_until_order_price_lookback_ready_when_opted_in():
    h = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]], dtype=np.float64)
    mats = {
        "C": np.ones((5, 1), dtype=np.float64),
        "H": h,
        "highest_H_3": h.copy(),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = "Highest(H,3)"
        entry_time = None
        exit_rule = "0"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest",
                 "entry_order_price_requires_full_lookback": True},
        initial_capital=1000.0,
    )

    prices = p.strategies[0].entry_stop[:, 0]
    assert np.isnan(prices[0])
    assert np.isnan(prices[1])
    assert np.isnan(prices[2])
    assert prices[3] == 12.0
    assert prices[4] == 13.0


@pytest.mark.parametrize("explicit", [True, False])
def test_compile_portfolio_rt_entry_order_full_lookback_gate_is_off_by_default(explicit):
    # 1h native control (wave_d/h1_mask_clock*): RealTest holds no entry price beyond its own value
    h = np.array([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64)
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
        "H": h,
        "highest_H_3": h.copy(),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = "Highest(H,3)"
        entry_time = None
        exit_rule = "0"

    p = compile_portfolio(
        [_S()],
        mats,
        options={
            "use_prev_bar_for_entries": False,
            "allocator_mode": "realtest",
            **({"entry_order_price_requires_full_lookback": False} if explicit else {}),
        },
        initial_capital=1000.0,
    )

    prices = p.strategies[0].entry_stop[:, 0]
    assert np.isnan(prices[0])
    assert prices[1] == 10.0
    assert prices[2] == 11.0


def test_compile_portfolio_keeps_constant_rt_entry_stop_prices_ungated():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
        "H": np.array([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = "10"
        entry_time = None
        exit_rule = "0"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest"},
        initial_capital=1000.0,
    )

    prices = p.strategies[0].entry_stop[:, 0]
    assert np.isnan(prices[0])
    assert prices[1] == 10.0
    assert prices[2] == 10.0


def test_compile_portfolio_keeps_omitted_entry_time_unresolved_in_fast_mode():
    mats = {"C": np.ones((2, 1), dtype=np.float64)}
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.5
        entry_setup = "O > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        entry_time = None
        exit_rule = "0"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "fast"},
        initial_capital=1000.0,
    )
    strat = p.strategies[0]
    assert strat.entry_time is None
    assert bool(strat.entry_signals[0, 0]) is True


def test_compile_portfolio_uses_fallback_ast_for_dynamic_highest_exit_fields():
    mats = {"C": np.ones((4, 1), dtype=np.float64), "H": np.ones((4, 1), dtype=np.float64), "L": np.ones((4, 1), dtype=np.float64)}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "C < HHV(C, bars_held + 1)"
        exit_limit = "Highest(H, bars_held + 1)"
        exit_stop = "Lowest(L, bars_held + 1)"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None
    assert strat.exit_limit_ast is None
    assert strat.exit_limit_fallback_ast is not None
    assert strat.exit_stop_ast is None
    assert strat.exit_stop_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_sincehigh_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
        "H": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "SinceHigh(H, bars_held + 1) >= 1"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_highestbars_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
        "H": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "HighestBars(H, bars_held + 1) >= 1"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_sincetrue_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "SinceTrue(C, bars_held + 1) >= 1"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_counttrue_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
        "cond": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "CountTrue(cond, bars_held + 1) >= 1"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_avg_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "C < Avg(C, bars_held + 1)"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_stddev_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "StdDev(C, bars_held + 1) > 0"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_uses_fallback_ast_for_dynamic_ref_exit_rule():
    mats = {
        "C": np.ones((4, 1), dtype=np.float64),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "Ref(C, bars_held) >= 0"

    p = compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
    strat = p.strategies[0]
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_flatten_expr_supports_offset_variable_literal_opcode():
    mats = _mats_c(d=4, n=1)
    ast = parse_expression("bars_held > 0 & C[1] > 0")
    m_index = {"C": 0, "O": 1}
    flat = flatten_expr(ast, m_index)
    assert codes.OP_LOOKUP_OFFSET in set(flat.node_ops.tolist())
    # offset should be stored in node_values
    idxs = np.where(flat.node_ops == codes.OP_LOOKUP_OFFSET)[0]
    assert len(idxs) == 1
    assert flat.node_values[int(idxs[0])] == pytest.approx(1.0, abs=1e-12)


def test_compile_portfolio_does_not_flip_setup_score_for_short_strategies():
    mats = {"C": np.ones((1, 2), dtype=np.float64), "score": np.asarray([[1.0, 2.0]], dtype=np.float64)}
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "score"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    scores = p.strategies[0].setup_scores
    assert scores.shape == (1, 2)
    # Ranking direction is user-controlled; don't auto-flip by side.
    assert float(scores[0, 0]) == pytest.approx(1.0)
    assert float(scores[0, 1]) == pytest.approx(2.0)


def test_compile_portfolio_strips_pure_canonical_opposite_gate_without_residual_ast_when_working_orders_disabled():
    mats = {
        "C": np.asarray([[1.0, 2.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 2), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "allow_opposite_same_sym == 0 and Combined(PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "exposure_mode": "weight", "entry_order_days": 0},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_matrix is None
    assert not portfolio.setup_skip_packed.any()


def test_compile_portfolio_keeps_exposure_cap_residual_after_opposite_gate_lowering_when_working_orders_disabled():
    mats = {
        "C": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 3), dtype=np.float64),
        "maxlongnetexposure": np.ones((1, 3), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "((allow_opposite_same_sym == 0 and Combined(PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))) or NetExp > maxlongnetexposure) or O > 2"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "exposure_mode": "weight", "selector_mode": "realtest", "entry_order_days": 0},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_eval_mode == 0
    assert strat.setup_skip_matrix is not None
    assert strat.setup_skip_matrix.shape == (1, 3)
    np.testing.assert_array_equal(strat.setup_skip_matrix, np.asarray([[False, True, True]], dtype=bool))


def test_compile_portfolio_strips_opposite_pending_gate_when_creation_time_allocator_covers_it():
    mats = {
        "C": np.asarray([[1.0, 2.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 2), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "allow_opposite_same_sym == 0 and Combined(PositionSum(side < 0, symbol) + PendingCount)"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={
            "use_prev_bar_for_entries": False,
            "exposure_mode": "weight",
            "entry_order_days": 1,
            "working_orders_mode": "creation_time",
        },
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_fallback_ast is None
    assert strat.setup_skip_ast is None


def test_compile_portfolio_strips_bare_opposite_pending_clause_after_creation_time_import_lowering():
    mats = {"C": np.asarray([[1.0, 2.0]], dtype=np.float64)}
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "Combined(PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={
            "use_prev_bar_for_entries": False,
            "exposure_mode": "weight",
            "entry_order_days": 1,
            "working_orders_mode": "creation_time",
        },
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_fallback_ast is None
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_matrix is None


def test_compile_portfolio_keeps_bare_opposite_pending_clause_when_opposites_are_allowed():
    mats = {"C": np.asarray([[1.0, 2.0]], dtype=np.float64)}
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "Combined(PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={
            "use_prev_bar_for_entries": False,
            "exposure_mode": "weight",
            "entry_order_days": 1,
            "working_orders_mode": "creation_time",
            "allow_opposite_same_sym": True,
        },
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None


def test_compile_portfolio_strips_pure_canonical_long_exposure_cap_without_residual_ast():
    mats = {
        "C": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "maxlongnetexposure": np.ones((1, 3), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "NetExp > maxlongnetexposure"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "exposure_mode": "weight", "selector_mode": "realtest"},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_matrix is None
    assert strat.setup_skip_eval_mode == 0
    assert strat.setup_skip_allocator_guards == ("maxlongnetexposure",)


def test_compile_portfolio_strips_pure_canonical_short_exposure_cap_without_residual_ast():
    mats = {
        "C": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "maxshortnetexposure": np.full((1, 3), 0.5, dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "NetExp < -maxshortnetexposure"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "exposure_mode": "weight", "selector_mode": "realtest"},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_matrix is None
    assert strat.setup_skip_eval_mode == 0
    assert strat.setup_skip_allocator_guards == ("maxshortnetexposure",)


def test_compile_portfolio_preserves_directional_exposure_cap_when_matrix_is_symbol_specific():
    mats = {
        "C": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "maxlongnetexposure": np.asarray([[0.5, 1.0, 1.5]], dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "NetExp > maxlongnetexposure"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "exposure_mode": "weight", "selector_mode": "realtest"},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is not None
    assert strat.setup_skip_eval_mode == SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT
    assert strat.setup_skip_allocator_guards == ()
    assert codes.OP_RUNTIME_NET_EXP in set(strat.setup_skip_ast.node_ops.tolist())


def test_compile_portfolio_preserves_canonical_ordersum_gate_when_working_orders_enabled():
    mats = {
        "C": np.asarray([[1.0, 2.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 2), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "allow_opposite_same_sym == 0 and Combined(OrderSum(side < 0, symbol))"
        entry_limit = "O"
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "entry_order_days": 1},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None
    assert any(
        isinstance(node, FuncCall) and node.name.lower() == "ordersum"
        for node in walk(strat.setup_skip_fallback_ast)
    )


def test_compile_portfolio_preserves_canonical_ordersum_gate_when_working_orders_use_default_days():
    mats = {
        "C": np.asarray([[1.0, 2.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 2), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "allow_opposite_same_sym == 0 and Combined(OrderSum(side < 0, symbol))"
        entry_limit = "O"
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None
    assert any(
        isinstance(node, FuncCall) and node.name.lower() == "ordersum"
        for node in walk(strat.setup_skip_fallback_ast)
    )


def test_compile_portfolio_preserves_noncanonical_positionsum_setupskip_usage():
    mats = {
        "C": np.asarray([[1.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 1), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "PositionSum(side < 0, symbol) > 1"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None
    assert strat.setup_skip_eval_mode == SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT


def test_compile_portfolio_preserves_general_positionsum_and_setupsum_entry_fields_as_fallback_asts():
    mats = {
        "C": np.asarray([[100.0, 101.0]], dtype=np.float64),
        "entry": np.asarray([[True, True]], dtype=bool),
        "is_in_universe": np.ones((1, 2), dtype=bool),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 2
        max_setups = "SetupSum(C > 100)"
        qty_type = "shares"
        quantity = 1.0
        quantity_expr = "1 + PositionSum(position_shares * (O > fill_price))"
        entry_setup = "entry"
        setup_score = "1"
        setup_skip = "PositionSum(position_shares * (O - fill_price)) > 0"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.max_setups_ast is None
    assert strat.max_setups_fallback_ast is not None
    assert strat.quantity_ast is None
    assert strat.quantity_fallback_ast is not None
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None
    assert strat.setup_skip_eval_mode == SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT


def test_compile_portfolio_preserves_tradestat_runtime_fields_as_fallback_asts():
    mats = {
        "C": np.asarray([[100.0, 101.0]], dtype=np.float64),
        "entry": np.asarray([[True, True]], dtype=bool),
        "is_in_universe": np.ones((1, 2), dtype=bool),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 2
        qty_type = "shares"
        quantity = 1.0
        quantity_expr = "1 + TradeStatSum(T.Profit, 1)"
        entry_setup = "entry"
        setup_score = "1"
        setup_skip = "TradeStatAvg(T.NetPct, 1) > 0"
        entry_limit = None
        entry_stop = None
        exit_rule = "TradeStatMax(T.Profit, 1, symbol) > 0"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    strat = portfolio.strategies[0]
    assert strat.quantity_ast is None
    assert strat.quantity_fallback_ast is not None
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None
    assert strat.exit_rule_ast is None
    assert strat.exit_rule_fallback_ast is not None


def test_compile_portfolio_rejects_invalid_max_setups_expression():
    # Review P1-1 (CMP-06): an invalid MaxSetups raises; it no longer removes the limit.
    mats = {"C": np.ones((2, 1), dtype=np.float64)}

    class _S:
        name = "bad_max_setups"
        side = "long"
        max_positions = 1
        max_setups = "bad("
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    with pytest.raises(ValueError, match="'bad_max_setups': invalid max_setups 'bad\\('"):
        compile_portfolio(
            [_S()],
            mats,
            options={"use_prev_bar_for_entries": False},
            initial_capital=1000.0,
        )


def test_compile_portfolio_strict_exceptions_raises_on_invalid_max_setups_expression():
    mats = {"C": np.ones((2, 1), dtype=np.float64)}

    class _S:
        name = "bad_max_setups"
        side = "long"
        max_positions = 1
        max_setups = "bad("
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    with pytest.raises(ValueError, match="invalid max_setups"):
        compile_portfolio(
            [_S()],
            mats,
            options={"use_prev_bar_for_entries": False, "strict_exceptions": True},
            initial_capital=1000.0,
        )


def test_compile_portfolio_reports_invalid_start_idx_option_with_structured_payload():
    mats = {"C": np.ones((2, 1), dtype=np.float64)}
    warnings: list[dict[str, object]] = []
    mats["O"] = mats["C"].copy()

    class _S:
        name = "bad_start"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "start_idx": "bad"},
        initial_capital=1000.0,
        warning_sink=warnings.append,
    )

    assert portfolio.start_idx == 0
    assert len(warnings) == 1
    warning = warnings[0]
    assert warning["stage"] == "compile"
    assert warning["handler"] == "start_idx_option"
    assert warning["expression"] == "start_idx"
    assert warning["fallback_action"] == "fallback_to_zero_start_idx"
    assert warning["exception_type"]


def test_compile_portfolio_reports_invalid_entry_order_days_option_with_structured_payload():
    mats = {
        "C": np.asarray([[1.0, 2.0]], dtype=np.float64),
        "allow_opposite_same_sym": np.zeros((1, 2), dtype=np.float64),
    }
    warnings: list[dict[str, object]] = []
    mats["O"] = mats["C"].copy()

    class _S:
        name = "bad_days"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "allow_opposite_same_sym == 0 and Combined(OrderSum(side < 0, symbol))"
        entry_limit = "O"
        entry_stop = None
        exit_rule = "false"

    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "entry_order_days": "bad"},
        initial_capital=1000.0,
        warning_sink=warnings.append,
    )

    strat = portfolio.strategies[0]
    assert strat.setup_skip_ast is None
    assert strat.setup_skip_fallback_ast is not None
    assert any(
        isinstance(node, FuncCall) and node.name.lower() == "ordersum"
        for node in walk(strat.setup_skip_fallback_ast)
    )
    assert len(warnings) == 1
    warning = warnings[0]
    assert warning["stage"] == "compile"
    assert warning["handler"] == "entry_order_days_option"
    assert warning["expression"] == "entry_order_days"
    assert warning["fallback_action"] == "fallback_to_default_entry_order_days"
    assert warning["exception_type"]


def test_compile_portfolio_strict_exceptions_raises_on_invalid_entry_order_days_option():
    mats = {"C": np.ones((2, 1), dtype=np.float64)}

    class _S:
        name = "bad_days"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = "C"
        entry_stop = None
        exit_rule = "0"

    with pytest.raises(RuntimeError, match="compile/entry_order_days_option failed"):
        compile_portfolio(
            [_S()],
            mats,
            options={"use_prev_bar_for_entries": False, "entry_order_days": "bad", "strict_exceptions": True},
            initial_capital=1000.0,
        )


def test_compile_portfolio_keeps_an_exposure_cap_guard_inside_an_and():
    # SSG-2: stripping the guard out of `X and guard` left `X`, so the entry was skipped
    # whenever X held (and the allocator blocked whenever the guard held): AND became OR.
    # The allocator can enforce a guard only when it is an OR branch of the whole SetupSkip.
    mats = {
        "C": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "maxlongnetexposure": np.ones((1, 3), dtype=np.float64),
    }
    mats["O"] = mats["C"].copy()

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "O > 0"
        setup_score = "1"
        setup_skip = "O > 2 and NetExp > maxlongnetexposure"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    options = {"use_prev_bar_for_entries": False, "exposure_mode": "weight", "selector_mode": "realtest"}
    strat = compile_portfolio([_S()], mats, options=options, initial_capital=1000.0).strategies[0]
    assert strat.setup_skip_allocator_guards == ()
    kept = strat.setup_skip_ast
    _S.setup_skip = "O > 2 and NetExp > 5"
    same_shape = compile_portfolio([_S()], mats, options=options, initial_capital=1000.0).strategies[0]
    assert kept is not None and kept.n_nodes == same_shape.setup_skip_ast.n_nodes  # the guard stays

    _S.setup_skip = "O > 2 or NetExp > maxlongnetexposure"
    strat = compile_portfolio([_S()], mats, options=options, initial_capital=1000.0).strategies[0]
    assert strat.setup_skip_allocator_guards == ("maxlongnetexposure",)
