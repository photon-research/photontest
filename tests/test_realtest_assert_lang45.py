"""Assert uses headless Stop and evaluates only selected IF branch cells."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.expr_eval import BarContext, ExpressionError, RowContext, eval_row, eval_scalar
from photontest.expr_parser import parse_expression
from photontest.normalize import normalize_expression


def _node(formula):
    return parse_expression(normalize_expression(formula, source='realtest'))


def test_constant_success_preserves_native_numeric_predicate():
    assert normalize_expression('Assert(1)', source='realtest') == '1'
    assert normalize_expression('Assert(2, "ignored")', source='realtest') == '2'
    assert normalize_expression('Assert(-1)', source='realtest') == '-1'


def test_false_constant_is_inert_until_evaluated():
    node = _node('Assert(0, "stop text")')
    with pytest.raises(ExpressionError, match='Assert.*stop text'):
        eval_scalar(node, BarContext(data={}))


def test_scalar_dynamic_assert_and_nested_branch_masks():
    formula = 'If(C>0, If(C<10, Assert(C>0), Assert(0)), 7)'
    assert eval_scalar(_node(formula), BarContext(data={'C': 2})) == 1
    assert eval_scalar(_node(formula), BarContext(data={'C': -2})) == 7
    with pytest.raises(ExpressionError, match='Assert'):
        eval_scalar(_node(formula), BarContext(data={'C': 20}))


def test_vector_assert_checks_only_selected_branch_cells():
    formula = 'If(C>0, If(C<10, Assert(C>0), 3), Assert(C<0))'
    ctx = RowContext(data={'C': np.array([2., -2., 20.])}, symbols=['AAA','BBB','CCC'])
    np.testing.assert_array_equal(eval_row(_node(formula), ctx), [1,1,3])
    with pytest.raises(ExpressionError, match='Assert.*BBB'):
        eval_row(_node('If(C>0, 7, Assert(C>0))'), ctx)


def test_dynamic_assert_text_must_be_constant():
    with pytest.raises(ValueError, match='Assert.*constant text'):
        _node('Assert(C>0, C)')


def _run(assertion, core, *, library=None):
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    dates = pd.bdate_range('2025-01-06', periods=6)
    frame = pd.DataFrame({'O': [100.]*6, 'H': [101.]*6, 'L': [99.]*6,
                          'C': [100.]*6, 'V': [1000.]*6}, index=dates)
    frame = pd.concat({'AAA': frame}, names=['symbol','date']).swaplevel().sort_index()
    strategy = AdvancedStrategy(name='AssertProbe', side='long', entry_setup='C>0',
        entry_skip=normalize_expression(assertion, source='realtest'),
        quantity=1, qty_type='shares', max_positions=1, exit_rule='bars_held>=1')
    from photontest.engine import run as run_module
    paths = []
    original = run_module.run_simulation
    def wrapped(*args, **kwargs):
        state = original(*args, **kwargs)
        paths.append(state.core_path)
        return state
    run_module.run_simulation = wrapped
    try:
        result = run_backtest(strategy, frame, options={'bar_core': core, 'library': library or {}})
    finally:
        run_module.run_simulation = original
    return result, paths


@pytest.mark.parametrize('core', ['off','auto'])
def test_runtime_assert_false_stops_with_full_context(core):
    with pytest.raises(ExpressionError, match=r'Assert.*stop me.*formula=.*strategy=AssertProbe.*symbol=AAA.*date/time=2025'):
        _run('Assert(C<0, "stop me")', core)


def test_runtime_masked_assert_reaches_actual_core_with_same_results():
    from photontest.engine.core.exprs import OP_ASSERT, OP_JUMP_FALSE, OP_JUMP, ExprTable, compile_expression, MODE_ENTRY_SKIP
    formula = _node('If(C>0, 0, Assert(C<0))')
    table = ExprTable({'C': np.full((6,1), 100.)}, 6, 1, {}, {}, np.empty((0,0), dtype=np.int64), 1)
    code, _, _ = compile_expression(formula, table, MODE_ENTRY_SKIP)
    assert OP_ASSERT in code[::2] and OP_JUMP_FALSE in code[::2] and OP_JUMP in code[::2]
    off = _run('If(C>0, 0, Assert(C<0))', 'off')
    auto = _run('If(C>0, 0, Assert(C<0))', 'auto')
    assert auto[1] == ['core']
    assert auto[0] == off[0]


def test_vector_success_preserves_nonboolean_values():
    ctx = RowContext(data={'C': np.array([2., -1.])})
    np.testing.assert_array_equal(eval_row(_node('Assert(C)'), ctx), [2, -1])
    assert eval_scalar(_node('Assert(C)'), BarContext(data={'C': -2.})) == -2


def test_assertion_mask_survives_expression_offset():
    ctx = RowContext(data={'C': np.array([2., -2.])}, bar=1,
        all_data={'C': np.array([[2., -2.], [2., -2.]])})
    np.testing.assert_array_equal(eval_row(_node('If(C>0, Assert(C>0)[1], 7)'), ctx), [1,7])


def test_unused_library_assertion_is_inert():
    from photontest.engine.library import preprocess_library
    unused = normalize_expression('Assert(0, "unused")', source='realtest')
    _, parsed, _ = preprocess_library({'Unused': unused})
    assert 'Unused' in parsed


@pytest.mark.parametrize('strict', [False, True])
def test_data_assertion_stop_has_source_context_even_without_strict(strict):
    import pandas as pd
    from photontest.tf_resolve import evaluate_tf_expressions
    dates = pd.bdate_range('2025-01-06', periods=3)
    frame = pd.DataFrame({'O': [1.]*3, 'H': [2.5]*3, 'L': [.5]*3,
                          'C': [1., 2., 1.], 'V': [100.]*3}, index=dates)
    frame = pd.concat({'AAA': frame}, names=['symbol','date']).swaplevel().sort_index()
    with pytest.raises(ExpressionError, match=r'Assert.*symbol=AAA.*formula=Checked.*strategy=Data.*date/time=2025'):
        evaluate_tf_expressions(frame, {'Checked': _node('Assert(C<1.5)')}, ['AAA'], strict=strict)


def test_nan_assertion_chooses_stop_in_scalar_and_vector():
    node = _node('Assert(C)')
    with pytest.raises(ExpressionError, match='Assert'):
        eval_scalar(node, BarContext(data={'C': float('nan')}))
    with pytest.raises(ExpressionError, match='Assert.*BBB'):
        eval_row(node, RowContext(data={'C': np.array([1., np.nan])}, symbols=['AAA','BBB']))


def test_unused_library_assertion_does_not_abort_backtest():
    baseline = _run('0', 'off')
    unused = normalize_expression('Assert(0, "unused")', source='realtest')
    assert _run('0', 'off', library={'Unused': unused}) == baseline


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_runtime_nan_assertion_stops_instead_of_returning_success(core):
    with pytest.raises(ExpressionError, match='Assert.*strategy=AssertProbe.*date/time=2025'):
        _run('Assert((C-C)/(C-C))', core)


def test_referenced_library_assertion_preserves_scalar_branch_mask():
    baseline = _run('0', 'off')
    failed = normalize_expression('Assert(C<0, "masked library")', source='realtest')
    assert _run('If(C>0,0,Never)', 'off', library={'Never': failed}) == baseline


def test_string_assertion_condition_keeps_specific_refusal():
    with pytest.raises(ValueError, match='Assert.*numeric condition.*string'):
        _node('Assert("unsettled")')


def test_dynamic_string_condition_stops_with_named_refusal():
    with pytest.raises(ExpressionError, match='Assert.*numeric condition.*string'):
        _run('Assert(If(C>0,"yes","no"))', 'off')
    with pytest.raises(ExpressionError, match='Assert.*numeric condition.*string'):
        eval_row(_node('Assert(If(C>0,"yes","no"))'), RowContext(data={'C': np.array([1.])}))


@pytest.mark.parametrize('formula', ['Assert(0/0)', 'Assert(NaN)'])
def test_imported_native_zero_division_and_literal_nan_stop(formula):
    from photontest.rts_import import normalize_imported_rts_expression
    node = parse_expression(normalize_imported_rts_expression(formula))
    with pytest.raises(ExpressionError, match='Assert'):
        eval_scalar(node, BarContext(data={}))
