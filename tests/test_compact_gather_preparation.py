import numpy as np
import pytest

from photontest.engine import compiler
from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
from photontest.engine.strategy_clock import ClockRows
from photontest.expr_parser import parse_expression
from tests.test_compiler_packed_storage import _daily_plan, _matrices, _orders_strategy


@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.bool_])
@pytest.mark.parametrize('per_symbol', [False, True])
def test_compact_scheduled_gather_matches_dense(monkeypatch, workers, dtype, per_symbol):
    values = np.array([[0, 1], [2, 3], [4, 5]], dtype=dtype)
    if dtype != np.bool_:
        values[0, 0] = np.nan
        values[1, 1] = -0.0
    compact = ClockRows(values, np.array([0, 1, 1, 2], dtype=np.int32))
    sources = (np.array([[-1, 2], [0, -1], [3, 1], [2, 0]]) if per_symbol
               else np.array([-1, 0, 3, 2]))
    dense = compact.dense()
    with use_scheduler(SetupScheduler(workers)):
        expected = compiler._gather_scheduled_rows(dense, sources, fill_value=-np.inf)
        monkeypatch.setattr(ClockRows, 'dense', lambda self: pytest.fail('gather densified its input'))
        actual = compiler._gather_scheduled_rows(compact, sources, fill_value=-np.inf)
        assert actual.dtype == expected.dtype
        assert np.array_equal(actual, expected, equal_nan=True)
        assert actual.tobytes() == expected.tobytes()
        rows = np.array([3, 0, 2, 2])
        assert np.array_equal(compiler._rows_float64(compact, rows), dense[rows], equal_nan=True)
        out = np.empty(sources.shape if per_symbol else (4, 2))
        symbol_sources = sources if per_symbol else np.broadcast_to(sources[:, None], (4, 2))
        compiler._gather_symbol_rows(compact, symbol_sources, out, slice(None))
        valid = symbol_sources >= 0
        wanted = np.full((4, 2), np.nan)
        columns = np.broadcast_to(np.arange(2), (4, 2))
        wanted[valid] = dense[symbol_sources[valid], columns[valid]]
        assert np.array_equal(out, wanted, equal_nan=True)


@pytest.mark.parametrize('workers', [1, 4])
def test_compiler_gathers_bare_clock_variables_without_densifying(monkeypatch, workers):
    matrices = _matrices()
    compact = ClockRows(
        np.array([[np.nan, np.nan], [10., 11.], [20., 21.]], dtype=np.float32),
        np.array([0, 1, 1, 2], dtype=np.int32),
    )
    matrices['clock_value'] = compact
    strategy = _orders_strategy(
        'Compact', entry_time='intraday', setup_score='clock_value',
        entry_limit='clock_value', entry_stop='clock_value', limit_extra='clock_value',
        entry_score='clock_value', category='clock_value',
        quantity_expr='clock_value',
    )
    kwargs = dict(options={'use_prev_bar_for_entries': False}, initial_capital=10_000.,
                  strategy_clock_plans=(_daily_plan(),))
    with use_scheduler(SetupScheduler(workers)):
        expected = compiler.compile_portfolio([strategy], dict(matrices, clock_value=compact.dense()), **kwargs)
        monkeypatch.setattr(ClockRows, 'dense', lambda self: pytest.fail('bare gathered variable densified'))
        actual = compiler.compile_portfolio([strategy], matrices, **kwargs)
    left, right = actual.strategies[0], expected.strategies[0]
    for name in ('setup_scores', 'entry_score_matrix', 'category_values', 'limit_extra'):
        a, b = getattr(left, name), getattr(right, name)
        assert a.dtype == b.dtype
        assert np.array_equal(a, b, equal_nan=True)
    for name in ('entry_limit', 'entry_stop', 'quantity_matrix'):
        a, b = getattr(left, name), getattr(right, name)
        assert a.dtype == b.dtype
        for field in ('rows', 'bar_to_row', 'missing_row'):
            x, y = getattr(a, field), getattr(b, field)
            assert x.dtype == y.dtype
            assert np.array_equal(x, y, equal_nan=True)


def test_category_cache_serves_scheduled_and_unscheduled_readers():
    matrices = _matrices()
    compact = ClockRows(np.array([[1., 2.], [3., 4.]]), np.array([0, 0, 1, 1]))
    strategies = [_orders_strategy('Scheduled', entry_time='intraday', entry_limit='C', category='clock_value'),
                  _orders_strategy('Unscheduled', category='clock_value')]
    kwargs = dict(options={'use_prev_bar_for_entries': False}, initial_capital=10_000.,
                  strategy_clock_plans=(_daily_plan(), None))
    expected = compiler.compile_portfolio(strategies, dict(matrices, clock_value=compact.dense()), **kwargs)
    actual = compiler.compile_portfolio(strategies, dict(matrices, clock_value=compact), **kwargs)
    for a, b in zip(actual.strategies, expected.strategies):
        assert a.category_values.dtype == b.category_values.dtype
        assert np.array_equal(a.category_values, b.category_values, equal_nan=True)


def test_compact_scheduled_gather_preserves_index_validation():
    compact = ClockRows(np.ones((1, 2)), np.zeros(3, dtype=np.int32))
    with pytest.raises(ValueError, match='scheduled source rows'):
        compiler._gather_scheduled_rows(compact, np.zeros((3, 1), dtype=int), fill_value=0)
    for sources in (np.array([0, 3, -1]), np.array([[0, 3], [-1, 0], [1, 2]])):
        with pytest.raises(IndexError):
            compiler._gather_scheduled_rows(compact, sources, fill_value=0)


@pytest.mark.parametrize('expression', ['clock_value > 0', '(clock_value > 0) & (C > 0)', 'clock_value + C'])
def test_operators_still_evaluate_full_dense_matrices(monkeypatch, expression):
    matrices = _matrices()
    compact = ClockRows(np.array([[np.nan, np.nan], [10., 11.]], dtype=np.float32),
                        np.array([0, 1, 1, 1], dtype=np.int32))
    dense = compact.dense()
    ast = parse_expression(expression)
    expected = compiler.compile_static(ast, dict(matrices, clock_value=dense))
    calls = []
    original = ClockRows.dense
    def observe(self):
        calls.append(self)
        return original(self)
    monkeypatch.setattr(ClockRows, 'dense', observe)
    actual = compiler.compile_static(ast, dict(matrices, clock_value=compact))
    assert calls == [compact]
    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected, equal_nan=True)
