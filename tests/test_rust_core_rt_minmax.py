"""Imported RTS extrema propagate NaN in each Rust evaluator; generic extrema stay unchanged."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.engine.rust.evalcheck import check_expressions
from photontest.engine.rust.spec import _group_entry_rule, _group_entry_table

pytest.importorskip('photon_rust_core')


def _frame():
    dates = pd.date_range('2025-01-01', periods=12, freq='D')
    return pd.DataFrame({**{k: 100. for k in 'OHLC'}, 'V': 1000.},
        index=pd.MultiIndex.from_product([dates, ['A']], names=['date','symbol']))


def test_imported_and_generic_extrema_columns():
    expressions = ['rt_min(C[2],2)', 'rt_min(2,C[2])', 'rt_max(C[2],2)',
        'rt_max(2,C[2])', 'rt_min(2,rt_max(1,C[2]))', 'rt_max(1,rt_min(10,C[2]))',
        'Min(C[2],2)', 'Min(2,C[2])', 'Max(C[2],2)', 'Max(2,C[2])']
    reports = check_expressions(expressions, _frame())
    assert all(r.passed for r in reports.values()), reports


def test_imported_extrema_recursive_columns():
    library = {name: f'If(IsNaN({name}[1]),1,{expr})' for name, expr in {
        'first': 'rt_min(first[1]+1,C[2])',
        'second': 'rt_max(C[2],second[1]+1)',
        'nested': 'rt_min(2,rt_max(nested[1]+1,C[2]))',
    }.items()}
    reports = check_expressions(library, _frame(), options={'library':library})
    assert all(r.passed for r in reports.values()), reports


@pytest.mark.parametrize('expression', ['rt_min(BarsHeld,NaN)', 'rt_min(NaN,BarsHeld)',
    'rt_max(BarsHeld,NaN)', 'rt_max(NaN,BarsHeld)',
    'rt_min(2,rt_max(1,BarsHeld+NaN))', 'rt_max(1,rt_min(2,BarsHeld+NaN))',
    'Min(BarsHeld,NaN)', 'Max(NaN,BarsHeld)'])
def test_imported_and_generic_extrema_event_fills(expression):
    strategy = AdvancedStrategy(name='RuntimeExtrema', side='long', entry_setup='BarNum=2',
        quantity=1, qty_type='shares', exit_rule=f'IsNaN({expression})')
    options = {'timeframe':'1d', 'qty_round_step':0, 'liquidate_on_end':True}
    reference = run_backtest(strategy, _frame(), 10000., {**options, 'bar_core':'off'})
    result = run_backtest(strategy, _frame(), 10000., {**options, 'core':'rust'})
    assert result['core_path'] == 'rust' and not result.get('core_fallback'), result.get('core_fallback')
    comparison = compare_results(reference, result, kind='case')
    assert comparison.passed, comparison.text()
    assert reference['trades']


@pytest.mark.parametrize('name', ['Max', 'rt_max'])
def test_group_entry_allowance_accepts_imported_finite_extremum(name):
    rule, book = _group_entry_rule(f'{name}(0,7-PosCount)', {}, 'Book')
    assert book is False
    table = _group_entry_table(rule, 10)
    assert table == (7, 6, 5, 4, 3, 2, 1, 0)


def test_library_clamp_with_literal_bounds_preserves_missing_history():
    strategy = AdvancedStrategy(name="Bounded", side="long", qty_type="shares", quantity=1,
                                entry_setup="Clipped == 90 or Clipped == 20", exit_rule="BarsHeld >= 1")
    frame = _frame()
    options = {"liquidate_on_end": True, "library": {"Clipped": "Clamp(C[1], 20, 90)"}}
    reference = run_backtest(strategy, frame, 10_000., {**options, "core": "python"})
    assert reference["trades"][0]["entry_date"] == 2  # first possible fill after a known prior close
    candidate = run_backtest(strategy, frame, 10_000., {**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    report = compare_results(reference, candidate, kind="case", exact=False)
    assert report.passed, report.text()


def test_library_clamp_with_matrix_bounds_still_refuses_an_unproven_width():
    strategy = AdvancedStrategy(name="Bounded", side="long", qty_type="shares", quantity=1,
                                entry_setup="Clipped == 90", exit_rule="BarsHeld >= 1")
    options = {"library": {"Clipped": "Clamp(C[1], L, 90)"}, "core": "rust_only"}
    with pytest.raises(RustFallbackRefused, match="Clamp in Library"):
        run_backtest(strategy, _frame(), 10_000., options)
