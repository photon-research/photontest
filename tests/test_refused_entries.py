"""Compact entry refusals identify the cap and the actual owner without tracing."""
from dataclasses import replace

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _run(group, **extra):
    dates = pd.date_range('2024-01-02', periods=2, freq='B')
    frame = pd.DataFrame(dict(O=100., H=100., L=100., C=100., V=1_000_000.),
        index=pd.MultiIndex.from_product([dates, ['AAA', 'BBB']], names=['date', 'symbol']))
    strategies = [AdvancedStrategy(name=name, side='long', entry_setup='BarNum == 1',
        entry_time='this_close', exit_rule='0', qty_type='shares', quantity=1., max_positions=2)
        for name in ['First', 'Second']]
    scores = extra.pop('strategy_scores', None)
    if scores:
        strategies = [replace(strategy, strategy_score=score) for strategy, score in zip(strategies, scores)]
    opts = dict(use_prev_bar_for_entries=False, shared_cash=True, selector_mode="realtest",
        allow_multi_strategy_same_symbol=True, liquidate_on_end=False,
        fee_bps=0., slippage_bps=0., include_refused_entries=True,
        stats_groups={'Pair': {'members': ['First', 'Second'], **group}})
    opts.update(extra)
    results = run_backtest(strategies, frame, initial_capital=1000., options=opts)
    return next(r for r in results if r['strategy_name'] == 'PORTFOLIO')


@pytest.mark.parametrize('cap,value', [('max_positions', 1), ('max_same_symbol', 1),
                                      ('max_invested', 150.)])
def test_refusal_records_name_of_stats_group_and_cap(cap, value):
    result = _run({cap: value})
    rows = result['refused_entries']
    assert rows
    assert all(row['cap_name'] == cap for row in rows)
    assert all(row['cap_owner'] == 'Pair' and row['cap_owner_type'] == 'stats_group' for row in rows)
    assert all(row['strategy'] in ['First', 'Second'] and row['symbol'] in ['AAA', 'BBB'] for row in rows)
    assert all(row['date'].startswith('2024-01-02') and isinstance(row['reason_code'], int) for row in rows)
    assert 'allocator_trace' not in result
    baseline = _run({cap: value}, include_refused_entries=False)
    assert result['equity_curve'] == baseline['equity_curve']
    assert result['trades'] == baseline['trades']


def test_empty_refusal_table_is_distinct_from_disabled():
    result = _run({})
    assert result['refused_entries'] == []
    assert _run({}, include_refused_entries=False).get('refused_entries') is None


@pytest.mark.parametrize("selector", ["sequential", "turns", "global"])
def test_count_allocators_record_group_names_without_tracing(selector):
    result = _run({'max_same_symbol': 1}, selector_mode=selector)
    assert result['refused_entries']
    assert all(row['cap_owner'] == 'Pair' and row['cap_name'] == 'max_same_symbol'
               for row in result['refused_entries'])


def test_fill_stage_account_cap_has_capacity_code_and_account_owner():
    from photontest.engine import codes
    result = _run({}, selector_mode='sequential', max_invested=100.)
    rows = result['refused_entries']
    assert rows
    assert all(row['cap_name'] == 'max_invested' and row['cap_owner'] == 'account'
               and row['reason_code'] == codes.REJ_CAPACITY for row in rows)


def test_count_allocator_unpermutes_refusal_owners_with_strategy_scores():
    result = _run({'max_same_symbol': 1}, selector_mode='sequential', strategy_scores=[0., 10.])
    assert result['refused_entries']
    assert all(row['strategy'] == 'First' and row['cap_owner'] == 'Pair'
               for row in result['refused_entries'])


def test_target_stats_group_refusal_keeps_actual_group_owner():
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    from photontest.engine.results import build_results
    from tests.test_target_mode_engine import _matrices, _strategy
    strategy = _strategy(timing='this_close', name='Target', is_tracker=True)
    portfolio = compile_portfolio([strategy], _matrices([2., 2.]), options={
        'stats_groups': {'Pair': {'members': ['Target'], 'max_invested': 150.}}}, initial_capital=1000.)
    capture = {'result_recording': {}}
    state = run_simulation(portfolio, selector_mode='realtest', options={
        'include_refused_entries': True, '_rts_output_capture': capture, 'liquidate_on_end': False})
    rows = build_results(state, portfolio, result_recording=capture['result_recording'])[-1]['refused_entries']
    assert rows
    assert all(row['cap_owner'] == 'Pair' and row['cap_name'] == 'max_invested' for row in rows)


def test_generated_strategy_cap_group_reports_strategy_owner():
    result = _run({'max_positions': 1}, stats_groups={
        '__strategy_caps_0_First': {'members': ['First'], 'max_positions': 1},
    })
    rows = result['refused_entries']
    assert rows
    assert all(row['cap_owner_type'] == 'strategy' and row['cap_owner'] == 'First'
               for row in rows)


def test_refused_entries_are_deduplicated_and_capped(monkeypatch):
    from photontest.engine import results as result_builder

    monkeypatch.setattr(result_builder, 'REFUSED_ENTRIES_MAX_ROWS', 2)
    rows = [
        {'date': '2024-01-02', 'strategy': 'First', 'symbol': 'AAA', 'cap_name': 'a'},
        {'date': '2024-01-02', 'strategy': 'First', 'symbol': 'AAA', 'cap_name': 'b'},
        {'date': '2024-01-02', 'strategy': 'Second', 'symbol': 'AAA', 'cap_name': 'c'},
        {'date': '2024-01-02', 'strategy': 'First', 'symbol': 'BBB', 'cap_name': 'd'},
        {'date': '2024-01-03', 'strategy': 'First', 'symbol': 'AAA', 'cap_name': 'e'},
    ]

    assert result_builder._compact_refused_entries(rows) == [
        rows[0], rows[2],
        {'truncated': 2, 'reason': 'truncated: 2 more'},
    ]


def test_truncation_marker_survives_an_analysis_start(monkeypatch):
    # A run whose output starts after a warm-up trims the refusals to the kept dates; the truncation marker row
    # carries no date and used to crash that trim (KeyError: 'date').
    import photontest.engine.results as results
    monkeypatch.setattr(results, "REFUSED_ENTRIES_MAX_ROWS", 1)
    dates = pd.date_range('2024-01-02', periods=3, freq='B')
    frame = pd.DataFrame(dict(O=100., H=100., L=100., C=100., V=1_000_000.),
        index=pd.MultiIndex.from_product([dates, ['AAA', 'BBB']], names=['date', 'symbol']))
    strategies = [AdvancedStrategy(name=name, side='long', entry_setup='BarNum == 2', entry_time='this_close',
        exit_rule='0', qty_type='shares', quantity=1., max_positions=2) for name in ['First', 'Second']]
    opts = dict(use_prev_bar_for_entries=False, shared_cash=True, selector_mode="realtest",
        allow_multi_strategy_same_symbol=True, liquidate_on_end=False, fee_bps=0., slippage_bps=0.,
        include_refused_entries=True, analysis_start=True, start_idx=1,
        stats_groups={'Pair': {'members': ['First', 'Second'], 'max_positions': 1}})
    results_ = run_backtest(strategies, frame, initial_capital=1000., options=opts)
    rows = next(r for r in results_ if r['strategy_name'] == 'PORTFOLIO')['refused_entries']
    assert rows[0]['date'].startswith('2024-01-03')
    assert rows[-1]['truncated'] >= 1 and 'date' not in rows[-1]
