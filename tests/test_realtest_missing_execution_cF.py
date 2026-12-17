"""Native decisions projected onto Photon clocks, not original RTS parity.

Original controls: f_weekly_nextopen_{complete,sparse}_{false,true}.
The native authored daily BarDate context remains a separate import refusal.
"""
import pandas as pd
import pytest

from photontest.engine.core.corpus import (
    _missing_weekly_build as _weekly_build, _missing_target_build as _target_build,
    _missing_close_build as _close_build, _missing_target_open_build as _target_open_build,
)
from photontest.engine.core.harness import run_parity
from photontest.engine.run import run_backtest


@pytest.mark.parametrize('fields,accepted', [
    ({'exit_time': 'next_close'}, True),
    ({'exit_limit': '110', 'exit_limit_time': 'this_close'}, True),
    ({'exit_stop': '90', 'exit_stop_time': 'next_close'}, True),
    ({'entry_time': 'next_close'}, False),
    ({'position_mode': 'target', 'entry_time': 'next_open', 'exit_time': 'next_close'}, False),
    ({'bar_size': 'monthly', 'exit_time': 'next_close'}, False),
    ({'exit_limit': '110', 'exit_limit_time': 'intraday'}, False),
])
def test_weekly_native_settlement_is_the_same_schema_and_compile_boundary(fields, accepted):
    from photontest import AdvancedStrategy
    from photontest.config_schema import validate_portfolio_dict
    spec = {'name': 'Week', 'side': 'long', 'entry_setup': '0', 'exit_rule': '0',
            'bar_size': 'weekly', **fields}
    _, notes = validate_portfolio_dict({'name': 'Clock', 'strategies': [spec]})
    assert bool([note for note in notes if note.level == 'error']) != accepted
    _, frame, options, capital = _close_build()
    if accepted:
        run_backtest([AdvancedStrategy(**spec)], frame, capital, options)
    else:
        with pytest.raises(ValueError, match='non-daily strategy'):
            run_backtest([AdvancedStrategy(**spec)], frame, capital, options)


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('policy', [False, True])
@pytest.mark.parametrize('sparse', [False, True])
def test_native_weekly_nextopen_uses_first_available_bar(sparse, policy, explicit):
    build = lambda: _weekly_build(sparse, policy, explicit)
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    assert len(result['trades']) == 1
    trade = result['trades'][0]
    dates = frame.index.get_level_values('date').unique()
    expected = pd.Timestamp('2024-09-10' if sparse else '2024-09-09')
    assert dates[trade['entry_date']] == expected
    assert dates[trade['exit_date']] == pd.Timestamp('2024-09-16')
    assert (trade['entry_price'], trade['exit_price'], trade['shares']) == (101.,102.,10.)
    report = run_parity(build, check_bars=True, rewind_splits=2)
    assert report.ok and report.loop_error is None, report
    assert report.bars == len(dates)


def test_carried_weekly_decision_does_not_read_later_quantity_or_score():
    # The later physical bar changes execution price, never decision fields.
    build = lambda: _weekly_build(True, False, future=117.)
    strategies, frame, options, capital = build()
    strategies[0].quantity_expr = 'C / 10'
    strategies[0].setup_score = 'C'
    strategies[0].qty_round = 'C / 100'
    frame.loc[(pd.Timestamp('2024-09-10'), 'AAA'), 'C'] = 80.
    result = run_backtest(strategies, frame, capital, options)
    assert len(result['trades']) == 1
    assert result['trades'][0]['shares'] == 10.
    assert result['trades'][0]['entry_price'] == 117.

    def frozen_build():
        strategies, frame, options, capital = build()
        strategies[0].quantity_expr = 'C / 10'
        strategies[0].setup_score = 'C'
        strategies[0].qty_round = 'C / 100'
        frame.loc[(pd.Timestamp('2024-09-10'), 'AAA'), 'C'] = 80.
        return strategies, frame, options, capital
    report = run_parity(frozen_build, check_bars=True, rewind_splits=2)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize('kind', ['add','trim','flatten','reverse'])
@pytest.mark.parametrize('sparse', [False, True])
def test_native_weekly_target_missing_close_reduces_old_leg(kind, sparse):
    build = lambda: _target_build(kind, sparse)
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    dates = frame.index.get_level_values('date').unique()
    fills = result['target']['fills']
    initial = [f for f in fills if dates[f['bar_index']] == pd.Timestamp('2024-09-06')]
    assert len(initial) == 1 and initial[0]['symbol'] == 'AAA'
    assert initial[0]['opened_quantity'] == (20 if kind == 'trim' else 10)
    at_close = [f for f in fills if dates[f['bar_index']] == pd.Timestamp('2024-09-13')]
    if sparse and kind == 'add':
        assert at_close == []
    else:
        assert len(at_close) == 1
        fill = at_close[0]
        assert fill['symbol'] == 'AAA' and fill['execution_price'] == 100.
        assert fill['closed_quantity'] == {'add':0,'trim':13,'flatten':10,'reverse':10}[kind]
        assert fill['opened_quantity'] == (10 if kind == 'add' else 8 if kind == 'reverse' and not sparse else 0)
    report = run_parity(build, check_bars=True, rewind_splits=2)
    assert report.ok and report.loop_error is None, report


def test_missing_weekly_reduction_does_not_use_future_close():
    for future in (75.,125.):
        strategies, frame, options, capital = _target_build('flatten', True, future)
        result = run_backtest(strategies, frame, capital, options)
        fills = [f for f in result['target']['fills'] if f['closed_quantity']]
        assert len(fills) == 1 and fills[0]['execution_price'] == 100.


@pytest.mark.parametrize('policy', [False, True])
@pytest.mark.parametrize('sparse', [False, True])
def test_held_weekly_nextclose_uses_following_week_end(policy, sparse):
    build = lambda: _close_build(policy=policy, sparse=sparse)
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    trade, = result['trades']
    dates = frame.index.get_level_values('date').unique()
    assert dates[trade['entry_date']] == pd.Timestamp('2024-08-30')
    assert dates[trade['exit_date']] == pd.Timestamp('2024-09-13')
    assert trade['entry_price'] == trade['exit_price'] == 100.
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize('kind', ['limit', 'stop'])
@pytest.mark.parametrize('timing', ['this_close', 'next_close'])
@pytest.mark.parametrize('variant', ['complete', 'sparse', 'sparse_future'])
@pytest.mark.parametrize('touch', [False, True])
def test_held_weekly_close_levels_use_last_current_week_close(kind, timing, variant, touch):
    build = lambda: _close_build(kind, timing, variant != 'complete', touch,
                                 variant == 'sparse_future')
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    dates = frame.index.get_level_values('date').unique()
    if touch or (variant == 'sparse_future' and kind == 'limit'):
        trade, = result['trades']
        assert dates[trade['entry_date']] == pd.Timestamp('2024-08-30')
        assert dates[trade['exit_date']] == pd.Timestamp('2024-09-13' if touch else '2024-09-20')
        assert trade['exit_price'] == ((120. if kind == 'limit' else 80.) if touch else 900.)
    else:
        assert result['trades'] == []
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize('kind', ['add', 'trim', 'flatten', 'reverse'])
@pytest.mark.parametrize('sparse', [False, True])
def test_held_weekly_nextopen_target_adjustment(kind, sparse):
    build = lambda: _target_open_build(kind, sparse)
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    dates = frame.index.get_level_values('date').unique()
    fills = result['target']['fills']
    initial = [fill for fill in fills if dates[fill['bar_index']] == pd.Timestamp('2024-09-03')]
    assert len(initial) == 1 and initial[0]['opened_quantity'] == (20 if kind == 'trim' else 10)
    adjustment = [fill for fill in fills if dates[fill['bar_index']] == pd.Timestamp('2024-09-10' if sparse else '2024-09-09')]
    assert len(adjustment) == 1
    fill, = adjustment
    assert fill['closed_quantity'] == {'add':0, 'trim':13, 'flatten':10, 'reverse':10}[kind]
    assert fill['opened_quantity'] == {'add':10, 'trim':0, 'flatten':0, 'reverse':8}[kind]
    assert fill['execution_price'] == 101.
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report


def test_heterogeneous_held_close_queue_keeps_each_strategy_clock():
    from photontest import AdvancedStrategy
    def build():
        strategies, frame, options, capital = _close_build(sparse=True)
        strategies[0].name = 'Weekly'
        strategies.append(AdvancedStrategy(
            name='Daily', side='long', symbols=['BBB'], entry_setup='bar_num == 5',
            exit_rule='bar_num == 9', entry_time='this_close', exit_time='next_close',
            quantity=10., qty_type='shares', qty_round=0., price_round=0.,
        ))
        return strategies, frame, options, capital
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    dates = frame.index.get_level_values('date').unique()
    actual = {row['strategy_name']: [(dates[trade['entry_date']], dates[trade['exit_date']],
                                     trade['entry_price'], trade['exit_price'])
                                    for trade in row['trades']]
              for row in result if row['strategy_name'] != 'PORTFOLIO'}
    assert actual == {
        'Daily': [(pd.Timestamp('2024-08-30'), pd.Timestamp('2024-09-09'), 100., 100.)],
        'Weekly': [(pd.Timestamp('2024-08-30'), pd.Timestamp('2024-09-13'), 100., 100.)],
    }
    report = run_parity(build, check_bars=True, rewind_splits=2)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize('policy', [False, True])
def test_weekly_nextopen_routing_is_independent_of_future_missing_prices(policy):
    import numpy as np
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.strategy_clock import build_strategy_clock_plan

    strategies, frame, options, capital = _weekly_build(False, policy)
    from dataclasses import replace
    strategies = [replace(strategies[0], entry_setup='1', exit_rule='0')]
    dates = frame.index.get_level_values('date').unique()
    symbols = frame.index.get_level_values('symbol').unique()
    plan = build_strategy_clock_plan(dates, 'weekly')

    def compile_frame(source):
        matrices = {field: source[field].unstack('symbol').reindex(
            index=dates, columns=symbols).to_numpy() for field in ('O', 'H', 'L', 'C', 'V')}
        return compile_portfolio(strategies, matrices, options, capital,
                                 dates=dates, symbols=symbols,
                                 strategy_clock_plans=(plan,)).strategies[0]

    complete = compile_frame(frame)
    future_missing = frame.copy()
    future_missing.loc[(dates[-1], 'AAA'), ['O', 'H', 'L', 'C']] = np.nan
    changed = compile_frame(future_missing)
    assert complete.entry_source_rows is not None
    np.testing.assert_array_equal(complete.entry_source_rows[:-1],
                                  changed.entry_source_rows[:-1])


def test_sparse_weekly_money_target_holds_the_symbol_that_is_not_due():
    # BBB fills Monday; AAA (no Monday bar) is due Tuesday. Tuesday's decision must
    # hold BBB: its saved target is in shares, never a money target ($5 sold 4 BBB).
    from photontest import AdvancedStrategy

    def build():
        _, frame, options, capital = _weekly_build(True, True)
        strategy = AdvancedStrategy(
            name='Target', side='long', entry_setup='', exit_rule='', position_mode='target',
            quantity_expr='IF(BarDate < 20240830, 0, 500)', qty_type='money',
            entry_time='next_open', exit_time='next_open', bar_size='weekly',
            allow_missing_bar=True, qty_round=0., price_round=0.,
        )
        return [strategy], frame, options, capital

    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    dates = frame.index.get_level_values('date').unique()
    fills = [(str(dates[fill['bar_index']].date()), fill['symbol'], fill['opened_quantity'],
              fill['closed_quantity']) for fill in result['target']['fills']]
    assert fills == [('2024-09-03', 'AAA', 5., 0.), ('2024-09-03', 'BBB', 5., 0.)]
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report
