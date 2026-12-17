"""Wave Q (QB) controls: compile/option paths that silently dropped money or read later data.

Each control asserts the engine path it ran on (`core_path`), so a Numba fallback cannot hide a loop-only fix.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_core_handoff import _run as _run_core


def _run(build, bar_core):
    result, info = _run_core(build, bar_core)
    return (result if isinstance(result, list) else [result]), info


# Q10: FeesList amounts dated on the first test day of an intraday run were discarded (a RealTest startup quirk).

def _hourly_fee_case(first_day_fee):
    dates = pd.to_datetime(['2025-01-06 09:00', '2025-01-06 10:00', '2025-01-06 11:00',
                            '2025-01-07 09:00', '2025-01-07 10:00', '2025-01-07 11:00'])
    frame = pd.DataFrame({'O': 100., 'H': 101., 'L': 99., 'C': 100., 'V': 10000.},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    fees = [['2025-01-07', 25.]] + ([['2025-01-06', first_day_fee]] if first_day_fee else [])
    strategies = [AdvancedStrategy('Fees', 'long', '0', '0', owner_fees_in_out=fees),
                  AdvancedStrategy('Other', 'long', '0', '0')]
    options = {'timeframe': '1h', 'allocator_mode': 'realtest', 'full_rt_compatibility': True,
               'time_index_guard': 'off', 'liquidate_on_end': True, 'fee_model': 'commission'}
    return lambda: (strategies, frame, options, 10000.)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q10_first_day_intraday_fees_are_booked(bar_core):
    without, info = _run(_hourly_fee_case(0.), bar_core)
    with_fee, info2 = _run(_hourly_fee_case(100.), bar_core)
    assert info['path'] == info2['path'] == ('core' if bar_core == 'auto' else None)
    moved = with_fee[0]['equity_curve'][-1] - without[0]['equity_curve'][-1]
    assert moved == pytest.approx(100.)


# Q11: a bare S.NetPct (RTNetPct) is the unfinished period's return; it is published only at period end, so a
# trading formula always read 0. The contract refuses it; the completed-period S.NetPct[1] stays supported.

def _netpct_case(expression, core=None):
    from photontest.normalize import normalize_expression
    from photontest.rts_import import _map_equity_refs
    dates = pd.bdate_range('2025-01-06', periods=6)
    frame = pd.DataFrame({'O': 100., 'H': 110., 'L': 90., 'C': [100., 101., 99., 102., 103., 104.], 'V': 1e4},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    quantity = normalize_expression(_map_equity_refs(f'10 + 0 * ({expression})'), source='realtest')
    strategies = [AdvancedStrategy('A', 'long', 'BarDate >= 20250107', 'BarsHeld >= 1', qty_type='shares',
                                   quantity_expr=quantity, entry_time='this_close')]
    options = {'allocator_mode': 'realtest', 'liquidate_on_end': True}
    if core:
        options['core'] = core
    return lambda: (strategies, frame, options, 10000.)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('expression', ['S.NetPct', 'Extern(@A, S.NetPct)', 'RTNetPct'])
def test_q11_bare_current_period_netpct_is_refused(bar_core, expression):
    with pytest.raises(ValueError, match=r'S\.NetPct\[1\]'):
        _run(_netpct_case(expression), bar_core)


def test_q11_bare_netpct_is_refused_when_rust_is_requested():
    from photontest.engine import run as run_module
    strategies, frame, options, capital = _netpct_case('S.NetPct[1]', core='rust')()
    assert run_module.run_backtest(strategies, frame, capital, options)['core_path'] == 'rust'
    strategies, frame, options, capital = _netpct_case('S.NetPct', core='rust')()
    with pytest.raises(ValueError, match=r'S\.NetPct\[1\]'):
        run_module.run_backtest(strategies, frame, capital, options)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q11_completed_period_netpct_stays_supported(bar_core):
    result, info = _run(_netpct_case('S.NetPct[1]'), bar_core)
    assert info['path'] == ('core' if bar_core == 'auto' else None)
    assert result[0]['trades']


# Q3: a PriceRound formula reading the bar's own close rounded that bar's opening fill with the later close.

def _price_round_case(later_close, price_round='if(C > O, 1, .01)', core=None):
    dates = pd.bdate_range('2025-01-06', periods=5)
    closes = [100., 100., later_close, 100.5, 100.5]
    frame = pd.DataFrame({'O': [100., 100., 100.37, 100.5, 100.5], 'H': 102., 'L': 98., 'C': closes, 'V': 1e4},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    strategies = [AdvancedStrategy('A', 'long', 'BarDate == 20250107', 'BarsHeld >= 2', qty_type='shares',
                                   quantity_expr='10', entry_time='next_open', price_round=price_round)]
    options = {'allocator_mode': 'realtest', 'liquidate_on_end': True}
    if core:
        options['core'] = core
    return lambda: (strategies, frame, options, 10000.)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q3_price_round_does_not_read_the_fill_bars_close(bar_core):
    up, info = _run(_price_round_case(101.), bar_core)
    down, info2 = _run(_price_round_case(99.), bar_core)
    assert info['path'] == info2['path'] == ('core' if bar_core == 'auto' else None)
    assert [t['entry_price'] for t in up[0]['trades']] == [t['entry_price'] for t in down[0]['trades']]
    # The last completed bar (C 100 == O 100) selects the 0.01 step.
    assert up[0]['trades'][0]['entry_price'] == pytest.approx(100.37)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q3_open_known_price_round_keeps_the_current_row(bar_core):
    # O and completed-bar reads are known at the open: the fill bar's own row is used, as before.
    result, info = _run(_price_round_case(101., price_round='if(O > 100.2, 1, .01) + 0 * C[1]'), bar_core)
    assert info['path'] == ('core' if bar_core == 'auto' else None)
    assert result[0]['trades'][0]['entry_price'] == pytest.approx(100.)


def test_q3_rust_core_rounds_a_current_bar_price_round_with_the_prior_step():
    pytest.importorskip('photon_rust_core')
    from photontest.engine import run as run_module
    from photontest.engine.rust.compare import compare_results

    def run(price_round, core):
        strategies, frame, options, capital = _price_round_case(101., price_round, core=core)()
        return run_module.run_backtest(strategies, frame, capital, options)

    known = run('if(O > 100.2, 1, .01)', 'rust')
    assert known['core_path'] == 'rust' and known['trades'][0]['entry_price'] == pytest.approx(100.)
    current = run('if(C > O, 1, .01)', 'rust')
    assert current['core_path'] == 'rust' and not current.get('core_fallback')
    assert current['trades'][0]['entry_price'] == pytest.approx(100.37)
    assert compare_results(run('if(C > O, 1, .01)', None), current, kind='case').passed


# Q4: options that let a decision read later data from its own bar are refused with a clear message.

def _same_bar_case(options, core=None, **strategy_fields):
    dates = pd.bdate_range('2025-01-06', periods=5)
    frame = pd.DataFrame({'O': 100., 'H': 104., 'L': 96., 'C': [100., 101., 99., 102., 100.], 'V': 1e4},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    fields = dict(qty_type='shares', quantity_expr='10', exit_stop='C * .97')
    fields.update(strategy_fields)
    strategies = [AdvancedStrategy('A', 'long', 'C > O', 'BarsHeld >= 2', **fields)]
    return lambda: (strategies, frame, dict(options, **({'core': core} if core else {})), 10000.)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('options', [{'exit_before_alloc': True}, {'rt_stage_cap_to_free_slots': True},
                                     {'exit_order_expr_timing': 'current_bar'}], ids=str)
def test_q4_look_ahead_options_are_refused(bar_core, options):
    with pytest.raises(ValueError, match='Look-ahead options are refused'):
        _run(_same_bar_case(options, entry_time='next_open'), bar_core)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q4_same_bar_entry_context_without_timing_is_refused(bar_core):
    with pytest.raises(ValueError, match='use_prev_bar_for_entries=False without an explicit entry_time'):
        _run(_same_bar_case({'use_prev_bar_for_entries': False}), bar_core)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q4_same_bar_entry_context_with_close_timing_stays(bar_core):
    result, info = _run(_same_bar_case({'use_prev_bar_for_entries': False}, entry_time='this_close'), bar_core)
    assert info['path'] == ('core' if bar_core == 'auto' else None)
    assert result[0]['trades']


def test_q4_same_bar_entry_context_is_refused_when_rust_is_requested():
    from photontest.engine import run as run_module
    strategies, frame, options, capital = _same_bar_case({'use_prev_bar_for_entries': False}, core='rust',
                                                         exit_stop=None)()
    with pytest.raises(ValueError, match='use_prev_bar_for_entries=False without an explicit entry_time'):
        run_module.run_backtest(strategies, frame, capital, options)


# Q9: a missing QtyRound/PriceRound value silently turned rounding off; a used non-finite step now warns, and
# DataValueFile Pad names the symbols it zero-fills.

def _round_metadata_case():
    dates = pd.bdate_range('2025-01-06', periods=5)
    index = pd.MultiIndex.from_product([dates, ['AAA', 'BBB']], names=['date', 'symbol'])
    frame = pd.DataFrame({'O': 100., 'H': 101., 'L': 99., 'C': 100., 'V': 1e4,
                          'step': [1. if s == 'AAA' else np.nan for _, s in index]}, index=index)
    strategies = [AdvancedStrategy('A', 'long', 'BarDate == 20250107', 'BarsHeld >= 1', qty_type='shares',
                                   quantity_expr='10.5', qty_round='step', price_round='step / 100',
                                   entry_time='next_open', max_positions=2)]
    options = {'liquidate_on_end': True}
    return lambda: (strategies, frame, options, 10000.)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q9_nonfinite_used_round_step_warns(bar_core):
    result, info = _run(_round_metadata_case(), bar_core)
    assert info['path'] == ('core' if bar_core == 'auto' else None)
    shares = {t['symbol']: t['shares'] for t in result[0]['trades']}
    assert shares == {'AAA': 10., 'BBB': 10.5}
    missing = sorted((w['symbol'], w['message'].split(' step')[0].split(': ')[1])
                     for w in result[0]['warning_events'] if w['handler'] == 'round_step_missing')
    assert missing == [('BBB', 'PriceRound'), ('BBB', 'QtyRound')]


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q9_nonfinite_round_step_of_a_still_open_position_warns(bar_core):
    def build():
        strategies, frame, _, capital = _round_metadata_case()()
        held = [AdvancedStrategy('A', 'long', 'BarDate == 20250107', '0', qty_type='shares',
                                 quantity_expr='10.5', qty_round='step', price_round='step / 100',
                                 entry_time='next_open', max_positions=2)]
        return held, frame, {'liquidate_on_end': False}, capital
    result, info = _run(build, bar_core)
    assert info['path'] == ('core' if bar_core == 'auto' else None)
    assert not result[0]['trades']
    missing = sorted((w['symbol'], w['message'].split(' step')[0].split(': ')[1])
                     for w in result[0]['warning_events'] if w['handler'] == 'round_step_missing')
    assert missing == [('BBB', 'PriceRound'), ('BBB', 'QtyRound')]


def test_q9_data_value_file_pad_names_absent_symbols_and_keeps_authored_zero():
    import warnings
    from photontest.data_value_files import align_data_value_file
    dates = pd.bdate_range('2025-01-06', periods=3)
    raw = pd.DataFrame({'Date': [dates[0], dates[0]], 'Symbol': ['AAA', 'BBB'], 'Step': [0.01, 0.]})
    valid = np.ones((3, 3), dtype=bool)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        padded = align_data_value_file(raw, 'Step', dates, ['AAA', 'BBB', 'CCC'], valid, pad=True)
    assert [str(w.message) for w in caught] == [
        'DataValueFile Step: no value for CCC; Pad sets them to 0 (a QtyRound/PriceRound step of 0 does not round)']
    assert padded[0].tolist() == [0.01, 0., 0.]


# Q4/Q3 detector: generated aliases (a hoisted ``#rank(C)``) and canonical indicator names (``ma_2``) read the
# bar's own close too; scope wrappers such as Combined read bar data only through their arguments.

def test_unopened_bar_detector_resolves_indicator_names_and_scope_wrappers():
    from photontest.engine.compiler import reads_unopened_bar
    assert reads_unopened_bar('ma_2 > O') and reads_unopened_bar('MA2 > O') and reads_unopened_bar('highest_H_20')
    assert not reads_unopened_bar('ma_2[1] > O')
    assert not reads_unopened_bar('Combined(PositionSum(1)) > 0')
    assert reads_unopened_bar('Combined(PositionSum(C)) > 0')


def _rank_case(core=None):
    dates = pd.bdate_range('2025-01-06', periods=5)
    frame = pd.DataFrame({'O': 100., 'H': 104., 'L': 96., 'C': [100., 101., 99., 102., 100.] * 2, 'V': 1e4},
                         index=pd.MultiIndex.from_product([dates, ['AAA', 'BBB']], names=['date', 'symbol']))
    strategies = [AdvancedStrategy('A', 'long', '#rank(C) <= 1', 'BarsHeld >= 2', qty_type='shares',
                                   quantity_expr='10')]
    options = {'use_prev_bar_for_entries': False, **({'core': core} if core else {})}
    return lambda: (strategies, frame, options, 10000.)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q4_hoisted_cross_sectional_alias_is_refused(bar_core):
    with pytest.raises(ValueError, match='use_prev_bar_for_entries=False without an explicit entry_time'):
        _run(_rank_case(), bar_core)


def test_q4_hoisted_cross_sectional_alias_is_refused_when_rust_is_requested():
    from photontest.engine import run as run_module
    strategies, frame, options, capital = _rank_case(core='rust')()
    with pytest.raises(ValueError, match='use_prev_bar_for_entries=False without an explicit entry_time'):
        run_module.run_backtest(strategies, frame, capital, options)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_q3_price_round_canonical_indicator_name_does_not_read_the_fill_bars_close(bar_core):
    # ma_1 is MA(C, 1), the fill bar's own close.
    up, info = _run(_price_round_case(101., price_round='if(ma_1 > O, 1, .01)'), bar_core)
    down, _ = _run(_price_round_case(99., price_round='if(ma_1 > O, 1, .01)'), bar_core)
    assert info['path'] == ('core' if bar_core == 'auto' else None)
    assert up[0]['trades'][0]['entry_price'] == down[0]['trades'][0]['entry_price'] == pytest.approx(100.37)


def test_q3_price_round_prior_step_keeps_missing_values_and_skips_absent_rows():
    # Codex wave-8 finding 6: the prior-bar step is the symbol's previous observed bar. A NaN step there stays
    # NaN (no silent stale step); a row where the symbol has no bar is skipped.
    from photontest.engine.compiler import compile_portfolio
    close = np.array([[100., 100.], [100., np.nan], [100., 100.], [100., 100.]])
    step = np.array([[1., 1.], [np.nan, 5.], [2., 2.], [3., 3.]])
    mats = {'O': close.copy(), 'H': close + 1, 'L': close - 1, 'C': close, 'V': np.full((4, 2), 1e4),
            'step': step, 'is_in_universe': np.ones((4, 2), dtype=bool)}
    strategy = AdvancedStrategy('A', 'long', 'O > 0', 'false', qty_type='shares', quantity=1.0,
                                price_round='if(C > 0, step, step)')
    compiled = compile_portfolio([strategy], mats, options={}, initial_capital=1e4).strategies[0]
    expected = np.array([[np.nan, np.nan], [1., 1.], [np.nan, 1.], [2., 2.]])
    np.testing.assert_array_equal(compiled.price_round_matrix, expected)
