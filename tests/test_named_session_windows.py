from types import SimpleNamespace

import pandas as pd
import pytest

from photontest.bar_context import expand_named_session_windows


def _window(start, end, *, weekdays=None, symbol=None, list_name=None):
    return SimpleNamespace(start_minute=start, end_minute=end, weekdays=weekdays,
                           symbol=symbol, list_name=list_name)


def _expand(windows, **kwargs):
    return expand_named_session_windows(windows, '2025-01-06', '2025-01-07',
                                       timezone='UTC', symbol='A', **kwargs)


def test_specific_rows_replace_general_and_list_schedules():
    windows = [_window(480, 960), _window(540, 900, list_name='stocks'),
               _window(600, 660, symbol='A')]
    result = _expand(windows, include_lists={'stocks': ['A']})
    assert list(result.start.dt.hour) == [10, 10, 10]
    assert list(result.end.dt.hour) == [11, 11, 11]
    list_result = _expand(windows[:-1], include_lists={'stocks': ['A']})
    assert list(list_result.start.dt.hour) == [9, 9, 9]


def test_overnight_weekday_uses_start_and_ends_in_next_session():
    result = _expand([_window(17*60, 9*60, weekdays=(0,))])
    assert list(result.session_id) == [20250107]
    assert result.iloc[0].start == pd.Timestamp('2025-01-06 17:00Z')
    assert result.iloc[0].end == pd.Timestamp('2025-01-07 09:00Z')


def test_midnight_and_equal_endpoints_are_full_overnight_windows():
    result = _expand([_window(0, 0, weekdays=(0,))])
    assert list(result.session_id) == [20250106]
    assert result.iloc[0].end - result.iloc[0].start == pd.Timedelta(days=1)


def test_calendar_intersection_retains_break_and_short_close():
    calendar = pd.DataFrame({
        'start': pd.to_datetime(['2025-01-06 09:30Z', '2025-01-06 12:30Z']),
        'end': pd.to_datetime(['2025-01-06 12:00Z', '2025-01-06 13:00Z']),
    })
    result = _expand([_window(9*60, 16*60)], calendar_windows=calendar)
    assert list(result.start) == list(calendar.start)
    assert list(result.end) == list(calendar.end)


def test_overlap_is_rejected_without_merging_authored_windows():
    with pytest.raises(ValueError, match='overlap'):
        _expand([_window(480, 600), _window(540, 660)])


def test_dst_keeps_local_window_at_the_same_wall_time():
    result = expand_named_session_windows([_window(570, 960)], '2025-03-07', '2025-03-10',
                                         timezone='America/New_York', symbol='A')
    assert set(result.start.dt.tz_convert('America/New_York').dt.hour) == {9}
    assert set(result.start.dt.hour) == {13, 14}


def test_named_strategy_clock_closes_at_declared_window_and_keeps_full_source():
    from photontest.engine.source_clock import resolve_scheduled_clocks
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6,7,8) for hour,minute in ((8,30),(9,0),(9,30),(10,0),(10,30),(11,0))])
    frame = pd.DataFrame({key: 100. for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends,['A']], names=['date','symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    strategy = SimpleNamespace(decision_timeframe='1d', bar_size=None, session='early')
    context = resolve_scheduled_clocks(frame, options={'timeframe':'30m','sessions':{'early':'08:00 - 09:30'}}, strategies=[strategy])
    plan = context.strategy_plans[0]
    assert len(context.source_ends) == 18
    assert list(ends[plan.decision_mask]) == list(ends[2::6])
    assert list(plan.higher_timeframe_row_index[:6] >= 0) == [True,True,True,False,False,False]
    assert plan.next_execution_row[2] == 6


def test_named_daily_strategy_runs_at_short_close_through_public_engine():
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6,7,8) for hour,minute in ((8,30),(9,0),(9,30),(10,0),(10,30),(11,0))])
    prices = [100*day+i for day in (1,2,3) for i in range(1,7)]
    frame = pd.DataFrame({key: prices for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends,['A']], names=['date','symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    strategy = AdvancedStrategy(name='early', side='long', decision_timeframe='1d', session='early',
                                entry_setup='C == 103', entry_time='this_close', exit_rule='False',
                                qty_type='shares', quantity=1, max_positions=1)
    result = run_backtest(strategy, frame, options={'timeframe':'30m', 'sessions':{'early':'08:00 - 09:30'},
                          'working_orders_mode':'creation_time', 'liquidate_on_end':True})
    assert len(result['trades']) == 1
    trade = result['trades'][0]
    assert trade['entry_price'] == 103
    assert pd.Timestamp(trade['entry_timestamp']) == pd.Timestamp('2025-01-06 09:30Z')


def _heterogeneous_prepared(expression, field="quantity_expr"):
    from photontest import AdvancedStrategy
    from photontest.engine.expression_preparation import prepare_expressions
    from photontest.engine.source_clock import resolve_scheduled_clocks
    from photontest.shared_cache import SharedDataCache
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6,7,8) for hour,minute in ((8,30),(9,0),(9,30),(10,0),(10,30),(11,0))])
    values = [value for day in (1,2,3) for i in range(1,7) for value in (100*day+i,1000*day+i)]
    frame = pd.DataFrame({key: values for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends,['A','B']], names=['date','symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    strategy = AdvancedStrategy(name='mixed', side='long', decision_timeframe='1d', session='mixed',
                                entry_setup='False', exit_rule='False', **{field: expression})
    options = {'timeframe':'30m', 'sessions':{'mixed':'08:00 - 11:00, A 08:00 - 09:30'}}
    context = resolve_scheduled_clocks(frame, options=options, strategies=[strategy])
    prepared = prepare_expressions([strategy], {}, SharedDataCache.from_df(frame, dtype='float64'),
                                   options=options, clock_context=context)
    return prepared.generated_matrices[getattr(prepared.strategies[0], field)]


def test_heterogeneous_session_values_publish_on_each_symbols_own_close():
    import numpy as np
    result = _heterogeneous_prepared('C')
    np.testing.assert_allclose(result[[2,5,8,11]], [[103,float('nan')],[float('nan'),1006],[203,1006],[float('nan'),2006]], equal_nan=True)


def test_heterogeneous_offsets_count_symbol_bars_not_other_symbols_closes():
    import numpy as np
    result = _heterogeneous_prepared('C[1]')
    np.testing.assert_allclose(result[[8,11,14]], [[103,float('nan')],[float('nan'),1006],[203,1006]], equal_nan=True)


def test_heterogeneous_rank_reads_other_symbols_completed_values():
    import numpy as np
    result = _heterogeneous_prepared('#rank(C)')
    np.testing.assert_allclose(result[[2,5,8,11]], [[1,float('nan')],[float('nan'),1],[2,1],[float('nan'),1]], equal_nan=True)


def test_heterogeneous_daily_setup_freezes_each_symbols_previous_named_close():
    import numpy as np
    result = _heterogeneous_prepared('C < 1500', field='daily_setup')
    np.testing.assert_array_equal(result[6:12], [[True, True]] * 3 + [[False, True]] * 3)
    np.testing.assert_array_equal(result[12:18], [[True, False]] * 3 + [[False, False]] * 3)
    assert not result[:6].any()


def test_advanced_strategy_selector_survives_preparation_and_uses_own_clock():
    from photontest import AdvancedStrategy
    from photontest.engine.expression_preparation import prepare_expressions
    from photontest.engine.source_clock import resolve_scheduled_clocks
    from photontest.shared_cache import SharedDataCache
    import numpy as np
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:00Z' for day in (6,7,8) for hour in (9,10,11)])
    prices = [101,102,103,201,202,203,301,302,303]
    frame = pd.DataFrame({key: prices for key in 'OHLCV'}, index=pd.MultiIndex.from_product([ends, ['A']], names=['date','symbol']))
    frame.attrs.update(timeframe='1h', bar_label='end')
    strategy = AdvancedStrategy(name='selected', side='long', decision_timeframe='1d', entry_setup='True', exit_rule='False')
    strategy._selector_contract = {'universe': 'is_in_universe', 'score': 'C[1]', 'top_n': 1, 'freeze_time': '11:00'}
    # Three declared bars per day: a day completes at its own third bar (Q6; undeclared, it publishes on the
    # next day's first bar and score[5] would still read the day before).
    options = {'timeframe':'1h', 'bars_per_session':3}
    context = resolve_scheduled_clocks(frame, options=options, strategies=[strategy])
    prepared = prepare_expressions([strategy], {}, SharedDataCache.from_df(frame,dtype='float64'), options=options, clock_context=context)
    rewritten = prepared.strategies[0]._selector_contract
    assert rewritten['top_n'] == 1
    assert rewritten['freeze_time'] == '11:00'
    assert strategy._selector_contract['score'] == 'C[1]'
    score = prepared.generated_matrices[rewritten['score']][:,0]
    assert np.isnan(score[:5]).all()
    assert score[5] == 103


def test_named_include_list_membership_is_case_insensitive():
    result = _expand([_window(480, 960), _window(540, 600, list_name='BENCH')],
                     include_lists={'bench': ['a']})
    assert set(result.start.dt.hour) == {9}
    assert set(result.end.dt.hour) == {10}


def test_named_session_on_naive_uncalendared_source_reads_wall_clock_as_utc():
    # CSV data without a calendar or timezone has no zone: its
    # wall clock is read as UTC instead of crashing on a tz-naive window.
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}'
                             for day in (6,7,8) for hour,minute in ((8,30),(9,0),(9,30),(10,0),(10,30),(11,0))])
    prices = [100*day+i for day in (1,2,3) for i in range(1,7)]
    frame = pd.DataFrame({key: prices for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends,['A']], names=['date','symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    strategy = AdvancedStrategy(name='early', side='long', decision_timeframe='1d', session='early',
                                entry_setup='C == 103', entry_time='this_close', exit_rule='False',
                                qty_type='shares', quantity=1, max_positions=1)
    result = run_backtest(strategy, frame, options={'timeframe':'30m', 'sessions':{'early':'08:00 - 09:30'},
                          'working_orders_mode':'creation_time', 'liquidate_on_end':True})
    assert len(result['trades']) == 1
    trade = result['trades'][0]
    assert trade['entry_price'] == 103
    assert pd.Timestamp(trade['entry_timestamp']).tz_localize(None) == pd.Timestamp('2025-01-06 09:30')


# Uncalendared data under a named session: the Daily clock follows the observed
# day, while the declared windows stay the schedule. A day ends at its last bar
# only when that bar reaches the session's declared end; otherwise it is known
# complete when the next session starts and decides there (1e, as D17).

def _hourly(days, hours, *, tz='Z', base=None):
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:00{tz}' for day in days for hour in hours])
    prices = [100*(k+1) + hour for k, _day in enumerate(days) for hour in hours] if base is None else base
    frame = pd.DataFrame({key: prices for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends, ['A']], names=['date', 'symbol']))
    frame.attrs.update(timeframe='1h', bar_label='end')
    return frame


def _daily_clock(frame, session, **strategy):
    from photontest.engine.source_clock import resolve_scheduled_clocks
    strategy = SimpleNamespace(decision_timeframe='1d', bar_size=None, session='s', **strategy)
    return resolve_scheduled_clocks(frame, options={'timeframe': '1h', 'sessions': {'s': session}},
                                    strategies=[strategy])


def _decision_ends(frame, context, index=0):
    ends = frame.index.get_level_values(0)
    return [str(stamp) for stamp in ends[context.strategy_plans[index].decision_mask]]


def _run(frame, session, **fields):
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    params = dict(name='d', side='long', decision_timeframe='1d', exit_rule='False',
                  entry_time='next_open', qty_type='shares', quantity=1, max_positions=1)
    params.update(fields)
    options = {'timeframe': '1h', 'liquidate_on_end': True, 'working_orders_mode': 'creation_time'}
    if session is not None:
        params['session'] = 's'
        options['sessions'] = {'s': session}
    result = run_backtest(AdvancedStrategy(**params), frame, options=options)
    return [(pd.Timestamp(t['entry_timestamp']), t['entry_price']) for t in result['trades']]


def test_data_only_named_session_on_naive_source_runs():
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    frame = _hourly((6, 7, 8), range(10, 17), tz='')
    strategy = AdvancedStrategy(name='h', side='long', entry_setup='DayClose > 0', exit_rule='False',
                                qty_type='shares', quantity=1, max_positions=1)
    result = run_backtest(strategy, frame, options={
        'timeframe': '1h', 'liquidate_on_end': True, 'sessions': {'s': '0:00 - 24:00'},
        'data_definitions': {'DayClose': {'expression': 'C', 'bar_size': '1d', 'session': 's'}}})
    assert len(result['trades']) == 1


def test_wide_session_daily_decides_when_the_next_session_starts_and_withholds_final_day():
    frame = _hourly((6, 7, 8), range(10, 17))
    context = _daily_clock(frame, '0:00 - 24:00')
    # 16:00 is not the declared 24:00 end: each day is known complete at the next day's first bar.
    assert _decision_ends(frame, context) == ['2025-01-07 10:00:00+00:00', '2025-01-08 10:00:00+00:00']
    # Days reaching their declared end complete at their last bar, the final one too.
    assert _decision_ends(frame, _daily_clock(frame, '0:00 - 16:00')) == [
        '2025-01-06 16:00:00+00:00', '2025-01-07 16:00:00+00:00', '2025-01-08 16:00:00+00:00']
    # Stored windows stay the declared schedule (order lifetime, session values).
    windows = context.strategy_windows[0]
    assert set(windows.end.dt.hour) == {0} and set(windows.start.dt.hour) == {0}


@pytest.mark.parametrize('tz', ['Z', ''])
def test_wide_session_daily_decides_on_the_next_session(tz):
    # A session wider than the data (0:00 - 24:00 over 10:00-16:00 bars): the 1/6 decision happens on the
    # 1/7 first bar and fills at the next open, one bar later than without a session, where the equity
    # default of 7 hourly bars declares 16:00 as the end (RealTest fills both at the 1/7 first open).
    frame = _hourly((6, 7, 8), range(10, 17), tz=tz)
    trades = _run(frame, '0:00 - 24:00', entry_setup='C == 116')
    assert [(stamp.tz_localize(None), price) for stamp, price in trades] == [(pd.Timestamp('2025-01-07 10:00'), 211)]
    assert [(stamp.tz_localize(None) if stamp.tz else stamp, price)
            for stamp, price in _run(frame, None, entry_setup='C == 116')] == [(pd.Timestamp('2025-01-07 09:00'), 210)]


def test_wide_session_skips_days_without_bars_like_no_session():
    frame = _hourly((3, 6, 7), range(10, 17))  # Fri, Mon, Tue
    # Monday's C[1] reads Friday's close; Monday decides on Tuesday's first bar (see above).
    trades = _run(frame, '0:00 - 24:00', entry_setup='C[1] == 116')
    assert trades == [(pd.Timestamp('2025-01-07 10:00Z'), 311)]
    assert _run(frame, None, entry_setup='C[1] == 116') == [(pd.Timestamp('2025-01-07 09:00Z'), 310)]


def test_split_session_completes_per_window_and_keeps_declared_windows():
    frame = _hourly((6, 7), (10, 11, 12, 14, 15, 16))
    context = _daily_clock(frame, '9:00 - 12:00, 13:00 - 16:00')
    assert _decision_ends(frame, context) == ['2025-01-06 16:00:00+00:00', '2025-01-07 16:00:00+00:00']
    assert len(context.strategy_windows[0]) == 2 * 3  # day before, two days; two windows each


def test_overnight_session_daily_missing_its_tail_decides_on_the_next_session():
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:00Z'
                             for day, hours in ((6, (19, 20, 21, 22, 23)), (7, (0, 1, 2, 3, 19, 20, 21, 22, 23)),
                                                (8, (0, 1, 2, 3))) for hour in hours])
    frame = pd.DataFrame({key: 100. for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends, ['A']], names=['date', 'symbol']))
    frame.attrs.update(timeframe='1h', bar_label='end')
    # The 1/7 session ends 03:00, before its declared 09:00 end: it decides on the next session's first bar.
    assert _decision_ends(frame, _daily_clock(frame, '17:00 - 9:00')) == ['2025-01-07 19:00:00+00:00']


def test_intraday_named_clock_keeps_declared_grid():
    from photontest.engine.source_clock import resolve_scheduled_clocks
    frame = _hourly((6, 7), range(10, 17))
    strategy = SimpleNamespace(decision_timeframe='4h', bar_size=None, session='s')
    context = resolve_scheduled_clocks(frame, options={'timeframe': '1h', 'sessions': {'s': '0:00 - 24:00'}},
                                       strategies=[strategy])
    # 0:00-anchored 4h grid: 12:00-16:00 is complete, 08:00-12:00 lacks its 09:00 bar.
    assert _decision_ends(frame, context) == ['2025-01-06 16:00:00+00:00', '2025-01-07 16:00:00+00:00']


@pytest.mark.parametrize('fields', [
    dict(entry_setup='EndOfWeek > 0'),
    dict(entry_setup='RankN(1, EndOfWeek, 1) > 0'),
    dict(entry_setup='PercentRankN(2, EndOfWeek) > 0'),
    dict(entry_setup='WeekEnd > 0'),
    dict(decision_timeframe='1h', entry_setup='True', daily_setup='BarsLeft >= 0'),
])
def test_observed_daily_named_clock_rejects_session_forecasts(fields):
    frame = _hourly((6, 7, 8), range(10, 17))
    extra = {}
    if 'WeekEnd' in fields['entry_setup']:
        extra = {'data_definitions': {'WeekEnd': {'expression': 'EndOfWeek', 'bar_size': '1d', 'session': 's'}}}
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    params = dict(name='d', side='long', decision_timeframe='1d', session='s', exit_rule='False',
                  qty_type='shares', quantity=1, max_positions=1)
    params.update(fields)
    with pytest.raises(ValueError, match='requires declared calendar boundaries'):
        run_backtest(AdvancedStrategy(**params), frame,
                     options={'timeframe': '1h', 'sessions': {'s': '0:00 - 24:00'}, **extra})


def test_observed_daily_close_keeps_straddling_bar_rejection():
    frame = _hourly((6, 7), (10, 11, 12))  # 09:00-12:00 bars against a 09:30 open
    with pytest.raises(ValueError, match='straddles'):
        _daily_clock(frame, '9:30 - 12:00')


# Native RealTest 2.0.99.22 controls: bars 10:00..16:00 labelled at bar end, Daily
# strategies entering NextOpen. D16 needs day 1 to close on 16:00, D15 on 15:00.
# Native closes a day at its last observed bar; PhotonTest (1e) only when that bar
# reaches the declared session end, else the day decides on the next session's
# first bar and fills one bar later (documented difference; native kept as reference).
NATIVE_SESSION_EDGES = [
    (None, [], ('D16', '2024-01-09 09:00', 2100), None),
    ('9:00 - 16:00', [], ('D16', '2024-01-09 09:00', 2100), None),
    ('9:00 - 16:00', [(2, 10)], ('D16', '2024-01-09 10:00', 2110), None),
    ('9:00 - 16:00', [(1, 16)], ('D15', '2024-01-09 09:00', 2100), ('D15', '2024-01-09 10:00', 2110)),
    ('0:00 - 24:00', [], ('D16', '2024-01-09 09:00', 2100), ('D16', '2024-01-09 10:00', 2110)),
    ('0:00 - 24:00', [(2, 10)], ('D16', '2024-01-09 10:00', 2110), ('D16', '2024-01-09 11:00', 2120)),
    ('0:00 - 24:00', [(1, 16)], ('D15', '2024-01-09 09:00', 2100), ('D15', '2024-01-09 10:00', 2110)),
]


@pytest.mark.parametrize('session, dropped, native, photontest', NATIVE_SESSION_EDGES)
def test_session_edges_match_native_realtest(session, dropped, native, photontest):
    expected = photontest or native
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    rows, index = [], []
    for k, day in enumerate(('2024-01-08', '2024-01-09', '2024-01-10', '2024-01-11'), start=1):
        for hour in range(10, 17):
            if (k, hour) not in dropped:
                o = k*1000 + hour*10
                index.append(pd.Timestamp(f'{day} {hour}:00'))
                rows.append((o, o + 5, o - 5, o + 1, 1e5))
    frame = pd.DataFrame(rows, columns=list('OHLCV'),
                         index=pd.MultiIndex.from_product([pd.DatetimeIndex(index), ['AAA']], names=['date', 'symbol']))
    frame.attrs.update(timeframe='1h', bar_label='end')
    extra = {'session': 's'} if session else {}
    strategies = [AdvancedStrategy(name=name, side='long', decision_timeframe='1d', entry_setup=f'C = {close}',
                                   exit_rule='False', entry_time='next_open', qty_type='shares', quantity=1,
                                   max_positions=1, **extra)
                  for name, close in (('D16', 1161), ('D15', 1151))]
    options = {'timeframe': '1h', 'liquidate_on_end': True, **({'sessions': {'s': session}} if session else {})}
    results = run_backtest(strategies, frame, options=options)
    trades = [(result['strategy_name'], pd.Timestamp(trade['entry_timestamp']).tz_localize(None), trade['entry_price'])
              for result in results if result['strategy_name'] != 'PORTFOLIO' for trade in result['trades']]
    name, stamp, price = expected
    assert trades == [(name, pd.Timestamp(stamp), price)]


def test_a_session_in_the_dst_gap_after_the_data_still_resolves():
    # The month counters read the named schedule past the last bar; a window that does not exist on a later DST day
    # (02:30 New York on 2025-03-09) must not stop a run whose bars end before it.
    from photontest.engine.source_clock import resolve_named_symbol_windows, resolve_scheduled_clocks
    ends = pd.DatetimeIndex([f'2025-02-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (25, 26, 27, 28) for hour, minute in ((15, 0), (15, 30), (16, 0))])
    frame = pd.DataFrame({key: 100. for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends, ['A']], names=['date', 'symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    options = {'timeframe': '30m', 'calendar': 'XNYS', 'sessions': {'s': '02:30 - 04:00, 09:30 - 10:30'}}
    strategy = SimpleNamespace(decision_timeframe='1d', bar_size=None, session='s')
    context = resolve_scheduled_clocks(frame, options=options, strategies=[strategy])
    (view,) = resolve_named_symbol_windows(context, ['A'], 's', options)
    assert len(view) == 5 and context.strategy_plans[0] is not None  # Feb 24 (the day before the first bar) to 28
