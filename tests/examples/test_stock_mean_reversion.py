import importlib.util

import numpy as np
import pandas as pd
import pytest


def test_stock_mean_reversion_membership_next_open_and_close_exit():
    module = 'examples.strategy_library.stocks.stock_mean_reversion'
    assert importlib.util.find_spec(module) is not None, 'stock example is missing'
    from examples.strategy_library.stocks.stock_mean_reversion import ENGINE_OPTIONS, create_strategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range('2020-01-01', periods=240)
    close = np.linspace(70, 100, len(dates))
    close[220:225] = [98, 96, 94, 95, 101]
    frames = []
    for symbol, member in [('AAA', True), ('BBB', True), ('OUT', False)]:
        frame = pd.DataFrame({'O': close + .2, 'H': close + 1, 'L': close - 1,
                              'C': close, 'V': 1e6, 'pit_member': member}, index=dates)
        if member:
            frame.loc[dates[224]:, 'pit_member'] = False
        if symbol == 'BBB':
            frame.loc[dates[220:223], ['O', 'H', 'L', 'C']] += .3
        frame['symbol'] = symbol
        frames.append(frame)
    data = pd.concat(frames).rename_axis('date').reset_index().set_index(['date', 'symbol']).sort_index()
    result = run_backtest(create_strategy(max_positions=1), data, 100000,
                          {**ENGINE_OPTIONS, 'bar_core': 'off'})
    trades = result['trades']
    assert trades
    assert {t['symbol'] for t in trades} == {'AAA'}
    first = trades[0]
    assert dates[first['entry_date']].date() == dates[223].date()
    assert first['raw_entry_price'] == pytest.approx(data.loc[(dates[223], 'AAA'), 'O'])
    assert dates[first['exit_date']].date() == dates[224].date()
    assert first['raw_exit_price'] == pytest.approx(101)
    assert first['shares'] * first['raw_entry_price'] / first['allocation_basis'] == pytest.approx(.10)

    # A still-weak close must time out on held session ten, including entry.
    time_data = data.loc[data.index.get_level_values('symbol') == 'AAA'].copy()
    for i in range(224, len(dates)):
        c = 95 - .5 * (i - 223)
        time_data.loc[(dates[i], 'AAA'), ['O', 'H', 'L', 'C']] = [c+.2, c+1, c-1, c]
    timed = run_backtest(create_strategy(max_positions=1), time_data, 100000,
                         {**ENGINE_OPTIONS, 'bar_core': 'off'})['trades'][0]
    assert timed['entry_date'] == 223
    assert timed['exit_date'] == 232
