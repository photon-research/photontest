import importlib.util

import numpy as np
import pandas as pd


def test_stock_monthly_momentum_reenters_and_regime_flattens():
    module = 'examples.strategy_library.stocks.stock_monthly_momentum'
    assert importlib.util.find_spec(module) is not None, 'stock example is missing'
    from examples.strategy_library.stocks.stock_monthly_momentum import ENGINE_OPTIONS, create_strategy, prepare_data
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range('2020-01-01', '2021-06-04')
    frames = []
    for symbol, slope, member in [('AAA', .2, True), ('BBB', .1, True), ('OUT', .4, False), ('SPY', .1, False)]:
        close = 80 + slope * np.arange(len(dates))
        if symbol == 'SPY':
            close[dates >= '2021-05-28'] = 70
        frame = pd.DataFrame({'O': close - 1, 'H': close + 1, 'L': close - 1,
                              'C': close, 'V': 1e6, 'pit_member': member}, index=dates)
        frame['symbol'] = symbol
        frames.append(frame)
    data = pd.concat(frames).rename_axis('date').reset_index().set_index(['date', 'symbol']).sort_index()
    data = prepare_data(data)
    # At Jan 2021's close, the score ends at Dec 2020 and starts at Jan 2020.
    end = dates[dates < '2021-01-01'][-1]
    start = dates[dates < '2020-02-01'][-1]
    assert np.isclose(data.loc[(pd.Timestamp('2021-01-29'), 'AAA'), 'momentum_12_1'],
                      data.loc[(end, 'AAA'), 'C'] / data.loc[(start, 'AAA'), 'C'] - 1)
    result = run_backtest(create_strategy(n_held=1), data, 100000,
                          {**ENGINE_OPTIONS, 'bar_core': 'off'})
    trades = result['trades']
    assert {t['symbol'] for t in trades} == {'AAA'}
    entries = [dates[t['entry_date']].date() for t in trades]
    assert entries == [pd.Timestamp(d).date() for d in ['2021-02-01', '2021-03-01', '2021-04-01', '2021-05-03']]
    assert dates[trades[-1]['exit_date']].date() == pd.Timestamp('2021-06-01').date()

    # A late-starting SPY must not use a partial 200-session regime average.
    late = data.loc[(data.index.get_level_values('symbol') != 'SPY') |
                    (data.index.get_level_values('date') >= '2021-01-01')].copy()
    late = prepare_data(late)
    no_regime = run_backtest(create_strategy(n_held=1), late, 100000,
                             {**ENGINE_OPTIONS, 'bar_core': 'off'})
    assert no_regime['trades'] == []

    # An interior missing SPY session must also disable its partial SMA.
    gap = data.loc[~((data.index.get_level_values('symbol') == 'SPY') &
                     (data.index.get_level_values('date') == pd.Timestamp('2021-01-15')))].copy()
    gap = prepare_data(gap)
    incomplete = run_backtest(create_strategy(n_held=1), gap, 100000,
                              {**ENGINE_OPTIONS, 'bar_core': 'off'})
    assert incomplete['trades'] == []
