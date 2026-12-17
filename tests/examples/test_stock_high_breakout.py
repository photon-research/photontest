import importlib.util

import numpy as np
import pandas as pd


def test_stock_high_breakout_uses_close_watermark_and_next_open():
    module = 'examples.strategy_library.stocks.stock_high_breakout'
    assert importlib.util.find_spec(module) is not None, 'stock example is missing'
    from examples.strategy_library.stocks.stock_high_breakout import ENGINE_OPTIONS, create_strategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range('2020-01-01', periods=285)
    close = 70 + .1 * np.arange(len(dates))
    close[270:] = close[269] - .8 * np.arange(1, 16)
    frames = []
    for symbol, member in [('AAA', True), ('LOW', True), ('OUT', False)]:
        frame = pd.DataFrame({'O': close + .1, 'H': close + .5, 'L': close - .5,
                              'C': close, 'V': 1e5 if symbol == 'LOW' else 1e6,
                              'pit_member': member}, index=dates)
        if member:
            frame.loc[dates[264]:, 'pit_member'] = False
        # A large intraday high is deliberately NOT the trailing close watermark.
        frame.loc[dates[260], 'H'] = close[260] + 20
        # Opening fills must also stay out of the highest-completed-close state.
        frame.loc[dates[253], 'O'] = close[253] + 12
        frame.loc[dates[253], 'H'] = close[253] + 12.5
        frame['symbol'] = symbol
        frames.append(frame)
    data = pd.concat(frames).rename_axis('date').reset_index().set_index(['date', 'symbol']).sort_index()
    result = run_backtest(create_strategy(max_positions=1), data, 100000,
                          {**ENGINE_OPTIONS, 'bar_core': 'off'})
    trades = result['trades']
    assert len(trades) == 1
    trade = trades[0]
    assert trade['symbol'] == 'AAA'
    assert dates[trade['entry_date']].date() == dates[253].date()
    assert dates[trade['exit_date']].date() > dates[273].date()
    exit_day = dates[trade['exit_date']]
    assert np.isclose(trade['raw_exit_price'], data.loc[(exit_day, 'AAA'), 'O'])
