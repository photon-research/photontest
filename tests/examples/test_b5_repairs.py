from pathlib import Path

import numpy as np
import pandas as pd

from examples.strategy_library.crypto.binance_momentum import add_liquidity_rank
from photontest.pts_parser import parse_pts_file


def test_crypto_volume_rank_is_lagged_and_prefix_invariant():
    dates = pd.bdate_range('2024-01-02', periods=6)
    idx = pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'symbol'])
    data = pd.DataFrame({'C': 1., 'V': [10, 1, 10, 1, 1, 10000, 1, 10000, 1, 10000, 1, 10000]}, index=idx)
    ranked = add_liquidity_rank(data, lookback=2)
    # Today's enormous B volume must not affect today's ranking.
    assert ranked.loc[(dates[2], 'A'), 'liquidity_rank'] == 1
    assert ranked.loc[(dates[2], 'B'), 'liquidity_rank'] == 2
    assert np.isinf(ranked.loc[(dates[1], 'A'), 'liquidity_rank'])
    assert ranked.loc[(dates[3], 'B'), 'liquidity_rank'] == 1
    prefix = data.loc[data.index.get_level_values('date') <= dates[2]]
    pd.testing.assert_series_equal(add_liquidity_rank(prefix, lookback=2)['liquidity_rank'], ranked.loc[prefix.index, 'liquidity_rank'])
    future = data.copy()
    future.loc[future.index.get_level_values('date') > dates[2], 'V'] = 999999
    pd.testing.assert_series_equal(add_liquidity_rank(future, lookback=2).loc[prefix.index, 'liquidity_rank'], ranked.loc[prefix.index, 'liquidity_rank'])


def test_orb_uses_completed_observations_and_close_exit():
    path = Path(__file__).resolve().parents[2] / 'examples/dsl_strategies/pts/intraday_opening_range.pts'
    cfg, notes = parse_pts_file(path)
    assert not [n for n in notes if n.level == 'error']
    assert cfg['engine_options']['use_prev_bar_for_entries'] is True
    assert cfg['library']['or_high'] == 'SessionHigh[1]'
    assert cfg['library']['or_low'] == 'SessionLow[1]'
    for strategy in cfg['strategies']:
        assert strategy['exit_time'] == 'this_close'
        assert 'SessionBarNum > 6' in strategy['entry_setup']


def test_deterministic_order_example_executes_every_order_path():
    from examples.advanced_order_strategies import main
    main()  # The runnable lesson asserts kind, price and signal/fill bar for all seven cases.


def test_retired_bybit_fixture_binds_caller_symbols():
    import runpy
    path = Path(__file__).resolve().parents[2] / 'tests/integration/fixtures/bybit_demo_smoke.py'
    factory = runpy.run_path(str(path))['create_strategies']
    assert factory(['DEMO'])[0].symbols == ['DEMO']
