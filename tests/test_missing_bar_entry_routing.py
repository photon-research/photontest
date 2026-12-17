import numpy as np
import pytest

from photontest.order_timing import build_next_open_source_rows


@pytest.mark.parametrize("carry", [False, True])
def test_missing_destination_routes_only_from_observed_signal_bar(carry):
    available = np.array([[1, 0], [0, 1], [0, 1], [1, 1], [1, 0]], dtype=bool)
    rows = build_next_open_source_rows(
        np.ones(5, dtype=bool), np.array([1, 2, 3, 4, -1]),
        bar_available=available, carry_missing=carry,
    )
    expected = np.array([[-1, -1], [-1, -1], [-1, 1],
                         [0 if carry else -1, 2], [3, -1]])
    np.testing.assert_array_equal(rows, expected)
    assert not rows.flags.writeable


def test_present_bar_is_not_skipped_by_missing_bar_routing():
    # Availability deliberately has no volume or universe filter: their gates
    # must reject on this bar rather than postpone an order to another bar.
    rows = build_next_open_source_rows(
        [True, False, False], [1, 2, -1],
        bar_available=np.ones((3, 1), dtype=bool), carry_missing=True,
    )
    np.testing.assert_array_equal(rows[:, 0], [-1, 0, -1])


def test_missing_bar_routing_preserves_collision_error():
    with pytest.raises(ValueError, match="multiple scheduled decisions"):
        build_next_open_source_rows(
            [True, True, False], [2, 2, -1],
            bar_available=np.ones((3, 1), dtype=bool), carry_missing=True,
        )


@pytest.mark.parametrize('scheduled', [False, True])
@pytest.mark.parametrize('timeframe', ['1d', '1h'])
@pytest.mark.parametrize('policy', [None, False, True])
@pytest.mark.parametrize('mode', ['creation_time'])
def test_gap_next_open_uses_native_clock_policy(timeframe, policy, mode, scheduled):
    from pathlib import Path
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    fixtures = Path(__file__).parent / 'fixtures' / 'rts_compatibility'
    raw = pd.read_csv(fixtures / ('bar_policy.csv' if timeframe == '1h' else 'bar_policy_daily.csv'))
    dates = raw.pop('Date')
    if 'Time' in raw:
        dates = dates + ' ' + raw.pop('Time')
    symbols = raw.pop('Symbol')
    data = raw.rename(columns=dict(Open='O', High='H', Low='L', Close='C', Volume='V'))
    data.index = pd.MultiIndex.from_arrays([pd.to_datetime(dates), symbols], names=['date', 'symbol'])
    data = data.sort_index()
    data.attrs.update(timeframe=timeframe, bar_label='end')
    strategy = AdvancedStrategy(
        name='probe', side='long', qty_type='shares', quantity=1, max_positions=10,
        entry_setup='BarTime == 900' if timeframe == '1h' else 'BarDate == 20250106',
        entry_time='next_open', exit_rule='BarsHeld >= 1', exit_time='next_open',
    )
    strategy.allow_missing_bar = policy
    if scheduled:
        strategy.decision_timeframe = timeframe
    result = run_backtest(strategy, data, 100000, {
        'timeframe': timeframe, 'bar_label': 'end', 'time_index_guard': 'off',
        'allocator_mode': 'realtest', 'selector_mode': 'realtest',
        'working_orders_mode': mode, 'qty_round_step': 0, 'liquidate_on_end': True,
        **({'data_definitions': {'Present': {'expression': 'C', 'bar_size': timeframe}}} if scheduled else {}),
    })
    trades = {trade['symbol']: trade for trade in result['trades']}
    assert trades['REGULAR']['entry_date'] == 1
    carries = policy is not None and (timeframe == '1h' or policy)
    assert ('GAP' in trades) == carries
    if carries:
        assert trades['GAP']['entry_date'] == 2


def test_carried_candidate_keeps_all_prepared_source_fields():
    from photontest import AdvancedStrategy
    from photontest.engine.compiler import compile_portfolio
    values = np.array([[100.0], [np.nan], [120.0], [130.0]])
    strategy = AdvancedStrategy(
        name='carry', side='long', qty_type='shares', quantity=1,
        quantity_expr='C / 10', entry_setup='C == 100', setup_score='C',
        category='C', entry_limit='C + 5', entry_score='C + 1',
        entry_time='next_open', exit_rule='False', allow_missing_bar=True,
    )
    portfolio = compile_portfolio([strategy],
        {**{field: values.copy() for field in ['O', 'H', 'L', 'C']}, 'V': np.ones_like(values)},
        options={'timeframe': '1d'}, initial_capital=10000,
    )
    compiled = portfolio.strategies[0]
    assert compiled.execution_source_rows is None
    assert compiled.entry_source_rows[2, 0] == 0
    assert compiled.entry_signals[2, 0]
    assert portfolio.setup_scores_packed.at(0, 2, 0) == 100
    assert compiled.quantity_matrix[2, 0] == 10
    assert compiled.entry_limit[2, 0] == 105
    assert compiled.entry_score_matrix[2, 0] == 101


@pytest.mark.parametrize('mode', ['creation_time'])
@pytest.mark.parametrize('runtime_skip', [False, True])
def test_carried_setup_skip_and_qty_final_keep_signal_data(mode,  runtime_skip):
    from photontest import AdvancedStrategy
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    values = np.array([[100.0], [np.nan], [200.0], [210.0]])
    strategy = AdvancedStrategy(
        name='carry', side='long', qty_type='shares', quantity=1,
        entry_setup='C == 100', setup_skip='C != 100' + (' & PosCount >= 0' if runtime_skip else ''),
        qty_final='C / 10', entry_time='next_open', exit_rule='False',
        allow_missing_bar=True,
    )
    options = {'timeframe': '1d', 'allocator_mode': 'realtest', 'selector_mode': 'realtest',
               'working_orders_mode': mode,
               'qty_round_step': 0, 'liquidate_on_end': True}
    portfolio = compile_portfolio([strategy],
        {**{field: values.copy() for field in ['O', 'H', 'L', 'C']}, 'V': np.ones_like(values)},
        options=options, initial_capital=10000,
    )
    result = run_simulation(portfolio, options=options)
    assert len(result.trades[0]) == 1
    assert result.trades[0][0]['shares'] == 10


@pytest.mark.parametrize('policy', [False, True])
@pytest.mark.parametrize('mode', ['creation_time'])
@pytest.mark.parametrize('touch_returned_bar', [False, True])
def test_intraday_gap_order_expires_after_first_available_bar(policy, mode, touch_returned_bar):
    """Native 0a481af1: a later touch must not revive an expired entry."""
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    times = pd.date_range('2025-01-06 09:00', periods=5, freq='h')
    rows = []
    for i, timestamp in enumerate(times):
        rows.append((timestamp, 'CLOCK', 100, 101, 100, 100, 1000))
        if i != 1:
            low = 99 if i >= 3 or (i == 2 and touch_returned_bar) else 100
            rows.append((timestamp, 'GAP', 100, 101, low, 100, 1000))
    data = pd.DataFrame(rows, columns=['date', 'symbol', 'O', 'H', 'L', 'C', 'V']).set_index(['date', 'symbol']).sort_index()
    data.attrs.update(timeframe='1h', bar_label='end')
    strategy = AdvancedStrategy(
        name='probe', side='long', qty_type='shares', quantity=1, max_positions=10,
        entry_setup='BarTime == 900', entry_limit='C - 1', entry_time='intraday',
        exit_rule='False', allow_missing_bar=policy,
    )
    result = run_backtest(strategy, data, 100000, {
        'timeframe': '1h', 'bar_label': 'end', 'time_index_guard': 'off',
        'allocator_mode': 'realtest', 'selector_mode': 'realtest',
        'working_orders_mode': mode, 'qty_round_step': 0, 'liquidate_on_end': True,
    })
    trades = [trade for trade in result['trades'] if trade['symbol'] == 'GAP']
    assert len(trades) == int(touch_returned_bar)
    if trades:
        assert trades[0]['entry_date'] == 2
