from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.data import load_binance_vision_offset_daily, load_binance_vision_offset_daily_many
from photontest.data_sources import registry
from photontest.engine.run import run_backtest
from photontest.metrics import calculate_metrics
from photontest.result_contract import validate_sleeve_options
from photontest.sleeves import run_sleeves, _run_sleeves, combine_sleeves


@pytest.fixture
def provider(monkeypatch):
    dates = pd.date_range('2024-01-01', periods=288 * 9, freq='5min', tz='UTC')
    price = 100 + np.arange(len(dates)) / 200
    raw = pd.DataFrame({'date': dates, 'symbol': 'BTCUSDT', 'O': price,
                        'H': price + 1, 'L': price - 1, 'C': price + .2, 'V': 1000.})
    other = raw.assign(symbol='ETHUSDT')
    raw = pd.concat([raw, other]).set_index(['date', 'symbol']).sort_index()

    class Provider:
        sync_calls = []
        load_calls = []

        def ensure_synced(self, **kwargs):
            self.sync_calls.append(kwargs)
            return SimpleNamespace(status='completed', success=True)

        def load(self, **kwargs):
            self.load_calls.append(kwargs)
            return raw.loc[raw.index.get_level_values('symbol').isin(kwargs['symbols'])].copy()

    instance = Provider()
    requests = []
    monkeypatch.setattr(registry, 'get_provider', lambda name, params: requests.append((name, params)) or instance)
    instance.requests = requests
    return instance


def config(offsets=-40):
    return {
        'strategies': [AdvancedStrategy(name='trend', side='long', entry_setup='True',
                       exit_rule='bars_held >= 2', qty_type='percent', quantity=.5,
                       max_positions=1)],
        'initial_capital': 10000.,
        'portfolio_options': {'bar_offset_minutes': offsets},
        'engine_options': {'market': 'crypto', 'trading_days_per_year': 365,
                           'fee_bps': 2, 'slippage_bps': 1,
                           'qty_round_step': .00000001},
    }


def load_args():
    return dict(symbols=['BTCUSDT', 'ETHUSDT'], start='2024-01-01', end='2024-01-09', sync=False)


def account(result):
    return next(r for r in result if r['strategy_name'] == 'PORTFOLIO') if isinstance(result, list) else result


def test_configuration_validation():
    assert validate_sleeve_options({'bar_offset_minutes': [-10, -40]}) == ([-10, -40], [.5, .5])
    assert validate_sleeve_options({'bar_offset_minutes': -40}) == ([-40], [1.])
    assert validate_sleeve_options({'bar_offset_minutes': [-40], 'sleeve_weights': [1]}) == ([-40], [1.])


@pytest.mark.parametrize('options', [
    {'bar_offset_minutes': []}, {'bar_offset_minutes': [-10, -10]},
    {'bar_offset_minutes': [True]}, {'bar_offset_minutes': [-3]},
    {'bar_offset_minutes': [-10, -40], 'sleeve_weights': [1]},
    {'bar_offset_minutes': [-10, -40], 'sleeve_weights': [0, 1]},
    {'bar_offset_minutes': [-10, -40], 'sleeve_weights': [.3, .3]},
    {'bar_offset_minutes': [-10], 'sleeve_weights': [float('nan')]},
    {'bar_offset_minutes': [-10], 'sleeve_weights': [True]},
])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        validate_sleeve_options(options)


def test_one_element_is_exact_scalar_run(provider):
    cfg = config([-40])
    data = load_binance_vision_offset_daily(offset_minutes=-40, market='um', **load_args())
    expected = run_backtest(cfg['strategies'], data, cfg['initial_capital'],
                            options={**cfg['engine_options'], 'bar_offset_minutes': -40})
    actual = run_sleeves(cfg, **load_args())
    np.testing.assert_equal(actual, expected)
    np.testing.assert_equal(calculate_metrics(account(actual)), calculate_metrics(account(expected)))


def test_prepare_called_once_with_each_offset_frame(provider):
    seen = []

    def prepare(offset, frame):
        seen.append((offset, frame))
        assert all(frame.index.get_level_values('date').minute == 60 + offset)
        return frame.assign(allow_entry=True), {}

    cfg = config([-10, -40])
    cfg['strategies'][0].entry_setup = 'allow_entry'
    result = run_sleeves(cfg, prepare=prepare, **load_args())
    assert [offset for offset, frame in seen] == [-10, -40]
    assert seen[0][1] is not seen[1][1]
    assert result['trades']


def test_singleton_with_prepare_equals_prepared_scalar(provider):
    def prepare(offset, frame):
        assert offset == -40
        return frame.assign(allow_entry=True), {'fee_bps': 7}

    cfg = config([-40])
    cfg['strategies'][0].entry_setup = 'allow_entry'
    data = load_binance_vision_offset_daily(offset_minutes=-40, market='um', **load_args())
    data, extra = prepare(-40, data)
    expected = run_backtest(cfg['strategies'], data, cfg['initial_capital'],
        options={**cfg['engine_options'], **extra, 'bar_offset_minutes': -40})
    actual = run_sleeves(cfg, prepare=prepare, **load_args())
    np.testing.assert_equal(actual, expected)


def test_linearity_and_combined_account(provider):
    cfg = config()
    full = account(run_sleeves(cfg, **load_args()))
    combined = _run_sleeves(cfg, [-40] * 4, [.25] * 4, **load_args())
    np.testing.assert_allclose(combined['equity_curve'], full['equity_curve'], atol=.0001, rtol=0)
    assert len(combined['trades']) == 4 * len(full['trades'])
    for sleeve in combined['sleeves']:
        assert sleeve['result']['initial_capital'] == 2500.
    np.testing.assert_array_equal(combined['equity_curve'],
        np.sum([s['result']['equity_curve'] for s in combined['sleeves']], axis=0))
    assert combined['trading_days_per_year'] == 365
    np.testing.assert_equal(combined['metrics'], calculate_metrics(combined))
    assert all(t['strategy'] == 'trend' and t['sleeve'] in range(4) for t in combined['trades'])


def test_all_offsets_share_sync_and_symbol_chunks(provider):
    actual = run_sleeves(config([-10, -40]), **{**load_args(), 'sync': True}, chunk_size=1)
    assert len(provider.sync_calls) == 1
    assert len(provider.load_calls) == 2
    assert all(len(call['symbols']) == 1 for call in provider.load_calls)
    assert provider.requests == [('binancevision', {'market': 'um', 'interval': '5m'})]
    assert len(actual['trades']) == sum(len(s['result']['trades']) for s in actual['sleeves'])
    assert actual['bar_dates'][0] == pd.Timestamp('2024-01-02', tz='UTC')


@pytest.mark.parametrize('offset', [-10, -40])
def test_offset_loader_joins_funding_at_bar_close(provider, tmp_path, monkeypatch, offset):
    from photontest.data_sources import binance_funding_rates as funding
    path = tmp_path / 'funding.parquet'
    pd.DataFrame({'funding_rate': [.01, .02, .04]},
        index=pd.to_datetime(['2024-01-02 23:00', '2024-01-02 23:55', '2024-01-03 08:00'], utc=True)).to_parquet(path)
    monkeypatch.setattr(funding, '_symbol_path', lambda market, symbol: path)
    monkeypatch.setattr(funding, '_manifest_path', lambda market: tmp_path / 'manifest.json')
    frames = load_binance_vision_offset_daily_many(['BTCUSDT', 'ETHUSDT'], [offset],
        '2024-01-01', '2024-01-09', sync=True, include_funding_rates=True)
    close = pd.Timestamp('2024-01-03', tz='UTC') + pd.Timedelta(minutes=offset)
    result = frames[offset]
    assert result.loc[(close, 'BTCUSDT'), 'funding_rate'] == .01
    assert result.loc[(close + pd.Timedelta(days=1), 'BTCUSDT'), 'funding_rate'] == pytest.approx(.06)
    assert pd.isna(result.loc[(close + pd.Timedelta(days=2), 'BTCUSDT'), 'funding_rate'])  # missing stays NaN, as on the UTC path
    assert provider.sync_calls[0]['include_funding_rates'] is True


def test_sleeves_default_charges_available_funding_and_warns_once(provider, tmp_path, monkeypatch):
    from photontest.data_sources import binance_funding_rates as funding

    monkeypatch.setattr(funding, '_manifest_path', lambda market: tmp_path / 'manifest.json')
    monkeypatch.setattr(funding, '_symbol_path', lambda market, symbol: tmp_path / f'{symbol}.parquet')
    stamps = pd.date_range('2024-01-02 08:00', periods=7, tz='UTC')
    pd.DataFrame({'funding_rate': .01}, index=stamps).to_parquet(tmp_path / 'BTCUSDT.parquet')
    cfg = config([-10, -40])
    with pytest.warns(UserWarning, match='missing for 1 symbol.*ETHUSDT') as caught:
        funded = run_sleeves(cfg, **load_args())
    assert len([warning for warning in caught if 'funding' in str(warning.message).lower()]) == 1
    cfg['engine_options']['accrue_funding'] = False
    unfunded = run_sleeves(cfg, **load_args())
    for charged, free in zip(funded['sleeves'], unfunded['sleeves']):
        assert charged['result']['final_equity'] < free['result']['final_equity']
    assert funded['final_equity'] < unfunded['final_equity']


@pytest.mark.parametrize('qty_type', ['shares', 'dollars'])
def test_fixed_quantity_refused_before_data(provider, qty_type):
    cfg = config([-10, -40])
    cfg['strategies'][0].qty_type = qty_type
    with pytest.raises(ValueError, match='sizing'):
        run_sleeves(cfg, **load_args())
    assert provider.load_calls == []


def test_fixed_sizing_capital_refused(provider):
    cfg = config([-10, -40])
    cfg['engine_options']['fixed_sizing_capital'] = 10000.
    with pytest.raises(ValueError, match='fixed_sizing_capital'):
        run_sleeves(cfg, **load_args())
    assert provider.load_calls == []


def test_hourly_strategy_refused(provider):
    cfg = config([-10, -40])
    cfg['strategies'][0].bar_size = '1h'
    with pytest.raises(ValueError, match='daily'):
        run_sleeves(cfg, **load_args())
    assert provider.load_calls == []


def sleeve_result(dates, equity, gross, capital):
    return {'bar_dates': list(pd.to_datetime(dates, utc=True)), 'equity_curve': equity,
            'gross_exposure_frac': gross, 'net_exposure_frac': gross,
            'long_exposure_frac': gross, 'short_exposure_frac': [0.] * len(dates),
            'initial_capital': capital, 'final_equity': equity[-1],
            'trades': [], 'trading_days_per_year': 365, 'strategy_name': 'trend'}


def test_closed_sessions_cash_before_start_and_notional_exposure():
    first = sleeve_result(['2024-01-02 23:50', '2024-01-03 23:50', '2024-01-04 23:50'],
                          [100., 110., 120.], [.5, 1., 0.], 100.)
    second = sleeve_result(['2024-01-03 23:20', '2024-01-04 23:20'], [300., 330.], [.2, .4], 300.)
    result = combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)
    assert result['equity_curve'] == [400., 410., 450.]
    assert result['bar_dates'] == list(pd.date_range('2024-01-02', periods=3, tz='UTC'))
    np.testing.assert_allclose(result['gross_exposure_frac'], [50 / 400, 170 / 410, 132 / 450])


def test_missing_mark_with_open_position_refused():
    first = sleeve_result(['2024-01-02 23:50', '2024-01-04 23:50'], [100., 120.], [1., 0.], 100.)
    second = sleeve_result(['2024-01-02 23:20', '2024-01-03 23:20', '2024-01-04 23:20'],
                           [300., 300., 300.], [0., 0., 0.], 300.)
    with pytest.raises(ValueError, match='missing.*mark'):
        combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)


def test_flat_sleeve_can_keep_cash_through_missing_session_and_tail():
    first = sleeve_result(['2024-01-02 23:50', '2024-01-04 23:50'], [100., 120.], [0., 0.], 100.)
    second = sleeve_result(['2024-01-02 23:20', '2024-01-03 23:20', '2024-01-04 23:20', '2024-01-05 23:20'],
                           [300., 300., 300., 330.], [0., 0., 0., 0.], 300.)
    result = combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)
    assert result['equity_curve'] == [400., 400., 420., 450.]


def test_missing_open_tail_is_an_error():
    first = sleeve_result(['2024-01-02 23:50'], [100.], [1.], 100.)
    second = sleeve_result(['2024-01-02 23:20', '2024-01-03 23:20'], [300., 300.], [0., 0.], 300.)
    with pytest.raises(ValueError, match='missing.*mark'):
        combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)


def test_trade_indices_follow_closed_sessions_after_analysis_slice():
    first = sleeve_result(['2024-01-03 23:50', '2024-01-04 23:50'], [100., 110.], [0., 0.], 100.)
    first['source_bar_offset'] = 3
    first['trades'] = [{'entry_date': 0, 'exit_date': 1, 'shares': 1., 'entry_price': 100., 'pnl': 10.}]
    second = sleeve_result(['2024-01-02 23:20', '2024-01-03 23:20', '2024-01-04 23:20'],
                           [300., 300., 300.], [0., 0., 0.], 300.)
    result = combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)
    trade = result['trades'][0]
    assert trade['entry_date'] == 1
    assert trade['exit_date'] == 2


def test_engine_analysis_slice_has_aligned_exposure_and_trade_dates(provider):
    cfg = config([-10, -40])
    cfg['engine_options']['analysis_start'] = '2024-01-05'
    result = run_sleeves(cfg, **load_args())
    assert result['bar_dates'][0] == pd.Timestamp('2024-01-05', tz='UTC')
    for sleeve in result['sleeves']:
        child = sleeve['result']
        assert child['source_bar_offset'] > 0
        assert len(child['gross_exposure_frac']) == len(child['bar_dates'])
        combined_trades = [t for t in result['trades'] if t['sleeve'] == sleeve['sleeve']]
        for original, combined in zip(child['trades'], combined_trades, strict=True):
            assert combined['entry_date'] == original['entry_date']
            assert combined['exit_date'] == original['exit_date']


def test_single_strategy_attribution_is_not_the_account_curve():
    first = sleeve_result(['2024-01-02 23:50', '2024-01-03 23:50'], [60., 66.], [.8, .8], 60.)
    first['equity_curve_role'] = 'strategy_attribution'
    first['portfolio_equity_curve'] = [100., 106.]
    for key in ('gross_exposure_frac', 'net_exposure_frac', 'long_exposure_frac'):
        first['portfolio_' + key] = [.4, .4]
    first['portfolio_short_exposure_frac'] = [0., 0.]
    second = sleeve_result(['2024-01-02 23:20', '2024-01-03 23:20'], [300., 306.], [0., 0.], 300.)
    result = combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)
    assert result['equity_curve'] == [400., 412.]
    assert result['sleeves'][0]['result']['initial_capital'] == 100.
    assert result['sleeves'][0]['strategy_results']['equity_curve'] == [60., 66.]
    np.testing.assert_allclose(result['gross_exposure_frac'], [40 / 400, 42.4 / 412])


def test_tracker_only_analytics_do_not_duplicate_account_trades():
    first = sleeve_result(['2024-01-02 23:50', '2024-01-03 23:50'], [100., 150.], [1., 1.], 100.)
    first.update(is_tracker=True, portfolio_equity_curve=[100., 100.], trades=[{'pnl': 50.}])
    for key in ('gross_exposure_frac', 'net_exposure_frac', 'long_exposure_frac', 'short_exposure_frac'):
        first['portfolio_' + key] = [0., 0.]
    second = sleeve_result(['2024-01-02 23:20', '2024-01-03 23:20'], [300., 300.], [0., 0.], 300.)
    result = combine_sleeves([first, second], [-10, -40], [.25, .75], 400.)
    assert result['trades'] == []
    assert result['equity_curve'] == [400., 400.]
    assert result['sleeves'][0]['strategy_results']['trades'] == [{'pnl': 50.}]


def test_multi_strategy_engine_result_excludes_tracker_trades(provider):
    cfg = config([-10, -40])
    cfg['engine_options']['allow_multi_strategy_same_symbol'] = True
    cfg['strategies'].append(AdvancedStrategy(name='second', side='long', entry_setup='True',
        exit_rule='bars_held >= 2', qty_type='percent', quantity=.25, max_positions=1))
    cfg['strategies'].append(AdvancedStrategy(name='tracker', side='long', entry_setup='True',
        exit_rule='bars_held >= 2', qty_type='percent', quantity=.5, max_positions=1, is_tracker=True))
    result = run_sleeves(cfg, **load_args())
    assert result['trades']
    assert {trade['strategy'] for trade in result['trades']} == {'trend', 'second'}
    for sleeve in result['sleeves']:
        rows = sleeve['strategy_results']
        assert next(row for row in rows if row.get('is_tracker'))['trades']
        real = [row for row in rows if row['strategy_name'] in {'trend', 'second'}]
        assert len(sleeve['result']['trades']) == sum(len(row['trades']) for row in real)


@pytest.mark.parametrize('count', [1, 2])
def test_tracker_only_engine_has_no_account_exposure(provider, count):
    cfg = config([-10, -40])
    cfg['strategies'][0].is_tracker = True
    if count == 2:
        cfg['strategies'].append(AdvancedStrategy(name='tracker_two', side='long', entry_setup='True',
            exit_rule='bars_held >= 2', qty_type='percent', quantity=.5, max_positions=1, is_tracker=True))
    result = run_sleeves(cfg, **load_args())
    assert result['trades'] == []
    assert result['equity_curve'] == [10000.] * len(result['bar_dates'])
    assert result['gross_exposure_frac'] == [0.] * len(result['bar_dates'])
    assert result['net_exposure_frac'] == [0.] * len(result['bar_dates'])
