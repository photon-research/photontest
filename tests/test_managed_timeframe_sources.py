"""Managed child history is resolved once without changing the saved request."""
import copy

import pandas as pd
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.app_services.domain.models import RunSpec


def _spec():
    return RunSpec('test', 'fine.csv', '2025-01-06', '2025-01-08', engine_options={
        'timeframe': '1h', 'initial_capital': 999.,
        'tf_data': {'1d': {'data_source': 'daily.csv', 'start_date': '2024-01-01',
                          'end_date': '2025-01-08',
                          'options': {'bar_label': 'end', 'timezone': 'UTC'}}},
    })


def _frame():
    return pd.DataFrame({k: [100.] for k in 'OHLCV'}, index=pd.MultiIndex.from_tuples(
        [(pd.Timestamp('2024-01-02'), 'A')], names=['date', 'symbol']))


def test_child_history_uses_own_dates_and_does_not_mutate_saved_descriptor(monkeypatch):
    spec = _spec()
    original = copy.deepcopy(spec.engine_options)
    seen = []
    def load(child, emit, *, portfolio_config=None):
        seen.append(child)
        return _frame()
    monkeypatch.setattr(adapter, 'load_data', load)
    resolved = adapter.load_timeframe_sources(spec)
    assert len(seen) == 1
    child = seen[0]
    assert (child.start_date, child.end_date) == ('2024-01-01', '2025-01-08')
    assert child.data_source == 'daily.csv'
    assert child.engine_options['timeframe'] == '1d'
    assert 'tf_data' not in child.engine_options
    assert 'initial_capital' not in child.engine_options
    assert resolved['1d'].attrs['timeframe'] == '1d'
    assert resolved['1d'].attrs['timezone'] == 'UTC'
    assert spec.engine_options == original


def test_child_loader_failure_is_not_silently_aggregated(monkeypatch):
    def load(child, emit, *, portfolio_config=None):
        raise FileNotFoundError('missing daily.csv')
    monkeypatch.setattr(adapter, 'load_data', load)
    with pytest.raises(FileNotFoundError, match='daily.csv'):
        adapter.load_timeframe_sources(_spec())


def test_child_declared_resolution_conflict_is_rejected(monkeypatch):
    def load(child, emit, *, portfolio_config=None):
        frame = _frame()
        frame.attrs['timeframe'] = '1h'
        return frame
    monkeypatch.setattr(adapter, 'load_data', load)
    with pytest.raises(ValueError, match='timeframe'):
        adapter.load_timeframe_sources(_spec())


def test_managed_pipeline_binds_child_content_before_simulation(monkeypatch):
    from types import SimpleNamespace
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

    spec = _spec()
    spec.engine_options.pop('initial_capital')
    config = PortfolioConfig(name='test', strategies=[StrategyConfig(name='inactive', entry_setup='False')])
    spec.engine_options.update(use_portfolio_config=True, portfolio_config_json=config.to_json(),
                              instrument_metadata_by_symbol={'A': {'price_currency': 'USD', 'point_value': 1}})
    original = copy.deepcopy(spec.engine_options)
    loads = []
    def load(child, emit, *, portfolio_config=None):
        loads.append(child.data_source)
        frame = _frame()
        if child.data_source == 'fine.csv':
            frame.attrs['timeframe'] = '1h'
        return frame
    seen = []
    def run(runtime, data, emit, portfolio):
        assert loads == ['fine.csv', 'daily.csv']
        assert isinstance(runtime.engine_options['tf_data']['1d'], pd.DataFrame)
        assert runtime.data_provenance['input_manifest']['metadata']['tf_data_sources']['1d']['data_identity']['content_sha256']
        seen.append(runtime)
        return {}
    monkeypatch.setattr(adapter, 'load_data', load)
    monkeypatch.setattr(adapter, 'run_backtest', run)
    monkeypatch.setattr(adapter, 'calculate_metrics_safe', lambda *args: {})
    monkeypatch.setattr(adapter, 'convert_to_result_model', lambda *args: SimpleNamespace(equity_dates=[]))
    adapter.run_full_backtest('test-run', spec)
    assert len(seen) == 1
    assert spec.engine_options == {**original, "core": "rust"}
    assert isinstance(spec.engine_options['tf_data']['1d'], dict)


def test_managed_engine_uses_daily_warmup_and_retains_source_identity(monkeypatch):
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    spec = _spec()
    spec.engine_options.pop('initial_capital')
    config = PortfolioConfig(name='test', strategies=[StrategyConfig(
        name='daily', decision_timeframe='1d', entry_setup='C[1] > 500',
        entry_time='next_open', exit_rule='False', qty_type='shares', quantity=1,
    )])
    spec.engine_options.update(
        use_portfolio_config=True, portfolio_config_json=config.to_json(),
        instrument_metadata_by_symbol={'A': {'price_currency': 'USD', 'point_value': 1}},
        time_index_guard='off', bars_per_session=2, liquidate_on_end=True,
    )
    def load(child, emit, *, portfolio_config=None):
        if child.data_source == 'daily.csv':
            dates = pd.to_datetime(['2025-01-03', '2025-01-06', '2025-01-07'])
            prices = [600., 601., 602.]
            timeframe = '1d'
        else:
            dates = pd.to_datetime(['2025-01-06 09:00', '2025-01-06 10:00',
                                    '2025-01-07 09:00', '2025-01-07 10:00'])
            prices = [100., 101., 102., 103.]
            timeframe = '1h'
        frame = pd.DataFrame({k: prices for k in 'OHLCV'},
                             index=pd.MultiIndex.from_product([dates, ['A']], names=['date', 'symbol']))
        frame.attrs.update(timeframe=timeframe, bar_label='end')
        return frame
    monkeypatch.setattr(adapter, 'load_data', load)
    result = adapter.run_full_backtest('daily-source-run', spec)
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade['entry_price'] == 102.
    metadata = result.input_manifest['metadata']['tf_data_sources']['1d']
    assert metadata['date_start'].startswith('2025-01-03')
    assert metadata['attrs']['timeframe'] == '1d'
    assert metadata['data_identity']['content_sha256']
    assert isinstance(spec.engine_options['tf_data']['1d'], dict)


def test_unresolved_descriptor_cannot_silently_fall_back_to_fine_aggregation():
    import numpy as np
    from photontest.tf_resolve import resolve_tf_data
    with pytest.raises(ValueError, match='descriptor.*resolv'):
        resolve_tf_data('1d', ['A'], pd.Timestamp('2025-01-06'), pd.Timestamp('2025-01-08'),
                        _spec().engine_options['tf_data'], _frame(), np.array([20240102]), 60)


def test_child_bar_label_alias_does_not_conflict_with_loader_metadata(monkeypatch):
    spec = _spec()
    spec.engine_options['tf_data']['1d']['options']['bar_label'] = 'close'
    def load(child, emit, *, portfolio_config=None):
        frame = _frame()
        frame.attrs.update(timeframe='1d', bar_label='end')
        return frame
    monkeypatch.setattr(adapter, 'load_data', load)
    result = adapter.load_timeframe_sources(spec)
    assert result['1d'].attrs['bar_label'] == 'close'


def test_managed_native_csv_uses_imported_source_clock_and_preserves_daily_dates(tmp_path):
    import json
    fine = tmp_path / 'fine.csv'
    fine.write_text('Date,Time,Symbol,Open,High,Low,Close,Volume\n2025-01-06,09:05,A,100,101,99,100,10\n')
    spec = RunSpec('native', str(fine), '2025-01-06', '2025-01-06', engine_options={
        'timeframe': '1h', 'use_portfolio_config': True,
        'portfolio_config_json': json.dumps({'realtest_source': {'import_settings': {'bar_size': '5-Minute', 'bar_times': 'End'}}}),
    })
    data = adapter.load_data(spec)
    assert data.index[0] == (pd.Timestamp('2025-01-06 09:05'), 'A')
    assert data.attrs['timeframe'] == '5m'
    assert data.attrs['bar_label'] == 'end'
    daily = tmp_path / 'daily.csv'
    daily.write_text('Date,Symbol,Open,High,Low,Close,Volume\n2025-01-03,A,100,101,99,100,10\n')
    spec.engine_options['tf_data'] = {'1d': {'data_source': str(daily), 'start_date':'2025-01-03', 'end_date':'2025-01-06'}}
    frame = adapter.load_timeframe_sources(spec)['1d']
    assert frame.index[0] == (pd.Timestamp('2025-01-03'), 'A')
    assert frame.attrs['timeframe'] == '1d'
