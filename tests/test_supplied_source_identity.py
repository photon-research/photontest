"""Supplied timeframe inputs must participate in reproducible run identity."""
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.reconciliation_manifest import build_timeframe_source_metadata


def _frames():
    fine = pd.DataFrame(
        {key: [100., 101., 102., 103.] for key in 'OHLCV'},
        index=pd.MultiIndex.from_product([
            pd.to_datetime(['2025-01-06 09:00', '2025-01-06 10:00',
                            '2025-01-07 09:00', '2025-01-07 10:00']), ['A']],
            names=['date', 'symbol']),
    )
    fine.attrs.update(timeframe='1h', bar_label='end')
    daily = fine.groupby(level='symbol').tail(1).copy()
    daily.attrs.update(timeframe='1d', bar_label='end')
    daily['Factor'] = 1.
    return fine, daily


def test_daily_content_and_features_change_source_identity():
    _, daily = _frames()
    original = build_timeframe_source_metadata({'tf_data': {'1d': daily}})['1d']['data_identity']
    same = build_timeframe_source_metadata({'tf_data': {'1d': daily.copy()}})['1d']['data_identity']
    assert original == same
    for column in ['C', 'Factor']:
        changed = daily.copy()
        changed[column] += 1
        other = build_timeframe_source_metadata({'tf_data': {'1d': changed}})['1d']['data_identity']
        assert other['content_sha256'] != original['content_sha256']


def test_daily_content_changes_public_input_manifest_without_changing_fine_input():
    fine, daily = _frames()
    strategy = AdvancedStrategy(name='inactive', side='long', entry_setup='False',
                                exit_rule='False', qty_type='shares', quantity=1,
                                decision_timeframe='1h', entry_time='next_open')
    def run(source):
        return run_backtest(strategy, fine, options={
            'timeframe': '1h', 'bars_per_session': 2, 'time_index_guard': 'off',
            'tf_data': {'1d': source},
        })
    before = run(daily)
    changed = daily.copy()
    changed['Factor'] = 2.
    after = run(changed)
    assert before['input_manifest']['data_identity'] == after['input_manifest']['data_identity']
    assert before['input_manifest']['manifest_sha256'] != after['input_manifest']['manifest_sha256']
    assert before['input_manifest']['metadata']['tf_data_sources'] == before['tf_data_sources']
