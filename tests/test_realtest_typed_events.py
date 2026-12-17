from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.events import build_realtest_event_series, event_column


def panel(dates=('2025-01-09', '2025-01-10', '2025-01-13', '2025-01-14')):
    index = pd.MultiIndex.from_product([pd.to_datetime(list(dates)), ['AAA']], names=['date', 'symbol'])
    return pd.DataFrame(100., index=index, columns=['O', 'H', 'L', 'C', 'V'])


def events(rows, time=True):
    return pd.DataFrame(rows, columns=['Symbol', 'Date', 'Type', 'Value'] + (['Time'] if time else []))


def test_after_close_and_zero_latest_are_causal():
    data = panel()
    table = events([('AAA', '2025-01-10', 7, 3, 'after_close'),
                    ('AAA', '2025-01-14', 7, 0, 'before_open')])
    bound = build_realtest_event_series(data, table, [(7, False), (7, True)])
    assert bound[event_column(7, False)].tolist() == [0, 0, 3, 0]
    assert bound[event_column(7, True)].tolist() == [0, 0, 3, 0]
    future = pd.concat([table, events([('AAA', '2025-01-15', 7, 99, 0)])])
    with pytest.warns(UserWarning, match='no matching symbol/date'):
        perturbed = build_realtest_event_series(data, future, [(7, False), (7, True)])
    pd.testing.assert_frame_equal(bound, perturbed)


@pytest.mark.parametrize('time', [0, 93000, 155959, 160000])
def test_cutoff_is_completed_date_bar(time):
    table = events([('AAA', '2025-01-10', 8, -4, time)])
    bound = build_realtest_event_series(panel(), table, [(8, False), (8, True)])
    assert bound[event_column(8, False)].tolist() == [0, -4, 0, 0]
    assert bound[event_column(8, True)].tolist() == [0, -4, -4, -4]


def test_no_time_schema_unordered_rows_and_sparse_symbol_bar():
    data = panel(('2025-01-09', '2025-01-10', '2025-01-14'))
    table = events([('AAA', '2025-01-14', 2, 0), ('AAA', '2025-01-10', 2, 5)], time=False)
    bound = build_realtest_event_series(data, table[['Value', 'Type', 'Date', 'Symbol']], [(2, True)])
    assert bound[event_column(2, True)].tolist() == [0, 5, 0]
    table = events([('AAA', '2025-01-10', 2, 7, 160001)])
    bound = build_realtest_event_series(data, table, [(2, False)])
    assert bound[event_column(2, False)].tolist() == [0, 0, 7]


def test_off_grid_and_terminal_events_report_source_and_row():
    table = events([('AAA', '2025-01-11', 2, 7, 0), ('ZZZ', '2025-01-10', 2, 7, 0),
                    ('AAA', '2025-01-14', 2, 7, 160001)])
    with pytest.warns(UserWarning) as warnings:
        bound = build_realtest_event_series(panel(), table, [(2, False)], source='events.csv')
    assert len(warnings) == 3
    assert all('events.csv row' in str(item.message) for item in warnings)
    assert (bound == 0).all().all()


def test_ambiguous_duplicates_are_refused_until_native_settlement():
    table = events([('AAA', '2025-01-10', 2, 7, 0), ('AAA', '2025-01-10', 2, 8, 0)])
    with pytest.raises(ValueError, match='duplicate.*native'):
        build_realtest_event_series(panel(), table, [(2, False)])


def test_off_grid_latest_uses_source_chronology_without_backstamping_exact():
    table = events([('AAA', '2025-01-13', 2, 0, 0),
                    ('AAA', '2025-01-12', 2, 8, 0),
                    ('AAA', '2025-01-11', 2, 7, 170000)])
    with pytest.warns(UserWarning, match='no matching symbol/date'):
        bound = build_realtest_event_series(panel(), table, [(2, False), (2, True)])
    assert bound[event_column(2, False)].tolist() == [0, 0, 0, 0]
    assert bound[event_column(2, True)].tolist() == [0, 0, 0, 0]
    with pytest.warns(UserWarning, match='no matching symbol/date'):
        carried = build_realtest_event_series(panel(), table.iloc[1:], [(2, False), (2, True)])
    assert carried[event_column(2, False)].tolist() == [0, 0, 0, 0]
    assert carried[event_column(2, True)].tolist() == [0, 0, 8, 8]


def test_weekend_latest_is_newer_than_shifted_friday_after_close_event():
    table = events([('AAA', '2025-01-12', 2, 8, 170000),
                    ('AAA', '2025-01-10', 2, 7, 170000)])
    with pytest.warns(UserWarning, match='no matching symbol/date'):
        bound = build_realtest_event_series(panel(), table, [(2, False), (2, True)])
    assert bound[event_column(2, False)].tolist() == [0, 0, 7, 0]
    assert bound[event_column(2, True)].tolist() == [0, 0, 8, 8]


def test_conflicting_off_grid_values_remain_refused():
    table = events([('AAA', '2025-01-11', 2, 7, 0), ('AAA', '2025-01-11', 2, 8, 0)])
    with pytest.warns(UserWarning, match='no matching symbol/date'), pytest.raises(ValueError, match='duplicate.*native'):
        build_realtest_event_series(panel(), table, [(2, True)])


def test_timed_intraday_and_early_close_are_refused():
    data = panel()
    data.attrs['timeframe'] = '1h'
    with pytest.raises(ValueError, match='daily completed-bar'):
        build_realtest_event_series(data, events([('AAA', '2025-01-10', 2, 7, 93000)]), [(2, False)])
    with pytest.raises(ValueError, match='early.close'):
        build_realtest_event_series(panel(('2025-11-28',)),
                                    events([('AAA', '2025-11-28', 2, 7, 150000)]), [(2, False)])


@pytest.mark.parametrize('row, message', [
    (('AAA', 'bad', 2, 7, 0), 'Date'), (('AAA', '2025-01-10', 2.5, 7, 0), 'Type'),
    (('AAA', '2025-01-10', 2, np.nan, 0), 'Value'),
    (('AAA', '2025-01-10', 2, 7, 'unknown'), 'Time'),
])
def test_invalid_rows_have_precise_errors(row, message):
    with pytest.raises(ValueError, match=rf'events.csv row 2.*{message}'):
        build_realtest_event_series(panel(), events([row]), [(2, False)], source='events.csv')


def test_unused_types_allocate_nothing_but_validate():
    data = panel()
    bound = build_realtest_event_series(data, events([('AAA', '2025-01-10', 99, 7, 0)]), [])
    assert not len(bound.columns)
    pd.testing.assert_index_equal(bound.index, data.index)


def test_timed_date_is_not_silently_truncated():
    table = events([('AAA', '2025-01-10 17:00:00', 7, 3, 0)])
    with pytest.raises(ValueError, match='Date.*Time'):
        build_realtest_event_series(panel(), table, [(7, False)])


def test_after_close_uses_next_price_bar_not_a_nan_grid_row():
    data = panel(('2025-01-10', '2025-01-13', '2025-01-14'))
    data.loc[(pd.Timestamp('2025-01-13'), 'AAA'), ['O', 'H', 'L', 'C']] = np.nan
    table = events([('AAA', '2025-01-10', 7, 3, 160001)])
    assert build_realtest_event_series(data, table, [(7, False)])[event_column(7)].tolist() == [0, 0, 3]
