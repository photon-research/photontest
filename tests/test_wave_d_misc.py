"""Wave D (misc) controls: metrics, validation, data and indicators (D2, D5, D6, D7, D10, D13, D16).

Engine controls run on the Python loop and the Numba core and assert the path that ran (`info['path']`).
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_core_handoff import _run


def _daily(closes, **columns):
    closes = np.asarray(closes, dtype=float)
    dates = pd.bdate_range('2024-01-01', periods=len(closes))
    frame = pd.DataFrame({'O': closes, 'H': closes + 1., 'L': closes - 1., 'C': closes, 'V': 1e6},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    for name, value in columns.items():
        frame[name] = value
    return frame


def _details(result):
    return result.get('engine_warning_details', [])


def _path(bar_core):
    return 'core' if bar_core == 'auto' else None


# D13: alloc_uses_prev_close_equity only changes alloc_base_mode='cash'; elsewhere it does nothing, and says so.

@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('extra', [{}, {'strict_exceptions': True}], ids=['default', 'strict'])
def test_d13_prev_close_equity_outside_cash_mode_warns(bar_core, extra):
    frame = _daily(100 + np.sin(np.arange(30) / 3) * 5)
    strategy = AdvancedStrategy('S', 'long', 'C < C[1]', 'BarsHeld >= 1', qty_type='percent', quantity=0.1)
    build = lambda options: (lambda: ([strategy], frame, options, 100000.))
    plain, _ = _run(build(dict(extra)), bar_core)
    flagged, info = _run(build(dict(extra, alloc_uses_prev_close_equity=True)), bar_core)
    assert info['path'] == _path(bar_core)
    warning = [w for w in _details(flagged) if w['handler'] == 'alloc_uses_prev_close_equity']
    assert len(warning) == 1 and "alloc_base_mode='portfolio_equity'" in warning[0]['message']
    assert warning[0]['stage'] == 'options'
    assert not flagged['fallback_events']
    assert flagged['trades'] == plain['trades']
    cash, _ = _run(build(dict(extra, alloc_uses_prev_close_equity=True, alloc_base_mode='cash')), bar_core)
    assert not [w for w in _details(cash) if w['handler'] == 'alloc_uses_prev_close_equity']


# D10: a data column named like an indicator is the user's data; the computed indicator must not replace it.

@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('column', ['ATR_5', 'RSI_5', 'EMA_200', 'MA_20'])
def test_d10_data_column_named_like_an_indicator_wins(bar_core, column):
    closes = 100 + np.sin(np.arange(60) / 2) * 5
    # Far from any computed value: the column (200) never passes C > column, the indicator always would.
    frame = _daily(closes, **{column: 200.})
    strategy = AdvancedStrategy('S', 'long', f'(C > {column}) | (BarNum == 50)', 'BarsHeld >= 1',
                                qty_type='shares', quantity=1)
    result, info = _run(lambda: ([strategy], frame, {}, 100000.), bar_core)
    assert info['path'] == _path(bar_core)
    assert len(result['trades']) == 1  # only the BarNum == 50 entry
    note = [w for w in _details(result) if w['handler'] == 'data_column_shadows_indicator']
    assert len(note) == 1 and note[0]['stage'] == 'info' and note[0]['expression'] == column
    assert column.lower() in note[0]['message']


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_d10_indicator_without_a_same_named_column_is_unchanged(bar_core):
    frame = _daily(100 + np.sin(np.arange(60) / 2) * 5, SMA_20=200.)
    strategy = AdvancedStrategy('S', 'long', '(C > MA_20) & (C < C[1])', 'BarsHeld >= 1',
                                qty_type='shares', quantity=1)
    result, _ = _run(lambda: ([strategy], frame, {}, 100000.), bar_core)
    assert result['trades']
    assert not [w for w in _details(result) if w['handler'] == 'data_column_shadows_indicator']


# D7: the data's last day cannot be proven complete; that is an info line, not a warning.

def _hourly(drop=()):
    labels = pd.DatetimeIndex([f'2025-01-{d:02d} {h:02d}:00' for d in (6, 7, 8, 9) for h in range(10, 17)])
    # The data ends one bar before the last day's close (D17: a full declared last day completes at its last bar,
    # so D7's "data ends before the session close" needs the final 16:00 bar missing).
    labels = labels.drop(pd.DatetimeIndex(('2025-01-09 16:00', *drop)))
    frame = pd.DataFrame({'O': 100., 'H': 101., 'L': 99., 'C': 100., 'V': 1000.},
                         index=pd.MultiIndex.from_product([labels, ['AAA']], names=['date', 'symbol']))
    frame.attrs.update(timeframe='1h', bar_label='end')
    return frame


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('drop', [(), ('2025-01-07 13:00',)], ids=['trailing_only', 'interior_gap'])
def test_d7_trailing_day_is_info_and_interior_gap_warns(bar_core, drop):
    strategy = AdvancedStrategy('m', 'long', 'False', 'BarsHeld >= 1', qty_type='shares', quantity=1,
                                decision_timeframe='1d')
    result, _ = _run(lambda: ([strategy], _hourly(drop), {'timeframe': '1h', 'time_index_guard': 'off'},
                              100000.), bar_core)
    by_handler = {w['handler']: w for w in _details(result)}
    info = by_handler['data_ends_before_session_close']
    assert info['stage'] == 'info' and '2025-01-09' in info['message']
    if drop:
        warning = by_handler['scheduled_period_incomplete']
        assert '2025-01-07' in warning['message'] and '2025-01-09' not in warning['message']
    else:
        assert 'scheduled_period_incomplete' not in by_handler
    assert not [e for e in result['fallback_events'] if e['handler'] == 'data_ends_before_session_close']


def test_d7_trailing_info_does_not_raise_under_strict_exceptions():
    strategy = AdvancedStrategy('m', 'long', 'False', 'BarsHeld >= 1', qty_type='shares', quantity=1,
                                decision_timeframe='1d')
    result, _ = _run(lambda: ([strategy], _hourly(), {'timeframe': '1h', 'time_index_guard': 'off',
                                                      'strict_exceptions': True}, 100000.), 'off')
    assert any(w['handler'] == 'data_ends_before_session_close' for w in _details(result))


# D5: fill_bar quantity timing is allowed when the formula reads only the fill bar's open (and earlier bars).

def _fill_bar_case(quantity_expr, timing):
    opens = np.array([100., 100., 101., 99., 102., 98., 103., 97.])
    closes = np.array([100., 101., 99., 102., 98., 103., 97., 100.])
    dates = pd.bdate_range('2025-01-06', periods=len(opens))
    frame = pd.DataFrame({'O': opens, 'H': np.maximum(opens, closes) + 1., 'L': np.minimum(opens, closes) - 1.,
                          'C': closes, 'V': 1e6},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    strategy = AdvancedStrategy('S', 'long', 'True', 'BarsHeld >= 1', qty_type='shares', quantity_expr=quantity_expr,
                                entry_time='next_open', exit_time='next_open', max_positions=1)
    options = {'entry_quantity_expr_timing': timing, 'liquidate_on_end': True}
    return lambda: ([strategy], frame, options, 100000.), opens


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_d5_fill_bar_quantity_reading_the_fill_bar_open_runs(bar_core):
    build, opens = _fill_bar_case('if(O > C[1], 10, 20)', 'fill_bar')
    result, info = _run(build, bar_core)
    assert info['path'] == _path(bar_core)
    closes = build()[1]['C'].to_numpy()
    trades = result['trades']
    assert trades
    for trade in trades:
        bar = int(trade['entry_date'])
        # Sized on the fill bar: its open against the previous (setup) close.
        assert float(trade['shares']) == (10. if opens[bar] > closes[bar - 1] else 20.)
    setup, _ = _run(_fill_bar_case('if(O > C[1], 10, 20)', 'setup_bar')[0], bar_core)
    assert [t['shares'] for t in setup['trades']] != [t['shares'] for t in trades]


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('quantity_expr', ['if(C > O, 10, 20)', 'H - L', '10 + 0 * V', 'MA(C, 2)'])
def test_d5_fill_bar_quantity_reading_later_fill_bar_data_is_refused(bar_core, quantity_expr):
    build, _ = _fill_bar_case(quantity_expr, 'fill_bar')
    with pytest.raises(ValueError, match="entry_quantity_expr_timing='fill_bar'.*look-ahead"):
        _run(build, bar_core)


# D16: the PTS/legacy EMA starts with the mean of its first n values, as the RealTest EMA does.

def test_d16_ema_seed_is_the_running_mean_of_the_first_values():
    from photontest.indicators_v2 import ema_2d
    from photontest.realtest_indicators import _seeded_smoothing, realtest_ema_2d
    from photontest.indicators_v2 import _ema_2d

    rng = np.random.default_rng(7)
    values = 100 + rng.standard_normal((260, 2)).cumsum(axis=0)
    values[:9, 1] = np.nan
    shared = _ema_2d(values, 20, np.float64)
    native = realtest_ema_2d(values, 20, np.float64)
    seeded = np.isfinite(native)
    np.testing.assert_allclose(shared[seeded], native[seeded], rtol=0, atol=1e-9)
    np.testing.assert_allclose(shared[:, 0], _seeded_smoothing(values[:, 0], 20, 2 / 21), rtol=0, atol=1e-9)
    np.testing.assert_allclose(shared[:3, 0], np.cumsum(values[:3, 0]) / np.arange(1, 4))
    assert np.isnan(shared[:9, 1]).all() and shared[9, 1] == values[9, 1]
    np.testing.assert_array_equal(ema_2d(values, 20), shared.astype(np.float32))


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize(('threshold', 'trades'), [(103., 0), (102.5, 1)])
def test_d16_engine_ema_reads_the_mean_seeded_value(bar_core, threshold, trades):
    # Five closes of 100, then 110. EMA(10) on bar 6 (BarNum 7): mean seed (500 + 220) / 7 = 102.86;
    # the old first-value seed gave 103.31.
    frame = _daily(np.r_[np.full(5, 100.), np.full(15, 110.)])
    strategy = AdvancedStrategy('S', 'long', f'(EMA(C, 10) > {threshold}) & (BarNum == 7)', 'BarsHeld >= 1',
                                qty_type='shares', quantity=1)
    result, info = _run(lambda: ([strategy], frame, {}, 100000.), bar_core)
    assert info['path'] == _path(bar_core)
    assert len(result['trades']) == trades


# D6: check and run give the same answer.

D6_BARS = 'Date,Symbol,Open,High,Low,Close,Volume\n' + '\n'.join(
    f'2025-01-{day:02d},AAA,{100 + day},{102 + day},{99 + day},{101 + day},10000' for day in (6, 7, 8, 9, 10)) + '\n'
D6_IMPORT = '''Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd
Settings:
    DataFile: bars.rtd
    StartDate: 2025-01-06
    EndDate: 2025-01-10
    AccountSize: 10000
'''


@pytest.fixture
def no_default_data(monkeypatch, tmp_path):
    monkeypatch.delenv('PHOTONTEST_DEFAULT_DATA', raising=False)
    monkeypatch.setenv('PHOTONTEST_GUI_SETTINGS_PATH', str(tmp_path / 'settings' / 'settings.json'))


def _d6_script(tmp_path, settings, strategy):
    (tmp_path / 'bars.csv').write_text(D6_BARS)
    path = tmp_path / 'case.rts'
    path.write_text(D6_IMPORT + settings + strategy)
    return path


def test_d6_check_reports_what_run_refuses_for_resting_entry_trade_exports(tmp_path, no_default_data):
    from photontest.realtest_execution import run_rts
    from photontest.rts_check import RtsRefusal, check_rts

    path = _d6_script(tmp_path, '    SaveTradesAs: trades.csv\n', '''Strategy: Dip
    Side: Long
    Quantity: 10
    QtyType: Shares
    MaxPositions: 1
    EntrySetup: BarNum = 1
    EntryLimit: C * 0.99
    Allocation: S.Equity * 0.5
    ExitRule: BarsHeld >= 1
''')
    # A preflight export refusal (the resting-entry Fraction refusal used here became data-dependent: only a fill
    # at the open or close is refused, after the run; the close-timed exit refusal used next was lifted in wave V3).
    errors = [d.message for d in check_rts(path) if d.severity == 'error']
    with pytest.raises(RtsRefusal) as refused:
        run_rts(path, output_dir=tmp_path / 'out')
    assert errors == [d.message for d in refused.value.diagnostics if d.severity == 'error']
    assert 'dynamic explicit Allocation' in errors[0]


def test_d6_rt_audit_never_lists_an_unknown_function_field_as_first_class(tmp_path, no_default_data):
    from photontest.rt_audit import audit_rts_file

    path = _d6_script(tmp_path, '', '''Strategy: S
    Side: Long
    Quantity: 10
    QtyType: Shares
    MaxPositions: 1
    EntrySetup: Foo(C) > 1
    ExitRule: BarsHeld >= 1
''')
    findings = [f for f in audit_rts_file(path).findings if f.path == 'S.entry_setup']
    assert {f.compatibility_class for f in findings} == {'unsupported'}
    exit_rule = [f for f in audit_rts_file(path).findings if f.path == 'S.exit_rule']
    assert [f.compatibility_class for f in exit_rule] == ['first-class']


def test_d6_default_data_example_check_says_default_data_is_needed(no_default_data):
    from pathlib import Path

    from photontest.realtest_execution import run_rts
    from photontest.rts_check import RtsRefusal, check_rts

    example = Path(__file__).resolve().parents[1] / 'examples' / 'rts' / 'default_data_trend.rts'
    errors = [d for d in check_rts(example) if d.severity == 'error']
    assert [d.code for d in errors] == ['data.no_source']
    assert 'no default data is set' in errors[0].message and 'PHOTONTEST_DEFAULT_DATA' in errors[0].message
    with pytest.raises(RtsRefusal) as refused:
        run_rts(example)
    assert [d.code for d in refused.value.diagnostics] == ['data.no_source']


# D2: one run, one answer: the testlist, PhotonDesk (the S3 worker's result model) and a sweep agree.

def _d2_script(folder, weekends, compounded):
    dates = pd.date_range('2023-01-02', periods=240, freq='D' if weekends else 'B')
    rows = []
    for symbol, phase in (('AAA', 0.0), ('BBB', 1.3)):
        closes = 100 * np.exp(np.cumsum(0.012 * np.sin(np.arange(len(dates)) / 6 + phase) - 0.001))
        rows += [dict(Date=d.date().isoformat(), Symbol=symbol, Open=c, High=c * 1.01, Low=c * 0.99, Close=c,
                      Volume=1e6) for d, c in zip(dates, closes)]
    pd.DataFrame(rows).to_csv(folder / 'bars.csv', index=False)
    path = folder / 'case.rts'
    path.write_text(f'''Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd
Settings:
    DataFile: bars.rtd
    AccountSize: 100000
Strategy: Swing
    Side: Long
    Compounded: {compounded}
    QtyType: Percent
    Quantity: 40
    MaxPositions: 2
    EntrySetup: BarNum > 30 and C > C[3]
    ExitRule: BarsHeld >= 4
''')
    return path


@pytest.mark.parametrize('weekends', [False, True], ids=['5_day', '7_day'])
@pytest.mark.parametrize('compounded', ['True', 'False'])
def test_d2_testlist_desk_and_sweep_agree(tmp_path, no_default_data, weekends, compounded):
    from photontest.app_services.worker.worker_main import _rts_result_model
    from photontest.realtest_execution import run_rts
    from photontest.rts_variants import list_numbers, prepare_sweep, run_variant

    path = _d2_script(tmp_path, weekends, compounded)
    result = run_rts(path)
    testlist = result.tables['testlist'].iloc[0]
    desk = _rts_result_model('run', str(path), result.results).portfolio_metrics
    name = next(r['name'] for r in list_numbers(path) if r['name'].startswith('swing.quantity@'))
    sweep = run_variant(prepare_sweep(path, [name], values=[40])['jobs'][0])
    assert sweep['status'] == 'completed', sweep
    for metrics in (desk, sweep['metrics']):
        assert metrics['ROR'] == pytest.approx(testlist['ROR'], abs=1e-6)
        assert metrics['CAGR'] == pytest.approx(testlist['ROR'], abs=1e-6)
        assert metrics['NetProfit'] == pytest.approx(testlist['NetProfit'], abs=1e-3)
        # PhotonDesk keeps its documented unit: MaxDD in percent points, positive.
        assert metrics['MaxDD'] == pytest.approx(-100 * testlist['MaxDD'], abs=1e-3)
        # One calculation (1e): PhotonDesk and sweeps also read the six-decimal returns of the testlist.
        assert metrics['Sharpe'] == pytest.approx(testlist['Sharpe'], rel=1e-12, abs=1e-12)
    first = int(pd.DatetimeIndex(result.results[0]['bar_dates']).searchsorted(
        pd.Timestamp(result.results[0]['realtest_first_entry_date'])))
    assert first > 30  # the delayed first entry is part of the control
    weekday = _d2_script(tmp_path, False, compounded) if weekends else None
    if weekday is not None:
        # The same trades on a 7-day calendar annualize Sharpe on 365 periods, not 252.
        five = run_rts(weekday).tables['testlist'].iloc[0]
        assert testlist['Sharpe'] / five['Sharpe'] == pytest.approx(np.sqrt(365 / 252), rel=0.05)
