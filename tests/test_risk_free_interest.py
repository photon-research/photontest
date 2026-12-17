"""Causal dated-rate accounting; native evidence remains pending."""
import numpy as np
import pandas as pd
import pytest

from photontest.engine import run as run_module
from photontest.engine.core.harness import run_parity
from photontest.engine.options import validate_photon_options
from photontest.advanced_strategy import AdvancedStrategy


def build_case(*, margin=False, hourly=False, spread=-0.5, series=None):
    dates = pd.to_datetime(['2024-09-05', '2024-09-06', '2024-09-09', '2024-09-10'])
    if hourly:
        dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in dates for h in (10, 11, 12)])
    frame = pd.DataFrame(100., index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']),
                         columns=['O', 'H', 'L', 'C', 'V'])
    strategy = AdvancedStrategy(name='probe', side='long', entry_setup='BarNum = 1' if margin else '0',
                                exit_rule='0', quantity=150, qty_type='shares')
    options = dict(liquidate_on_end=False, fee_bps=0., slippage_bps=0., selector_mode='realtest',
                   account_ledger_audit=True, account_type='margin' if margin else 'cash',
                   allow_negative_free_cash=margin, CashIntPct=0. if margin else spread,
                   risk_free_rate_series=series if series is not None else {
                       '2024-09-05': 36.525, '2024-09-06': 73.05, '2024-09-10': 146.1})
    if margin:
        options['MarginIntPct'] = spread
    if hourly:
        options['timeframe'] = '1h'
    return [strategy], frame, options, 10000.


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('hourly', [False, True])
@pytest.mark.parametrize('spread', [-0.5, 0., None])
def test_cash_uses_strict_prior_close_once_per_date(monkeypatch, bar_core, hourly, spread):
    strategies, frame, options, capital = build_case(hourly=hourly, spread=spread)
    if spread is None:
        options.pop('CashIntPct')
    states = []
    original = run_module.run_simulation
    def capture(*args, **kwargs):
        state = original(*args, **kwargs)
        states.append(state)
        return state
    monkeypatch.setattr(run_module, 'run_simulation', capture)
    result = run_module.run_backtest(strategies, frame, initial_capital=capital,
                                    options={**options, 'bar_core': bar_core})
    if bar_core == 'auto':
        assert states[-1].core_path == 'core'
    expected = capital
    if spread:
        for rate, days in [(36.525, 1), (73.05, 3), (73.05, 1)]:
            expected *= 1 + max(0., rate + spread) / 100 * days / 365.25
    assert result['equity_curve'][-1] == pytest.approx(expected, abs=1e-9)
    events = [e for e in states[-1].account_ledger_events if e.component == 'cash_interest_credit']
    assert len(events) == (3 if spread else 0)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_cash_floor_and_no_backfill_before_first_known_close(bar_core):
    strategies, frame, options, capital = build_case(series={
        '2024-09-06': .25, '2024-09-09': 1., '2024-09-10': 999.})
    result = run_module.run_backtest(strategies, frame, initial_capital=capital,
                                    options={**options, 'bar_core': bar_core})
    np.testing.assert_allclose(result['equity_curve'], [10000., 10000., 10000.,
                               10000. * (1 + .005 / 365.25)], rtol=0, atol=1e-9)


@pytest.mark.parametrize('hourly', [False, True])
@pytest.mark.parametrize('spread', [1.5, 0., -0.5])
def test_dated_margin_and_cash_paths_match_every_bar_and_rewind(spread, hourly):
    report = run_parity(lambda: build_case(margin=True, hourly=hourly, spread=spread), rewind_splits=2)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
@pytest.mark.parametrize('spread', [1.5, 0., -0.5, None])
def test_margin_adds_reference_rate_on_prior_borrowed_cash(bar_core, spread):
    strategies, frame, options, capital = build_case(margin=True, spread=spread)
    if spread is None:
        options.pop('MarginIntPct')
    result = run_module.run_backtest(strategies, frame, initial_capital=capital,
                                    options={**options, 'bar_core': bar_core})
    # Entry at Friday's open: Monday and Tuesday post on borrowed cash.
    borrowed = 5000.
    for days in (3, 1):
        borrowed *= 1 + (73.05 + (spread or 0.)) / 100 * days / 365.25
    assert result['equity_curve'][-1] == pytest.approx(15000. - borrowed, abs=1e-9)


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_negative_effective_margin_rate_refuses_instead_of_flooring(bar_core):
    strategies, frame, options, capital = build_case(margin=True, spread=-300.)
    with pytest.raises(ValueError, match='negative effective margin'):
        run_module.run_backtest(strategies, frame, initial_capital=capital,
                               options={**options, 'bar_core': bar_core})


@pytest.mark.parametrize('series', [[], {'bad-date': 5.}, {'2024-01-01': np.nan},
    pd.Series([1., 2.], index=pd.to_datetime(['2024-01-01', '2024-01-01']))])
def test_invalid_dated_rates_refuse(series):
    with pytest.raises((ValueError, TypeError), match='risk_free_rate_series'):
        validate_photon_options({'risk_free_rate_series': series})


def test_dated_rates_refuse_disabled_or_nonshared_balance_model():
    for extra in ({'account_interest_model': 'off'}, {'shared_cash': False},
                  {'accrue_financing_interest': True}, {'financing_periods_per_year': 252}):
        with pytest.raises(ValueError):
            validate_photon_options({'risk_free_rate_series': {'2024-01-01': 5.}, **extra})


def import_case(tmp_path, *, symbol='RATE', strategy_extra=''):
    from photontest.rts_import import import_rts
    (tmp_path / 'bars.csv').write_text('Date,Symbol,Open,High,Low,Close,Volume\n'
        '2024-09-05,AAA,100,100,100,100,1000\n'
        '2024-09-06,AAA,100,100,100,100,1000\n'
        '2024-09-09,AAA,100,100,100,100,1000\n'
        '2024-09-05,RATE,36.525,36.525,36.525,36.525,0\n'
        '2024-09-06,RATE,73.05,73.05,73.05,73.05,0\n')
    script = tmp_path / 'case.rts'
    script.write_text(f'''Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
Settings:
    StartDate: 2024-09-06
    EndDate: 2024-09-09
    AccountSize: 10000
    RiskFreeRateSym: {symbol}
    CashIntPct: -0.5
Strategy: Probe
    EntrySetup: 1
    ExitRule: 0
    Quantity: 1
    QtyType: Shares
    Compounded: True
{strategy_extra}''')
    cfg, notes = import_rts(script)
    assert not [n for n in notes if n.level == 'error'], notes
    return cfg


def load_import(cfg):
    import json
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec
    return load_data(RunSpec(portfolio_name=cfg['name'], data_source=cfg['data_source'],
        start_date=cfg['start_date'], end_date=cfg['end_date'], initial_capital=10000.,
        engine_options={**cfg['engine_options'], 'use_portfolio_config': True,
                        'portfolio_config_json': json.dumps(cfg)}))


@pytest.mark.parametrize('bar_core', ['off', 'auto'])
def test_imported_rate_is_data_only_and_preserves_prestart_history(tmp_path, bar_core):
    from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    cfg = import_case(tmp_path)
    frame = load_import(cfg)
    assert set(frame.index.get_level_values('symbol')) == {'AAA'}
    assert frame.attrs['risk_free_rate_source']['rates'][pd.Timestamp('2024-09-05', tz='UTC')] == 36.525
    result = run_module.run_backtest(build_advanced_strategies_from_config(PortfolioConfig.from_dict(cfg)),
        frame, initial_capital=10000., options={**cfg['engine_options'], 'bar_core': bar_core,
                                               'account_ledger_audit': True})
    # Warmup produces Friday's entry; Monday posts on Friday's remaining $9,900.
    assert result['equity_curve'][-1] == pytest.approx(10000. + 9900. * .7255 * 3 / 365.25)
    assert all(t['symbol'] == 'AAA' for t in result['trades'])


def test_missing_imported_rate_refuses_clearly(tmp_path):
    cfg = import_case(tmp_path, symbol='ABSENT')
    with pytest.raises(ValueError, match='RiskFreeRateSym.*ABSENT.*not present'):
        load_import(cfg)


def test_prior_date_last_rate_is_frozen_and_excludes_current_date():
    from photontest.engine.driver_accounting import prior_close_balance_rates
    dates = pd.to_datetime(['2024-09-05 10:00', '2024-09-05 11:00',
                            '2024-09-06 10:00', '2024-09-06 11:00'])
    series = pd.Series([1., 90., 80., 70.], index=pd.to_datetime([
        '2024-09-05 09:00', '2024-09-05 10:00', '2024-09-05 11:00', '2024-09-06 10:00']))
    options = {'risk_free_rate_series': series, 'cash_interest_rate_annual': -.005}
    cash, _ = prior_close_balance_rates(dates, np.ones(4, bool), options, 4)
    np.testing.assert_allclose(cash, [0., 0., .795, .795], rtol=0, atol=1e-15)
    prefix, _ = prior_close_balance_rates(dates[:3], np.ones(3, bool), options, 3)
    np.testing.assert_array_equal(prefix, cash[:3])


@pytest.mark.parametrize('extra', ['    StartPercent: 100\n', '    Compounded: False\n'])
def test_imported_rate_preserves_account_interest_constraints(tmp_path, extra):
    from photontest.rts_import import import_rts
    cfg = import_case(tmp_path)
    path = tmp_path / 'case.rts'
    path.write_text(path.read_text().replace('    Compounded: True\n', extra))
    _, notes = import_rts(path)
    assert any(n.level == 'error' and 'interest' in n.message for n in notes)


def test_reference_short_proceeds_interest_refuses_clearly():
    with pytest.raises(ValueError, match='short-proceeds interest'):
        validate_photon_options({'risk_free_rate_series': {'2024-01-01': 5.},
                                 'ShortPrcdsIntPct': -0.5})


def test_naive_close_times_use_the_declared_timezone():
    from photontest.engine.driver_accounting import prior_close_balance_rates
    dates = pd.to_datetime(['2024-09-05 10:00', '2024-09-06 10:00'])
    options = {'timezone': 'America/New_York', 'cash_interest_rate_annual': -.005,
               'risk_free_rate_series': {'2024-09-05 16:00': 1., '2024-09-06 10:00': 99.}}
    cash, _ = prior_close_balance_rates(dates, np.ones(2, bool), options, 2)
    np.testing.assert_allclose(cash, [0., .005], rtol=0, atol=1e-15)


@pytest.mark.parametrize('label', ['start', 'Start', 'open'])
@pytest.mark.parametrize('timeframe', ['1h', '1d'])
def test_start_labels_preserve_rate_calendar_dates(label, timeframe):
    from photontest.engine.driver_accounting import bind_risk_free_rate_symbol
    frame = pd.DataFrame({'C': [1., 100.]}, index=pd.MultiIndex.from_tuples([
        (pd.Timestamp('2024-09-05 23:30'), 'RATE'), (pd.Timestamp('2024-09-05 10:00'), 'AAA')],
        names=['date', 'symbol']))
    frame.attrs.update(timeframe=timeframe, bar_label=label)
    _, rates = bind_risk_free_rate_symbol(frame, 'RATE')
    assert list(rates.index) == [pd.Timestamp('2024-09-05 23:30', tz='UTC')]


def test_imported_start_label_rate_uses_prior_calendar_date(tmp_path):
    from photontest.engine.driver_accounting import prior_close_balance_rates
    cfg = import_case(tmp_path)
    path = tmp_path / 'case.rts'
    path.write_text(path.read_text().replace('CSVFields: Date,Symbol', 'CSVFields: Date,Time,Symbol')
        .replace('Settings:', '    BarSize: Hourly\n    BarTimes: Start\nSettings:\n    BarSize: Hourly'))
    (tmp_path / 'bars.csv').write_text('Date,Time,Symbol,Open,High,Low,Close,Volume\n'
        '2024-09-05,09:30,RATE,1,1,1,1,0\n'
        '2024-09-05,10:00,AAA,100,100,100,100,1000\n'
        '2024-09-06,09:30,RATE,99,99,99,99,0\n'
        '2024-09-06,10:00,AAA,100,100,100,100,1000\n'
        '2024-09-09,10:00,AAA,100,100,100,100,1000\n')
    from photontest.rts_import import import_rts
    cfg, notes = import_rts(path)
    assert not [n for n in notes if n.level == 'error'], notes
    frame = load_import(cfg)
    rates = frame.attrs['risk_free_rate_source']['rates']
    assert pd.Timestamp('2024-09-06 09:30', tz='UTC') in rates
    cash, _ = prior_close_balance_rates(frame.index.get_level_values('date'), np.ones(len(frame), bool),
        {'risk_free_rate_series': rates, 'cash_interest_rate_annual': -.005}, len(frame))
    friday = frame.index.get_level_values('date') == pd.Timestamp('2024-09-06 10:00')
    assert cash[friday][0] == pytest.approx(.005)


def test_provider_reference_import_refuses_missing_prestart_history(monkeypatch):
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec
    import json
    source = {'import_sources': [{'DataSource': 'FlexData', 'IncludeList': 'AAA,RATE'}]}
    cfg = {'realtest_source': source, 'engine_options': {'_risk_free_rate_symbol': 'RATE'}}
    with pytest.raises(ValueError, match='RiskFreeRateSym.*pre-start.*CSV'):
        load_data(RunSpec(portfolio_name='probe', data_source='flexdata:AAA,RATE',
            start_date='2024-09-06', end_date='2024-09-09',
            engine_options={'_risk_free_rate_symbol': 'RATE', 'use_portfolio_config': True,
                            'portfolio_config_json': json.dumps(cfg)}))


def test_midnight_daily_rates_are_not_available_on_their_date_in_hourly_runs():
    from photontest.engine.driver_accounting import prior_close_balance_rates
    dates = pd.to_datetime(['2024-09-05 10:00', '2024-09-05 11:00',
                            '2024-09-06 10:00', '2024-09-06 11:00'])
    cash, _ = prior_close_balance_rates(dates, np.ones(4, bool), {
        'risk_free_rate_series': {'2024-09-05': 1., '2024-09-06': 99.},
        'cash_interest_rate_annual': -.005}, 4)
    np.testing.assert_allclose(cash, [0., 0., .005, .005], rtol=0, atol=1e-15)


def test_naive_bars_use_run_timezone_for_rate_dates():
    from photontest.engine.driver_accounting import prior_close_balance_rates
    # Naive bars are New York wall clock. The last New York observation on
    # September 5 is stamped September 6 in UTC.
    dates = pd.to_datetime(['2024-09-05 10:00', '2024-09-05 22:00',
                            '2024-09-06 10:00', '2024-09-06 11:00'])
    rates = pd.Series([1., 90., 2., 99.], index=pd.to_datetime([
        '2024-09-05 02:00Z', '2024-09-05 04:00Z',
        '2024-09-06 03:00Z', '2024-09-06 04:00Z']))
    cash, _ = prior_close_balance_rates(dates, np.ones(4, bool), {
        'timezone': 'America/New_York', 'risk_free_rate_series': rates,
        'cash_interest_rate_annual': -.005}, 4)
    np.testing.assert_allclose(cash, [.005, .005, .015, .015], rtol=0, atol=1e-15)


def test_rates_follow_the_interest_posting_calendar():
    from photontest.engine.driver_accounting import balance_accrual_years, prior_close_balance_rates
    # Aware UTC bars post on their own UTC dates (balance_accrual_years), so the
    # rate must change on exactly those posting rows, whatever the run timezone.
    dates = pd.to_datetime(['2024-09-05 14:00Z', '2024-09-06 02:00Z',
                            '2024-09-06 14:00Z', '2024-09-06 15:00Z'])
    rates = pd.Series([1., 90., 2., 99.], index=pd.to_datetime([
        '2024-09-05 02:00Z', '2024-09-05 04:00Z',
        '2024-09-06 03:00Z', '2024-09-06 04:00Z']))
    cash, _ = prior_close_balance_rates(dates, np.ones(4, bool), {
        'timezone': 'America/New_York', 'risk_free_rate_series': rates,
        'cash_interest_rate_annual': -.005}, 4)
    years = balance_accrual_years(dates, 4, np.ones(4, bool))
    np.testing.assert_array_equal(np.flatnonzero(years), [1])
    np.testing.assert_allclose(cash, [0., .895, .895, .895], rtol=0, atol=1e-15)


def test_imported_rate_runs_through_the_managed_run_spec(tmp_path):
    from photontest.app_services.adapters.photontest_adapter import run_full_backtest
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
    cfg = import_case(tmp_path)
    spec, _, errors = build_run_spec_from_portfolio(
        PortfolioConfig.from_dict(cfg), extra_options={"time_index_guard": "off", "instrument_metadata_by_symbol": {
            "AAA": {"price_currency": "USD", "point_value": 1.}}})
    assert not errors
    result = run_full_backtest("risk-free-managed", spec)
    assert all(t["symbol"] == "AAA" for t in result.trades)
    # The -0.5 spread must survive managed option validation (bound before the series).
    assert result.equity_curves["Combined"][-1] == pytest.approx(10000. + 9900. * .7255 * 3 / 365.25)
