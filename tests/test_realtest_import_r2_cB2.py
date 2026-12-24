"""Importer-only MA scope and the owner's guarded breadth/foreign MA paths."""
import numpy as np
import pandas as pd
import pytest

from photontest.normalize import normalize_expression
from photontest.rts_import import normalize_imported_rts_expression
from photontest.engine.library import _eval_full_matrix
from photontest.expr_parser import parse_expression


@pytest.mark.parametrize('resolve', [False, True])
def test_ma_lowering_is_importer_only(resolve):
    expression = 'MA(C,3)'
    assert normalize_expression(expression, source='realtest', resolve_functions=resolve) == expression
    assert normalize_imported_rts_expression(expression, resolve_functions=resolve) == 'rt_ma(C,3)'
    assert normalize_imported_rts_expression('MA(V*C,MIN(BarNum,3))', resolve_functions=True) == 'ma_dollar_3_avail'


@pytest.mark.parametrize('filter_expression,expected', [('C<120', 104.66666666666667), ('C<0', np.nan)])
def test_native_guarded_breadth_predicate_respects_isnan_boundary(filter_expression, expected):
    breadth = f'#avg(if({filter_expression},C,nan))'
    expression = f'not ((not IsNan({breadth})) and {breadth}<105) and C>0'
    normalized = normalize_imported_rts_expression(expression, resolve_functions=True)
    arrays = {'C': np.array([[100., 100., 114., 121.]])}
    actual = _eval_full_matrix(parse_expression(normalized), arrays, symbols=['AAA','BBB','CCC','DDD'], rank_mode='default', dtype=np.float64)
    np.testing.assert_array_equal(actual, np.full((1,4), np.isnan(expected) or expected>=105))


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_imported_foreign_ma_uses_source_physical_history(tmp_path, core, monkeypatch):
    from photontest.loader import load
    from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
    from photontest.app_services.adapters.photontest_adapter import run_full_backtest

    path = tmp_path / 'foreign.rts'
    path.write_text('''Import:
    DataSource: CSV
    CSVFile: ?scriptpath?\\prices.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    StartDate: Earliest
    EndDate: Latest
    SaveAs: ?scriptpath?\\prices.rtd
Settings:
    DataFile: ?scriptpath?\\prices.rtd
    BarSize: Daily
    StartDate: 2025-01-06
    EndDate: 2025-01-11
Data:
    Regime: Extern($BTCUSDT, C > MA(C,3))
Strategy: Probe
    Side: Long
    EntrySetup: C>100 and Regime>0
    EntryTime: ThisClose
    ExitRule: BarsHeld>=1
    ExitTime: ThisClose
    Quantity: 1
    QtyType: Shares
    QtyRound: 0
    Commission: 0
    Slippage: 0
''')
    dates = pd.date_range('2025-01-06', periods=6)
    frame = pd.DataFrame({'O': 200., 'H': 201., 'L': 199., 'C': 200., 'V': 1000.}, index=pd.MultiIndex.from_product([dates,['BBB','BTCUSDT']],names=['date','symbol']))
    for index, close in enumerate([10.,11.,np.nan,12.,13.,14.]):
        if np.isfinite(close):
            frame.loc[(dates[index],'BTCUSDT'),['O','H','L','C']] = close
        else:
            frame = frame.drop((dates[index],'BTCUSDT'))
    frame.reset_index().rename(columns={'date':'Date','symbol':'Symbol','O':'Open',
        'H':'High','L':'Low','C':'Close','V':'Volume'}).to_csv(tmp_path/'prices.csv',index=False)
    config = load(path)
    spec, _, errors = build_run_spec_from_portfolio(config)
    assert not errors
    spec.engine_options.update(bar_core=core, parallel_indicators=False,
        instrument_metadata_by_symbol={symbol:{'price_currency':'USD','point_value':1.}
                                       for symbol in ['BBB','BTCUSDT']})
    import photontest.engine.run as run_module
    original = run_module.run_simulation
    executions = []
    def capture(portfolio, **kwargs):
        state = original(portfolio, **kwargs)
        executions.append((portfolio.bar_dates, state.trades[0], state.core_path))
        return state
    monkeypatch.setattr(run_module, 'run_simulation', capture)
    result = run_full_backtest('foreign', spec)
    assert result.trades
    assert pd.Timestamp(result.equity_dates[result.trades[0]['entry_date_idx']]) == dates[3]
    if result.core_path == 'rust':
        assert result.core_fallback is None
        assert executions == []
    else:
        assert result.core_path == 'python'
        assert result.core_fallback['requested'] == 'rust'
        assert result.core_fallback['reason']
        assert [execution[2] for execution in executions] == ['core' if core == 'auto' else None]
    assert {trade['symbol'] for trade in result.trades} == {'BBB'}



def test_static_foreign_ma_comparison_is_missing_until_full_window():
    # a comparison with a missing side is missing (native w3_expr/cmp_nan)
    arrays={'C':np.array([[10.],[11.],[np.nan],[12.],[13.]])}
    actual=_eval_full_matrix(parse_expression('C > rt_ma(C,3)'),arrays,symbols=['BTCUSDT'],rank_mode='default',dtype=np.float64)
    np.testing.assert_array_equal(actual[:,0],[np.nan,np.nan,np.nan,True,True])


@pytest.mark.parametrize('seed', range(4))
def test_foreign_ma_corpus_has_exact_per_bar_core_parity(seed):
    from photontest.engine.core.corpus import data_input_close_case
    from photontest.engine.core.harness import run_parity
    report = run_parity(lambda: data_input_close_case(seed, 'foreign_ma'),
                        check_bars=True, rewind_splits=2)
    assert report.ok and report.loop_error is None, report
