"""Static panel stages compared with the prepared Python engine matrices."""
import numpy as np
import pytest

from photontest.engine.rust.evalcheck import check_expressions
from tests.test_rust_core_evalcheck import panel


def test_pre_futures_wire_version_is_refused():
    """A stale extension must never silently ignore the new money-path wire fields."""
    import json
    import photon_rust_core

    values = np.ones(1)
    with pytest.raises(ValueError, match="program version 1"):
        photon_rust_core.evaluate(json.dumps({"version": 1, "nodes": []}), [],
            np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64), *([values] * 5), 86400000)


def assert_parity(texts, timeframe, **options):
    frame = panel(timeframe, rows=240)
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    reports = check_expressions(texts, frame,
                                options={"data_validation_mode": "off", "time_index_guard": "off", **options},
                                base_timeframe=timeframe)
    assert all(r.passed for r in reports.values()), {k: v for k, v in reports.items() if not v.passed}


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
@pytest.mark.parametrize("mode", ["default", "realtest"])
def test_cross_stages_filters_ties_and_missingness(timeframe, mode):
    assert_parity(["#Rank(C)", "#Rank(1)", "#Sum(C)", "#Avg(V)",
                   "#Rank(C,C>33)", "#Sum(C,C>1000)",
                   "MA(#Avg(C),3)", "#Rank(MA(C,3))", "#Sum(#Rank(C))"],
                  timeframe, rt_rank_mode=mode)


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
def test_external_symbol_alignment(timeframe):
    assert_parity(['Extern($AAA,C)', 'Extern($LATE,C)', 'Extern($LATE,MA(C,3))',
                   'Extern($LATE,1)', 'C/Extern($AAA,C)', '#Rank(Extern($LATE,C)+C)'], timeframe)


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
def test_symbol_comparisons(timeframe):
    assert_parity(['Symbol==$AAA', 'Symbol!=$LATE', 'If(Symbol==$AAA,C,V)', 'Symbol', 'Symbol==1'], timeframe)


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
def test_legacy_available_helpers(timeframe):
    assert_parity(['highest_h_30_avail', 'lowest_c_180_avail', 'ma_dollar_5_avail'], timeframe)


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
def test_recursive_library_initialization_and_multiple_lags(timeframe):
    assert_parity(['counter', 'unseeded', 'counter[1]+C', '#Rank(counter)'], timeframe,
                  library={"counter": "If(IsNaN(counter[1]),1,counter[1]+1)",
                           "unseeded": "unseeded[1]+1"})


def test_daily_barriers_on_hourly_grid():
    assert_parity(['Extern(~Daily,#Rank(C))', 'Extern(~Daily,#Avg(C))',
                   'Extern(~Daily,MA(#Sum(C),3))', 'Extern(~Daily,#Avg(V))',
                   'Extern(~Daily,Extern($LATE,C))'], '1h')


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
def test_extern_indicator_windows_ignore_caller_strictness(timeframe):
    assert_parity(['Extern($AAA,MA(C,3))', 'Extern($LATE,MA(C,3))',
                   'Extern($LATE,Highest(C,3))', 'window', 'Extern($LATE,window)'],
                  timeframe, use_available_bars=False, library={'window': 'MA(C,3)'})


@pytest.mark.parametrize("clock", ["", "1d"])
def test_unknown_native_symbol_literal_refuses(clock):
    import json
    import photon_rust_core

    with pytest.raises(ValueError, match="unrecognized symbol literal"):
        check_expressions(['Symbol==$MISSING'], panel("1h" if not clock else "1d"),
                          base_timeframe="1h" if not clock else "1d",
                          options={"data_validation_mode": "off", "time_index_guard": "off"})
    nodes = [{"op": "synth:symbol_literal", "args": [], "attr": "MISSING", "clock": clock}]
    field = np.array([1., 2.])
    with pytest.raises(ValueError, match="unrecognized symbol literal"):
        photon_rust_core.evaluate(json.dumps({"version": 2, "nodes": nodes}), [0],
                                  np.array([0, 2], dtype=np.int64), np.array([0, 86400000], dtype=np.int64),
                                  *([field] * 5), 86400000, symbol_names=["AAA"])


def test_static_root_is_usable_in_graph_with_dynamic_offset():
    import json
    import photon_rust_core

    nodes = [{"op": "field", "args": [], "attr": "C"},
             {"op": "position:bars_held", "args": [], "flags": ["position"]},
             {"op": "offset", "args": [0, 1], "flags": ["position"]}]
    field = np.array([1., 2.])
    column = photon_rust_core.evaluate(json.dumps({"version": 2, "nodes": nodes}), [0],
                                       np.array([0, 2], dtype=np.int64), np.array([0, 86400000], dtype=np.int64),
                                       *([field] * 5), 86400000)[0]
    np.testing.assert_array_equal(column, field)


def test_bare_symbol_uses_python_column_indices():
    import json
    import photon_rust_core
    from photontest.tf_resolve import _bind_symbol_aliases
    from photontest.expr_parser import parse_expression

    symbols = ["ZZZ", "AAA"]
    arrays = {"C": np.ones((2, 2))}
    _bind_symbol_aliases(arrays, symbols, {"probe": parse_expression("Symbol")}, dtype=np.dtype('float64'))
    fields = np.ones(4)
    program = json.dumps({"version": 2, "nodes": [{"op": "synth:symbol", "args": []}]})
    result = photon_rust_core.evaluate(program, [0], np.array([0, 2, 4], dtype=np.int64),
                                       np.array([0, 86400000, 0, 86400000], dtype=np.int64),
                                       *([fields] * 5), 86400000, symbol_names=symbols)[0]
    np.testing.assert_array_equal(result, arrays['symbol'].T.ravel())


def test_constant_data_expressions_are_available_before_daily_completion():
    assert_parity(['enabled', 'weight'], '1h', data_definitions={
        'one': {'expression': '1', 'bar_size': '1d'},
        'enabled': {'expression': 'one == one', 'bar_size': '1d'},
        'weight': {'expression': 'one * 0.25', 'bar_size': '1d'},
    })


def test_daily_producer_does_not_publish_incomplete_symbol_end():
    frame = panel('1h', rows=120)
    frame.attrs.update(timeframe='1h', bar_label='start')
    final = frame.index.get_level_values('date').max()
    frame.loc[(final, 'AAA'), :] = np.nan
    reports = check_expressions(['daily_close', 'Extern(~Daily,C)'], frame, base_timeframe='1h',
                                options={'data_validation_mode': 'off', 'time_index_guard': 'off',
                                         'rt_source_lifecycle': True, 'market': 'crypto',
                                         'data_definitions': {'daily_close': {'expression': 'C', 'bar_size': '1d'}}})
    assert all(r.passed for r in reports.values()), reports


def test_native_daily_indicators_keep_float64_precision():
    frame = panel('1h', rows=240)
    frame.attrs.update(timeframe='1h', bar_label='start')
    reports = check_expressions(['Extern(~Daily,CCI(3))', 'Extern(~Daily,ADX(3))',
                                 'Extern(~Daily,MA(C,3))'], frame, base_timeframe='1h', rel=1e-10,
                                options={'data_validation_mode': 'off', 'time_index_guard': 'off'})
    assert all(r.passed for r in reports.values()), reports


def test_columnar_keeps_oracle_symbol_order_with_late_earlier_name():
    import pandas as pd
    from photontest.engine.rust.spec import columnar
    from photontest.shared_cache import SharedDataCache

    dates = pd.date_range('2024-01-01', periods=3)
    index = pd.MultiIndex.from_tuples([(dates[0], 'ZZZ'), (dates[1], 'AAA'), (dates[1], 'ZZZ'),
                                      (dates[2], 'AAA'), (dates[2], 'ZZZ')], names=['date', 'symbol'])
    frame = pd.DataFrame({'O': 10., 'H': 11., 'L': 9., 'C': 10., 'V': 100.}, index=index)
    oracle = SharedDataCache.from_df(frame, validation_mode='off')
    packed = columnar(frame)
    assert packed['symbols'] == oracle.symbols == ['ZZZ', 'AAA']


def test_late_daily_values_wait_for_symbols_first_completed_bar():
    import pandas as pd

    dates = pd.date_range('2024-01-01', periods=72, freq='h')
    frame = pd.concat([pd.DataFrame({'date': dates[start:], 'symbol': symbol,
                                     'O': 10., 'H': 11., 'L': 9., 'C': 10., 'V': 100.})
                       for symbol, start in [('AAA', 0), ('BBB', 33)]]).set_index(['date', 'symbol']).sort_index()
    frame.attrs.update(timeframe='1h', bar_label='start', timezone='UTC')
    reports = check_expressions(['one', 'symbol_value', 'Extern(~Daily,1)', 'Extern(~Daily,#Avg(C))'],
                                frame, base_timeframe='1h', options={
                                    'data_validation_mode': 'off', 'time_index_guard': 'off',
                                    'data_definitions': {'one': {'expression': '1', 'bar_size': '1d'},
                                                         'symbol_value': {'expression': 'Symbol', 'bar_size': '1d'}}})
    assert all(r.passed for r in reports.values()), reports
