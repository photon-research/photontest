"""Named-session schedule facts feed native evaluation and chronological execution."""
from __future__ import annotations

import pytest

from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results
from tests.core_corpus_inputs import corporate_action_inputs
from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one

pytest.importorskip("photon_rust_core")


def _items(result):
    return result if isinstance(result, list) else [result]


@pytest.mark.parametrize("builder,family", [("hetero_session_case", None), ("split_case", "hetero"),
                                            ("coarse_case", "windows")])
def test_named_session_corpus_runs_natively(builder, family):
    fn = getattr(corpus, builder)
    strategies, frame, options, capital = fn(0) if family is None else fn(0, family)
    # KNOWN_BUGS Daily-Intraday-1 case 3 (Rust-only): s1's ThisClose `BarsHeld >= 4` is read on a day's last row,
    # which counts the closes held before it, so it exits a day after [PY] ([PY] runs it as `BarsHeld >= 5` for the
    # strict compare): its S03 long from the 1/9 open has held 1/9, 1/10, 1/13 and 1/14 at 1/15's close.
    case3 = builder != "coarse_case"
    with corporate_action_inputs():
        candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust"})
        python = python_close_rule_plus_one(strategies) if case3 else strategies
        reference = run_backtest(python, frame, capital, {**options, "core": "python"})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _items(candidate))
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    if case3:
        first = next(row for row in _items(candidate) if row["strategy_name"] == "s1")["trades"][0]
        assert (first["symbol"], str(first["entry_timestamp"])[:16], str(first["exit_timestamp"])[:16]) == (
            "S03", "2025-01-09 08:00", "2025-01-15 11:00")


def _compare(strategies, frame, options, python=None, rust_only=()):
    # python: [PY]'s own copies of the strategies (python_close_rule_plus_one); rust_only: Rust-only hand values
    candidate = run_backtest(strategies, frame, 10000.0, {**options, "core": "rust"})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _items(candidate))
    reference = run_backtest(python or strategies, frame, 10000.0, {**options, "core": "python"})
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=[*case1, *rust_only])
    assert report.passed, report.text()
    for expected, actual in zip(_items(reference), _items(candidate)):
        for key in ("session_labels", "session_policy"):
            assert actual.get(key) == expected.get(key)
    return candidate


@pytest.mark.parametrize("expression", ["C", "C[1]", "#rank(C)"])
def test_heterogeneous_native_values_and_offsets(expression):
    from photontest import AdvancedStrategy
    import pandas as pd
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6, 7, 8, 9) for hour, minute in
                             ((8,30), (9,0), (9,30), (10,0), (10,30), (11,0))])
    values = [v for day in (1,2,3,4) for i in range(1,7) for v in (100*day+i, 1000*day+i)]
    frame = pd.DataFrame({key: values for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends, ['A','B']], names=['date','symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    strategy = AdvancedStrategy(name='mixed', side='long', decision_timeframe='1d', session='mixed',
                                entry_setup='True', exit_rule='BarsHeld >= 1', entry_time='this_close',
                                exit_time='this_close', qty_type='shares', quantity_expr=expression, max_positions=2)
    # KNOWN_BUGS Daily-Intraday-1 case 3 (Rust-only): the ThisClose `BarsHeld >= 1` read on a day's last row counts
    # the closes held before it, so A's first long (A's day ends at its 09:30 bar) closes two days after its entry,
    # at 300 + 3, not at [PY]'s next-day close ([PY] runs it as `BarsHeld >= 2` for the strict compare)
    candidate = _compare(strategy, frame, {'timeframe':'30m', 'sessions':{'mixed':'08:00 - 11:00, A 08:00 - 09:30'},
                                           'liquidate_on_end':True, 'allocator_mode':'realtest',
                                           'selector_mode':'realtest'}, python=python_close_rule_plus_one([strategy]))
    first = next(t for t in _items(candidate)[0]["trades"] if t["symbol"] == "A")
    assert (first["entry_price"], first["exit_price"]) == {"C[1]": (203., 403.)}.get(expression, (103., 303.))


@pytest.mark.parametrize("boundary", [None, "18:00"])
def test_native_session_calendar_leaves(boundary):
    from tests.test_session_calendar_features import _make_df_from_timestamps, _simple_strat
    import pandas as pd
    days = pd.bdate_range('2024-01-02', periods=4)
    frame = _make_df_from_timestamps([d + off for d in days for off in
                                     (pd.Timedelta(hours=9, minutes=30), pd.Timedelta(hours=12, minutes=30),
                                      pd.Timedelta(hours=15, minutes=30))])
    strategy = _simple_strat(entry_setup='BarTime >= 930 & SessionHigh >= SessionOpen',
                             exit_rule='BarTime >= 1530 | C <= SessionLow')
    _compare(strategy, frame, {'timeframe':'1h', 'bars_per_session':3,
                               'time_index_guard':'off', 'session_boundary_time':boundary})


@pytest.mark.parametrize("session, dropped", [(None, []), ('9:00 - 16:00', []),
                                            ('9:00 - 16:00', [(2, 10)]),
                                            ('0:00 - 24:00', [(1, 16)])])
def test_native_named_session_edges(session, dropped):
    from tests import test_named_session_windows as reference_tests
    import photontest.engine.run as run_module
    original = run_module.run_backtest
    def compare_public(strategies, frame, initial_capital=100000.0, options=None):
        candidate = original(strategies, frame, initial_capital, {**(options or {}), 'core':'rust'})
        assert all(row.get('core_path') == 'rust' for row in _items(candidate))
        expected = original(strategies, frame, initial_capital, {**(options or {}), 'core':'python'})
        case1 = daily_last_row_bars_held(expected, candidate, frame, options)  # Daily-Intraday-1 case 1 only
        report = compare_results(expected, candidate, kind='case', expected=case1)
        assert report.passed, report.text()
        return candidate
    from unittest.mock import patch
    with patch.object(run_module, 'run_backtest', compare_public):
        row = next(row for row in reference_tests.NATIVE_SESSION_EDGES if row[:2] == (session, dropped))
        reference_tests.test_session_edges_match_native_realtest(*row)


def test_bare_symbol_literal_and_data_column():
    from photontest import AdvancedStrategy
    import pandas as pd
    dates = pd.bdate_range('2025-01-06', periods=5)
    frame = pd.DataFrame({key:[100.0]*10 for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([dates,['AAA','BBB']],names=['date','symbol']))
    frame['okflag'] = 1.0
    strategy = AdvancedStrategy(name='literal',side='long', entry_setup='Symbol == AAA & okflag > 0',
                                exit_rule='BarsHeld >= 1',qty_type='shares',quantity=1,max_positions=2)
    _compare(strategy, frame, {})


def test_supplied_timeframe_without_session_stays_refused():
    from photontest.engine.rust.sessions import prepare
    from photontest.engine.rust.dispatch import RustUnsupported
    strategies, frame, options, _ = corpus.coarse_case(0, 'windows')
    from dataclasses import replace
    strategies = [replace(st, session=None) for st in strategies]
    with pytest.raises(RustUnsupported, match='without a named Session'):
        prepare(frame, strategies, {**options, 'sessions':{}})


@pytest.mark.parametrize('name', [
    'test_named_daily_strategy_runs_at_short_close_through_public_engine',
    'test_named_session_on_naive_uncalendared_source_reads_wall_clock_as_utc',
    'test_data_only_named_session_on_naive_source_runs',
    'test_bartime_and_session_identifiers_work_in_strategy_expressions',
    'test_half_day_session_warns_with_custom_session_boundary',
    'test_dst_calendar_with_timezone_aware_bars_passes_strict_guard',
    'test_session_identifier_forces_arrays_path_on_daily_single_strategy',
])
def test_existing_session_entrypoints_use_rust(name):
    from tests import test_named_session_windows, test_session_calendar_features
    import photontest.engine as package
    import photontest.engine.run as module
    original = module.run_backtest
    def compare_public(strategies, frame, initial_capital=100000.0, options=None):
        candidate = original(strategies, frame, initial_capital, {**(options or {}), 'core':'rust'})
        assert all(row.get('core_path') == 'rust' for row in _items(candidate)), candidate
        expected = original(strategies, frame, initial_capital, {**(options or {}), 'core':'python'})
        case1 = daily_last_row_bars_held(expected, candidate, frame, options)  # Daily-Intraday-1 case 1 only
        report = compare_results(expected, candidate, kind='case', expected=case1)
        assert report.passed, report.text()
        for a, b in zip(_items(expected), _items(candidate)):
            for key in ('session_labels', 'session_policy'):
                assert a.get(key) == b.get(key)
        return candidate
    from unittest.mock import patch
    test = getattr(test_named_session_windows, name, None) or getattr(test_session_calendar_features, name)
    with patch.object(module, 'run_backtest', compare_public), patch.object(package, 'run_backtest', compare_public):
        test()


def test_boundary_owned_daily_clock_matches_reference():
    import pandas as pd
    from photontest import AdvancedStrategy
    dates = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:00Z' for day in (6,7,8,9) for hour in (10,16,19)])
    frame = pd.DataFrame({key:[100+i for i in range(len(dates))] for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([dates,['A']],names=['date','symbol']))
    frame.attrs.update(timeframe='1h',bar_label='end')
    strategy = AdvancedStrategy(name='overnight',side='long',decision_timeframe='1d',entry_setup='True',
                                exit_rule='BarsHeld >= 1',qty_type='shares',quantity=1,max_positions=1)
    _compare(strategy,frame,{'timeframe':'1h','session_boundary_time':'18:00','time_index_guard':'off',
                             'liquidate_on_end':True})


def test_supplied_daily_ma_after_weekend_preserves_comparison_order():
    strategies, frame, options, capital = corpus.coarse_case(3, 'windows')
    candidate = run_backtest(strategies, frame, capital, {**options, 'core':'rust'})
    assert all(row.get('core_path') == 'rust' for row in _items(candidate))
    reference = run_backtest(strategies, frame, capital, {**options, 'core':'python'})
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind='case', expected=case1)
    assert report.passed, report.text()


def test_named_extra_input_samples_last_owner_row():
    from photontest import AdvancedStrategy
    from tests.test_named_session_windows import _hourly
    import numpy as np
    frame = _hourly((6,7,8,9), range(10,17))
    frame['okflag'] = np.arange(len(frame), dtype=float) + 1
    strategy = AdvancedStrategy(name='extra',side='long',decision_timeframe='1d',session='s',
                                entry_setup='okflag > 0',entry_time='this_close',exit_rule='BarsHeld >= 1',
                                exit_time='this_close',qty_type='shares',quantity_expr='okflag',max_positions=1)
    # KNOWN_BUGS Daily-Intraday-1 case 3 (Rust-only): the 1/6 close long (7 shares, okflag) reads BarsHeld 0 on 1/7's
    # last row and closes at 1/8's 316 ([PY]: 1/7's 216; [PY] runs `BarsHeld >= 2` for the strict compare)
    candidate = _compare(strategy,frame,{'timeframe':'1h','sessions':{'s':'09:00 - 16:00'},'liquidate_on_end':True,
                                         'selector_mode':'realtest','allocator_mode':'realtest'},
                         python=python_close_rule_plus_one([strategy]))
    first = _items(candidate)[0]["trades"][0]
    assert (first["shares"], first["entry_price"], first["exit_price"], first["pnl"]) == (7., 116., 316., 1400.)


@pytest.mark.parametrize('seed', [2, 3])
def test_named_session_corpus_with_extra_inputs(seed):
    strategies, frame, options, capital = corpus.hetero_session_case(seed)
    # 1e item 6: s1's AllowMissingBar entry decides on a symbol's other bars of a day missing its last one.
    candidate = run_backtest(strategies, frame, capital, {**options, 'core':'rust'})
    assert all(row.get('core_path') == 'rust' for row in _items(candidate)), candidate
    reference = run_backtest(strategies, frame, capital, {**options, 'core':'python'})
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind='case', expected=case1)
    assert report.passed, report.text()
    for left, right in zip(_items(reference), _items(candidate)):
        assert left.get('build_warning_details', []) == right.get('build_warning_details', [])


# seed 3 (s0's intraday ExitStop reads NetExp on a Session) runs since 543 P3-b2 row 33 (1886e8434): Rust == Python loop
# in test_named_session_corpus_with_extra_inputs[3] and test_rust_parity_p3_exit_levels.py
@pytest.mark.parametrize('seed,reason', [(1,'runtime offsets require a static base-clock source')])
def test_named_session_unrelated_runtime_combinations_stay_refused(seed, reason):
    from photontest.engine.rust.spec import run
    from photontest.engine.rust.dispatch import RustUnsupported
    strategies, frame, options, capital = corpus.hetero_session_case(seed)
    with pytest.raises(RustUnsupported, match=reason):
        run(strategies, frame, capital, options)


def test_early_close_exit_levels_read_previous_own_decision():
    from photontest import AdvancedStrategy
    import pandas as pd
    dates = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z' for day in (6,7,8)
                              for hour,minute in ((8,30),(9,0),(9,30),(10,0),(10,30),(11,0))])
    index = pd.MultiIndex.from_product([dates,['A','B']], names=['date','symbol'])
    frame = pd.DataFrame({key:[value for _ in dates for value in (10.0,100.0)] for key in 'OHLC'},index=index)
    frame['H'] += 0.5
    frame['L'] -= 0.5
    frame['V'] = 1000.0
    frame.loc[(slice(pd.Timestamp('2025-01-08',tz='UTC'), None), 'A'),'H'] = 15.0
    frame.attrs.update(timeframe='30m',bar_label='end')
    strategy = AdvancedStrategy(name='early',side='short',decision_timeframe='1d',session='s',
                                entry_setup='Symbol == A',exit_rule='False',exit_stop='C + 1',
                                qty_type='shares',quantity=1,max_positions=1)
    _compare(strategy,frame,{'timeframe':'30m','sessions':{'s':'08:00 - 11:00, A 08:00 - 09:30'},
                             'liquidate_on_end':True,'selector_mode':'realtest','allocator_mode':'realtest'})


def test_named_extern_absent_symbol_is_refused():
    from photontest import AdvancedStrategy
    from photontest.engine.rust.spec import run
    from photontest.engine.rust.dispatch import RustUnsupported
    from tests.test_named_session_windows import _hourly
    strategy = AdvancedStrategy(name='missing',side='long',decision_timeframe='1d',session='s',
                                entry_setup='Extern($MISSING, C) > 0',exit_rule='False',
                                qty_type='shares',quantity=1,max_positions=1)
    with pytest.raises(RustUnsupported, match='Extern symbol.*absent'):
        run(strategy,_hourly((6,7,8),range(10,17)),10000.0,
            {'timeframe':'1h','sessions':{'s':'09:00 - 16:00'}})


# P8-G: price entries rest to the plan's expiry row; P8-H: attached exits are set once per owner period from the
# scheduled source row, as a Daily clock's (strict: test_rust_core_coarse_intraday_8g.py)
@pytest.mark.parametrize('field', ['entry_limit','entry_stop','exit_stop','exit_limit'])
def test_named_intraday_price_and_attached_exit_orders_are_accepted(field):
    from photontest import AdvancedStrategy
    from photontest.engine.rust.spec import portfolio_spec
    from photontest.engine.rust.lower import lower
    from photontest.engine.rust.normalize import normalize
    strategy = AdvancedStrategy(name='four',side='long',decision_timeframe='4h',session='day',
                                entry_setup='True',exit_rule='False',qty_type='shares',quantity=1,
                                **{field:'C'})
    norm = normalize([strategy],{'timeframe':'1h','sessions':{'day':'09:00 - 17:00'},
                                'selector_mode':'realtest','allocator_mode':'realtest'})
    program = lower(norm.strategies,norm.library,base_timeframe='1h',options=norm.options)
    portfolio_spec(norm.strategies,program,norm.options,10000.0)


@pytest.mark.parametrize("ending", [False, True])
def test_a_symbol_session_this_close_rule_does_not_fill_on_a_day_missing_its_tail(ending):
    # B's own Session window (09:00 - 11:00) and its day 2 lacks the 10:00 - 11:00 bars (a gap, or the end of its
    # data). [PY] compiler period_close_start_rows is None for a symbol-qualified Session, so a ThisClose rule decided
    # on that day's 11:00 row has no close to fill at: B holds (Rust filled at B's 09:30 close).
    from photontest import AdvancedStrategy
    import pandas as pd
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6, 7, 8, 9) for hour, minute in
                             ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))])
    frame = pd.DataFrame({key: [100.0 + k for k in range(len(ends)) for _ in 'AB'] for key in 'OHLC'},
                         index=pd.MultiIndex.from_product([ends, ['A', 'B']], names=['date', 'symbol']))
    frame['V'] = 1e6
    missing = [(d, 'B') for d in ends if (d.day == 7 and d.hour >= 10) or (ending and d.day > 7)]
    frame = frame.drop(missing)
    frame.attrs.update(timeframe='30m', bar_label='end')
    strategy = AdvancedStrategy(name='mixed', side='long', decision_timeframe='1d', session='mixed',
                                entry_setup='Day == 6', exit_rule='True', entry_time='this_close',
                                exit_time='this_close', qty_type='shares', quantity=10., max_positions=2)
    # KNOWN_BUGS Daily-Intraday-1 case 5 (Rust-only): with B's data ending, its 1/6 long holds one close (1/7's 09:30
    # bar) when liquidated at the end; [PY] counts the empty 1/8 and 1/9 too
    rust_only = [ExpectedDifference(candidate_values={"bars_held": 1}, predicate=lambda piece: (
        piece["symbol"] == "B" and piece["entry_date"] == 5))] if ending else []
    _compare(strategy, frame, {'timeframe': '30m', 'sessions': {'mixed': '08:00 - 11:00, B 09:00 - 11:00'},
                               'liquidate_on_end': True, 'allocator_mode': 'realtest', 'selector_mode': 'realtest'},
             rust_only=rust_only)


@pytest.mark.parametrize("boundary", [None, "18:00"])
def test_session_vwap_trades_match(boundary):
    # SessionVWAP reaches the Rust core as a prepared column: the same trades as [PY]
    from tests.test_session_calendar_features import _simple_strat, vwap_frame
    candidate = _compare(_simple_strat(entry_setup="C > SessionVWAP", exit_rule="bars_held >= 1"), vwap_frame(),
                         {"timeframe": "1m", "bars_per_session": 4, "time_index_guard": "off",
                          "session_boundary_time": boundary})
    assert _items(candidate)[0]["trades"]
