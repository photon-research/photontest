"""Public execution comparisons at the remaining clock boundaries."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame(dates, prices, timeframe):
    frame = pd.DataFrame({key: np.asarray(prices, dtype=float) for key in 'OHLCV'},
        index=pd.MultiIndex.from_product([dates,['A']], names=['date','symbol']))
    frame.attrs.update(timeframe=timeframe,bar_label='end')
    return frame


@pytest.mark.parametrize("first,ambiguity,expected", [
    ("stop", "target", 90.), ("target", "stop", 110.),
    ("both", "stop", 90.), ("both", "target", 110.),
])
@pytest.mark.parametrize("is_tracker", [False, True])
def test_daily_protection_uses_first_fine_touch_and_only_then_ambiguity(first, ambiguity, expected, is_tracker):
    dates = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{day} {hour}:00Z")
                              for day in (6, 7, 8) for hour in (9, 10)])
    frame = _frame(dates, [100.] * len(dates), "1h")
    first_bar, later_bar = (dates[2], "A"), (dates[3], "A")
    frame.loc[first_bar, "L"] = 85. if first in ("stop", "both") else 100.
    frame.loc[first_bar, "H"] = 115. if first in ("target", "both") else 100.
    frame.loc[later_bar, ["L", "H"]] = [85., 115.]
    strategy = AdvancedStrategy(is_tracker=is_tracker, name="ProtectedDaily", side="long", decision_timeframe="1d",
        session="full", entry_setup="BarDate == 20250106", entry_time="this_close",
        exit_rule="False", exit_stop="90", exit_limit="110",
        exit_stop_time="intraday", exit_limit_time="intraday", qty_type="shares", quantity=1)
    result = run_backtest(strategy, frame, options={"timeframe":"1h", "bars_per_session":2,
        "sessions":{"full":"08:00 - 10:00"}, "ambiguity_mode":ambiguity})
    assert len(result["trades"]) == 1
    assert result["trades"][0]["exit_price"] == expected
    assert result["trades"][0]["exit_timestamp"] == pd.Timestamp("2025-01-07 09:00Z")


@pytest.mark.parametrize("source,test,decision,session", [
    ("10m", "10m", "15m", "14:00 - 16:00"),
    ("1h", "1h", "1d", "14:00 - 15:40"),
])
def test_public_execution_rejects_indivisible_clocks(source, test, decision, session):
    dates = pd.date_range("2025-01-06 15:00Z", "2025-01-06 16:00Z", freq="h")
    frame = _frame(dates, [100.,100.], source)
    strategy = AdvancedStrategy(name="Invalid", side="long", decision_timeframe=decision,
        session="window", entry_setup="True", exit_rule="False", qty_type="shares", quantity=1)
    with pytest.raises(ValueError, match="(?i)(divis|integer multiple|unsupported|split|boundary|align)"):
        run_backtest(strategy, frame, options={"timeframe":test,
            "sessions":{"window":session}, "time_index_guard":"off"})


def test_minute_exit_proceeds_are_available_to_later_hourly_decision():
    dates = pd.DatetimeIndex([stamp for day in (6, 7, 8)
        for stamp in pd.date_range(f"2025-01-{day} 08:01Z", f"2025-01-{day} 10:00Z", freq="min")])
    frame = _frame(dates, np.full(len(dates), 100.), "1m")
    frame.loc[(pd.Timestamp("2025-01-07 09:15Z"), "A"), "H"] = 110.
    daily = AdvancedStrategy(name="Daily", side="long", decision_timeframe="1d", session="full",
        entry_setup="BarDate == 20250106", entry_time="this_close", exit_rule="False",
        exit_limit="110", exit_limit_time="intraday", qty_type="shares", quantity=100,
        allocation=1.)
    hourly = AdvancedStrategy(name="Hourly", side="long", decision_timeframe="1h", session="full",
        entry_setup="BarDate == 20250107 and BarTime == 1000 and Extern(@Combined, Cash) > 100000",
        entry_time="this_close", exit_rule="False", qty_type="shares", quantity=1, allocation=0.)
    options = {"timeframe":"1h", "sessions":{"full":"08:00 - 10:00"},
        "liquidate_on_end":True, "selector_mode":"realtest",
        "stats_groups":[{"name":"Combined", "members":["Daily","Hourly"], "max_positions":1}]}
    result = {r["strategy_name"]:r for r in run_backtest([daily,hourly], frame, options=options)}
    assert result["Daily"]["trades"][0]["exit_timestamp"] == pd.Timestamp("2025-01-07 09:15Z")
    assert result["Daily"]["trades"][0]["pnl"] == 1000.
    assert len(result["Hourly"]["trades"]) == 1
    assert result["Hourly"]["trades"][0]["entry_timestamp"] == pd.Timestamp("2025-01-07 10:00Z")
    assert result["PORTFOLIO"]["final_equity"] == 101000.
    # Without the fine-bar exit, the later decision cannot spend unreleased cash.
    untouched = frame.copy()
    untouched["H"] = 100.
    control = {r["strategy_name"]:r for r in run_backtest([daily,hourly], untouched, options=options)}
    assert control["Hourly"]["trades"] == []


@pytest.mark.parametrize("budget,expected_symbols", [
    ("max_new_entries", ["A", "B"]),
    ("max_new_entries_per_strategy", ["A"]),
])
def test_minute_partial_fills_do_not_replenish_owner_or_test_entry_budget(budget, expected_symbols):
    dates = pd.DatetimeIndex([stamp for day in (6, 7)
        for stamp in pd.date_range(f"2025-01-{day} 08:01Z", f"2025-01-{day} 10:00Z", freq="min")])
    frame = pd.DataFrame({"O":100., "H":100., "L":100., "C":100., "V":2.},
        index=pd.MultiIndex.from_product([dates,["A","B"]], names=["date","symbol"]))
    frame.attrs.update(timeframe="1m", bar_label="end")
    for symbol, times in (("A", ("08:15", "08:16")),
                          ("B", ("08:45", "08:46", "09:15", "09:16"))):
        for stamp in times:
            frame.loc[(pd.Timestamp(f"2025-01-07 {stamp}Z"), symbol), "L"] = 94.
    daily = AdvancedStrategy(name="Daily", side="long", decision_timeframe="1d", session="full",
        entry_setup="BarDate == 20250106", entry_time="intraday", entry_limit="95",
        exit_rule="False", qty_type="shares", quantity=2, max_positions=2, allocation=1.)
    peer = AdvancedStrategy(name="Hourly", side="long", decision_timeframe="1h", session="full",
        entry_setup="False", exit_rule="False", qty_type="shares", quantity=1, allocation=0.)
    result = {r["strategy_name"]:r for r in run_backtest([daily,peer], frame, options={
        "timeframe":"1h", "sessions":{"full":"08:00 - 10:00"}, budget:1,
        "max_volume_participation":0.5, "volume_overflow":"spill", "liquidate_on_end":True,
    })}
    trades = result["Daily"]["trades"]
    assert [trade["symbol"] for trade in trades] == expected_symbols
    assert all(trade["shares"] == 2. for trade in trades)
    assert trades[0]["entry_timestamp"] == pd.Timestamp("2025-01-07 08:14Z")
    if budget == "max_new_entries":
        assert trades[1]["entry_timestamp"] == pd.Timestamp("2025-01-07 09:14Z")
    assert result["Hourly"]["trades"] == []


def test_imported_single_day_tag_controls_the_entire_stop_limit_order(tmp_path):
    from photontest.rts_import import import_rts
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.adapters.photontest_adapter import build_advanced_strategy_from_config

    script = tmp_path / "day.rts"
    script.write_text("""Settings:
    BarSize: HalfHourly
Sessions:
    full: 08:00 - 11:00
Strategy: StopLimit
    BarSize: Hourly
    Session: full
    Side: Long
    QtyType: Shares
    Quantity: 1
    EntrySetup: BarTime == 900
    EntryTime: Intraday
    EntryStop: 105
    EntryLimit: 110 {TIF: Day}
    ExitRule: 0
""")
    imported, _ = import_rts(script)
    config = PortfolioConfig.from_dict(imported)
    strategy = build_advanced_strategy_from_config(config.strategies[0])
    assert strategy.entry_order_tif == "day"
    dates = pd.date_range("2025-01-06 08:30Z", "2025-01-06 11:00Z", freq="30min")
    frame = _frame(dates, [100.,100.,102.,102.,100.,100.], "30m")
    frame.loc[(dates[4], "A"), "O"] = 102.
    frame.loc[(dates[4], "A"), "H"] = 106.
    frame.loc[(dates[4], "A"), "L"] = 99.
    options = {"timeframe":"30m", "sessions":config.sessions, "liquidate_on_end":True,
               "time_index_guard":"off"}
    result = run_backtest(strategy, frame, options=options)
    assert len(result["trades"]) == 1
    assert result["trades"][0]["entry_price"] == 105.
    assert result["trades"][0]["entry_kind"] == "stop"
    assert result["trades"][0]["entry_timestamp"] == pd.Timestamp("2025-01-06 10:00Z")
    strategy.entry_order_tif = "bar"
    assert run_backtest(strategy, frame, options=options)["trades"] == []


def test_daily_and_matching_hourly_execution_have_equal_market_economics():
    days = pd.date_range('2025-01-06', periods=4)
    daily = _frame(days, [100,110,120,130], '1d')
    fine_dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in (9,10)])
    fine = _frame(fine_dates, [100,100,110,110,120,120,130,130], '1h')
    strategy = AdvancedStrategy(name='Daily',side='long',decision_timeframe='1d',
        entry_setup='BarDate == 20250107',exit_rule='BarDate == 20250108',
        entry_time='this_close',exit_time='this_close',qty_type='shares',quantity=2)
    daily_result = run_backtest(strategy,daily,options={'timeframe':'1d'})
    fine_result = run_backtest(strategy,fine,options={'timeframe':'1h','bars_per_session':2,'time_index_guard':'off'})
    assert len(daily_result['trades']) == len(fine_result['trades']) == 1
    for field in ('symbol','entry_price','exit_price','shares','pnl'):
        assert daily_result['trades'][0][field] == fine_result['trades'][0][field]
    assert daily_result['final_equity'] == fine_result['final_equity'] == 100020.
    assert daily_result['entry_signal_matches'] == fine_result['entry_signal_matches'] == 1


def test_minute_source_hourly_test_daily_session_closes_exactly_at_1540():
    dates = pd.DatetimeIndex([timestamp for day in ('2025-01-06','2025-01-07')
        for timestamp in pd.date_range(f'{day} 14:01Z',f'{day} 16:00Z',freq='min')])
    fine = _frame(dates, np.arange(len(dates))+100., '1m')
    strategy = AdvancedStrategy(name='EarlyDaily',side='long',decision_timeframe='1d',session='early',
        entry_setup='BarDate == 20250106',exit_rule='BarDate == 20250107',
        entry_time='this_close',exit_time='this_close',qty_type='shares',quantity=1)
    result = run_backtest(strategy,fine,options={'timeframe':'1h','sessions':{'early':'14:00 - 15:40'}})
    assert len(result['trades']) == 1
    trade = result['trades'][0]
    assert trade['entry_timestamp'] == pd.Timestamp('2025-01-06 15:40Z')
    assert trade['exit_timestamp'] == pd.Timestamp('2025-01-07 15:40Z')
    assert trade['entry_price'] == 199.
    assert trade['exit_price'] == 319.
    assert result['final_equity'] == 100120.


def test_lower_clock_data_read_does_not_add_daily_decisions():
    dates = pd.DatetimeIndex([pd.Timestamp(f'2025-01-{day:02d} {hour}:00Z')
                              for day in (6,7,8) for hour in (9,10)])
    fine = _frame(dates, np.arange(len(dates))+100., '1h')
    strategy = AdvancedStrategy(name='DailyReadsHourly',side='long',decision_timeframe='1d',session='full',
        entry_setup='HourlyClose > 0',exit_rule='False',
        entry_time='this_close',qty_type='shares',quantity=1,max_positions=1)
    result = run_backtest(strategy,fine,options={'timeframe':'1h','bars_per_session':2,
        'sessions':{'full':'08:00 - 10:00'}, 'liquidate_on_end':True,
        'data_definitions':{'HourlyClose':{'expression':'C','bar_size':'1h','session':'full'}}})
    assert result['entry_signal_matches'] == 3
    assert len(result['trades']) == 1
    assert result['trades'][0]['entry_timestamp'] == pd.Timestamp('2025-01-06 10:00Z')


@pytest.mark.parametrize("is_tracker", [False, True])
def test_public_ranked_working_order_prefix_and_future_mutation_are_causal(is_tracker):
    dates = pd.DatetimeIndex([pd.Timestamp(f'2025-01-{day:02d} {hour}:00Z')
                              for day in (6,7,8) for hour in (9,10)])
    frame = pd.DataFrame({'O':np.tile([100.,200.],6),'H':np.tile([101.,201.],6),
                          'L':np.tile([100.,200.],6),'C':np.tile([100.,200.],6),'V':1000.},
        index=pd.MultiIndex.from_product([dates,['A','B']],names=['date','symbol']))
    frame.loc[(pd.Timestamp('2025-01-07 10:00Z'),'B'),'L'] = 198.
    frame.attrs.update(timeframe='1h',bar_label='end')
    strategy = AdvancedStrategy(is_tracker=is_tracker, name='RankedDaily',side='long',decision_timeframe='1d',session='full',
        entry_setup='BarDate == 20250106 and #rank(C) == 1',entry_limit='C - 1',
        entry_time='intraday',entry_order_tif='day',exit_rule='BarDate == 20250107',
        exit_time='this_close',qty_type='shares',quantity=2,max_positions=1)
    options = {'timeframe':'1h','bars_per_session':2,'sessions':{'full':'08:00 - 10:00'}}
    baseline = run_backtest(strategy,frame,options=options)
    prefix = frame.loc[frame.index.get_level_values('date') <= pd.Timestamp('2025-01-07 10:00Z')].copy()
    truncated = run_backtest(strategy,prefix,options=options)
    future = frame.copy()
    future.loc[future.index.get_level_values('date') > pd.Timestamp('2025-01-07 10:00Z'), ['O','H','L','C','V']] *= 100.
    mutated = run_backtest(strategy,future,options=options)
    assert len(baseline['trades']) == 1
    assert baseline['trades'][0]['symbol'] == 'B'
    assert baseline['trades'][0]['entry_price'] == 199.
    assert baseline['trades'] == truncated['trades'] == mutated['trades']
    assert baseline['entry_signal_matches'] == truncated['entry_signal_matches'] == mutated['entry_signal_matches'] == 1
    assert baseline['equity_curve'][:4] == truncated['equity_curve'] == mutated['equity_curve'][:4]


@pytest.mark.parametrize("is_tracker", [False, True])
def test_long_daily_warmup_with_mid_session_fine_start_never_creates_warmup_trades(is_tracker):
    history = pd.bdate_range('2024-01-01',periods=250)
    days = pd.bdate_range(history[-1] + pd.offsets.BDay(), periods=30)
    dates = pd.DatetimeIndex([day.tz_localize('UTC') + pd.Timedelta(hours=h)
                             for index,day in enumerate(days) for h in ((10,) if index == 0 else (9,10))])
    fine = _frame(dates,np.full(len(dates),10.),'1h')
    # The partial opening fine session has no authoritative Daily completion.
    daily = _frame(history.append(days[1:]),np.full(279,100.),'1d')
    daily.attrs['session'] = 'full'
    strategy = AdvancedStrategy(is_tracker=is_tracker, name='Warmed',side='long',decision_timeframe='1d',session='full',
        entry_setup='MA(C,250) > 99',exit_rule='False',entry_time='this_close',
        qty_type='shares',quantity=1,max_positions=1)
    result = run_backtest(strategy,fine,options={'timeframe':'1h','bars_per_session':2,
        'sessions':{'full':'08:00 - 10:00'},'tf_data':{'1d':daily},'liquidate_on_end':True,
        'time_index_guard':'off'})
    assert len(result['bar_dates']) == len(dates)
    assert pd.Timestamp(result['bar_dates'][0]) == dates[0]
    assert len(result['trades']) == 1
    assert result['trades'][0]['entry_timestamp'] == days[1].tz_localize('UTC') + pd.Timedelta(hours=10)
    assert result['trades'][0]['entry_price'] == 10.
    assert result['final_equity'] == 100000.


def test_day_pending_order_holds_capacity_until_expiry_then_releases_once():
    dates = pd.DatetimeIndex([pd.Timestamp(f'2025-01-{day:02d} {hour}:00Z')
                              for day in (6,7,8) for hour in (9,10)])
    fine = _frame(dates,np.full(6,100.),'1h')
    pending = AdvancedStrategy(name='Pending',side='long',decision_timeframe='1h',session='full',
        entry_setup='BarDate == 20250106 and BarTime == 1000',entry_limit='C - 10',
        entry_order_tif='day',entry_time='intraday',exit_rule='False',
        qty_type='shares',quantity=1,max_positions=1,allocation=1.)
    competitor = AdvancedStrategy(name='Competitor',side='long',decision_timeframe='1h',session='full',
        entry_setup='BarDate >= 20250107 and BarTime == 900',entry_time='this_close',
        exit_rule='False',qty_type='shares',quantity=1,max_positions=1,allocation=0.)
    results = run_backtest([pending,competitor],fine,options={'timeframe':'1h','bars_per_session':2,
        'sessions':{'full':'08:00 - 10:00'},'liquidate_on_end':True,'selector_mode':'realtest',
        'stats_groups':[{'name':'Combined','members':['Pending','Competitor'],'max_positions':1}]})
    by_name = {result['strategy_name']:result for result in results}
    assert by_name['Pending']['trades'] == []
    assert len(by_name['Competitor']['trades']) == 1
    assert by_name['Competitor']['trades'][0]['entry_timestamp'] == pd.Timestamp('2025-01-08 09:00Z')
    assert by_name['PORTFOLIO']['final_equity'] == 100000.


@pytest.mark.parametrize("is_tracker", [False, True])
def test_named_open_across_dst_takes_the_next_bar_when_the_open_is_missing(is_tracker):
    # Uncalendared data: like RealTest, a session day is built from the bars that
    # exist, so a missing opening bar makes the next bar the day's open.
    dates = pd.DatetimeIndex([pd.Timestamp(f'{day} {hour}',tz='America/New_York')
        for day in ('2025-03-07','2025-03-10','2025-03-11') for hour in ('10:00','10:30','11:00')])
    fine = _frame(dates,np.full(len(dates),100.),'30m')
    strategy = AdvancedStrategy(is_tracker=is_tracker, name='DST',side='long',decision_timeframe='1d',session='early',
        entry_setup='BarDate == 20250307',exit_rule='False',entry_time='next_open',
        qty_type='shares',quantity=1,max_positions=1)
    options = {'timeframe':'30m','sessions':{'early':'Mon-Fri 09:30 - 11:00'},'liquidate_on_end':True,
               'time_index_guard':'off'}
    complete = run_backtest(strategy,fine,options=options)
    assert len(complete['trades']) == 1
    assert complete['trades'][0]['entry_timestamp'] == pd.Timestamp('2025-03-10 13:30Z')
    missing = fine.drop(index=(pd.Timestamp('2025-03-10 10:00',tz='America/New_York'),'A'))
    result = run_backtest(strategy,missing,options=options)
    assert len(result['trades']) == 1
    assert result['trades'][0]['entry_timestamp'] == pd.Timestamp('2025-03-10 14:00Z')
