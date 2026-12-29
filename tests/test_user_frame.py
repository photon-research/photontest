"""Tables as people have them: both engines read them alike, with answers worked out by hand."""
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt

pytest.importorskip("photon_rust_core")

ENGINES = pytest.mark.parametrize("engine", [{"core": "rust_only"}, {"core": "python", "bar_core": "off"}], ids=["rust", "python"])
DAYS = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])


def prices(stamps=DAYS, closes=(10, 12, 13, 11, 14), symbol="AAA"):
    """Each bar opens one below its close."""
    close = np.asarray(closes, float)
    return pd.DataFrame({"date": stamps, "symbol": symbol, "O": close - 1, "H": close, "L": close - 1, "C": close, "V": 1000.0})


def indexed(*rows):
    return pd.concat(rows).set_index(["date", "symbol"]).sort_index()


def trades(frame, engine, options=None, **rule):
    """Bought at the open after a close of 12, sold at the open after a close of 11, unless ``rule`` says otherwise."""
    strategy = pt.AdvancedStrategy(**{**dict(name="S", side="long", entry_setup="C == 12", exit_rule="C == 11", entry_time="next_open",
                                             exit_time="next_open", qty_type="shares", quantity=1, max_positions=9), **rule})
    result = pt.run_backtest(strategy, frame, 1000.0, options={**(options or {}), **engine})
    dates = pd.DatetimeIndex(result["bar_dates"])
    return [(trade["symbol"], str(dates[trade["entry_date"]].date()), trade["entry_price"], str(dates[trade["exit_date"]].date()),
             trade["exit_price"]) for trade in result["trades"]]


#: 12 on January 3 buys at the next open, 13 - 1; 11 on January 5 sells at the open of January 8, 14 - 1.
ONE_TRADE = [("AAA", "2024-01-04", 12.0, "2024-01-08", 13.0)]


@ENGINES
@pytest.mark.parametrize("one_symbol", [False, True])
def test_dates_written_as_numbers_are_those_days(engine, one_symbol):
    rows = prices().assign(date=[20240102, 20240103, 20240104, 20240105, 20240108])
    frame = rows.set_index("date") if one_symbol else rows.set_index(["date", "symbol"])
    given = frame.copy()
    assert trades(frame, engine) == ONE_TRADE
    pd.testing.assert_frame_equal(frame, given)


@ENGINES
@pytest.mark.parametrize("numbers", [range(5), [1704153600 + 86400 * day for day in range(5)], [20240102, 20240103, 20240104, 20240105, 20240199]],
                         ids=["row numbers", "seconds", "no such day"])
def test_other_numbers_are_no_dates(engine, numbers):
    with pytest.raises(ValueError, match="the dates of this table are numbers"):
        trades(prices().assign(date=list(numbers)).set_index(["date", "symbol"]), engine)


def said(run, *args, **kwargs):
    """What a run says on the screen."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        run(*args, **kwargs)
    return [str(warning.message) for warning in seen if issubclass(warning.category, UserWarning)
            and not issubclass(warning.category, DeprecationWarning)]


@ENGINES
def test_both_engines_say_that_a_symbol_ended_early(engine):
    short = prices(DAYS[:3], (12, 13, 14), "OLD")
    words = said(trades, indexed(prices(), short), engine)
    assert [word[:44] for word in words] == ["OLD: data ended early, not a known delisting"]


def test_a_run_of_a_python_strategy_class_says_it_too():
    class NoEntry(pt.PythonStrategy):
        strategy_id = "tests.user-frame-no-entry"

        def compile_entries(self, cache):
            return np.zeros_like(cache.C, dtype=bool)

        def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return False

    frame = indexed(prices(), prices(DAYS[:3], (12, 13, 14), "OLD"))
    frame.attrs.update(python_worker_boundary="diagnostic_in_process", account_model="usd_cash_equities",
                       instrument_metadata_by_symbol={symbol: {"price_currency": "USD", "point_value": 1} for symbol in ("AAA", "OLD")})
    words = said(pt.run_backtest_protocol, NoEntry(), frame, 1000.0)
    assert [word[:44] for word in words if "OLD" in word] == ["OLD: data ended early, not a known delisting"]


@ENGINES
def test_only_three_of_many_ended_symbols_are_named(engine):
    words = said(trades, indexed(prices(), *(prices(DAYS[:3], (12, 13, 14), f"OLD{number}") for number in range(5))), engine)
    assert [word[:4] for word in words[:3]] == ["OLD0", "OLD1", "OLD2"]
    assert words[3:] == ["the data of 2 more symbols ended early too (the result's warning_events names them)"]


@ENGINES
def test_both_engines_count_the_bars_of_a_session(engine):
    # New York has seven hourly bars a day; these days have five.
    stamps = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in DAYS[:2] for hour in range(10, 15)])
    frame = indexed(prices(stamps, range(10, 20)))
    words = said(trades, frame, engine, {"timeframe": "1h"})
    assert len(words) == 1 and "2 session(s) with bar count != expected 7" in words[0]
    assert said(trades, frame, engine, {"timeframe": "1h", "time_index_guard": "off"}) == []


def hours(symbol="AAA", days=20, bars=7, minutes=60, first="09:30", zone=None, seed=3):
    """Bars inside the day on a random walk."""
    opens = [day + pd.Timedelta(f"{first}:00") for day in pd.bdate_range("2024-02-05", periods=days)]
    stamps = pd.DatetimeIndex([open_ + pd.Timedelta(minutes=minutes * bar) for open_ in opens for bar in range(bars)])
    closes = 50 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.004, len(stamps))))
    return prices(stamps.tz_localize(zone) if zone else stamps, closes, symbol)


CROSSING = dict(entry_setup="C > MA(C, 6)", exit_rule="C < MA(C, 6)", quantity=10)


def yearly(frame, engine, options=None):
    result = pt.run_backtest(pt.AdvancedStrategy(name="S", side="long", entry_time="next_open", exit_time="next_open", qty_type="shares",
                                                 max_positions=9, **CROSSING), frame, 1000.0, options={**(options or {}), **engine})
    numbers = pt.calculate_metrics(result)
    return result, numbers["Sharpe"], numbers["Volatility"]


@ENGINES
@pytest.mark.parametrize("size, bars, minutes, zone", [("1h", 7, 60, None), ("1h", 7, 60, "America/New_York"), ("30m", 13, 30, None), ("5m", 78, 5, None)])
def test_the_bar_size_is_read_from_the_times(engine, size, bars, minutes, zone):
    frame = indexed(hours(bars=bars, minutes=minutes, zone=zone), hours("BBB", bars=bars, minutes=minutes, zone=zone, seed=4))
    given = dict(frame.attrs)
    result, sharpe, volatility = yearly(frame, engine)
    # By hand: from one day's last bar to the next, 252 days a year.
    account = pd.Series(result["portfolio_equity_curve"], pd.DatetimeIndex(result["bar_dates"]).normalize()).groupby(level=0).last()
    daily = account.pct_change().dropna()
    assert result["timeframe"] == size
    assert volatility == pytest.approx(daily.std() * 252 ** 0.5 * 100, rel=1e-6)
    assert (sharpe, volatility) == pytest.approx(yearly(frame, engine, {"timeframe": size})[1:])
    assert frame.attrs == given


@ENGINES
def test_a_cache_tells_its_bar_size_too(engine):
    from photontest.shared_cache import SharedDataCache

    frame = indexed(hours(), hours("BBB", seed=4))
    result, *numbers = yearly(SharedDataCache.from_df(frame), engine)
    assert result["timeframe"] == "1h" and numbers == pytest.approx(yearly(frame, engine)[1:])


def test_bar_sizes_that_are_clear_and_that_are_not():
    from photontest.timeframe import bar_size

    day = pd.Timestamp("2024-02-05")
    at = lambda *minutes: pd.DatetimeIndex([day + pd.Timedelta(minutes=minute) for minute in minutes])
    assert bar_size(DAYS) == bar_size(DAYS + pd.Timedelta(hours=16)) == "1d"
    assert bar_size(pd.date_range("2024-01-05", periods=9, freq="W-FRI")) == "1d"
    assert bar_size(at(570, 600, 660, 720, 780, 840, 900)) == "1h"  # 9:30, then whole hours
    assert bar_size(at(0, 1, 2, 4, 5, 9, 10, 11)) == "1m"  # minutes without a trade are missing
    assert bar_size(at(0, 7, 9, 30, 31, 55)) is None
    assert bar_size(at(0, 45, 90, 135)) is None  # no engine has a 45-minute bar


@ENGINES
@pytest.mark.parametrize("rule, options", [
    ({"decision_timeframe": "1d"}, {}), ({"bar_size": "weekly"}, {}), ({"entry_setup": "C > Extern(~Weekly, C) * 0"}, {}),
    ({"entry_setup": "C > D1 * 0"}, {"data_definitions": {"D1": {"expression": "MA(C, 3)", "bar_size": "1d"}}})],
    ids=["decides daily", "weekly", "reads a week", "a Data item"])
def test_a_run_with_a_clock_of_its_own_goes_on_when_the_bar_size_is_unsaid(engine, rule, options):
    # With the size known, such a run also asks for the bars' label or zone, which the times do not tell. It stays the run it was, takes
    # each bar for a day as with timeframe 1d, and says so.
    frame = indexed(hours(), hours("BBB", seed=4))
    rule = {**CROSSING, **rule}
    assert trades(frame, engine, options, **rule) == trades(frame, engine, {**options, "timeframe": "1d"}, **rule)
    assert any("Say the bar size" in word for word in said(trades, frame, engine, options, **rule))


@ENGINES
def test_an_unclear_bar_size_is_asked_for(engine):
    stamps = pd.DatetimeIndex([day + pd.Timedelta(minutes=minute) for day in DAYS for minute in (0, 7, 9, 30, 31, 55)])
    words = said(trades, indexed(prices(stamps, range(10, 40))), engine)
    assert len(words) == 1 and "Say the bar size, for example options={'timeframe': '1h'}" in words[0]


@ENGINES
@pytest.mark.parametrize("dates, year, options", [
    (pd.date_range("2022-01-07", periods=110, freq="W-FRI"), 52, {}), (pd.date_range("2022-01-07", periods=110, freq="W-FRI"), 52, {"timeframe": "1w"}),
    (pd.date_range("2022-01-02", periods=110, freq="W-SUN"), 52, {"trading_days_per_year": 365}), (pd.date_range("2010-01-31", periods=100, freq="ME"), 12, {}),
    (pd.date_range("2010-01-31", periods=100, freq="ME"), 12, {"timeframe": "1mo"}), (pd.bdate_range("2022-01-03", periods=300), 252, {}),
    (pd.date_range("2022-01-01", periods=500), 365, {}), (pd.date_range("2022-01-07", periods=110, freq="W-FRI"), 50, {"trading_days_per_year": 50})],
    ids=["weeks", "weeks, said", "weeks of a 365-day market", "months", "months, said", "days", "every day", "an own number"])
def test_yearly_numbers_count_the_bars_of_a_year(engine, dates, year, options):
    closes = 50 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.03, len(dates))))
    result, sharpe, volatility = yearly(indexed(prices(dates, closes)), engine, options)
    account = pd.Series([1000.0, *result["portfolio_equity_curve"]]).pct_change().dropna().iloc[1:]
    assert volatility == pytest.approx(account.std() * year ** 0.5 * 100, rel=1e-3)
    assert sharpe == pytest.approx(account.mean() / account.std() * year ** 0.5, rel=2e-2)
    assert pt.calculate_metrics(result)["ROR"] == pytest.approx((result["portfolio_equity_curve"][-1] / 1000) ** (year / len(dates)) - 1, rel=2e-2)


@ENGINES
@pytest.mark.parametrize("freq, year", [("W-FRI", 52), ("ME", 12), ("B", 252)])
def test_a_yearly_interest_rate_is_charged_once_a_year(engine, freq, year):
    # 10% a year on 100 shares at 10, held for one year of bars, is 100.
    dates = pd.date_range("2020-01-03", periods=year + 3, freq=freq)
    flat = prices(dates, np.full(len(dates), 10.0)).assign(O=10.0, H=10.0, L=10.0, V=[1.0] + [2.0] * (year + 2))
    result = pt.run_backtest(pt.AdvancedStrategy(name="S", side="long", entry_setup="V == 1", exit_rule=f"bars_held >= {year}", quantity=100,
                                                 entry_time="next_open", exit_time="next_open", qty_type="shares"), indexed(flat), 5000.0,
                             options={**engine, "accrue_financing_interest": True, "long_financing_rate_annual": 0.10})
    assert result["portfolio_equity_curve"][-1] == pytest.approx(4900.0, abs=0.01)


@ENGINES
def test_a_weekly_timeframe_on_daily_bars_says_what_to_write(engine):
    words = said(trades, indexed(prices()), engine, {"timeframe": "1w"})
    assert len(words) == 1 and "write decision_timeframe='1w' in the strategy" in words[0]


def test_a_shared_page_counts_the_year_as_the_run_does():
    from photontest.share import _metrics

    days = pd.date_range("2022-01-01", periods=300)
    account = pd.Series(1000 * np.exp(np.cumsum(np.random.default_rng(5).normal(0.001, 0.02, 300))), days)
    returns = account.pct_change().dropna()
    assert _metrics(account)["sharpe"] == pytest.approx(returns.mean() / returns.std() * 365 ** 0.5)


@ENGINES
@pytest.mark.parametrize("zone", [None, "UTC"])
def test_daily_bars_belong_to_their_day_whatever_their_hour(engine, zone):
    at = lambda hour: (DAYS + pd.Timedelta(hours=hour)).tz_localize(zone)
    frame = indexed(prices(at(16)), prices(at(17), (12, 13, 11, 14, 15), "BBB"))
    given = frame.copy()
    want = [("AAA", "2024-01-04", 12.0, "2024-01-08", 13.0), ("BBB", "2024-01-03", 12.0, "2024-01-05", 13.0)]
    assert sorted(trades(frame, engine)) == want
    assert sorted(trades(frame, engine, {"timeframe": "1d"})) == want
    assert said(trades, frame, engine) == []
    pd.testing.assert_frame_equal(frame, given)


@ENGINES
def test_hourly_bars_that_come_once_a_day_keep_their_hours(engine):
    from photontest.shared_cache import SharedDataCache

    frame = indexed(prices(DAYS + pd.Timedelta(hours=10)), prices(DAYS + pd.Timedelta(hours=11), symbol="BBB"))
    assert len(SharedDataCache.from_df(frame).all_dates) == 10
    result = yearly(frame, engine, {"timeframe": "1h", "time_index_guard": "off"})[0]
    assert len(result["bar_dates"]) == 10


@ENGINES
def test_bars_inside_the_day_keep_their_hours(engine):
    frame = indexed(hours(days=3), hours("BBB", days=3, first="10:00", seed=4))
    result = yearly(frame, engine, {"timeframe": "1h", "time_index_guard": "off"})[0]
    assert len(result["bar_dates"]) == 3 * 14 and pd.Timestamp(result["bar_dates"][1]) == pd.Timestamp("2024-02-05 10:00")


LONG = {"O": "Open", "H": "High", "L": "Low", "C": "Close", "V": "Volume"}


def two_symbols():
    return pd.concat([prices(), prices(DAYS, (12, 13, 11, 14, 15), "BBB")], ignore_index=True)


#: BBB closes at 12 on the first day and at 11 on the third.
TWO_TRADES = [("AAA", "2024-01-04", 12.0, "2024-01-08", 13.0), ("BBB", "2024-01-03", 12.0, "2024-01-05", 13.0)]


def yahoo_table(rows, first="Price"):
    """What yfinance's download gives: a block of columns a field, a column a symbol (group_by='ticker': the other way round)."""
    table = rows.rename(columns=LONG).set_index(["date", "symbol"])[list(LONG.values())].unstack()
    table.index.name, table.columns.names = "Date", ["Price", "Ticker"]
    return table if first == "Price" else table.swaplevel(axis=1).sort_index(axis=1)


SHAPES = {
    "yfinance, two symbols": lambda: yahoo_table(two_symbols()),
    "yfinance, by ticker": lambda: yahoo_table(two_symbols(), "Ticker"),
    "columns date and symbol": two_symbols,
    "columns Date and Ticker": lambda: two_symbols().rename(columns={"date": "Date", "symbol": "Ticker", **LONG}),
    "dates in the index, symbols in a column": lambda: two_symbols().set_index("date"),
    "symbol before date": lambda: two_symbols().set_index(["symbol", "date"]).sort_index(),
    "symbol before date, no names": lambda: two_symbols().set_index(["symbol", "date"]).sort_index().rename_axis([None, None]),
    "small letters": lambda: two_symbols().rename(columns=str.lower).set_index(["date", "symbol"]).sort_index(),
    "dates in the index and in a column": lambda: two_symbols().set_index("date", drop=False),
    "no volume": lambda: two_symbols().drop(columns="V").set_index(["date", "symbol"]).sort_index(),
}


@ENGINES
@pytest.mark.parametrize("shape", SHAPES)
def test_common_tables_simply_work(engine, shape):
    frame = SHAPES[shape]()
    given = frame.copy()
    assert sorted(trades(frame, engine)) == TWO_TRADES
    pd.testing.assert_frame_equal(frame, given)


def test_the_report_takes_the_table_the_run_took(tmp_path):
    table = yahoo_table(pd.concat([prices(symbol="SPY"), prices(symbol="QQQ")]))
    strategy = pt.AdvancedStrategy(name="S", side="long", entry_setup="C == 12", exit_rule="C == 11", qty_type="shares", quantity=1)
    files = pt.write_report(pt.run_backtest(strategy, table, 1000.0, options={"core": "python", "bar_core": "off"}), tmp_path, data=table)
    assert "SPY, bought and held" in open(files["report"], encoding="utf-8").read()


@ENGINES
@pytest.mark.parametrize("table", [lambda: yahoo_table(prices()), lambda: prices().iloc[::-1].set_index("date"), lambda: prices().assign(symbol="AAA")[::-1]],
                         ids=["yfinance", "newest first, by date", "newest first, columns"])
def test_a_table_of_one_symbol_in_any_shape(engine, table):
    assert trades(table(), engine) == ONE_TRADE


@ENGINES
def test_a_day_that_one_symbol_lacks_in_a_wide_table_is_no_bar(engine):
    rows = two_symbols()
    table = yahoo_table(rows[~((rows["symbol"] == "BBB") & (rows["date"] == DAYS[4]))])
    assert table.isna().any(axis=None)
    assert sorted(trades(table, engine)) == TWO_TRADES


@ENGINES
@pytest.mark.parametrize("table, sentence", [
    (lambda: indexed(prices()).iloc[:0], "the table has no rows"), (lambda: prices().drop(columns=["date", "symbol"]), "df = df.set_index\\('date'\\)"),
    (lambda: indexed(prices()).iloc[::-1], "df = df.sort_index\\(\\)"),
    (lambda: two_symbols().assign(date=[*DAYS[:4], pd.NaT, *DAYS]), "1 row\\(s\\) of the data have no date that can be read")],
    ids=["empty", "no dates", "not in order", "a row without a date"])
def test_what_does_not_work_says_what_to_type(engine, table, sentence):
    with pytest.raises(ValueError, match=sentence):
        trades(table(), engine)


CSV = """Settings:
    DataFile: {file}
    BarSize: {size}
    AccountSize: 1000

Strategy: S
    Side: Long
    EntrySetup: C = 12
    ExitRule: C = 11
    QtyType: Shares
    Quantity: 1
"""


def script_trades(tmp_path, table, name="AAA.csv", size="Daily", **how):
    table.to_csv(tmp_path / name, index=False, **how)
    (tmp_path / "s.rts").write_text(CSV.format(file=tmp_path / name, size=size))
    result = pt.run_rts(str(tmp_path / "s.rts"), mode="test", engine_options={"core": "rust_only"}).results
    row = result[-1] if isinstance(result, list) else result
    dates = pd.DatetimeIndex(row["bar_dates"])
    return [(trade["symbol"], str(dates[trade["entry_date"]].date()), trade["entry_price"], str(dates[trade["exit_date"]].date()),
             trade["exit_price"]) for trade in row["trades"]]


@pytest.mark.parametrize("columns", [{"date": "Date"}, {"date": "date"}, {"date": "Datetime"}, {"date": "timestamp"}])
def test_a_csv_of_one_symbol_takes_its_name_from_the_file(tmp_path, columns):
    assert script_trades(tmp_path, prices().drop(columns="symbol").rename(columns={**columns, **LONG})) == ONE_TRADE


def test_a_csv_with_dates_as_numbers(tmp_path):
    dates = [20240102, 20240103, 20240104, 20240105, 20240108]
    assert script_trades(tmp_path, prices().drop(columns="symbol").assign(date=dates)) == ONE_TRADE
    assert sorted(script_trades(tmp_path, two_symbols().assign(date=dates * 2))) == TWO_TRADES


@pytest.mark.parametrize("columns", [{"date": "date", "symbol": "ticker"}, {"date": "Datetime", "symbol": "Symbol"}, {"date": "timestamp", "symbol": "symbol"}])
def test_a_csv_of_several_symbols_under_other_names(tmp_path, columns):
    assert sorted(script_trades(tmp_path, two_symbols().rename(columns={**columns, **LONG}))) == TWO_TRADES


@pytest.mark.parametrize("table, how, sentence", [
    (lambda: prices().drop(columns=["symbol", "C"]).rename(columns={"date": "Date"}), {}, "AAA.csv has no column for the close"),
    (lambda: prices().drop(columns=["symbol", "date"]), {}, "AAA.csv has no column for the date"),
    (lambda: prices().drop(columns="symbol"), {"sep": ";"}, "separates its columns with semicolons")], ids=["no close", "no date", "semicolons"])
def test_a_csv_that_cannot_be_read_says_the_true_reason(tmp_path, table, how, sentence):
    with pytest.raises(Exception, match=sentence):
        script_trades(tmp_path, table(), **how)


def with_a_hole(day=3):
    """AAA has no bar on day number ``day``; BBB, which never trades, has one every day."""
    rows = prices(DAYS, (10, 12, 13, 11, 14))
    return indexed(rows.drop(index=day - 1), prices(DAYS, (20, 21, 22, 23, 24), "BBB"))


#: The signal of January 3 finds no bar on the 4th. It buys at the open of the 5th, 11 - 1; 11 that day sells on the 8th at 14 - 1.
LATE = [("AAA", "2024-01-05", 10.0, "2024-01-08", 13.0)]


@ENGINES
@pytest.mark.parametrize("rule, want", [
    ({"allow_missing_bar": True}, LATE), ({"allow_missing_bar": True, "entry_time": "next_open"}, LATE), ({}, []), ({"allow_missing_bar": False}, []),
    # A limit of 10.5 is met by the open of the 5th, at 10.
    ({"allow_missing_bar": True, "entry_limit": "10.5"}, LATE), ({"entry_limit": "10.5"}, [])],
    ids=["switched on", "switched on, time written", "default", "switched off", "limit, switched on", "limit, default"])
def test_allow_missing_bar_needs_no_written_entry_time(engine, rule, want):
    assert trades(with_a_hole(), engine, **{"entry_time": None, **rule}) == want


@ENGINES
def test_allow_missing_bar_needs_no_written_entry_time_inside_the_day(engine):
    stamps = pd.DatetimeIndex([DAYS[0] + pd.Timedelta(hours=hour) for hour in range(10, 15)])
    frame = indexed(prices(stamps, (10, 12, 13, 11, 14)).drop(index=2), prices(stamps, (20, 21, 22, 23, 24), "BBB"))
    found = trades(frame, engine, {"timeframe": "1h", "time_index_guard": "off"}, entry_time=None, allow_missing_bar=True)
    assert [(trade[2], trade[4]) for trade in found] == [(10.0, 13.0)]


@ENGINES
@pytest.mark.parametrize("waits, want", [(True, [("AAA", "2024-01-02 10:06", 50.0)]), (None, [])], ids=["switched on", "default"])
@pytest.mark.parametrize("entry_time", [None, "intraday"])
def test_a_limit_order_of_a_five_minute_strategy_waits_for_the_next_minute_bar(engine, waits, want, entry_time):
    # The five minutes from 10:00 close at 50 with a volume of 5,500, so the order is for 10:05. AAA has no bar then; its next opens at 50.
    minutes = pd.date_range("2024-01-02 09:30", periods=60, freq="min", tz="America/New_York")
    flat = lambda symbol: pd.DataFrame({"date": minutes, "symbol": symbol, "O": 50.0, "H": 50.1, "L": 49.9, "C": 50.0, "V": 1000.0})
    rows = flat("AAA")
    rows.loc[30, "V"] = 1500.0
    frame = indexed(rows.drop(index=35), flat("BBB"))
    frame.attrs["timeframe"] = "1m"
    result = pt.run_backtest(pt.AdvancedStrategy(name="S", side="long", entry_setup="V > 5000", entry_limit="C + 0.05", exit_rule="bars_held >= 1",
                                                 qty_type="shares", quantity=1, decision_timeframe="5m", entry_time=entry_time, allow_missing_bar=waits),
                             frame, 1000.0, options={"timeframe": "1m", "calendar": "XNYS", "bar_label": "start", "time_index_guard": "off", **engine})
    dates = pd.DatetimeIndex(result["bar_dates"])
    assert [(trade["symbol"], f"{dates[trade['entry_date']]:%Y-%m-%d %H:%M}", trade["entry_price"]) for trade in result["trades"]] == want


#: AAA closes at 12 on January 3 and has no bar on the 4th.
DROPPED = ("1 entry was dropped: AAA had no bar on the row after the signal (2024-01-04). To let an entry wait for its symbol's next bar, "
           "write AllowMissingBar: True (allow_missing_bar=True in Python)")


@ENGINES
def test_an_entry_lost_for_want_of_a_bar_is_said(engine):
    frame = with_a_hole()
    assert said(trades, frame, engine) == [DROPPED]
    assert said(trades, frame, engine, allow_missing_bar=True) == []
    result = pt.run_backtest(pt.AdvancedStrategy(name="S", side="long", entry_setup="C == 12", exit_rule="C == 11", qty_type="shares", quantity=1),
                             frame, 1000.0, options=engine)
    assert [event["message"] for event in result["warning_events"]] == [DROPPED] and not result["fallback_events"]


@ENGINES
def test_only_entries_that_were_lost_are_counted(engine):
    # A close above 11.5 on the first four days: bought on the 3rd and held over the hole of the 5th, so the setup there loses nothing.
    held = indexed(prices(DAYS, (12, 12, 13, 14, 15)).drop(index=3), prices(DAYS, (5, 5, 5, 5, 5), "BBB"))
    rule = dict(entry_setup="C > 11.5", exit_rule="C > 99", max_positions=1)
    assert said(trades, held, engine, **rule) == []
    # AAA holds the only slot when BBB's bar is missing.
    full = indexed(prices(DAYS, (12, 12, 13, 14, 15)), prices(DAYS, (5, 12, 13, 14, 15), "BBB").drop(index=2))
    assert said(trades, full, engine, **rule) == []
    assert said(trades, full, engine, **{**rule, "max_positions": 2})[0].startswith("1 entry was dropped: BBB")
    # A symbol that starts later or ends is none that lacks a bar.
    ends = indexed(prices(DAYS, (5, 5, 5, 5, 5)), prices(DAYS, (12, 12, 12, 12, 12), "BBB").iloc[:2], prices(DAYS, (12, 12, 12, 12, 11), "CCC").iloc[3:])
    assert [word[:20] for word in said(trades, ends, engine)] == ["BBB: data ended earl"]


@ENGINES
def test_many_lost_entries_are_one_line(engine):
    rows = [prices(DAYS, (10, 12, 13, 11, 14), f"S{number}").drop(index=2) for number in range(5)]
    words = said(trades, indexed(*rows, prices(DAYS, (20, 21, 22, 23, 24), "BBB")), engine)
    assert len(words) == 1 and words[0].startswith("5 entries were dropped: S0, S1, S2 and 2 more had no bar on the row after the signal (first on 2024-01-04).")


@ENGINES
@pytest.mark.parametrize("weights, dropped", [((0, 0.5, 0, 0, 0), True), ((0, 0.5, 0, 0.5, 0.5), False), ((0, 0, 0, 0.5, 0.5), False)],
                         ids=["for one bar", "still asked for", "asked for when it trades"])
def test_a_target_that_stood_for_a_missing_bar_only_is_said(engine, weights, dropped):
    # AAA has no bar on January 4. A target of the 3rd is bought then, or, when the 5th still asks for it, on the 8th.
    frame = with_a_hole().reset_index()
    frame["W"] = np.where(frame["symbol"] == "AAA", frame["date"].map(dict(zip(DAYS, weights))), 0.0)
    book = pt.AdvancedStrategy(name="W", side="long", position_mode="target", qty_type="weight", quantity=1, quantity_expr="W", entry_setup="", exit_rule="",
                               entry_time="next_open", exit_time="next_open")
    words = said(pt.run_backtest, book, frame, 1000.0, options=engine)
    assert words == (["1 target was dropped: AAA had no bar on the row after the decision (2024-01-04), and the next decision no longer asked "
                      "for it. A target that stands is bought then"] if dropped else [])


def test_the_lost_entry_stands_in_a_scripts_notes_and_its_report(tmp_path, capsys):
    from photontest.cli import main

    with_a_hole().reset_index().rename(columns={"date": "Date", "symbol": "Symbol", **LONG}).to_csv(tmp_path / "two.csv", index=False)
    (tmp_path / "s.rts").write_text(CSV.format(file=tmp_path / "two.csv", size="Daily"))
    assert DROPPED in pt.run_rts(str(tmp_path / "s.rts"), mode="test", engine_options={"core": "rust_only"}).notes
    capsys.readouterr()
    assert main(["-test", str(tmp_path / "s.rts"), "--output", str(tmp_path / "out")]) == 0
    screen = capsys.readouterr()
    assert screen.out.count("entry was dropped") == 1 and "dropped" not in screen.err
    assert "1 entry was dropped: AAA had no bar" in (tmp_path / "out" / "report.html").read_text()


# --- the time of day, when nobody said the bar size or what a bar's time means ----------------------------------------

BAR_COUNT = 13


def flat_until_the_last_bar(days=5):
    """30-minute bars at 100; only each day's last one, 15:30, closes at 120."""
    stamps = pd.DatetimeIndex([day + pd.Timedelta(minutes=570 + 30 * bar) for day in pd.bdate_range("2024-03-04", periods=days)
                               for bar in range(BAR_COUNT)])
    close = np.where(np.arange(len(stamps)) % BAR_COUNT == BAR_COUNT - 1, 120.0, 100.0)
    return pd.DataFrame({"O": 100.0, "H": close, "L": 100.0, "C": close, "V": 1e3,
                         "date": stamps, "symbol": "AAA"}).set_index(["date", "symbol"])


def decided_at(rule, frame, engine, **options):
    """The time of the bar that decided each entry."""
    result = pt.run_backtest(pt.AdvancedStrategy(name="S", side="long", entry_setup=rule, exit_rule="BarsHeld >= 1", qty_type="shares",
                                                 quantity=1, max_positions=1), frame, 1e5, options={**options, **engine})
    return [pd.Timestamp(result["bar_dates"][trade["entry_date"] - 1]).strftime("%d %H:%M") for trade in result["trades"]]


@ENGINES
@pytest.mark.parametrize("options", [{}, {"timeframe": "30m"}, {"timeframe": "1d"}])
@pytest.mark.parametrize("rule", ["C > 110 and Hour < 24", "C > 110 and Hour == 15 and Minute == 30", "C > 110 and BarDateTime > 0"])
def test_a_rule_with_the_time_of_day_reads_its_own_bar(engine, options, rule):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert decided_at(rule, flat_until_the_last_bar(), engine, **options) == [f"{day:02d} 15:30" for day in (4, 5, 6, 7)]


@ENGINES
def test_a_daily_value_of_a_run_that_takes_each_bar_for_a_day_is_the_bars_own(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert decided_at("Extern(~Daily, C) > 110", flat_until_the_last_bar(), engine, timeframe="1d")[0] == "04 15:30"


@ENGINES
@pytest.mark.parametrize("zone, first, bars", [(None, "09:30", 7), ("America/New_York", "09:30", 7), (None, "00:00", 24), ("UTC", "00:00", 24)])
def test_the_time_of_day_is_the_stamp_as_it_stands(engine, zone, first, bars):
    frame = indexed(hours(days=8, bars=bars, first=first, zone=zone))
    stamps = frame.index.get_level_values(0)
    for word, by_hand in {"Hour": stamps.hour, "Minute": stamps.minute, "DayOfWeek + 0 * Hour": stamps.dayofweek + 1,
                          "BarDateTime - 202400000000": (stamps.month * 100 + stamps.day) * 10000 + stamps.hour * 100 + stamps.minute}.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = pt.run_backtest(pt.AdvancedStrategy(name="S", side="long", entry_setup="C > 0", exit_rule="C > 0", qty_type="shares",
                                                         quantity_expr=f"{word} + 1", max_positions=1), frame, 1e10, options=engine)
        read = {trade["entry_date"] - 1: trade["shares"] - 1 for trade in result["trades"]}
        assert len(read) > 20 and read == {row: by_hand[row] for row in read}, word


@ENGINES
def test_one_line_says_what_was_read_from_the_times(engine):
    frame, rule = flat_until_the_last_bar(), "C > 110 and Hour < 24"
    (line,) = said(decided_at, rule, frame, engine)
    assert line == ("read from the bars' times: a bar is 30m long (to set it: timeframe); Hour, Minute, BarTime and BarDateTime are each bar's time "
                    "as it stands (to have the bar's end: bar_label='start' or 'end')")
    assert said(decided_at, "C > 110", frame, engine) == ["read from the bars' times: a bar is 30m long (to set it: timeframe)"]
    (line,) = said(decided_at, rule, frame, engine, timeframe="30m")
    assert "long" not in line and "as it stands" in line
    frame.attrs.update(timeframe="30m", bar_label="start")
    assert said(decided_at, rule, frame, engine) == []


@ENGINES
@pytest.mark.parametrize("word", ["SessionMin >= 0", "SessionBar >= 0", "RelVol(1) > 0", "SameBarAvg(C, 1) > 0"])
@pytest.mark.parametrize("facts, options, setting", [
    ({}, {}, "say their size in df.attrs\\['timeframe'\\]"), ({}, {"timeframe": "1d"}, "say their size in df.attrs\\['timeframe'\\]"),
    ({"timeframe": "30m"}, {}, "add bar_label='start'")], ids=["nothing said", "called days", "no label"])
def test_what_counts_within_a_day_names_the_setting_it_needs(engine, word, facts, options, setting):
    frame = flat_until_the_last_bar()
    frame.attrs.update(facts)
    if engine.get("core") == "rust_only" and not facts:  # it knows none of these words, and says that first
        setting = "the Rust core cannot run this backtest"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match=setting):
            decided_at(f"C > 110 and {word}", frame, engine, **options)


@pytest.mark.parametrize("core", ["python", "rust"])
@pytest.mark.parametrize("said", ["frame", "cache", "options"])
@pytest.mark.parametrize("rule", ["C > C[1]", "C > C[1] and BarTime > 0"])
def test_bars_of_a_size_without_a_name_here_run(core, said, rule):
    """`timeframe: custom` or `17m`: a run without a clock of its own needs no name for its bars. It stopped with "timeframe must be one of"."""
    from photontest.shared_cache import SharedDataCache

    dates, close = pd.date_range("2024-01-02", periods=120, freq="7min"), 100 + np.sin(np.arange(120))
    trades = []
    for size in (None, "custom", "17m"):
        frame = pd.DataFrame(dict(date=dates, symbol="AAA", O=close, H=close + 1, L=close - 1, C=close, V=1e5)).set_index(["date", "symbol"])
        facts = {"timeframe": size} if size else {}
        frame.attrs.update(facts if said == "frame" else {})
        data = SharedDataCache.from_df(frame) if said == "cache" else frame
        if said == "cache":
            data.build_metadata = {**(data.build_metadata or {}), **facts}
        strategy = pt.AdvancedStrategy(name="S", side="long", entry_setup=rule, exit_rule="bars_held >= 2", qty_type="shares", quantity=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = pt.run_backtest(strategy, data, 1e5, {"core": core, **(facts if said == "options" else {})})
        trades.append([(int(trade["entry_date"]), trade["pnl"]) for trade in result["trades"]])
    assert trades[0] and trades[0] == trades[1] == trades[2]


# --- the other notices about the data ----------------------------------------------------------------------------------

FUTURE = """Import:
    CSVFile: {folder}/fut.csv
    SymInfoFile: {folder}/contracts.csv

Settings:
    BarSize: Daily
    AccountSize: 15000

Strategy: S
    Side: Long
    EntrySetup: C = 5012
    ExitRule: C = 5011
    QtyType: Shares
    Quantity: 1
    FuturesMargin: 2000
"""
CONTRACT = ("FUT: one contract, traded on 2024-01-04, is worth $250,600, and the account held $15,000. To let the run check the margin, "
            "write FuturesMargin and MinFreeCash: 0")


def future_notes(tmp_path, engine, more="", currency=""):
    prices(DAYS, (5010, 5012, 5013, 5011, 5014), "FUT").reset_index(drop=True).rename(columns={"date": "Date", "symbol": "Symbol", **LONG}).to_csv(
        tmp_path / "fut.csv", index=False)
    (tmp_path / "contracts.csv").write_text(f"Symbol,Type,PointValue,Currency\nFUT,Fut,50,{currency}\n")
    (tmp_path / "s.rts").write_text(FUTURE.format(folder=tmp_path) + more)
    result = pt.run_rts(str(tmp_path / "s.rts"), mode="test", engine_options=engine)
    assert len(result.results[0]["trades"]) == 1
    return result.notes


@ENGINES
def test_a_contract_worth_far_more_than_the_account_is_said(tmp_path, engine):
    assert future_notes(tmp_path, engine).count(CONTRACT) == 1
    floor = "\nCombined:\n    MinFreeCash: 0\n"
    assert not [note for note in future_notes(tmp_path, engine, floor) if "one contract" in note]


@ENGINES
def test_an_average_that_counts_a_stocks_weekends_is_said(engine):
    stock, coin = prices(pd.bdate_range("2024-01-02", periods=28), range(10, 38)), prices(pd.date_range("2024-01-02", periods=40), range(50, 90), "BTC")
    line = ("MA counts weekends as days in this run, and AAA has no bar on them: 20 days are about 14 bars. "
            "Write rt_ma(C, 20) for MA(C, 20), or test stocks and coins in separate runs")
    notes = lambda frame, rule: [word for word in said(trades, frame, engine, entry_setup=rule, allow_missing_bar=True) if "weekends" in word]
    assert notes(indexed(stock, coin), "C > MA(C, 5)") == [line]
    assert notes(indexed(stock, coin), "C > rt_ma(C, 5) and C > EMA(C, 5)") == []
    assert notes(indexed(stock), "C > MA(C, 5)") == notes(indexed(coin), "C > MA(C, 5)") == []


@ENGINES
def test_dates_kept_as_text_run_without_the_line(engine):
    frame = indexed(prices(pd.bdate_range("2024-01-02", periods=28), range(10, 38)))
    frame.index = frame.index.set_levels(frame.index.levels[0].strftime("%Y-%m-%d"), level=0)
    assert trades(frame, engine, entry_setup="C > MA(C, 5)", exit_rule="BarsHeld >= 2", allow_missing_bar=True)


FOREIGN = "Prices are taken as they are, without conversion, and counted as dollars: FUT (EUR)"


@ENGINES
def test_a_symbol_marked_with_another_currency_is_said(tmp_path, engine):
    assert future_notes(tmp_path, engine, currency="EUR").count(FOREIGN) == 1
    assert FOREIGN not in future_notes(tmp_path, engine, currency="USD")
    marked = lambda **currencies: {"instrument_metadata_by_symbol": {symbol: {"price_currency": name} for symbol, name in currencies.items()}}
    assert said(trades, indexed(prices(symbol="FUT")), engine, marked(FUT="EUR", GONE="GBP")) == [FOREIGN]
    assert said(trades, indexed(prices(symbol="FUT")), engine, marked(FUT="USDT", GONE="GBP")) == []


@ENGINES
def test_a_script_that_holds_many_times_the_account_says_so(tmp_path, engine):
    stocks = [prices(symbol=symbol) for symbol in ("AAA", "BBB", "CCC")]
    pd.concat(stocks).reset_index(drop=True).rename(columns={"date": "Date", "symbol": "Symbol", **LONG}).to_csv(tmp_path / "p.csv", index=False)
    book = ("Import:\n    CSVFile: p.csv\nSettings:\n    BarSize: Daily\n    AccountSize: 100000\n{}"
            "Strategy: S\n    Side: Long\n    EntrySetup: C = 12\n    ExitRule: C = 99\n")

    def notes(line="", more=""):
        (tmp_path / "s.rts").write_text(book.format(line) + more)
        return [note for note in pt.run_rts(str(tmp_path / "s.rts"), mode="test", engine_options=engine).notes if "times the account" in note]

    [line] = notes()
    assert re.fullmatch(r"On 2024-01-0\d the book held [23]\.\d times the account, and no interest was charged. AccountType: Cash stops borrowing", line)
    assert notes("    AccountType: Cash\n") == []
    [paid] = notes("    AccountType: Margin\n    MarginIntPct: 6\n", "    Compounded: True\n")
    assert "interest" not in paid
