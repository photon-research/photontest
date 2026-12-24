"""BarsHeld of a strategy slower than its data: the strategy's own bar an exit fills in, minus the one the entry filled in.

Each strategy trades hourly bars on a Daily (7 bars a day) or 4-hour clock and must do what it does on day bars (4-hour bars)
put together by hand. Every bar of strategy bar k is flat at 100 + k, so a fill's price names the strategy bar it fell in."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")
ENGINES = {"python": {"core": "python", "bar_core": "off"}, "kernel": {"core": "python", "bar_core": "auto"}, "rust_only": {"core": "rust_only"}}
TIMES = ("next_open", "this_close")
CLOCKS = {"1d": (7, dict(bars_per_session=7)), "4h": (4, dict(market="crypto"))}


def _bars(index, number):
    price = 100. + np.asarray(number, dtype=float)
    frame = pd.DataFrame({"O": price, "H": price, "L": price, "C": price, "V": 1000.}, index=pd.DatetimeIndex(index, name="date"))
    return frame.assign(symbol="AAA").set_index("symbol", append=True)


def _hours(clock, bars=12):
    size = CLOCKS[clock][0]
    if clock == "1d":
        index = np.concatenate([pd.date_range(f"{day:%Y-%m-%d} 09:30", periods=size, freq="h")
                                for day in pd.bdate_range("2024-03-04", periods=bars)])
    else:
        index = pd.date_range("2024-03-04", periods=bars * size, freq="h")
    return _bars(index, np.arange(bars * size) // size)


def _by_hand(bars=12):
    return _bars(pd.bdate_range("2024-03-04", periods=bars), range(bars))


def _fills(frame, core, clock=None, options=None, **fields):
    """(strategy bar of the entry, strategy bar of the exit) of each trade, read off the flat prices."""
    options = {**ENGINES[core], "liquidate_on_end": False, **(options or {})}
    if clock:
        fields["decision_timeframe"] = clock
        frame = frame.copy()
        frame.attrs.update(timeframe="1h", bar_label="start")
        options = {"timeframe": "1h", "bar_label": "start", **CLOCKS[clock][1], **options}
    strategy = AdvancedStrategy(**{**dict(name="S", side="long", entry_setup="C == 102", qty_type="shares", quantity=1,
                                          max_positions=1), **fields})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, frame, 100_000., options)
    return [(int(t["raw_entry_price"]) - 100, int(t["raw_exit_price"]) - 100) for t in result["trades"] if t["symbol"] == "AAA"]


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("clock", list(CLOCKS))
@pytest.mark.parametrize("exit_time", [*TIMES, "next_close"])
@pytest.mark.parametrize("entry_time", TIMES)
def test_an_exit_after_n_bars_leaves_n_strategy_bars_after_the_entry(entry_time, exit_time, clock, core):
    entered = 3 if entry_time == "next_open" else 2  # bar 2 closes at 102
    for n in (1, 2, 3):
        rule = dict(entry_time=entry_time, exit_time=exit_time, exit_rule=f"BarsHeld >= {n}")
        assert _fills(_by_hand(), core, **rule) == [(entered, entered + n)]
        assert _fills(_hours(clock), core, clock, **rule) == [(entered, entered + n)]


# --- the same strategy on hourly bars and on the bars they make -------------------------------------------------------


def _walk(clock, hours, seed=3):
    """Hourly bars of AAA, a random walk: ``hours`` bars in each strategy bar (a half day has fewer), none on a holiday."""
    days = pd.bdate_range("2024-03-04", periods=len(hours) + 1).delete(5)  # the second Monday is a holiday
    starts = days if clock == "1d" else pd.date_range("2024-03-04", periods=len(hours), freq="4h")
    index = [pd.date_range(start + pd.Timedelta(hours=9.5 if clock == "1d" else 0), periods=n, freq="h") for start, n in zip(starts, hours)]
    number = np.repeat(np.arange(len(hours)), hours)
    rng = np.random.default_rng(seed)
    close = 100. * np.exp(np.cumsum(rng.normal(0, .006, len(number))))
    open_ = np.r_[100., close[:-1]]
    spread = rng.uniform(0, .003, (2, len(number)))
    frame = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * (1 + spread[0]), "L": np.minimum(open_, close) * (1 - spread[1]),
                          "C": close, "V": 1000., "bar": number}, index=pd.DatetimeIndex(np.concatenate(index), name="date"))
    return frame.assign(symbol="AAA").set_index("symbol", append=True)


def _made_by_hand(frame):
    bars = frame.groupby("bar").agg(O=("O", "first"), H=("H", "max"), L=("L", "min"), C=("C", "last"), V=("V", "sum"))
    bars.index = pd.MultiIndex.from_product([pd.bdate_range("2024-03-04", periods=len(bars)), ["AAA"]], names=["date", "symbol"])
    return bars


def _trades(frame, core, clock=None, others=None, options=None, **fields):
    """[(entry bar, exit bar, entry price, exit price, exit kind, the trade list's own count)], bars of the strategy."""
    bar = frame.droplevel(1)["bar"] if "bar" in frame else None
    data = frame.drop(columns="bar", errors="ignore")
    data = data if others is None else pd.concat([data, others]).sort_index()
    options = {**ENGINES[core], "liquidate_on_end": False, **(options or {})}
    if clock:
        fields["decision_timeframe"] = clock
        data.attrs.update(timeframe="1h", bar_label="start")
        options = {"timeframe": "1h", "bar_label": "start", **({} if clock == "1d" else {"market": "crypto"}), **options}
    fields = {**dict(name="S", side="long", entry_setup="C > C[1]", qty_type="shares", quantity=1, max_positions=1), **fields}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(AdvancedStrategy(**fields), data, 100_000., options)
    dates = pd.DatetimeIndex(result["bar_dates"])
    # a symbol without the day's last hour leaves on that hour's row at its own last close
    place = (lambda row: int(row)) if bar is None else (lambda row: int(bar[:dates[row]].iloc[-1]))
    return [(place(t["entry_date"]), place(t["exit_date"]), round(t["raw_entry_price"], 6), round(t["raw_exit_price"], 6),
             t["exit_kind"], int(t["bars_held"])) for t in result["trades"] if t["symbol"] == "AAA"]


FULL = {"1d": [7] * 40, "4h": [4] * 60}
FORMS = {
    "after n bars": dict(exit_rule="BarsHeld >= 3"),
    "a limit entry": dict(entry_limit="C * 0.996", exit_rule="BarsHeld >= 2"),
    "a stop entry": dict(entry_stop="C * 1.004", exit_rule="BarsHeld >= 2"),
    "a time stop that tightens": dict(exit_rule="BarsHeld >= 6", exit_stop="FillPrice * IF(BarsHeld >= 2, 0.999, 0.98)"),
    "a target that comes closer": dict(exit_rule="BarsHeld >= 6", exit_limit="FillPrice * IF(BarsHeld >= 2, 1.001, 1.03)"),
    "a library item": dict(exit_rule="HeldLong"),
    "a part first": dict(exit_rule="BarsHeld >= 1", exit_qty="IF(BarsHeld >= 3, 1, 0.5)", quantity=8),
}


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("clock", list(CLOCKS))
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("exit_time", TIMES)
@pytest.mark.parametrize("entry_time", TIMES)
def test_every_reader_of_the_count_trades_as_on_bars_made_by_hand(entry_time, exit_time, form, clock, core):
    fields = dict(FORMS[form], exit_time=exit_time)
    fields["entry_time"] = "intraday" if form.endswith("entry") else entry_time
    options = {"library": {"HeldLong": "BarsHeld >= 2"}, "selector_mode": "realtest", "allocator_mode": "realtest",
               "block_same_bar_reentry": False}  # after a stop at noon the hourly run could enter again at the day's close
    fine = _walk(clock, FULL[clock])
    wanted = _trades(_made_by_hand(fine), core, options=options, **fields)
    if clock == "1d":
        options["bars_per_session"] = 7
    assert _trades(fine, core, clock, options=options, **fields) == wanted
    assert len(wanted) >= 5


RULES = {"selector_mode": "realtest", "allocator_mode": "realtest", "block_same_bar_reentry": False}


def _bars_only(trades):
    return [(entered, left, held) for entered, left, _, _, _, held in trades]


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("exit_time", TIMES)
@pytest.mark.parametrize("entry_time", TIMES)
def test_half_days_missing_hours_and_missing_days_count_by_the_symbols_own_days(entry_time, exit_time, core):
    """Half days end at noon; another symbol trades every hour, AAA misses first and last hours and one whole day."""
    hours = [7] * 40
    hours[9] = hours[17] = hours[26] = 4
    fine = _walk("1d", hours)
    other = _walk("1d", hours, seed=8).drop(columns="bar").rename(index={"AAA": "ZZZ"}, level=1)
    row = fine.groupby("bar").cumcount()
    size = fine.groupby("bar")["C"].transform("size")
    drop = (fine.bar.isin([5, 12, 20]) & (row == 0)) | (fine.bar.isin([6, 13, 23, 30]) & (row == size - 1)) | (fine.bar == 15)
    fine = fine[~drop]
    days = sorted(fine.bar.unique())  # AAA's own days: 15 is none of them
    trades = _bars_only(_trades(fine, core, "1d", others=other, options={**RULES, "bars_per_session": 7}, entry_time=entry_time,
                                exit_time=exit_time, exit_rule="BarsHeld >= 3"))
    assert len(trades) >= 5
    assert {(days.index(left) - days.index(entered), held) for entered, left, held in trades} == {(3, 3)}


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("hour", [0, 3, 6])
def test_an_entry_that_waits_days_for_its_price_counts_from_the_day_it_fills(hour, core):
    fine = _hours("1d")
    fine.iloc[6 * 7 + hour, fine.columns.get_loc("L")] = 95.  # the first touch of 96, on day 6
    for exit_time in TIMES:
        for n in (1, 2):
            fields = dict(entry_setup="C >= 102", entry_time="intraday", entry_limit="96", exit_time=exit_time, exit_rule=f"BarsHeld >= {n}")
            assert _bars_only(_trades(fine.assign(bar=np.arange(84) // 7), core, "1d", options={**RULES, "bars_per_session": 7},
                                      **fields)) == [(6, 6 + n, n)]


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("exit_time", TIMES)
@pytest.mark.parametrize("entry_time", TIMES)
def test_a_strategy_on_the_datas_own_bars_trades_the_same_beside_a_slower_one(entry_time, exit_time, core):
    fine = _walk("1d", FULL["1d"]).drop(columns="bar")
    fine.attrs.update(timeframe="1h", bar_label="start")
    own = dict(side="long", entry_setup="C > C[1]", qty_type="shares", quantity=1, max_positions=1, entry_time=entry_time,
               exit_time=exit_time, exit_rule="BarsHeld >= 3")
    options = {**RULES, **ENGINES[core], "timeframe": "1h", "bar_label": "start", "bars_per_session": 7}

    def trades(*strategies):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_backtest(list(strategies), fine, 100_000., options)
        (mine,) = [r for r in (result if isinstance(result, list) else [result]) if r["strategy_name"] == "Own"]
        return [(t["entry_date"], t["exit_date"], t["bars_held"]) for t in mine["trades"]]
    alone = trades(AdvancedStrategy(name="Own", **own))
    slower = AdvancedStrategy(name="Slower", decision_timeframe="1d", **{**own, "symbols": ["AAA"]})
    assert trades(AdvancedStrategy(name="Own", **own), slower) == alone
    assert {left - entered for entered, left, _ in alone} == {3} and {held for *_, held in alone} == {3}


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("entry_time", TIMES)
def test_a_live_book_saved_with_the_earlier_count_goes_on_with_this_one(entry_time, core):
    """The saved state of day 5's end, its BarsHeld one less or one more: the count comes from the entry, not from there."""
    fine = _hours("1d")
    fine.attrs.update(timeframe="1h", bar_label="start")
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="1d", entry_setup="C == 102", qty_type="shares", quantity=1,
                                max_positions=1, entry_time=entry_time, exit_time="next_open", exit_rule="BarsHeld >= 5")
    options = {**ENGINES[core], "timeframe": "1h", "bar_label": "start", "bars_per_session": 7, **RULES}
    entered = 3 if entry_time == "next_open" else 2

    def orders(days, **more):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = fine.iloc[:days * 7].copy()
            data.attrs = dict(fine.attrs)
            return emit_next_bar_orders([strategy], data, 100_000., {**options, **more})
    seed = orders(6).basis["seed"]
    (position,) = seed["positions"]
    count = position["lifecycle"]["bars_held"]
    for saved in (count - 1, count, count + 1):
        position["lifecycle"]["bars_held"] = saved
        for days in range(7, 11):
            book = orders(days, seed=seed)
            held = days - 1 - entered + 1  # at the next open, the strategy bar after the last one here
            assert list(book.orders.action) == (["exit"] if held == 5 else []), (saved, days)
            assert len(book.positions) == (held <= 5)


@pytest.mark.parametrize("core", list(ENGINES))
@pytest.mark.parametrize("clock", [None, *CLOCKS])
@pytest.mark.parametrize("exit_time", [*TIMES, "next_close"])
@pytest.mark.parametrize("entry_time", TIMES)
def test_a_bar_the_symbol_misses_does_not_count(entry_time, exit_time, clock, core):
    """Another symbol trades on the strategy bar after AAA's entry, AAA does not: its next bar is the first after the entry's."""
    fine = _hours(clock) if clock else _by_hand()
    fine = fine.assign(bar=np.arange(len(fine)) // (len(fine) // 12))
    other = fine.drop(columns="bar").rename(index={"AAA": "ZZZ"}, level=1)
    entered = 3 if entry_time == "next_open" else 2
    fields = dict(entry_setup="C == 102", entry_time=entry_time, exit_time=exit_time, symbols=["AAA"])
    options = {**RULES, **({"bars_per_session": 7} if clock == "1d" else {})}
    for rule, held in (("BarsHeld >= 1", 1), ("BarsHeld == 1", 1), ("BarsHeld >= 2", 2)):
        trades = _trades(fine[fine.bar != entered + 1], core, clock, others=other, options=options, exit_rule=rule, **fields)
        assert _bars_only(trades) == [(entered, entered + 1 + held, held)], rule
