"""Engine session risk options on both cores (intraday plan W1-5, rows 4.2 and 4.3).

``flatten_bars_before_close: k``: the last k timestamp slots of each calendar session are the window. From the
slot before it (the cutoff) no entry fills and the working entry orders are cancelled; at every window open each
held position takes a full-size market exit, a normal open exit (not the maintenance queue).

``daily_loss_limit: X``: the reference is the equity at the prior session's last close (the starting equity on
the first session, before its fees), moved by deposits and withdrawals. From a close with the account equity at or
below reference x (1 - X), no entry fills for the rest of that session and working entry orders are cancelled.
"""
from __future__ import annotations

from dataclasses import replace
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine import session_risk
from photontest.engine.compiler import owner_dated_values
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.session_risk import flatten_rows, loss_limit_sessions

TZ = "America/New_York"
SESSIONS = ("2026-11-25", "2026-11-27", "2026-11-30")
CLOCK = {"timeframe": "1m", "bar_label": "start", "timezone": TZ, "calendar": "XNYS"}
CAPITAL = 10_000
CORES = {"python": {"core": "python"}, "python_loop": {"core": "python", "bar_core": "off"},
         "rust": {"core": "rust_only"}}


@pytest.fixture(params=list(CORES))
def core(request):
    return request.param


def stamp(day, minute):
    return pd.Timestamp(f"{day} {minute}", tz=TZ)


def panel(*, dips=(), symbols=("AAA",), full=False):
    """1m bars: the first four and the last 20 of each session (its close 15:59, the half day 12:59).
    ``dips``: (timestamp, low) cells of every symbol."""
    dips = dict(dips)
    data = []
    for day, close in zip(SESSIONS, ("15:59", "12:59", "15:59")):
        for i, minute in enumerate(pd.date_range(stamp(day, "09:30"), stamp(day, close), freq="min")):
            if not full and 4 <= i < (190 if close == "12:59" else 370):
                continue
            price = 100.0 + i / 16
            for symbol in symbols:
                data.append((minute, symbol, price, price, dips.get(minute, price), price, 1_000))
    return pd.DataFrame(data, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def thirty_minute_panel():
    data = []
    for day, close in zip(SESSIONS, ("15:30", "12:30", "15:30")):
        for i, minute in enumerate(pd.date_range(stamp(day, "09:30"), stamp(day, close), freq="30min")):
            price = 100.0 + i
            data.append((minute, "AAA", price, price, price, price, 1_000))
    return pd.DataFrame(data, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def strategy(name="s", **changes):
    return AdvancedStrategy(**{
        "name": name, "side": "long", "qty_type": "shares", "quantity": 4, "max_positions": 2,
        "entry_setup": "BarTime == 0931", "entry_time": "next_open", "exit_rule": "0", **changes,
    })


def run(data, strategies, core, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(list(strategies), data, CAPITAL, {**CLOCK, **CORES[core], **options})
    if core == "rust":
        assert all(row["core_path"] == "rust" for row in (result if isinstance(result, list) else [result]))
    return result


def trips(result):
    """(strategy, symbol, entry bar, exit bar, shares, raw exit price, exit kind), by entry then strategy."""
    if isinstance(result, list):  # a book of strategies: the account row holds every trade, with its strategy
        result, = (row for row in result if row["strategy_name"] == "PORTFOLIO")
    out = [(trade.get("strategy", result["strategy_name"]), trade["symbol"], result["bar_dates"][trade["entry_date"]],
            result["bar_dates"][trade["exit_date"]], trade["shares"], trade["raw_exit_price"], trade["exit_kind"])
           for trade in result["trades"]]
    return sorted(out, key=lambda row: (row[2], row[0], row[3]))


def assert_cores_agree(data, book, **options):
    """Every trade field and curve equal, exact, on the three cores; returns the trips."""
    reference, *others = [run(data, book, name, **options) for name in CORES]
    for other in others:
        report = compare_results(reference, other, exact=True)
        assert report.passed, report.text()
        assert trips(other) == trips(reference)
    assert trips(reference)
    return trips(reference)


# --- 4.2 flatten_bars_before_close -------------------------------------------------------------------------------


def test_k1_exits_every_position_at_the_last_slot_open(core):
    plain = strategy("plain")
    # a partial ExitQty strategy: its own rule sells half at 15:51; the window sells the rest, whole
    partial = strategy("partial", exit_rule="BarTime == 1551", exit_qty="0.5")
    got = trips(run(panel(), [plain, partial], core, flatten_bars_before_close=1, allow_multi_strategy_same_symbol=True))
    exits = [(SESSIONS[0], "15:59", 124.3125), (SESSIONS[1], "12:59", 113.0625), (SESSIONS[2], "15:59", 124.3125)]
    for name in ("plain", "partial"):
        mine = [row for row in got if row[0] == name and row[3].strftime("%H:%M") != "15:51"]
        # the half day has no 15:50 bar: the window sells all four shares there
        assert [(row[3], row[4], row[5], row[6]) for row in mine] == [
            (stamp(day, minute), 2.0 if name == "partial" and day != SESSIONS[1] else 4.0, price, "market")
            for day, minute, price in exits]
    halves = [row for row in got if row[0] == "partial" and row[3].strftime("%H:%M") == "15:51"]
    assert [row[4] for row in halves] == [2.0, 2.0]


def test_nothing_enters_from_the_cutoff_and_a_final_bar_setup_enters_next_session(core):
    before = strategy("before", entry_setup="BarTime == 1557 and Day == 25")
    at_cutoff = strategy("cutoff", entry_setup="BarTime == 1558 and Day == 25")
    final_bar = strategy("final", entry_setup="BarTime == 1600 and Day == 25")
    got = trips(run(panel(), [before, at_cutoff, final_bar], core, flatten_bars_before_close=1,
                    allow_multi_strategy_same_symbol=True))
    assert [(row[0], row[2], row[3]) for row in got] == [
        ("before", stamp(SESSIONS[0], "15:57"), stamp(SESSIONS[0], "15:59")),
        ("final", stamp(SESSIONS[1], "09:30"), stamp(SESSIONS[1], "12:59")),
    ]
    # without the option the cutoff setup fills at 15:58 (it exits the next morning: an open position is no trade)
    plain = trips(run(panel(), [replace(at_cutoff, exit_rule="BarTime == 0931")], core))
    assert plain[0][2] == stamp(SESSIONS[0], "15:58")


def test_working_entry_order_is_cancelled_at_the_cutoff(core):
    dips = [(stamp(SESSIONS[0], "15:58"), 85.0), (stamp(SESSIONS[1], "09:31"), 85.0)]
    resting = strategy("resting", entry_setup="BarTime == 1546 and Day == 25", entry_time="intraday",
                       entry_limit="90", exit_rule="BarTime == 0931")
    plain = trips(run(panel(dips=dips), [resting], core, entry_order_days=40))
    assert plain[0][2] == stamp(SESSIONS[0], "15:58")
    assert trips(run(panel(dips=dips), [resting], core, entry_order_days=40, flatten_bars_before_close=1)) == []


def test_thirty_minute_bars_and_the_half_day(core):
    got = trips(run(thirty_minute_panel(), [strategy(entry_setup="BarTime == 1000")], core,
                    **{**CLOCK, "timeframe": "30m"}, flatten_bars_before_close=1))
    assert [(row[2], row[3], row[5]) for row in got] == [
        (stamp(SESSIONS[0], "10:00"), stamp(SESSIONS[0], "15:30"), 112.0),
        (stamp(SESSIONS[1], "10:00"), stamp(SESSIONS[1], "12:30"), 106.0),
        (stamp(SESSIONS[2], "10:00"), stamp(SESSIONS[2], "15:30"), 112.0),
    ]


def test_cores_give_the_same_trades():
    dips = [(stamp(SESSIONS[0], "15:58"), 85.0)]
    book = [strategy("a"), strategy("b", entry_setup="BarTime == 1557", exit_rule="BarTime == 1558"),
            strategy("c", entry_time="intraday", entry_setup="BarTime == 1546", entry_limit="90")]
    got = assert_cores_agree(panel(dips=dips, symbols=("AAA", "BBB")), book, flatten_bars_before_close=2,
                             entry_order_days=40)
    assert {row[3].strftime("%H:%M") for row in got if row[0] == "a"} == {"15:58", "12:58"}
    assert "c" not in {row[0] for row in got}


def test_a_coarser_decision_clock_exits_at_the_window_open():
    # a 30m decision clock on 1m bars with close-timed rule exits: the window exit still fills at the 15:59 open
    st = strategy(decision_timeframe="30m", entry_setup="1", exit_time="this_close")
    data = panel(full=True)
    data.attrs["timeframe"] = "1m"
    got = assert_cores_agree(data, [st], flatten_bars_before_close=1)
    assert [row[3] for row in got] == [stamp(SESSIONS[0], "15:59"), stamp(SESSIONS[1], "12:59"),
                                       stamp(SESSIONS[2], "15:59")]
    for core in CORES:
        trade = run(data, [st], core, flatten_bars_before_close=1)["trades"][0]
        assert pd.Timestamp(trade["exit_timestamp"]) == stamp(SESSIONS[0], "15:59")


def _orders(data, strategies, core, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = emit_next_bar_orders(list(strategies), data, CAPITAL, {**CLOCK, **CORES[core], **options})
    if core == "rust":
        assert result.result["core_path"] == "rust"
    return result


@pytest.mark.parametrize(("day", "through", "following"), [
    (SESSIONS[0], "15:57", "15:58"), (SESSIONS[1], "12:57", "12:58"),
])
def test_orders_send_the_window_exit_as_a_normal_market_exit(core, day, through, following):
    data = panel(full=True)
    st = strategy()
    previous = (pd.Timestamp(f"{day} {through}") - pd.Timedelta(minutes=1)).strftime("%H:%M")
    quiet = _orders(data.loc[:stamp(day, previous)], [st], core, flatten_bars_before_close=2)
    assert quiet.orders.empty
    result = _orders(data.loc[:stamp(day, through)], [st], core, flatten_bars_before_close=2)
    row, = result.orders.itertuples(index=False)
    assert (row.action, row.order_type, row.quantity, row.timestamp) == ("exit", "market", 4.0, stamp(day, following))
    # the same order a strategy exit rule decided at that close sends
    rule = strategy(exit_rule=f"BarTime == {pd.Timestamp(f'{day} {through}') + pd.Timedelta(minutes=1):%H%M}")
    normal, = _orders(data.loc[:stamp(day, through)], [rule], core).orders.itertuples(index=False)
    assert row == normal


@pytest.mark.parametrize(("options", "message"), [
    ({"timeframe": "1d", "calendar": None, "bar_label": None}, "intraday"),
    ({"calendar": None}, "calendar"),
    ({"flatten_bars_before_close": 0}, "integer of at least 1"),
])
def test_flatten_refusals(core, options, message):
    data = panel()
    if options.get("timeframe") == "1d":
        data = data.groupby(pd.Grouper(level="date", freq="D")).last().dropna()
        data.index = pd.MultiIndex.from_product([data.index.tz_localize(None), ["AAA"]], names=["date", "symbol"])
    with pytest.raises(ValueError, match=message):
        run(data, [strategy()], core, **{"flatten_bars_before_close": 1, **options})


def test_crypto_needs_a_declared_session_boundary(core):
    hours = pd.date_range("2026-11-02 00:00", "2026-11-03 23:00", freq="h", tz="UTC")
    data = pd.DataFrame({"date": hours, "symbol": "BTC", "O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1_000.0}
                        ).set_index(["date", "symbol"])
    data["O"] = data["H"] = data["L"] = data["C"] = 100.0 + pd.Series(range(len(hours)), index=data.index) % 24
    crypto = {"timeframe": "1h", "market": "crypto", "calendar": None, "timezone": "UTC",
              "flatten_bars_before_close": 1}
    st = strategy(symbols=["BTC"], entry_setup="BarTime == 100", quantity=1)
    with pytest.raises(ValueError, match="session_boundary_time"):
        run(data, [st], core, **crypto)
    got = trips(run(data, [st], core, **crypto, session_boundary_time="00:00"))
    assert [(row[2].hour, row[3].hour, row[5]) for row in got] == [(1, 23, 123.0), (1, 23, 123.0)]


def test_the_crypto_boundary_is_utc():
    # the same 48 hours stamped in New York time (UTC-5) place the same window
    hours = pd.date_range("2026-11-02 00:00", "2026-11-03 23:00", freq="h", tz="UTC")
    options = {"timeframe": "1h", "market": "crypto", "bar_label": "start", "session_boundary_time": "00:00",
               "flatten_bars_before_close": 1}
    rows = flatten_rows(hours, options)
    assert list(hours[rows == 2].hour) == [23, 23] and list(hours[rows == 1].hour) == [22, 22]
    assert list(flatten_rows(hours.tz_convert(TZ), options)) == list(rows)


def test_the_window_reads_the_bar_label_of_the_data(core):
    # the label only in the data's attrs: the same run as with the option
    data = panel()
    data.attrs["bar_label"] = "start"
    got = trips(run(data, [strategy()], core, flatten_bars_before_close=1, bar_label=None))
    assert got and got == trips(run(panel(), [strategy()], core, flatten_bars_before_close=1))


def test_the_window_reads_the_bar_label_of_a_prebuilt_cache(core):
    from photontest.shared_cache import SharedDataCache

    cache = SharedDataCache.from_df(panel())
    cache.build_metadata = {**(cache.build_metadata or {}), "bar_label": "start"}
    got = trips(run(cache, [strategy()], core, flatten_bars_before_close=1, bar_label=None))
    assert got and got == trips(run(panel(), [strategy()], core, flatten_bars_before_close=1))


def test_session_close_routes_read_the_bar_label_of_the_data(core):
    # end-labelled bars: the exit decided on the bar that ends at 15:48 is in time for the closing auction
    data = panel()
    data.index = pd.MultiIndex.from_arrays([data.index.get_level_values(0) + pd.Timedelta(minutes=1),
                                            data.index.get_level_values(1)], names=data.index.names)
    st = strategy(entry_setup="BarTime == 0931 and Day == 25", exit_rule="BarTime == 1548", exit_time="session_close")
    expected = trips(run(data, [st], core, bar_label="end"))
    assert [row[3] for row in expected] == [stamp(SESSIONS[0], "16:00")]
    data.attrs["bar_label"] = "end"
    assert trips(run(data, [st], core, bar_label=None)) == expected


def test_flatten_refused_with_session_close_exits_and_target_mode(core):
    with pytest.raises(ValueError, match="flatten_bars_before_close.*session_close"):
        run(panel(), [strategy(exit_time="session_close")], core, flatten_bars_before_close=1)
    target = strategy(position_mode="target", entry_setup="", exit_rule="", quantity_expr="1")
    for option in ({"flatten_bars_before_close": 1}, {"daily_loss_limit": 0.05}):
        with pytest.raises(ValueError, match="target"):
            run(panel(), [target], core, **option)


# --- 4.3 daily_loss_limit -------------------------------------------------------------------------------------------


def loss_panel(*, second_day=None):
    """AAA (held) falls from 100 to 80 at 09:32 of the first session and is back at 100 at 15:40; BBB stays at
    100. ``second_day``: AAA's close on the half day from 09:31 on."""
    data = []
    for day, close in zip(SESSIONS, ("15:59", "12:59", "15:59")):
        for i, minute in enumerate(pd.date_range(stamp(day, "09:30"), stamp(day, close), freq="min")):
            if 4 <= i < (190 if close == "12:59" else 370):
                continue
            aaa = 100.0
            if day == SESSIONS[0] and 2 <= i < 370:
                aaa = 80.0
            if day == SESSIONS[1] and second_day is not None and i >= 1:
                aaa = second_day
            data.append((minute, "AAA", aaa, aaa, aaa, aaa, 1_000))
            low = 94.0 if (day, i) in {(SESSIONS[0], 3), (SESSIONS[1], 1)} else 100.0
            data.append((minute, "BBB", 100.0, 100.0, low, 100.0, 1_000))
    return pd.DataFrame(data, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def held(**changes):
    return strategy("held", **{"symbols": ["AAA"], "quantity": 50, "entry_setup": "BarTime == 0931 and Day == 25",
                               **changes})


def probe(**changes):
    # decided at 09:32 and 15:40 of the first session and 09:30 of the second; each holds one bar
    return strategy("probe", **{
        "symbols": ["BBB"], "quantity": 1, "exit_rule": "BarsHeld >= 1",
        "entry_setup": "(Day == 25 and (BarTime == 0933 or BarTime == 1541)) or (Day == 27 and BarTime == 0931)",
        **changes})


def probe_entries(result):
    return [row[2] for row in trips(result) if row[0] == "probe"]


def test_loss_latch_holds_after_a_rebound_and_clears_next_session(core):
    book = [held(), probe()]
    assert probe_entries(run(loss_panel(), book, core)) == [
        stamp(SESSIONS[0], "09:33"), stamp(SESSIONS[0], "15:41"), stamp(SESSIONS[1], "09:31")]
    assert probe_entries(run(loss_panel(), book, core, daily_loss_limit=0.05)) == [stamp(SESSIONS[1], "09:31")]
    # 10% down is not past a 15% limit
    assert len(probe_entries(run(loss_panel(), book, core, daily_loss_limit=0.15))) == 3


def test_a_resting_order_placed_before_the_breach_does_not_fill(core):
    resting = strategy("resting", symbols=["BBB"], quantity=1, entry_time="intraday", entry_limit="95",
                       entry_setup="BarTime == 0932 and Day == 25", exit_rule="BarsHeld >= 1")
    plain = trips(run(loss_panel(), [held(), resting], core, entry_order_days=5))
    assert [row[2] for row in plain if row[0] == "resting"] == [stamp(SESSIONS[0], "09:33")]
    limited = trips(run(loss_panel(), [held(), resting], core, entry_order_days=5, daily_loss_limit=0.05))
    assert [row for row in limited if row[0] == "resting"] == []


def test_a_first_day_fee_counts_against_the_starting_equity(core):
    book = [held(), probe()]
    flat = loss_panel(second_day=100.0)
    flat.loc[(slice(None), "AAA"), ["O", "H", "L", "C"]] = 100.0
    fees = {"fee_model": "commission", "commission_fixed": 600.0}
    assert probe_entries(run(flat, book, core, daily_loss_limit=0.07, **fees))[0] == stamp(SESSIONS[0], "09:33")
    assert probe_entries(run(flat, book, core, daily_loss_limit=0.05, **fees))[0] == stamp(SESSIONS[1], "09:31")


FLOWS = pytest.mark.parametrize(("flow", "second_day", "latched"), [
    (-3_000.0, 80.0, False),  # a withdrawal is no loss: AAA back at 80 (no change from the prior close)
    (10_000.0, 60.0, True),  # a deposit raises the reference: 1000 lost of 19000 is past 5%
])


def flow_case(flow, second_day):
    """The held book with an owner CashList amount on the second session, whose probe decides at its 09:31 close."""
    book = [held(owner_cash_in_out=[[SESSIONS[1], flow]]), probe(
        entry_setup="Day == 27 and BarTime == 0932")]
    data = loss_panel(second_day=second_day)
    # the first session ends with AAA at 80 too, so the second day's reference is 9000 + the flow
    data.loc[(slice(stamp(SESSIONS[0], "15:40"), stamp(SESSIONS[0], "15:59")), "AAA"), ["O", "H", "L", "C"]] = 80.0
    return book, data


@FLOWS
def test_deposits_and_withdrawals_move_the_reference(core, flow, second_day, latched):
    book, data = flow_case(flow, second_day)
    got = probe_entries(run(data, book, core, daily_loss_limit=0.05))
    assert got == ([] if latched else [stamp(SESSIONS[1], "09:32")])


def test_loss_cores_give_the_same_trades():
    book = [held(), probe(), strategy("resting", symbols=["BBB"], quantity=1, entry_time="intraday",
                                       entry_limit="95", entry_setup="BarTime == 0932", exit_rule="BarsHeld >= 1")]
    got = assert_cores_agree(loss_panel(), book, daily_loss_limit=0.05, entry_order_days=2)
    assert [row[2] for row in got if row[0] == "probe"] == [stamp(SESSIONS[1], "09:31")]
    assert "resting" not in {row[0] for row in got}


def full_and_reseeded(data, book, at):
    """A loop run with a 5% limit, and the same run resumed from its snapshot before the bar at ``at``."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation

    def go(**kwargs):
        captured = {}

        def wrapper(portfolio, **inner):
            state = real(portfolio, **inner, **kwargs)
            captured["portfolio"] = portfolio
            return state
        run_module.run_simulation = wrapper
        try:
            return run(data, book, "python_loop", daily_loss_limit=0.05), captured["portfolio"]
        finally:
            run_module.run_simulation = real

    full, portfolio = go()
    row = list(pd.DatetimeIndex(portfolio.bar_dates)).index(at)
    kept = []
    go(snapshot_row=row, snapshot_sink=kept.append)
    resumed, _ = go(resume=kept[0])
    return full, resumed


def test_a_reseed_mid_session_keeps_the_latch():
    full, resumed = full_and_reseeded(loss_panel(), [held(), probe()], stamp(SESSIONS[0], "15:40"))
    assert probe_entries(resumed) == probe_entries(full) == [stamp(SESSIONS[1], "09:31")]
    assert trips(resumed) == trips(full)


@FLOWS
def test_a_reseed_after_a_flow_keeps_the_moved_reference(flow, second_day, latched):
    """Resumed after the second session's deposit or withdrawal and before the close that decides the latch (the
    loop's own snapshot: a run with the limit never runs on the compiled core)."""
    book, data = flow_case(flow, second_day)
    full, resumed = full_and_reseeded(data, book, stamp(SESSIONS[1], "09:31"))
    assert probe_entries(resumed) == probe_entries(full) == ([] if latched else [stamp(SESSIONS[1], "09:32")])
    assert trips(resumed) == trips(full)


def test_daily_loss_limit_refusals(core):
    with pytest.raises(ValueError, match="daily_loss_limit"):
        run(loss_panel(), [held()], core, daily_loss_limit=1.5)


def test_a_seeded_book_refuses_the_loss_limit(core):
    # the Orders seed carries no reference equity or latch: a continued session would trade on after its breach
    data = loss_panel()
    seed = _orders(data.loc[:stamp(SESSIONS[0], "09:33")], [held()], core).basis["seed"]
    with pytest.raises(ValueError, match="daily_loss_limit cannot run on a seeded book"):
        _orders(data.loc[:stamp(SESSIONS[0], "15:40")], [held()], core, seed=seed, daily_loss_limit=0.05)
    _orders(data.loc[:stamp(SESSIONS[0], "15:40")], [held()], core, seed=seed, flatten_bars_before_close=2)


def test_crypto_loss_sessions_are_the_utc_sessions_of_the_declared_boundary():
    hours = pd.date_range("2026-11-02 00:00", "2026-11-04 12:00", freq="h", tz="UTC")
    options = {"timeframe": "1h", "market": "crypto", "bar_label": "start", "session_boundary_time": "06:00",
               "daily_loss_limit": 0.05, "flatten_bars_before_close": 1}
    ids = loss_limit_sessions(hours, options)
    assert list(hours[np.flatnonzero(np.diff(ids)) + 1].hour) == [6, 6, 6]
    assert list(loss_limit_sessions(hours.tz_convert(TZ), options)) == list(ids)
    # the same bars stamped at their end: the candle that ends at the boundary is the session's last, as in flatten
    for market in ("um", "cm", "spot"):  # every crypto market name
        named = {**options, "market": market}
        assert list(loss_limit_sessions(hours.tz_convert(TZ), named)) == list(ids)
        assert list(flatten_rows(hours, named)) == list(flatten_rows(hours, options))
    ended = {**options, "bar_label": "end"}
    assert list(loss_limit_sessions(hours + pd.Timedelta(hours=1), ended)) == list(ids)
    assert list(flatten_rows(hours + pd.Timedelta(hours=1), ended)) == list(flatten_rows(hours, options))


def test_a_daily_clock_has_no_loss_sessions():
    days = pd.date_range("2026-03-28", periods=4, freq="D", tz="Europe/London")  # two bars on one UTC day
    assert loss_limit_sessions(days, {"timeframe": "1d", "market": "crypto", "daily_loss_limit": 0.05}) is None


def test_a_crypto_loss_latch_holds_to_the_utc_boundary_on_new_york_stamps(core):
    # AAA falls 100 -> 80 at 02:00 UTC of 11-03; the probe is decided at 05:00 UTC (New York midnight) and at
    # 00:00 UTC of 11-04 (19:00 in New York), the first bar of the next session
    hours = pd.date_range("2026-11-02 00:00", "2026-11-04 12:00", freq="h", tz="UTC")
    data = pd.DataFrame([(hour.tz_convert(TZ), symbol, *[80.0 if symbol == "AAA" and hour >= pd.Timestamp(
        "2026-11-03 02:00", tz="UTC") else 100.0] * 4, 1_000.0) for hour in hours for symbol in ("AAA", "BBB")],
        columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    book = [held(entry_setup="Day == 1 and BarTime == 2000"),
            probe(entry_setup="Day == 3 and (BarTime == 100 or BarTime == 2000)")]
    crypto = {"timeframe": "1h", "market": "crypto", "calendar": None, "session_boundary_time": "00:00"}
    late = stamp("2026-11-03", "20:00")
    assert probe_entries(run(data, book, core, **crypto)) == [stamp("2026-11-03", "01:00"), late]
    assert probe_entries(run(data, book, core, **crypto, daily_loss_limit=0.05)) == [late]


def test_a_daily_clock_warns_once_that_the_loss_limit_does_nothing(core):
    data = panel().groupby(pd.Grouper(level="date", freq="D")).last().dropna()
    data.index = pd.MultiIndex.from_product([data.index.tz_localize(None), ["AAA"]], names=["date", "symbol"])
    options = {**CLOCK, **CORES[core], "timeframe": "1d", "calendar": None, "bar_label": None, "timezone": None}
    book = [strategy(entry_setup="1", exit_rule="BarsHeld >= 1")]
    plain = run_backtest(book, data, CAPITAL, options)["trades"]
    session_risk._warn_daily_clock.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        limited = [run_backtest(book, data, CAPITAL, {**options, "daily_loss_limit": 0.05})["trades"] for _ in range(2)]
    assert len([item for item in caught if "daily_loss_limit does nothing on a daily clock" in str(item.message)]) == 1
    assert [[(t["entry_date"], t["exit_date"], t["shares"]) for t in trades] for trades in limited] == [
        [(t["entry_date"], t["exit_date"], t["shares"]) for t in plain]] * 2


@pytest.mark.parametrize("bars_tz", [None, TZ])
def test_dated_owner_amounts_on_naive_and_aware_bars(bars_tz):
    bars = pd.DatetimeIndex([f"{day} {minute}" for day in SESSIONS for minute in ("09:30", "09:31")], tz=bars_tz)
    expected = [0.0, 0.0, 7.0, 0.0, 0.0, 0.0]
    # a plain date names the bars' own day; an aware date on aware bars stays the instant it was
    dates = [SESSIONS[1]] + ([pd.Timestamp(SESSIONS[1], tz=TZ), f"{SESSIONS[1]}T00:00:00-05:00"] if bars_tz else [])
    for value in dates:
        owner = SimpleNamespace(name="s", owner_cash_in_out=[[value, 7.0]])
        assert list(owner_dated_values(owner, "owner_cash_in_out", "CashList", bars, len(bars), 0)) == expected
