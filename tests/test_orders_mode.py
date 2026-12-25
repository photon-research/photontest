"""T5: Orders mode checked against the real next bar (plan sections 6 and 9).

``emit_next_bar_orders`` runs on data ending at bar ``K - 1``. A full run on the
same data through ``K + 1`` then shows what bar ``K`` really did. Bar ``K``'s open
is set to bar ``K - 1``'s close, so a quantity sized on the fill price uses the
same price in both runs. The self-check:

- every open market order fills at bar ``K`` with the same strategy, symbol,
  side and quantity, and every open market fill there was emitted;
- a resting stop or limit order fills at bar ``K`` exactly when bar ``K`` reaches
  its price, at the order price or the open; every stop or limit fill at bar
  ``K`` from an order older than bar ``K`` was emitted.

Rows marked not determined because they were decided, priced or sized on the
synthetic bar, exits attached to a bar-``K`` entry, symbols without bar ``K - 1``
(listed in ``without_bar`` instead), entries admitted into a slot that an exit
decided on bar ``K`` releases, same-bar re-entries after a bar-``K`` stop or limit
exit, and fill-time price-entry capacity (plan section 6) are outside the check.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import (
    append_synthetic_bar,
    emit_next_bar_orders,
    next_bar_timestamp,
)
from photontest.engine.run import run_backtest
from tests.engine_corpus import CORPUS, _random_walk_frame, _realtest_options, result_items

_CASES = {case.name: case for case in CORPUS}


def _dates(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))


def _open_at_prior_close(frame: pd.DataFrame, prior: pd.Timestamp, day: pd.Timestamp) -> pd.DataFrame:
    frame = frame.copy()
    closes = frame.xs(prior, level=0)["C"]
    for symbol, close in closes.items():
        if (day, symbol) in frame.index:
            row = frame.loc[(day, symbol)]
            frame.loc[(day, symbol), ["O", "H", "L"]] = [
                close, max(float(row["H"]), close), min(float(row["L"]), close),
            ]
    return frame


def _order_price(order: pd.Series) -> float:
    return order["stop_price"] if order["order_type"] == "stop" else order["limit_price"]


def _reached(order: pd.Series, bars: pd.DataFrame) -> bool:
    """Whether bar K reaches the order: its range, or only its open or close."""
    if order["symbol"] not in bars.index:
        return False
    bar = bars.loc[order["symbol"]]
    buying = (order["side"] == "long") == (order["action"] == "entry")
    price = _order_price(order)
    if order["boundary"] in {"open", "close"}:
        high = low = bar["O" if order["boundary"] == "open" else "C"]
    else:
        high, low = bar["H"], bar["L"]
    if order["order_type"] == "stop":
        return bool(high >= price) if buying else bool(low <= price)
    return bool(low <= price) if buying else bool(high >= price)


def _fill_prices(order: pd.Series, bars: pd.DataFrame) -> set:
    bar = bars.loc[order["symbol"]]
    if order["boundary"] == "open":
        return {np.float32(bar["O"])}
    if order["boundary"] == "close":
        return {np.float32(bar["C"])}
    return {np.float32(_order_price(order)), np.float32(bar["O"])}


def _fills_at_bar(result: Any, day: pd.Timestamp) -> tuple[list[dict], list[dict]]:
    items = result_items(result)
    bar_dates = pd.DatetimeIndex(items[-1]["bar_dates"])
    k = int(bar_dates.get_loc(day))
    entries: dict[tuple[str, str], dict] = {}
    exits: list[dict] = []
    for item in items:
        name = item.get("strategy_name") or item.get("name")
        if name == "PORTFOLIO":
            continue
        for trade in item["trades"]:
            if trade.get("tracker"):
                continue
            row = dict(trade, strategy=name)
            if trade["entry_date"] == k:
                entries.setdefault((name, trade["symbol"]), row)
            if trade["exit_date"] == k:
                exits.append(row)
    return list(entries.values()), exits


def _trades_before(result: Any, before: pd.Timestamp) -> list[tuple]:
    """Closed trades that exited before ``before``, dated (an analysis window shifts the rows)."""
    items = result_items(result)
    bar_dates = pd.DatetimeIndex(items[-1]["bar_dates"])
    return sorted(
        (item.get("strategy_name"), trade["symbol"], bar_dates[trade["entry_date"]],
         bar_dates[trade["exit_date"]], round(float(trade["shares"]), 9), trade["entry_kind"],
         trade["exit_kind"])
        for item in items if item.get("strategy_name") != "PORTFOLIO"
        for trade in item["trades"] if bar_dates[trade["exit_date"]] < before
    )


def _stale_tail(frame: pd.DataFrame, dates: pd.DatetimeIndex, cut: int,
                options: dict[str, Any]) -> dict[pd.Timestamp, list[str]]:
    """The live side's stale-symbol report for an Orders run ending at bar ``cut - 1``: a
    symbol that trades again later but misses the run's last bars was not fetched there
    (step_inputs ``stale_symbols``); a symbol that never trades again ended."""
    start = pd.Timestamp(options["analysis_start"]) if options.get("analysis_start") else dates[0]
    stale: dict[pd.Timestamp, list[str]] = {}
    later = set(frame.loc[dates[cut]:].index.get_level_values(1))
    for symbol in sorted(later):
        own = frame.xs(symbol, level=1).index
        before = own[own < dates[cut]]
        if not len(before) or before[-1] == dates[cut - 1]:
            continue
        for bar in dates[(dates > before[-1]) & (dates < dates[cut])]:
            if bar >= start:
                stale.setdefault(bar, []).append(symbol)
    return stale


def self_check(build, capital: float, cut: int, *, expect_next: bool = True,
               reached_fills: bool = True,
               fill_time_capped_strategies: frozenset[str] = frozenset(),
               next_timestamp: pd.Timestamp | None = None) -> pd.DataFrame | None:
    """Check bar ``cut``; None when prior histories differ. Fill-time capped members
    keep fill/reach/price checks, but a reached pending entry need not fill.
    """
    strategies, frame, options = build()
    dates = _dates(frame)
    prior, day = dates[cut - 1], dates[cut]
    frame = _open_at_prior_close(frame, prior, day)
    level = frame.index.get_level_values(0)
    rows_before = int(np.count_nonzero(dates < day))
    if "split_matrix" in options:
        options["split_matrix"] = options["split_matrix"][:rows_before]
    stale = _stale_tail(frame, dates, cut, options)
    if stale:
        options["stale_symbols"] = stale
    emitted = emit_next_bar_orders(strategies, frame[level < day], capital, options,
                                  next_timestamp=next_timestamp)
    if expect_next:
        assert emitted.timestamp == day, (emitted.timestamp, day, emitted.timestamp_rule)

    strategies, _, options = build()
    options["liquidate_on_end"] = True
    if "split_matrix" in options:
        options["split_matrix"] = options["split_matrix"][: rows_before + 2]
    full = run_backtest(strategies, frame[level <= dates[cut + 1]], capital, options)
    full_dates = pd.DatetimeIndex(result_items(full)[-1]["bar_dates"])
    if prior not in full_dates or dates[cut + 1] not in full_dates:
        return None  # the cut lies before the analysis window
    history = _trades_before(emitted.result, prior)
    if history != _trades_before(full, prior):
        # The backtest on data ending at K - 1 differs from the longer run before
        # K - 1 (for example ``liquidate_on_symbol_end`` read a gap at the data end
        # as the symbol's end). Orders continue the shorter backtest, so the
        # comparison does not apply.
        return None
    entries, exits = _fills_at_bar(full, day)
    # A symbol without bar K - 1 gets no synthetic bar and no orders (``without_bar``).
    priced = set(frame.xs(prior, level=0).index)
    # Entries sized on the fill bar read the synthetic bar, so they are not compared.
    fill_bar_sized = {name for name, reason in emitted.undetermined.items() if "fill bar" in reason}
    bar = frame.xs(day, level=0)

    def is_open_fill(row: dict, key: str) -> bool:
        return row["symbol"] in bar.index and np.float32(row[key]) == np.float32(bar.loc[row["symbol"], "O"])

    # An intrabar stop or limit exit on bar K lets the same bar re-enter that symbol;
    # such an entry follows a bar-K fill, which Orders mode never makes.
    reentered = {
        r["symbol"] for r in exits
        if r["exit_kind"] in {"stop", "limit"}
        and np.float32(r["raw_exit_price"]) != np.float32(bar.loc[r["symbol"], "C"])
    }
    entries = [r for r in entries if r["symbol"] in priced and r["strategy"] not in fill_bar_sized]
    exits = [r for r in exits if r["symbol"] in priced and r["entry_date"] != r["exit_date"]]
    # RealTest turns release a slot at bar K when an exit rule fires on bar K's close
    # (``_rt_next_open_exit_release_mask``); an entry admitted into that slot depends
    # on bar K and cannot be an order known before it.
    released: dict[str, int] = {}
    for row in _fills_at_bar(full, dates[cut + 1])[1]:
        if row["exit_kind"] == "market" and full_dates[row["entry_date"]] < day:
            released[row["strategy"]] = released.get(row["strategy"], 0) + 1
    orders = emitted.orders
    synthetic = ~orders.determined & ~orders.strategy.isin(list(emitted.undetermined))
    synthetic_keys = set(zip(orders[synthetic].strategy, orders[synthetic].symbol, orders[synthetic].order_type))
    exits = [r for r in exits if (r["strategy"], r["symbol"], r["exit_kind"]) not in synthetic_keys]
    checked = orders[~synthetic & ~(orders.strategy.isin(list(fill_bar_sized)) & (orders.action == "entry"))]

    # Open market orders, both directions, with quantities.
    for action, rows, kind, price_key in (
        ("entry", entries, "entry_kind", "raw_entry_price"),
        ("exit", exits, "exit_kind", "raw_exit_price"),
    ):
        want = checked[(checked.action == action) & (checked.order_type == "market") & (checked.boundary == "open")]
        got = [r for r in rows if r[kind] == "market" and is_open_fill(r, price_key)]
        want_keys = sorted(zip(want.strategy, want.symbol, want.side))
        got_keys = sorted((r["strategy"], r["symbol"], r["side"]) for r in got)
        assert want_keys == got_keys, (action, want_keys, got_keys)
        got_qty = {(r["strategy"], r["symbol"]): r["qty_in" if action == "entry" else "shares"] for r in got}
        for _, order in want.iterrows():
            assert order["quantity"] == pytest.approx(got_qty[(order.strategy, order.symbol)], rel=1e-9)

    # Stop and limit entries: a fill exactly when reached, at the price the order implies.
    resting = checked[(checked.action == "entry") & checked.order_type.isin(["stop", "limit"])]
    price_fills = {(r["strategy"], r["symbol"]): r for r in entries if r["entry_kind"] in {"stop", "limit"}}
    for _, order in resting.iterrows():
        fill = price_fills.pop((order.strategy, order.symbol), None)
        if fill is None:
            if reached_fills and order.strategy not in fill_time_capped_strategies:
                assert not _reached(order, bar), ("reached, not filled", order.to_dict())
            continue
        assert _reached(order, bar), ("filled, not reached", order.to_dict())
        assert np.float32(fill["raw_entry_price"]) in _fill_prices(order, bar), (order.to_dict(), fill)
    for strategy, symbol in price_fills:
        if symbol in reentered:
            continue
        released[strategy] = released.get(strategy, 0) - 1
        assert released[strategy] >= 0, ("stop/limit fills not emitted", sorted(price_fills))

    # Stop and limit exits of positions held before bar K.
    held = checked[(checked.action == "exit") & checked.order_type.isin(["stop", "limit"]) & ~checked.attached]
    for fill in (r for r in exits if r["exit_kind"] in {"stop", "limit"}):
        match = held[(held.strategy == fill["strategy"]) & (held.symbol == fill["symbol"])
                     & (held.order_type == fill["exit_kind"])]
        assert len(match) == 1, ("exit fill not emitted", {k: fill[k] for k in ("strategy", "symbol", "exit_kind", "entry_date", "exit_date", "raw_exit_price")})
        order = match.iloc[0]
        assert np.float32(fill["raw_exit_price"]) in _fill_prices(order, bar), (order.to_dict(), fill)
        assert order["quantity"] == pytest.approx(fill["shares"], rel=1e-9)
    exited = {(r["strategy"], r["symbol"]) for r in exits}
    for _, order in held.iterrows():
        if _reached(order, bar):
            assert (order.strategy, order.symbol) in exited, ("reached exit not filled", order.to_dict())
    return orders


def _cuts(dates: pd.DatetimeIndex) -> list[int]:
    cuts = [int(cut) for cut in np.linspace(len(dates) * 0.3, len(dates) - 3, 8)]
    if dates[0].hour:
        # Hourly: also a session's first bar (the last bar is a session close) and a mid-session bar.
        day = dates.normalize()
        first = int((np.flatnonzero(day[1:] != day[:-1]) + 1)[len(set(day)) // 2])
        cuts += [first, first + 3]
    return cuts


@pytest.mark.parametrize(
    "name",
    ["daily_turns_group_caps", "daily_lifecycle_fill_time", "hourly_carry_missing_symbol_end",
     "hourly_first_observed_daily_clocks", "daily_weekly_clock_runtime_warnings"],
)
def test_orders_match_the_real_next_bar(name: str) -> None:
    case = _CASES[name]
    cuts = _cuts(_dates(case.build()[1]))
    checked = [self_check(case.build, case.initial_capital, cut) for cut in cuts]
    compared = [orders for orders in checked if orders is not None]
    assert len(compared) >= len(cuts) - 2
    assert sum(len(orders) for orders in compared) > 0


# S04 is flat at cut 85: its stop entry on row 83 is stopped out on that row, which closes below the stop.
# B4's own-bar signals change the trade history: S04 exits on row 205 before cut 207,
# while carry_stop holds S04 through the stale rows at cut 232.
@pytest.mark.parametrize("cut, symbol", [(72, "S05"), (99, "S04"), (97, "S04"), (122, "S04"),
                                         (103, "S04"), (232, "S04"), (245, "S05")])
def test_a_stale_held_symbol_is_held(cut: int, symbol: str) -> None:
    """A held symbol missing the run's last bar(s) for a data failure, reported as
    ``stale_symbols``, is held with no end-of-data exit: the Orders history equals the
    backtest with the later bars, and the position is listed without a bar (one- and
    two-bar gaps)."""
    case = _CASES["hourly_carry_missing_symbol_end"]
    strategies, frame, options = case.build()
    dates = _dates(frame)
    assert symbol not in frame.xs(dates[cut - 1], level=0).index  # no latest bar
    assert symbol in set(frame.loc[dates[cut + 1]:].index.get_level_values(1))  # it trades later
    orders = self_check(case.build, case.initial_capital, cut)
    assert orders is not None  # the histories are equal
    level = frame.index.get_level_values(0)
    options["stale_symbols"] = _stale_tail(frame, dates, cut, options)
    emitted = emit_next_bar_orders(strategies, frame[level < dates[cut]], case.initial_capital, options)
    held = emitted.without_bar[emitted.without_bar["order_type"] == "position"]
    assert symbol in set(held["symbol"])


def _held_frame(missing: range) -> tuple[list, pd.DataFrame, dict]:
    index = pd.bdate_range("2024-01-01", periods=40)
    frame = _random_walk_frame(index, ["A", "B"], seed=7)
    drop = frame.index.isin([(index[k], "A") for k in missing])
    frame["go"] = 0.0
    frame.loc[(index[5], "A"), "go"] = 1.0
    hold = AdvancedStrategy(name="hold", side="long", entry_setup="go > 0",
                            exit_rule="0", setup_score="1", max_positions=1, qty_type="shares", quantity=10)
    return [hold], frame[~drop], {"liquidate_on_symbol_end": True, "use_prev_bar_for_entries": False,
                                  "rt_source_lifecycle": True}  # a held symbol without a bar keeps its last close


def test_a_three_bar_stale_gap_is_held_and_resumes() -> None:
    strategies, frame, options = _held_frame(range(20, 23))
    dates = _dates(frame)
    level = frame.index.get_level_values(0)
    stale = {dates[k]: ["A"] for k in (20, 21, 22)}
    during = emit_next_bar_orders(strategies, frame[level < dates[23]], 1e6,
                                  {**options, "stale_symbols": stale})
    assert "A" in set(during.without_bar["symbol"])
    after = emit_next_bar_orders(strategies, frame[level < dates[30]], 1e6, {**options, "stale_symbols": stale})
    full = run_backtest(strategies, frame, 1e6, {**options, "liquidate_on_end": False})
    assert _trades_before(after.result, dates[29]) == _trades_before(full, dates[29]) == []
    assert ("hold", "A") in {(row["owner"], row["symbol"]) for _, row in after.positions.iterrows()}


def test_a_symbol_whose_bars_end_without_a_stale_report_is_held() -> None:
    # the last bars are missing and nothing reports them stale or delisted: Q5 holds the
    # position at its last close as in the backtest (was: an end_of_data exit at its last bar)
    strategies, frame, options = _held_frame(range(20, 40))
    dates = _dates(frame)
    level = frame.index.get_level_values(0)
    emitted = emit_next_bar_orders(strategies, frame[level < dates[24]], 1e6, options)
    full = run_backtest(strategies, frame, 1e6, options)
    ended = _trades_before(emitted.result, dates[23])
    assert ended == _trades_before(full, dates[23]) == []
    assert "A" in set(emitted.without_bar["symbol"])
    # 1d: row 24 is A's 5th session without a bar: it closes there (data_ended) in the Orders history as in the
    # backtest, and is no longer listed
    emitted = emit_next_bar_orders(strategies, frame[level < dates[25]], 1e6, options)
    ended = _trades_before(emitted.result, dates[25])
    assert ended == _trades_before(full, dates[25])
    assert [(row[1], row[3], row[-1]) for row in ended] == [("A", dates[24], "data_ended")]
    assert "A" not in set(emitted.without_bar["symbol"])


def test_a_symbol_whose_bars_end_on_its_delisting_date_ends() -> None:
    # a known delisting (a DelistDate on its last bar) still ends at its last bar
    strategies, frame, options = _held_frame(range(20, 40))
    dates = _dates(frame)
    options["instrument_metadata_by_symbol"] = {"A": {"delist_date": str(dates[19].date())}}
    level = frame.index.get_level_values(0)
    emitted = emit_next_bar_orders(strategies, frame[level < dates[25]], 1e6, options)
    full = run_backtest(strategies, frame, 1e6, options)
    ended = _trades_before(emitted.result, dates[24])
    assert ended == _trades_before(full, dates[24])
    assert [row[-1] for row in ended] == ["end_of_data"]
    assert "A" not in set(emitted.without_bar["symbol"])


def test_pyramiding_is_refused() -> None:
    case = _CASES["daily_extern_skip_pyramid_costs"]
    strategies, frame, options = case.build()
    with pytest.raises(ValueError, match="Orders mode does not support: pyramiding"):
        emit_next_bar_orders(strategies, frame, case.initial_capital, options)


def test_synthetic_bar_is_flat_at_last_close_with_neutral_events() -> None:
    index = pd.bdate_range("2024-01-01", periods=3)
    frame = _random_walk_frame(index, ["A", "B"], seed=1)
    frame = frame[~((frame.index.get_level_values(0) == index[-1]) & (frame.index.get_level_values(1) == "B"))]
    frame["split_ratio"] = 2.0
    frame["DIV"] = 0.5
    frame["universe"] = 1.0
    extended = append_synthetic_bar(frame, index[-1] + pd.offsets.BDay(1))
    bar = extended.xs(index[-1] + pd.offsets.BDay(1), level=0)
    assert list(bar.index) == ["A"]
    last = frame.loc[(index[-1], "A")]
    assert (bar.loc["A", ["O", "H", "L", "C"]] == last["C"]).all()
    assert bar.loc["A", "V"] == last["V"]
    assert bar.loc["A", "split_ratio"] == 1.0 and bar.loc["A", "DIV"] == 0.0 and bar.loc["A", "universe"] == 1.0


def test_next_timestamp_rules() -> None:
    friday = pd.DatetimeIndex(["2024-03-07", "2024-03-08"])
    assert next_bar_timestamp(friday, timeframe="1d")[:2] == (pd.Timestamp("2024-03-11"), "business_day")
    crypto = pd.date_range("2024-03-01", periods=10, freq="D")
    assert next_bar_timestamp(crypto, timeframe="1d")[0] == pd.Timestamp("2024-03-11")
    # A declared calendar skips the holiday (Good Friday 2024-03-29).
    thursday = pd.DatetimeIndex(["2024-03-27", "2024-03-28"])
    assert next_bar_timestamp(thursday, timeframe="1d", calendar="NYSE")[0] == pd.Timestamp("2024-04-01")
    # Daily labels keep their wall time across a DST change.
    ny = pd.DatetimeIndex(["2024-03-07 16:00", "2024-03-08 16:00"]).tz_localize("America/New_York")
    assert next_bar_timestamp(ny, timeframe="1d")[0] == pd.Timestamp("2024-03-11 16:00", tz="America/New_York")
    # Hourly, seven end-labelled bars a session: mid-session, then at the close.
    # Without a calendar a short session may be a half day that closes now.
    hours = pd.DatetimeIndex([f"2024-03-08 {h}:00" for h in range(10, 17)])
    assert next_bar_timestamp(hours[:4], timeframe="1h", bars_per_session=7)[:3] == (
        pd.Timestamp("2024-03-08 14:00"), "same_session", False)
    assert next_bar_timestamp(hours, timeframe="1h", bars_per_session=7)[:3] == (
        pd.Timestamp("2024-03-11 10:00"), "next_business_day_session", False)
    # Without bars_per_session the session length is inferred and flagged.
    assert next_bar_timestamp(hours, timeframe="1h")[2] is False
    # An overnight session (boundary 17:00) that ends Friday reopens Sunday evening.
    overnight = pd.DatetimeIndex(["2024-03-07 18:00", "2024-03-07 19:00", "2024-03-08 16:00"])
    assert next_bar_timestamp(
        overnight, timeframe="1h", bars_per_session=3, session_boundary_time="17:00"
    )[0] == pd.Timestamp("2024-03-10 18:00")
    # A declared calendar ends the half day before Independence Day at 13:00 New York
    # time; clock-aligned bars keep their alignment in the next session.
    half_day = pd.DatetimeIndex([f"2024-07-03 {h}:00" for h in range(10, 14)]).tz_localize("America/New_York")
    assert next_bar_timestamp(half_day[:2], timeframe="1h", calendar="NYSE")[0] == half_day[2]
    assert next_bar_timestamp(half_day, timeframe="1h", calendar="NYSE")[0] == pd.Timestamp(
        "2024-07-05 10:00", tz="America/New_York")
    # UTC-stored bars keep the exchange's wall time across DST when the time zone is given.
    utc = pd.DatetimeIndex([f"2024-03-08 {h}:00" for h in range(15, 22)]).tz_localize("UTC")
    assert next_bar_timestamp(
        utc, timeframe="1h", bars_per_session=7, timezone="America/New_York"
    )[0] == pd.Timestamp("2024-03-11 14:00", tz="UTC")
    # Without a calendar, a next day that ends its week could be a holiday.
    thursday_before_july_4 = pd.DatetimeIndex(["2025-07-02", "2025-07-03"])
    assert next_bar_timestamp(thursday_before_july_4, timeframe="1d") == (
        pd.Timestamp("2025-07-04"), "business_day", False)


def test_calendar_start_labelled_bar_at_the_session_open() -> None:
    # A start-labelled bar exactly at the open belongs to that session, not the one before.
    first = pd.DatetimeIndex(["2024-03-07 15:30", "2024-03-08 09:30"]).tz_localize("America/New_York")
    assert next_bar_timestamp(first, timeframe="30m", calendar="NYSE")[0] == pd.Timestamp(
        "2024-03-08 10:00", tz="America/New_York")


def _month_end_frame() -> pd.DataFrame:
    # 2024-05-31 is a Friday that ends both a week and a month.
    return _random_walk_frame(pd.bdate_range("2024-01-02", "2024-06-14"), [f"S{i}" for i in range(5)], seed=9)


def _gated(setup: str) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    strategies = [
        AdvancedStrategy(
            name="gated", side="long", entry_setup=setup, setup_score="ROC(C, 5)",
            entry_time="next_open", exit_rule="BarsHeld >= 3", exit_time="next_open",
            max_positions=5, qty_type="percent", quantity=0.1,
        ),
    ]
    return strategies, _month_end_frame(), _realtest_options(working_orders_mode="creation_time")


@pytest.mark.parametrize("gate", ["EndOfMonth", "EndOfWeek"])
def test_period_end_gate_on_a_friday_month_end(gate: str) -> None:
    dates = _dates(_month_end_frame())
    friday = int(dates.get_loc(pd.Timestamp("2024-05-31")))
    orders = self_check(lambda: _gated(f"{gate} and C > 0"), 100_000.0, friday + 1)
    entries = orders[(orders.action == "entry") & (orders.boundary == "open")]
    assert len(entries) == 5


def test_end_of_month_gate_mid_month_emits_no_entries() -> None:
    dates = _dates(_month_end_frame())
    mid = int(dates.get_loc(pd.Timestamp("2024-05-15")))
    orders = self_check(lambda: _gated("EndOfMonth and C > 0"), 100_000.0, mid + 1)
    assert orders[orders.action == "entry"].empty


def test_weekly_clock_rebalance_on_friday() -> None:
    def build():
        strategies, frame, options = _gated("C > MA(C, 4)")
        strategies[0].decision_timeframe = "1w"
        return strategies, frame, options

    dates = _dates(_month_end_frame())
    friday = int(dates.get_loc(pd.Timestamp("2024-05-24")))
    orders = self_check(build, 100_000.0, friday + 1)
    assert not orders[orders.boundary == "open"].empty


def test_split_on_the_last_bar_is_not_applied_again() -> None:
    dates = _dates(_month_end_frame())
    split_row = int(dates.get_loc(pd.Timestamp("2024-05-30")))

    def build():
        strategies, frame, options = _gated("C > 0")
        split = np.ones((len(dates), 5))
        split[split_row, 0] = 2.0
        options["split_matrix"] = split
        return strategies, frame, options

    orders = self_check(build, 100_000.0, split_row + 1)
    assert not orders[(orders.symbol == "S0") & (orders.boundary == "open")].empty


def test_positions_on_a_symbol_without_the_last_bar_are_listed() -> None:
    strategies, frame, options = _gated("C > 0")
    dates = _dates(frame)
    cut = int(dates.get_loc(pd.Timestamp("2024-05-15")))
    frame = frame[frame.index.get_level_values(0) <= dates[cut]]
    frame = frame.drop(index=(dates[cut], "S0"))
    options["rt_source_lifecycle"] = True
    options["stale_symbols"] = {dates[cut]: ["S0"]}
    emitted = emit_next_bar_orders(strategies, frame, 100_000.0, options)
    assert "S0" not in set(emitted.orders.symbol)
    listed = emitted.without_bar
    assert list(listed.symbol) == ["S0"] and list(listed.order_type) == ["position"]


def test_declared_calendar_skips_the_holiday_end_to_end() -> None:
    strategies, frame, options = _gated("C > 0")
    frame = frame[frame.index.get_level_values(0) <= pd.Timestamp("2024-03-28")]
    options["calendar"] = "NYSE"
    emitted = emit_next_bar_orders(strategies, frame, 100_000.0, options)
    assert emitted.timestamp == pd.Timestamp("2024-04-01")
    assert emitted.timestamp_rule == "calendar:NYSE"
    assert (emitted.orders.timestamp == emitted.timestamp).all()


def _price_orders() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Stop and limit entries and exits priced near the close, so bar K often reaches them."""
    frame = _random_walk_frame(pd.bdate_range("2023-01-02", periods=200), [f"P{i:02d}" for i in range(12)], seed=77)
    strategies = [
        AdvancedStrategy(
            name="stop_at_open", side="long", entry_setup="C > C[1]", setup_score="ROC(C, 3)",
            entry_time="next_open", entry_stop="C * 1.001",
            exit_rule="BarsHeld >= 2", exit_time="next_open",
            max_positions=4, qty_type="percent", quantity=0.05,
        ),
        AdvancedStrategy(
            name="intraday_limit", side="long", entry_setup="C < C[1]", setup_score="-ROC(C, 3)",
            entry_limit="C * 0.997",
            exit_rule="BarsHeld >= 6", exit_stop="FillPrice * 0.99", exit_limit="FillPrice * 1.01",
            max_positions=4, qty_type="percent", quantity=0.05,
        ),
        AdvancedStrategy(
            name="stop_short", side="short", entry_setup="C < MA(C, 5)", setup_score="-ROC(C, 5)",
            entry_stop="C * 0.998",
            exit_rule="BarsHeld >= 5", exit_stop="FillPrice * 1.008", exit_stop_time="next_close",
            max_positions=3, qty_type="percent", quantity=0.05,
        ),
        AdvancedStrategy(
            name="close_stop_exit", side="long", entry_setup="C > MA(C, 5)", entry_time="next_open",
            exit_rule="BarsHeld >= 5", exit_stop="C[1] * 0.995", exit_stop_time="this_close",
            max_positions=3, qty_type="percent", quantity=0.05,
        ),
    ]
    return strategies, frame, _realtest_options(working_orders_mode="creation_time")


@pytest.mark.parametrize("working_orders", [True, False], ids=["working_orders", "day_orders"])
def test_stop_and_limit_orders_match_the_real_next_bar(working_orders: bool) -> None:
    def build():
        strategies, frame, options = _price_orders()
        if not working_orders:
            options["entry_order_days"] = 0
        return strategies, frame, options

    orders = [self_check(build, 100_000.0, cut) for cut in _cuts(_dates(build()[1])) + list(range(150, 162))]
    table = pd.concat([o for o in orders if o is not None])
    kinds = set(zip(table.action, table.order_type, table.boundary))
    assert {("entry", "stop", "open"), ("exit", "stop", "close"), ("exit", "stop", "intraday")} <= kinds
    assert ("entry", "limit", "intraday") in kinds
    synthetic = table[(table.strategy == "close_stop_exit") & (table.boundary == "close")]
    assert not synthetic.empty and not synthetic.determined.any()


def _jump_frame() -> pd.DataFrame:
    """One symbol rising 0.1 a day, with a 10-point jump on the last bar (setup C > C[1] * 1.05)."""
    dates = pd.bdate_range("2025-01-02", periods=30)
    rows = []
    for i, day in enumerate(dates):
        close = 100.0 + 0.1 * i + (10.0 if i == len(dates) - 1 else 0.0)
        rows.append((day, "AAA", close, close + 1.0, close - 1.0, close, 1e6))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def _limit_strategy(**fields: Any) -> AdvancedStrategy:
    params = dict(name="Lim", side="long", entry_setup="C > C[1] * 1.05", entry_limit="C - 1.5",
                  exit_rule="BarsHeld >= 3", qty_type="shares", quantity=100)
    params.update(fields)
    return AdvancedStrategy(**params)


def test_this_close_limit_entry_decided_on_the_synthetic_bar_is_not_determined() -> None:
    # F2: a ThisClose entry decides on the synthetic bar, so its order is not determined.
    strategy = _limit_strategy(entry_setup="C > 0", entry_time="this_close")
    orders = emit_next_bar_orders([strategy], _jump_frame(), 100_000.0, _realtest_options()).orders
    assert orders[["action", "order_type", "boundary"]].values.tolist() == [["entry", "limit", "close"]]
    assert not orders.determined.any()


def test_stop_limit_entry_has_an_order_key() -> None:
    # O1: the resting stop-limit entry is a row with both prices and a stop_limit key.
    strategy = _limit_strategy(name="StpLmt", entry_stop="C + 1", entry_limit="C + 2.5")
    emitted = emit_next_bar_orders([strategy], _jump_frame(), 100_000.0, _realtest_options())
    row = emitted.orders.iloc[0]
    assert len(emitted.orders) == 1
    assert (row.action, row.order_type, row.boundary, row.quantity) == ("entry", "stop_limit", "intraday", 100.0)
    close = 100.0 + 0.1 * 29 + 10.0
    assert row.stop_price == pytest.approx(close + 1, abs=1e-4)
    assert row.limit_price == pytest.approx(close + 2.5, abs=1e-4)
    assert row.order_key == f"StpLmt|AAA|{emitted.timestamp.isoformat()}|entry|buy|stop_limit"
    assert bool(row.determined)


# O4: same-day child exits of resting stop/limit entries (RTS Orders only)

def _children(strategy: AdvancedStrategy, **kwargs: Any):
    return emit_next_bar_orders([strategy], _jump_frame(), 100_000.0, _realtest_options(**kwargs),
                                price_entry_children=True)


def _brackets(**fields: Any) -> AdvancedStrategy:
    return _limit_strategy(**{"exit_limit": "FillPrice + 5", "exit_stop": "FillPrice - 5", **fields})


def test_limit_entry_children_are_priced_at_the_limit() -> None:
    emitted = _children(_brackets())
    orders = emitted.orders
    limit = float(orders.limit_price.iloc[0])
    assert limit == pytest.approx(100.0 + 0.1 * 29 + 10.0 - 1.5, abs=1e-4)
    table = orders[["action", "side", "order_type", "boundary", "quantity", "attached", "determined"]]
    assert table.values.tolist() == [
        ["entry", "long", "limit", "intraday", 100.0, False, True],
        ["exit", "long", "stop", "intraday", 100.0, True, True],
        ["exit", "long", "limit", "intraday", 100.0, True, True],
    ]
    assert orders.stop_price.iloc[1] == pytest.approx(limit - 5, abs=1e-4)
    assert orders.limit_price.iloc[2] == pytest.approx(limit + 5, abs=1e-4)
    stamp = emitted.timestamp.isoformat()
    assert orders.order_key.tolist()[1:] == [f"Lim|AAA|{stamp}|exit|sell|stop", f"Lim|AAA|{stamp}|exit|sell|limit"]


def test_day_limit_entry_children_follow_the_entry() -> None:
    # entry_order_days=0: the entry cannot rest, so it is a day entry (the other emit site)
    orders = _children(_brackets(), entry_order_days=0).orders
    assert orders[["action", "order_type", "attached"]].values.tolist() == [
        ["entry", "limit", False], ["exit", "stop", True], ["exit", "limit", True]]
    assert orders.determined.tolist() == [True, True, True]


def test_short_stop_entry_child_buys_above_the_stop() -> None:
    strategy = _limit_strategy(name="Stp", side="short", entry_setup="C > C[1] * 1.05",
                               entry_limit=None, entry_stop="C - 1", exit_stop="FillPrice + 5")
    orders = _children(strategy).orders
    stop = float(orders.stop_price.iloc[0])
    assert orders[["action", "order_type", "quantity", "attached"]].values.tolist() == [
        ["entry", "stop", 100.0, False], ["exit", "stop", 100.0, True]]
    assert orders.stop_price.iloc[1] == pytest.approx(stop + 5, abs=1e-4)
    assert orders.order_key.iloc[1].endswith("|exit|buy|stop")


def test_children_are_off_by_default() -> None:
    plain = emit_next_bar_orders([_brackets()], _jump_frame(), 100_000.0, _realtest_options())
    assert plain.orders[["action", "order_type"]].values.tolist() == [["entry", "limit"]]
    # a caller cannot switch them on through the options
    sneaked = emit_next_bar_orders([_brackets()], _jump_frame(), 100_000.0,
                                   _realtest_options(_orders_entry_children=True))
    pd.testing.assert_frame_equal(sneaked.orders, plain.orders)


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"exit_stop": "FillPrice - BarsHeld"}, "reads position state"),
        ({"exit_limit": "FillPrice * (1 + 0.01 * ExitNum)"}, "reads position state"),
        ({"exit_stop": "HighSinceEntry - 5"}, "reads position state"),
        ({"exit_limit": "FillPrice + MAE"}, "reads position state"),
        ({"exit_limit_qty": "0.5"}, "partial or formula quantity"),
        ({"exit_stop_qty": "if(C > 0, 1, 0.5)"}, "partial or formula quantity"),
        ({"entry_stop": "C + 1", "entry_limit": "C + 2.5"}, "stop-limit entries"),
        ({"entry_time": "next_open"}, "entry time next_open"),
        ({"exit_stop_time": "next_close"}, "ExitStop time next_close"),
    ],
)
def test_children_the_engine_cannot_price_are_refused(fields: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=f"same-day child exits of 'Lim' cannot be priced: .*{reason}"):
        _children(_brackets(**fields))


def test_whole_constant_child_quantity_is_accepted() -> None:
    orders = _children(_brackets(exit_limit_qty="1")).orders
    assert orders.quantity.tolist() == [100.0, 100.0, 100.0]


def test_refusals_need_the_flag_and_a_priced_exit() -> None:
    lifecycle = _brackets(exit_stop="FillPrice - BarsHeld")
    assert not emit_next_bar_orders([lifecycle], _jump_frame(), 100_000.0, _realtest_options()).orders.empty
    # a stop-limit entry without ExitStop/ExitLimit has no children to refuse
    orders = _children(_limit_strategy(entry_stop="C + 1", entry_limit="C + 2.5")).orders
    assert orders.order_type.tolist() == ["stop_limit"]
