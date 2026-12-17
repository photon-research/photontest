"""Live step inputs (live plan L2a, L0 design note 4.1, 4.3, 4.4, 4.10, 9 "L2").

Seed, fill corrections and account value act inside their bar on the Python
loop; the compiled core runs the bars before them. Checked here:

(a) a session of Orders runs with the model's own account value equals the
    plain Orders runs (invariant 4);
(b) seeding the backtest's own book at a mid-history bar reproduces the
    backtest from there on (state digest), in full runs and in a session;
(c) a fill correction that removes a missed entry removes exactly that
    position; partial entries, unexpected and missed exits as L0 4.4 / 4.8 say;
(d) loop and core give the same state for every input (dual run, and a corpus
    family over the core's handoff builders);
plus the seed rebuild (bars held, trailing marks, excursions) against the
engine's own state, the account-value split over StartPercent sleeves, the
per-owner targets of a cross-strategy flip and Orders runs on the core.
"""
from __future__ import annotations

import dataclasses
import sys
from types import CodeType
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.core_corpus_inputs import is_a_loop_path

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.session import StepSession
from photontest.engine.state_digest import state_digest
from photontest.engine.step_inputs import order_key, parse_order_key
from tests.engine_corpus import CORPUS, _random_walk_frame, result_items
from tests.depth import seeds

_REAL = run_module.run_simulation
_CASES = {case.name: case for case in CORPUS}
CAPITAL = 100_000.0


def _simulate(strategies, frame, options, capital=CAPITAL, **simulation_kwargs):
    """Run a backtest and return (result, final state, compiled portfolio)."""
    captured: dict = {}
    real_run = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        state = real_run(portfolio, **kwargs, **simulation_kwargs)
        captured["state"], captured["portfolio"] = state, portfolio
        return state

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, frame, capital, options)
    finally:
        run_module.run_simulation = real_run
    return result, captured["state"], captured["portfolio"]


def _digest(state) -> str:
    path, state.core_path = state.core_path, None
    try:
        return state_digest(state)
    finally:
        state.core_path = path


def _dual(strategies, frame, options, capital=CAPITAL):
    """Loop and core runs of the same inputs must give the same state."""
    _, looped, _ = _simulate(strategies, frame, dict(options, bar_core="off"), capital)
    result, cored, portfolio = _simulate(strategies, frame, dict(options, bar_core="auto"), capital)
    assert _digest(cored) == _digest(looped)
    return result, cored, portfolio


def _book(state, portfolio):
    """The book in a state as seed positions."""
    target = state.get("target_state")
    return [
        {
            "owner_key": portfolio.strategies[si].name,
            "symbol": portfolio.symbols[j],
            "quantity": float(target.side(si, j) if target is not None and target.is_target_strategy(si)
                              else portfolio.sides[si]) * float(state["shares"][si, j]),
            "entry_ts": portfolio.bar_dates[int(state["entry_bar_idx"][si, j])],
            "entry_price": float(state["fill_price_exec"][si, j]),
        }
        for si, j in zip(*np.nonzero(state["active"]))
        if not portfolio.strategies[si].is_tracker
    ]


def _trades(state, portfolio, *, skip=()):
    rows = set()
    for si, records in enumerate(state.trades):
        for record in records:
            row = (portfolio.strategies[si].name, int(record["symbol_idx"]), int(record["entry_date"]),
                   int(record["exit_date"]), float(record["shares"]), float(record["entry_price"]),
                   float(record["exit_price"]), record["exit_kind"])
            if row[:3] not in skip:
                rows.add(row)
    return rows


# ---------------------------------------------------------------------------
# A small daily book without capacity contention (shares sizing, ample cash)
# ---------------------------------------------------------------------------

_SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]


def _small_book(**updates):
    index = pd.bdate_range("2024-01-02", periods=90)
    frame = _random_walk_frame(index, _SYMBOLS, seed=17)
    strategies = [
        AdvancedStrategy(name="dip", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3",
                         qty_type="shares", quantity=10, max_positions=10, max_per_turn=4,
                         entry_time="next_open", setup_score="1", **updates),
        AdvancedStrategy(name="pop", side="short", entry_setup="C > C[1] and C[1] > C[2]",
                         exit_rule="BarsHeld >= 2", qty_type="shares", quantity=5, max_positions=10,
                         max_per_turn=4, entry_time="next_open", setup_score="1", **updates),
    ]
    options = {"allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
               "qty_round_step": 0, "allow_opposite_same_sym": True}
    return strategies, frame, options


def _entry_key(portfolio, si, record):
    side = "buy" if portfolio.sides[si] > 0 else "sell"
    return order_key(portfolio.strategies[si].name, portfolio.symbols[int(record["symbol_idx"])],
                     portfolio.bar_dates[int(record["entry_date"])], "entry", side, record["entry_kind"])


def _bar_fills(state, portfolio, row, **overrides):
    """Fill feedback for every entry the model made on bar ``row``, as filled (the live side
    reports every order it sent for a bar); ``overrides`` maps an order key to its quantity."""
    fills, seen = [], set()
    for si, records in enumerate(state.trades):
        for record in records:
            key = _entry_key(portfolio, si, record) if int(record["entry_date"]) == row else None
            if key is not None and key not in seen:
                seen.add(key)
                fills.append({"order_key": key, "filled_quantity": float(overrides.pop(key, record["qty_in"])),
                              "average_fill_price": float(record["entry_price"])})
    fills += [{"order_key": key, "filled_quantity": float(quantity), "average_fill_price": 1.0}
              for key, quantity in overrides.items()]
    return fills


def _mid_trade(state, portfolio, name):
    si = [strategy.name for strategy in portfolio.strategies].index(name)
    records = [r for r in state.trades[si] if r["exit_kind"] == "market"]
    return si, records[len(records) // 2]


# ---------------------------------------------------------------------------
# Order keys and refusals
# ---------------------------------------------------------------------------


def test_order_key_round_trips_and_refuses_bad_parts() -> None:
    key = order_key("dip", "AAA", pd.Timestamp("2024-03-01"), "entry", "buy", "limit")
    assert parse_order_key(key) == ("dip", "AAA", pd.Timestamp("2024-03-01"), "entry", "buy", "limit")
    with pytest.raises(ValueError, match="contains '\\|'"):
        order_key("a|b", "AAA", "2024-03-01", "entry", "buy", "market")
    with pytest.raises(ValueError, match="invalid"):
        order_key("dip", "AAA", "2024-03-01", "enter", "buy", "market")
    with pytest.raises(ValueError, match="not strategy"):
        parse_order_key("dip|AAA|2024-03-01|entry|buy")
    # O1: a stop-limit entry has a key; fill corrections refuse it (below)
    key = order_key("dip", "AAA", pd.Timestamp("2024-03-01"), "entry", "buy", "stop_limit")
    assert parse_order_key(key)[5] == "stop_limit"


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"account_value": {"2024-02-03": 1.0}}, "not a bar of the data"),
        ({"account_value": {"2024-05-06": 1.0}}, "last bar"),
        ({"account_value": {"2024-02-01": -5.0}}, "positive"),
        ({"fill_corrections": [{"order_key": "nope|AAA|2024-02-01T00:00:00|entry|buy|market",
                                "filled_quantity": 0}]}, "unknown"),
        ({"fill_corrections": [{"order_key": "dip|ZZZ|2024-02-01T00:00:00|entry|buy|market",
                                "filled_quantity": 0}]}, "unknown symbol"),
        ({"fill_corrections": [{"order_key": "dip|AAA|2024-02-01T00:00:00|entry|sell|market",
                                "filled_quantity": 0}]}, "side does not fit"),
        ({"fill_corrections": [{"order_key": "dip|AAA|2024-02-01T00:00:00|entry|buy|stop_limit",
                                "filled_quantity": 0}]}, "stop-limit orders have no fill correction"),
        ({"seed": {"bar": "2024-02-01", "positions": [
            {"owner_key": "pop", "symbol": "AAA", "quantity": 5, "entry_ts": "2024-01-30",
             "entry_price": 20.0}]}}, "does not fit"),
        ({"seed": {"bar": "2024-02-01", "positions": [
            {"owner_key": "dip", "symbol": "AAA", "quantity": 5, "entry_ts": "2024-02-05",
             "entry_price": 20.0}]}}, "after the seed bar"),
        ({"stale_symbols": {"2024-02-01": ["ZZZ"]}}, "unknown symbol"),
        ({"stale_symbols": {"2024-02-01": ["AAA"]}}, "has a bar"),
    ],
)
def test_inputs_are_refused_with_a_clear_error(inputs, message) -> None:
    strategies, frame, options = _small_book()
    with pytest.raises(ValueError, match=message):
        _simulate(strategies, frame, dict(options, **inputs))


# ---------------------------------------------------------------------------
# (c) fill corrections
# ---------------------------------------------------------------------------


def _book_after(strategies, frame, options, row):
    """The state before bar ``row`` (after bar ``row - 1``) and the trades closed by then."""
    snaps = []
    _simulate(strategies, frame, dict(options, bar_core="off"), snapshot_row=row, snapshot_sink=snaps.append)
    return snaps[0].payload["state"]


_SLOT_FIELDS = ("active", "shares", "fill_price_exec", "entry_bar_idx", "bars_held", "high_since_entry",
                "low_since_entry", "pend_entry")


def _only_slot_differs(base, other, si, j) -> None:
    for name in _SLOT_FIELDS:
        a, b = np.array(base[name], copy=True), np.array(other[name], copy=True)
        a[si, j] = b[si, j]
        np.testing.assert_array_equal(a, b, err_msg=name)


def test_missed_entry_removes_exactly_that_position_on_loop_and_core() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "dip")
    j, target = int(record["symbol_idx"]), int(record["entry_date"])
    fills = _bar_fills(base, portfolio, target, **{_entry_key(portfolio, si, record): 0.0})
    corrected_options = dict(options, fill_corrections=fills)
    _dual(strategies, frame, corrected_options)
    before = _book_after(strategies, frame, options, target + 1)
    after = _book_after(strategies, frame, corrected_options, target + 1)
    assert bool(before["active"][si, j]) and not bool(after["active"][si, j])
    _only_slot_differs(before, after, si, j)
    # Its cost is not paid: cash differs by exactly the entry's cash flow.
    paid = float(record["shares"]) * float(record["entry_price"]) + float(record["entry_commission"])
    assert float(after["cash"][0]) - float(before["cash"][0]) == pytest.approx(paid, abs=1e-6)
    closed_before = [r for records in before["trades"] for r in records]
    closed_after = [r for records in after["trades"] for r in records]
    assert state_digest(closed_after) == state_digest(closed_before)


def test_partial_entry_keeps_the_filled_part() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "dip")
    j, target = int(record["symbol_idx"]), int(record["entry_date"])
    corrected_options = dict(options, fill_corrections=_bar_fills(
        base, portfolio, target, **{_entry_key(portfolio, si, record): 4.0}))
    _dual(strategies, frame, corrected_options)
    after = _book_after(strategies, frame, corrected_options, target + 1)
    assert float(after["shares"][si, j]) == 4.0
    _only_slot_differs(_book_after(strategies, frame, options, target + 1), after, si, j)


def test_entry_fill_above_the_model_is_not_adopted() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "dip")
    fills = _bar_fills(base, portfolio, int(record["entry_date"]), **{_entry_key(portfolio, si, record): 25.0})
    _, corrected, _ = _simulate(strategies, frame, dict(options, fill_corrections=fills))
    assert _digest(corrected) == _digest(base)


def test_unexpected_stop_exit_closes_the_position_at_the_fill_price() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "dip")
    j, entry = int(record["symbol_idx"]), int(record["entry_date"])
    stopped = entry + 1  # the model still holds the position on this bar
    price = float(frame.xs(portfolio.bar_dates[stopped], level=0).loc[portfolio.symbols[j], "L"])
    key = order_key("dip", portfolio.symbols[j], portfolio.bar_dates[stopped], "exit", "sell", "stop")
    # Two of its exit orders filled, half each: the model closes their total at the
    # quantity-weighted price, as the larger (here equal, so the stop) order's type.
    market = order_key("dip", portfolio.symbols[j], portfolio.bar_dates[stopped], "exit", "sell", "market")
    half = float(record["shares"]) / 2.0
    fills = [{"order_key": key, "filled_quantity": half, "average_fill_price": price - 0.5},
             {"order_key": market, "filled_quantity": half, "average_fill_price": price + 0.5}]
    corrected_options = dict(options, fill_corrections=[*fills, *_bar_fills(base, portfolio, stopped)])
    _, corrected, _ = _dual(strategies, frame, corrected_options)
    picked = ("dip", j, entry)
    changed = {row for row in _trades(corrected, portfolio) if row[:3] == picked}
    assert changed == {("dip", j, entry, stopped, float(record["shares"]), float(record["entry_price"]),
                        price, "stop")}
    before = _book_after(strategies, frame, options, stopped + 1)
    after = _book_after(strategies, frame, corrected_options, stopped + 1)
    assert bool(before["active"][si, j]) and not bool(after["active"][si, j])
    _only_slot_differs(before, after, si, j)


def test_missed_exit_leaves_the_model_flat() -> None:
    """L0 4.8: the model already exited; the reconciler completes the exit."""
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "dip")
    key = order_key("dip", portfolio.symbols[int(record["symbol_idx"])],
                    portfolio.bar_dates[int(record["exit_date"])], "exit", "sell", "market")
    fill = {"order_key": key, "filled_quantity": 0.0, "average_fill_price": None}
    fills = [fill, *_bar_fills(base, portfolio, int(record["exit_date"]))]
    _, corrected, _ = _simulate(strategies, frame, dict(options, fill_corrections=fills))
    assert _digest(corrected) == _digest(base)


def test_exit_fills_compare_totals_across_exit_kinds() -> None:
    """A volume-capped exit drains under its own kind (exit_drain) and stays open; a broker that
    filled exactly the model's drain is no extra exit, whatever order type reported it."""
    strategies, frame, options = _small_book()
    strategies = [dataclasses.replace(strategy, exit_rule="BarsHeld == 3") for strategy in strategies]
    options = dict(options, exit_volume_participation=0.00004)
    _, base, portfolio = _simulate(strategies, frame, options)
    si = [strategy.name for strategy in portfolio.strategies].index("dip")
    record = next(r for r in base.trades[si] if r["exit_kind"] == "exit_drain" and r["partial"])
    row, j = int(record["exit_date"]), int(record["symbol_idx"])
    stop = order_key("dip", portfolio.symbols[j], portfolio.bar_dates[row], "exit", "sell", "stop")
    market = order_key("dip", portfolio.symbols[j], portfolio.bar_dates[row], "exit", "sell", "market")
    half = float(record["shares"]) / 2.0
    fills = [{"order_key": stop, "filled_quantity": half, "average_fill_price": 1.0},
             {"order_key": market, "filled_quantity": half, "average_fill_price": 3.0},
             *_bar_fills(base, portfolio, row)]
    _, corrected, _ = _dual(strategies, frame, dict(options, fill_corrections=fills))
    assert _digest(corrected) == _digest(base)


def test_an_order_that_was_never_sent_does_not_fill_on_a_reported_bar() -> None:
    """Finding 4, reachable: cycle k sends only x's entry (an exposure cap leaves no room for y);
    cycle k+1 reports it missed. Without the rule the model then fills y's entry, never sent."""
    index = pd.bdate_range("2024-01-02", periods=30)
    frame = _random_walk_frame(index, ["AAA", "BBB", "CCC"], seed=3)
    dates, symbols = frame.index.get_level_values(0), frame.index.get_level_values(1)
    frame["go"] = (dates == index[20]).astype(float)
    frame["rank"] = symbols.map({"AAA": 3.0, "BBB": 2.0, "CCC": 1.0}).astype(float)
    strategies = [
        AdvancedStrategy(name=name, side="long", entry_setup=setup, exit_rule="False", setup_score="rank",
                         qty_type="percent", quantity=0.25, max_positions=1, max_per_turn=1,
                         entry_time="next_open")
        for name, setup in (("x", "go > 0"), ("y", "go > 0 and rank < 3"))
    ]
    options = {"qty_round_step": 0, "allocator_mode": "fast", "selector_mode": "sequential",
               "working_orders_mode": "creation_time", "max_gross_exposure": 30_000.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cycle_k = emit_next_bar_orders(strategies, frame[dates <= index[20]].copy(), CAPITAL, options)
        sent = cycle_k.orders[cycle_k.orders["boundary"].isin(["open", "intraday"])]
        assert sent[["strategy", "symbol"]].values.tolist() == [["x", "AAA"]]
        reported = [{"order_key": key, "filled_quantity": 0.0, "average_fill_price": None}
                    for key in sent["order_key"]]
        data = frame[dates <= index[21]].copy()
        cycle_k1 = emit_next_bar_orders(strategies, data, CAPITAL, dict(options, fill_corrections=reported))
        unreported = emit_next_bar_orders(strategies, data, CAPITAL, options)
    assert cycle_k1.positions.empty
    assert unreported.positions["owner"].tolist() == ["x"]


def test_exit_beyond_the_model_without_a_price_is_refused() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "dip")
    key = order_key("dip", portfolio.symbols[int(record["symbol_idx"])],
                    portfolio.bar_dates[int(record["entry_date"]) + 1], "exit", "sell", "stop")
    with pytest.raises(ValueError, match="needs its fill price"):
        _simulate(strategies, frame, dict(options, fill_corrections=[
            {"order_key": key, "filled_quantity": 10.0, "average_fill_price": None}]))


# ---------------------------------------------------------------------------
# (b) seed
# ---------------------------------------------------------------------------


def _seed_inputs(build, fraction=0.6):
    """The plain run's book and equity at a mid-history bar, as seed inputs."""
    strategies, frame, options = build()
    snaps = []
    _, base, portfolio = _simulate(strategies, frame, dict(options, bar_core="off"))
    start, d = int(portfolio.start_idx), len(portfolio.bar_dates)
    row = start + int((d - start) * fraction)
    _simulate(strategies, frame, dict(options, bar_core="off"), snapshot_row=row + 1,
              snapshot_sink=snaps.append)
    bar = portfolio.bar_dates[row]
    seed = {"bar": bar, "positions": _book(snaps[0].payload["state"], portfolio),
            "account_value": float(base.equity_curves[row, 0])}
    return strategies, frame, options, base, portfolio, row, seed


@pytest.mark.parametrize("name", ["daily_turns_group_caps", "daily_lifecycle_fill_time",
                                  "hourly_first_observed_daily_clocks",
                                  "daily_weekly_clock_runtime_warnings"])
def test_seed_with_the_backtests_own_book_reproduces_it(name: str) -> None:
    case = _CASES[name]
    strategies, frame, options, base, _, _, seed = _seed_inputs(case.build)
    assert seed["positions"], "the seed bar should hold positions"
    _, seeded, _ = _dual(strategies, frame, dict(options, seed=seed), case.initial_capital)
    assert _digest(seeded) == _digest(base)


def test_seeded_session_equals_the_plain_session() -> None:
    case = _CASES["daily_lifecycle_fill_time"]
    strategies, frame, options, _, portfolio, row, seed = _seed_inputs(case.build, 0.5)
    dates = pd.DatetimeIndex(portfolio.bar_dates)

    def run(end, **inputs):
        data = frame[frame.index.get_level_values(0) <= end].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_module.run_backtest(strategies, data, case.initial_capital, dict(options, **inputs))

    session = StepSession(lambda end: run(end, seed=seed))
    for index in (row + 3, row + 4, row + 9):
        report = session.advance(dates[index])
        assert state_digest(result_items(session.result)) == state_digest(result_items(run(dates[index])))
    assert report.resumed_from is not None and report.resumed_from > row


def test_seed_creates_and_removes_positions_and_keeps_equity() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    row = 40
    bar = portfolio.bar_dates[row]
    di = [strategy.name for strategy in portfolio.strategies].index("dip")
    held_before = {(si, j) for si, j in zip(*np.nonzero(_state_before(strategies, frame, options, row + 1)))}
    assert held_before, "the model should hold positions at the seed bar"
    # A position the model does not hold, entered 2 bars before the seed bar.
    dj = next(j for j in range(len(portfolio.symbols)) if (di, j) not in held_before)
    symbol = portfolio.symbols[dj]
    entry_row = row - 2
    price = float(frame.xs(portfolio.bar_dates[entry_row], level=0).loc[symbol, "O"])
    seed = {"bar": bar, "positions": [{"owner_key": "dip", "symbol": symbol, "quantity": 7.0,
                                       "entry_ts": portfolio.bar_dates[entry_row], "entry_price": price}]}
    holding = {int(r["exit_date"]) - int(r["entry_date"]) for r in base.trades[di] if r["exit_kind"] == "market"}
    assert len(holding) == 1
    _, seeded, _ = _dual(strategies, frame, dict(options, seed=seed))
    # Equity is kept at the seed bar; no trade is recorded for the replaced book.
    assert float(seeded.equity_curves[row, 0]) == pytest.approx(float(base.equity_curves[row, 0]), abs=1e-6)
    exits_at_seed = [r for records in seeded.trades for r in records if int(r["exit_date"]) == row]
    assert exits_at_seed == [r for records in base.trades for r in records if int(r["exit_date"]) == row]
    # The seeded position exits by its own rule: BarsHeld >= 3 counted from its entry bar.
    seeded_trades = [r for r in seeded.trades[di] if int(r["symbol_idx"]) == dj and int(r["entry_date"]) == entry_row]
    assert len(seeded_trades) == 1
    trade = seeded_trades[0]
    assert float(trade["shares"]) == 7.0 and float(trade["entry_price"]) == price
    assert int(trade["exit_date"]) - entry_row == holding.pop()
    # Every model position the seed left out is gone, without a trade.
    for si, j in held_before:
        assert not any(int(r["symbol_idx"]) == j and int(r["exit_date"]) > row
                       and int(r["entry_date"]) <= row for r in seeded.trades[si])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_seed_position_with_a_broker_timestamp_uses_the_bar_calendar_date(bar_core) -> None:
    """A held position's entry time from the broker is tz-aware; the daily bars are naive dates.
    The entry maps to its New York session date, exactly as the naive bar label would."""
    strategies, frame, options = _small_book()
    _, _, portfolio = _simulate(strategies, frame, options)
    row, entry_row = 40, 38
    symbol = portfolio.symbols[0]
    price = float(frame.xs(portfolio.bar_dates[entry_row], level=0).loc[symbol, "O"])
    session = pd.Timestamp(portfolio.bar_dates[entry_row])
    # 09:31 New York on the entry session, as a UTC broker timestamp (14:31 or 13:31 UTC).
    broker_ts = (session + pd.Timedelta(hours=9, minutes=31)).tz_localize("America/New_York").tz_convert("UTC")

    def seeded(entry_ts):
        seed = {"bar": portfolio.bar_dates[row], "positions": [
            {"owner_key": "dip", "symbol": symbol, "quantity": 7.0, "entry_ts": entry_ts, "entry_price": price}]}
        return _simulate(strategies, frame, dict(options, seed=seed, bar_core=bar_core))[1]

    aware, naive = seeded(broker_ts.isoformat()), seeded(session)
    assert _digest(aware) == _digest(naive)
    di = [strategy.name for strategy in portfolio.strategies].index("dip")
    assert any(int(r["entry_date"]) == entry_row and int(r["symbol_idx"]) == 0 for r in aware.trades[di])


def _state_before(strategies, frame, options, row):
    snaps = []
    _simulate(strategies, frame, dict(options, bar_core="off"), snapshot_row=row, snapshot_sink=snaps.append)
    return snaps[0].payload["state"]["active"]


def test_seed_rebuilds_marks_like_the_engine() -> None:
    """A seeded position that differs only by quantity is rebuilt; its trailing marks and
    bars held equal the model's own, so it exits on the same bar."""
    case = _CASES["daily_lifecycle_fill_time"]
    strategies, frame, options, base, portfolio, row, seed = _seed_inputs(case.build)
    positions = [dict(position) for position in seed["positions"]]
    positions[0]["quantity"] *= 0.5
    _, seeded, _ = _dual(strategies, frame, dict(options, seed=dict(seed, positions=positions)),
                         case.initial_capital)
    si = [s.name for s in portfolio.strategies].index(positions[0]["owner_key"])
    j = portfolio.symbols.index(positions[0]["symbol"])
    entry = int(pd.DatetimeIndex(portfolio.bar_dates).get_loc(positions[0]["entry_ts"]))

    def exit_of(state):
        return [(int(r["exit_date"]), r["exit_kind"]) for r in state.trades[si]
                if int(r["symbol_idx"]) == j and int(r["entry_date"]) == entry]

    assert exit_of(seeded) == exit_of(base)


# ---------------------------------------------------------------------------
# Account value
# ---------------------------------------------------------------------------


def test_account_value_splits_over_start_percent_sleeves() -> None:
    strategies, frame, options = _small_book()
    strategies = [
        dataclasses.replace(strategies[0], allocation=0.3, qty_type="percent", quantity=0.05),
        dataclasses.replace(strategies[1], allocation=0.7, qty_type="percent", quantity=0.05),
    ]
    _, base, portfolio = _simulate(strategies, frame, options)
    row = 40
    target = 1.25 * float(base.equity_curves[row, 0])
    _, scaled, _ = _dual(strategies, frame,
                         dict(options, account_value={portfolio.bar_dates[row]: target}))
    assert float(scaled.equity_curves[row, 0]) == pytest.approx(target, rel=1e-12)
    before = base.equity_curves[row, 1:]
    after = scaled.equity_curves[row, 1:]
    delta = target - float(base.equity_curves[row, 0])
    np.testing.assert_allclose(after - before, delta * before / before.sum(), rtol=1e-12)
    np.testing.assert_array_equal(base.equity_curves[:row], scaled.equity_curves[:row])
    # The next entries size from the new sleeve equity (Percent of the strategy's equity).
    for si in range(2):
        first_base = min((r for r in base.trades[si] if int(r["entry_date"]) > row),
                         key=lambda r: (int(r["entry_date"]), int(r["symbol_idx"])))
        first_scaled = [r for r in scaled.trades[si] if int(r["entry_date"]) == int(first_base["entry_date"])
                        and int(r["symbol_idx"]) == int(first_base["symbol_idx"])]
        assert float(first_scaled[0]["shares"]) > float(first_base["shares"])


def test_own_account_value_changes_nothing() -> None:
    strategies, frame, options = _small_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    values = {portfolio.bar_dates[row]: float(base.equity_curves[row, 0]) for row in (20, 40, 60)}
    _, same, _ = _dual(strategies, frame, dict(options, account_value=values))
    assert _digest(same) == _digest(base)


# ---------------------------------------------------------------------------
# (a) invariant 4: Orders runs in a session, with the model's own account value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("split_on_stale_bar", [False, True])
def test_step_session_stale_tail_keeps_book_and_last_finite_mark(bar_core, split_on_stale_bar):
    """E5 (094ea761) must not treat declared live feed gaps as historical endings."""
    dates = pd.bdate_range("2024-01-02", periods=11)
    rows = [(day, symbol) for row, day in enumerate(dates)
            for symbol in ("HELD", "CTRL") if symbol != "HELD" or row < 8 or row == 10]
    frame = pd.DataFrame(100.0, index=pd.MultiIndex.from_tuples(rows, names=["date", "symbol"]),
                         columns=list("OHLC"))
    frame["V"] = 1000.0
    frame.loc[(dates[7], "HELD"), list("OHLC")] = 107.0
    frame.loc[(dates[10], "HELD"), list("OHLC")] = 55.0 if split_on_stale_bar else 110.0
    frame = frame.sort_index()
    strategy = AdvancedStrategy(name="held", side="long", symbols=["HELD"],
        entry_setup="BarNum == 1", entry_time="this_close", exit_rule="False",
        qty_type="shares", quantity=1)
    options = {"bar_core": bar_core, "qty_round_step": 0, "accounting_audit": True}
    stale = {}

    def run(end):
        data = frame[frame.index.get_level_values(0) <= end].copy()
        run_options = dict(options, stale_symbols=stale)
        if split_on_stale_bar:
            splits = np.ones((len(data.index.get_level_values(0).unique()), 2))
            if end >= dates[8]:
                splits[8, 1] = 2.0  # sorted panel columns: CTRL, HELD
            run_options["split_matrix"] = splits
        return emit_next_bar_orders([strategy], data, 10000, run_options)

    session = StepSession(run)
    session.advance(dates[7])
    assert session.result.positions[["symbol", "quantity"]].values.tolist() == [["HELD", 1.0]]
    for row in (8, 9):
        stale[dates[row]] = ["HELD"]
        report = session.advance(dates[row])
        if not split_on_stale_bar:  # a changed split_matrix option deliberately forces a full replay
            assert report.resumed_from is not None, report
        orders = session.result
        assert orders.positions[["symbol", "quantity"]].values.tolist() == [["HELD", 2.0 if split_on_stale_bar else 1.0]]
        assert "HELD" in orders.without_bar["symbol"].tolist()
        assert orders.orders.empty
        for item in result_items(orders.result):
            assert item["trades"] == []
            assert item["symbol_data_endings"] == []
            assert item["equity_curve"][-1] == pytest.approx(10007.0)
            assert not any(event.get("handler") == "symbol_data_end"
                           for event in item.get("warning_events", []))
        assert state_digest(result_items(orders.result)) == state_digest(result_items(run(dates[row]).result))
    session.advance(dates[10])
    assert session.result.without_bar.empty
    assert session.result.positions["quantity"].tolist() == [2.0 if split_on_stale_bar else 1.0]
    for item in result_items(session.result.result):
        assert item["trades"] == []
        assert item["equity_curve"][-1] == pytest.approx(10010.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_daily_clock_step_stale_tail_does_not_settle_the_completed_day(bar_core):
    """E5 (094ea761): declared stale bars also suppress native Daily source settlement."""
    dates = pd.date_range("2025-01-06 01:00", periods=72, freq="h")
    rows = [(day, symbol) for row, day in enumerate(dates)
            for symbol in ("HELD", "CTRL") if symbol != "HELD" or row < 24]
    frame = pd.DataFrame(100.0, index=pd.MultiIndex.from_tuples(rows, names=["date", "symbol"]),
                         columns=list("OHLC"))
    frame["V"] = 1000.0
    frame = frame.sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end", session="full")
    strategy = AdvancedStrategy(name="daily", side="long", symbols=["HELD"],
        decision_timeframe="1d", entry_setup="C > 0", entry_time="this_close",
        exit_rule="False", qty_type="shares", quantity=1)
    options = {"bar_core": bar_core, "timeframe": "1h", "market": "crypto", "bar_label": "end",
               "rt_source_lifecycle": True, "qty_round_step": 0, "accounting_audit": True,
               "allocator_mode": "realtest", "selector_mode": "realtest"}

    def run(end):
        data = frame[frame.index.get_level_values(0) <= end].copy()
        stale = {date: ["HELD"] for date in dates[24:] if date <= end}
        return emit_next_bar_orders([strategy], data, 10000, dict(options, stale_symbols=stale))

    session = StepSession(run)
    session.advance(dates[23])
    assert session.result.positions[["symbol", "quantity"]].values.tolist() == [["HELD", 1.0]]
    for row in (47, 71):
        report = session.advance(dates[row])
        if row == 71:
            assert report.resumed_from is not None, report
        orders = session.result
        assert orders.positions[["symbol", "quantity"]].values.tolist() == [["HELD", 1.0]]
        assert "HELD" in orders.without_bar["symbol"].tolist()
        for item in result_items(orders.result):
            assert item["trades"] == []
            assert item["symbol_data_endings"] == []
            assert item["equity_curve"][-1] == pytest.approx(10000.0)
        assert state_digest(result_items(orders.result)) == state_digest(result_items(run(dates[row]).result))


@pytest.mark.parametrize("name", ["daily_lifecycle_fill_time", "hourly_first_observed_daily_clocks"])
def test_orders_session_with_own_account_value_equals_plain_orders_runs(name: str) -> None:
    case = _CASES[name]
    _, frame, _ = case.build()
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    accounts: dict = {}

    def orders(end, **inputs):
        strategies, frame_, options = case.build()
        data = frame_[frame_.index.get_level_values(0) <= end].copy()
        captured = {}

        def wrapper(portfolio, **kwargs):
            captured["state"] = _REAL(portfolio, **kwargs)
            return captured["state"]

        run_module.run_simulation = wrapper
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = emit_next_bar_orders(strategies, data, case.initial_capital, dict(options, **inputs))
        finally:
            run_module.run_simulation = _REAL
        return result, captured["state"]

    def cycle(end):
        return orders(end, account_value=dict(accounts))[0]

    session = StepSession(cycle)
    base = int(len(dates) * 0.6)
    for index in range(base, base + 6):
        plain, state = orders(dates[index])
        session.advance(dates[index])
        live = session.result
        for field in ("orders", "positions", "targets"):
            pd.testing.assert_frame_equal(getattr(live, field), getattr(plain, field))
        # The next cycle reports the real account value at this bar: the model's own.
        accounts[dates[index]] = float(state.equity_curves[-2, 0])
    assert session.reports[-1].resumed_from is not None


@pytest.mark.parametrize("inputs", ["seed", "account_value"])
@pytest.mark.parametrize("name", ["daily_lifecycle_fill_time", "hourly_first_observed_daily_clocks"])
def test_resumed_orders_cycles_continue_on_the_core(name: str, inputs: str) -> None:
    """L2c: a resumed live cycle (an Orders run with step inputs) runs the bars from its
    snapshot to its first input on the core, and its orders and state equal the loop
    session's. A seed lies before every resume row, so each resumed cycle runs its bars on
    the core; a cycle's account value acts at the next cycle's resume row, so those cycles
    run on the loop from there."""
    case = _CASES[name]
    _, frame, _, _, _, _, seed = _seed_inputs(case.build, 0.5)
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    base = int(len(dates) * 0.6)
    runs = {}
    for core in ("off", "auto"):
        accounts: dict = {}
        states: list = []

        def cycle(end, core=core, accounts=accounts, states=states):
            strategies, frame_, options = case.build()
            data = frame_[frame_.index.get_level_values(0) <= end].copy()
            step = {"seed": seed} if inputs == "seed" else {"account_value": dict(accounts)}

            def wrapper(portfolio, **kwargs):
                states.append(_REAL(portfolio, **kwargs))
                return states[-1]

            run_module.run_simulation = wrapper
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return emit_next_bar_orders(strategies, data, case.initial_capital,
                                                dict(options, bar_core=core, **step))
            finally:
                run_module.run_simulation = _REAL

        session = StepSession(cycle)
        out = []
        for index in range(base, base + 18, 3):
            report = session.advance(dates[index])
            state = states[-1]
            out.append((session.result, _digest(state), report.resumed_from, state.core_path))
            accounts[dates[index]] = float(state.equity_curves[-2, 0])
        runs[core] = out
    for (loop_result, loop_digest, _, _), (core_result, core_digest, _, _) in zip(runs["off"], runs["auto"]):
        assert core_digest == loop_digest
        for field in ("orders", "positions", "targets"):
            pd.testing.assert_frame_equal(getattr(core_result, field), getattr(loop_result, field))
    paths = [(resumed, path) for _, _, resumed, path in runs["auto"][1:]]
    assert all(resumed is not None and path in ("core", None) for resumed, path in paths), paths
    if inputs == "seed":
        assert all(path == "core" for _, path in paths), paths


def test_session_resumes_while_older_inputs_are_unchanged() -> None:
    strategies, frame, options = _small_book()
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    inputs: dict = {"account_value": {}}

    def run(end):
        data = frame[frame.index.get_level_values(0) <= end].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_module.run_backtest(strategies, data, CAPITAL, dict(options, **inputs))

    session = StepSession(run)
    session.advance(dates[50])
    inputs["account_value"] = {dates[50]: 150_000.0}
    report = session.advance(dates[52])
    assert report.resumed_from is not None
    assert state_digest(result_items(session.result)) == state_digest(result_items(run(dates[52])))
    # An earlier input changes: the stored snapshot is after it, so the run starts over.
    inputs["account_value"] = {dates[30]: 90_000.0, dates[50]: 150_000.0}
    report = session.advance(dates[53])
    assert report.resumed_from is None and "step inputs" in report.fallback
    assert state_digest(result_items(session.result)) == state_digest(result_items(run(dates[53])))


# ---------------------------------------------------------------------------
# Targets for a flip through zero across owners, and the live types
# ---------------------------------------------------------------------------


def _flip_book():
    index = pd.bdate_range("2024-01-02", periods=40)
    frame = _random_walk_frame(index, ["XXX", "YYY"], seed=5)
    dates = frame.index.get_level_values(0)
    symbols = frame.index.get_level_values(1)
    frame["go_long"] = ((dates == index[5]) & (symbols == "XXX")).astype(float)
    frame["go_short"] = ((dates == index[30]) & (symbols == "XXX")).astype(float)
    strategies = [
        AdvancedStrategy(name="trend", side="long", entry_setup="go_long > 0", exit_rule="False",
                         qty_type="shares", quantity=10, max_positions=2, entry_time="next_open"),
        AdvancedStrategy(name="fade", side="short", entry_setup="go_short > 0", exit_rule="False",
                         qty_type="shares", quantity=30, max_positions=2, entry_time="next_open"),
    ]
    options = {"allocator_mode": "realtest", "selector_mode": "realtest", "qty_round_step": 0,
               "allow_opposite_same_sym": True}
    return strategies, frame[frame.index.get_level_values(0) <= index[30]].copy(), options


@pytest.mark.parametrize("broker_price", [None, 80.0])
def test_deferred_entry_adopts_once_with_seed_cash_and_lifecycle(broker_price) -> None:
    strategies, frame, options = _flip_book()
    strategies = strategies[:1]
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    original, good = dates[6], dates[8]
    frame = frame[frame.index.get_level_values(0) <= dates[12]].copy()
    frame = frame[~((frame.index.get_level_values(0) == original) &
                    (frame.index.get_level_values(1) == "XXX"))]
    options = dict(options, rt_source_lifecycle=True, liquidate_on_end=False)
    missed = {"order_key": order_key("trend", "XXX", original, "entry", "buy", "market"),
              "filled_quantity": 0., "average_fill_price": None}
    deferred = {"order_key": order_key("trend", "XXX", good, "entry", "buy", "market"),
                "filled_quantity": 10., "average_fill_price": broker_price,
                "client_order_id": "actual-entry" if broker_price is not None else "",
                "deferred_entry_ts": original}
    _, actual, portfolio = _dual(strategies, frame, dict(options, fill_corrections=(missed, deferred)))
    price = float(frame.loc[(good, "XXX"), "O"])
    seed = {"bar": good, "positions": [{"owner_key": "trend", "symbol": "XXX",
        "quantity": 10., "entry_ts": original, "entry_price": price}]}
    _, expected, _ = _simulate(strategies, frame, dict(options, fill_corrections=(missed,), seed=seed, bar_core="off"))
    for field in ("shares", "entry_bar_idx", "entry_fill_qty", "bars_held", "fill_price_exec",
                  "high_since_entry", "low_since_entry", "cash", "cash_strat", "equity_curves"):
        if getattr(expected, field) is None:
            assert getattr(actual, field) is None
        else:
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), equal_nan=True)
    symbol = portfolio.symbols.index("XXX")
    assert actual.shares[0, symbol] == 10.
    assert actual.fill_price_exec[0, symbol] == pytest.approx(price)
    assert actual.cash[0] == pytest.approx(CAPITAL - 10. * float(frame.loc[(good, "XXX"), "C"]))
    assert actual.equity_curves[-1, 0] == pytest.approx(CAPITAL + 10. * (
        float(frame.loc[(dates[12], "XXX"), "C"]) - float(frame.loc[(good, "XXX"), "C"])))


@pytest.mark.parametrize('source', ['real_fill', 'model_open', 'boundary'])
def test_seed_across_split_uses_booking_units_for_position_stop_and_marks(source):
    from tests.test_split_formula_units import _frame

    frame = _frame()
    dates = frame.index.get_level_values(0)
    frame.loc[(dates[2], 'AAA'), ['H', 'L', 'C']] = [110., 94., 102.]
    strategy = AdvancedStrategy(name='s', side='long', entry_setup='0', exit_rule='0',
                                exit_stop='FillPrice * 0.9', qty_type='shares', quantity=10)
    options = dict(corporate_action_policy='separate_actions', liquidate_on_end=False,
                   track_excursions=True, core='python', bar_core='off')
    if source == 'boundary':
        options['seed'] = dict(bar=dates[3], positions=[dict(owner_key='s', symbol='AAA',
            quantity=20., entry_ts=dates[2], entry_price=50.)])
    else:
        options['fill_corrections'] = [dict(order_key=order_key('s', 'AAA', dates[3], 'entry', 'buy', 'market'),
            filled_quantity=10., average_fill_price=100., deferred_at_fill_price=source == 'real_fill',
            deferred_entry_ts=dates[2])]
    _, state, _ = _simulate([strategy], frame, options)
    assert state.shares[0, 0] == state.entry_fill_qty[0, 0] == 20.
    assert state.fill_price_exec[0, 0] == 50.
    assert state.high_since_entry[0, 0] == (50.25 if source == 'real_fill' else 55.)
    assert state.low_since_entry[0, 0] == (49.75 if source == 'real_fill' else 47.)
    assert state.close_high_since_entry[0, 0] == 51.
    orders = emit_next_bar_orders([strategy], frame, CAPITAL, options).orders
    (stop,) = orders.loc[orders['action'] == 'exit', 'stop_price']
    assert stop == 45.


@pytest.mark.parametrize('source', ['real_fill', 'gap', 'next_open', 'this_close'])
def test_delayed_midbar_fill_skips_its_entry_range_and_native_entries_keep_theirs(source):
    dates = pd.date_range('2026-10-06 12:00', periods=4, freq='h')
    frame = pd.DataFrame(dict(O=100., H=103., L=98., C=100., V=10000.),
        index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    frame.loc[(dates[1], 'AAA'), ['H', 'L', 'C']] = [125., 60., 102.]
    setup = {'next_open': 'BarNum == 1', 'this_close': 'BarNum == 2'}.get(source, '0')
    strategy = AdvancedStrategy(name='s', side='long', entry_setup=setup, exit_rule='0',
                                entry_time='next_open' if source in ('real_fill', 'gap') else source,
                                qty_type='shares', quantity=10)
    options = dict(track_excursions=True, liquidate_on_end=False, core='python', bar_core='off',
                   selector_mode='realtest', allocator_mode='realtest')
    if source in ('real_fill', 'gap'):
        options['fill_corrections'] = [dict(order_key=order_key('s', 'AAA', dates[2], 'entry', 'buy', 'market'),
            filled_quantity=10., average_fill_price=100., deferred_at_fill_price=True,
            deferred_entry_ts=dates[1] + pd.Timedelta(minutes=30), deferred_in_gap=source == 'gap')]
    _, state, _ = _simulate([strategy], frame, options)
    assert state.entry_bar_idx[0, 0] == 1
    assert state.low_since_entry[0, 0] == (60. if source == 'next_open' else 98.)
    assert state.high_since_entry[0, 0] == (125. if source == 'next_open' else 103.)
    assert state.close_high_since_entry[0, 0] == (100. if source == 'gap' else 102.)
    entry_price = 102. if source == 'this_close' else 100.
    assert state.trade_mae[0, 0] == pytest.approx(state.low_since_entry[0, 0] / entry_price - 1.)


def test_targets_keep_owners_through_a_cross_strategy_flip() -> None:
    strategies, frame, options = _flip_book()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orders = emit_next_bar_orders(strategies, frame, CAPITAL, options)
    targets = orders.targets.set_index(["symbol", "owner"])
    assert targets.loc[("XXX", "trend"), ["held", "target"]].tolist() == [10.0, 10.0]
    assert targets.loc[("XXX", "fade"), ["held", "target"]].tolist() == [0.0, -30.0]
    assert set(targets.loc["XXX", "net_target"]) == {-20.0}
    entry = orders.orders.set_index("strategy").loc["fade"]
    assert entry["order_key"] == order_key("fade", "XXX", orders.timestamp, "entry", "sell", "market")
    assert orders.positions[["owner", "symbol", "quantity"]].values.tolist() == [["trend", "XXX", 10.0]]

    # The next cycle feeds the miss back (the shape of the live layer's OrderFill): no short.
    index = pd.bdate_range("2024-01-02", periods=40)
    full = _random_walk_frame(index, ["XXX", "YYY"], seed=5)
    full["go_long"] = frame["go_long"].reindex(full.index).fillna(0.0)
    full["go_short"] = frame["go_short"].reindex(full.index).fillna(0.0)
    data = full[full.index.get_level_values(0) <= orders.timestamp].copy()
    miss = {"client_order_id": "c1", "order_key": entry["order_key"], "filled_quantity": 0.0,
            "average_fill_price": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = emit_next_bar_orders(strategies, data, CAPITAL, dict(options, fill_corrections=(miss,)))
        filled = emit_next_bar_orders(strategies, data, CAPITAL, options)
    assert after.positions["owner"].tolist() == ["trend"]
    assert sorted(filled.positions["owner"].tolist()) == ["fade", "trend"]


# ---------------------------------------------------------------------------
# (d) loop = core for every input over the core's handoff families
# ---------------------------------------------------------------------------


def _family_builders():
    from tests.test_core_handoff import _BUILDERS

    return _BUILDERS


@pytest.mark.parametrize("seed", seeds(11, "STEP_INPUT_SEEDS"))
@pytest.mark.parametrize("builder", _family_builders(), ids=lambda item: item[0])
def test_all_inputs_loop_equals_core(builder, seed: int) -> None:
    strategies, frame, options, capital = builder[1](seed)
    original_symbols = tuple(sorted(set(frame.index.get_level_values("symbol"))))
    strategies = [
        dataclasses.replace(strategy, symbols=original_symbols)
        if strategy.symbols is None else strategy
        for strategy in strategies
    ]
    # Target planners manage the whole panel, independently of entry scopes.
    # Keep the auxiliary ticker flat without changing any original target.
    if any(strategy.position_mode == "target" for strategy in strategies):
        frame = frame.assign(e3_original_symbol=1.0)
        strategies = [
            dataclasses.replace(strategy, quantity_expr=(
                f"If(e3_original_symbol > 0, ({strategy.quantity_expr}), 0)"
            )) if strategy.position_mode == "target" else strategy
            for strategy in strategies
        ]
    # Give stale_symbols a real primary-panel symbol with an early source row,
    # absent at the handoff bar. Keep unrestricted strategies on the original
    # universe so the auxiliary ticker cannot generate candidates.
    stale_symbol = "E3_STALE"
    assert stale_symbol not in original_symbols
    options = dict(options)
    metadata = options.get("instrument_metadata_by_symbol")
    if metadata:
        template = next(iter(metadata.values()))
        options["instrument_metadata_by_symbol"] = {
            **metadata,
            stale_symbol: dict(template),
        }
    aux = frame.iloc[[0]].copy()
    if "e3_original_symbol" in aux.columns:
        aux["e3_original_symbol"] = 0.0
    aux.index = pd.MultiIndex.from_arrays(
        [[aux.index.get_level_values(0)[0]], [stale_symbol]],
        names=frame.index.names,
    )
    attrs = frame.attrs.copy()
    frame = pd.concat([frame, aux]).sort_index()
    frame.attrs = attrs
    _, base, portfolio = _simulate(strategies, frame, dict(options, bar_core="off"), capital)
    start, d = int(portfolio.start_idx), len(portfolio.bar_dates)
    row = start + (d - start) // 2
    if not start < row < d - 3:
        pytest.skip("too few bars")
    # Account adjustments require positive real-sleeve equity. An unallocated
    # cash reserve can keep Combined positive after the sleeves are insolvent.
    real = [si + 1 for si, strategy in enumerate(portfolio.strategies) if not strategy.is_tracker]
    sleeve_equity = np.sum(base.equity_curves[:, real], axis=1)
    if sleeve_equity[row] <= 0.0 or sleeve_equity[row + 1] <= 0.0:
        eligible = [t for t in range(start + 1, d - 3)
                    if sleeve_equity[t] > 0.0 and sleeve_equity[t + 1] > 0.0]
        assert eligible, "no valid row for the account adjustment fixture"
        row = min(eligible, key=lambda t: abs(t - row))
    snaps = []
    _simulate(strategies, frame, dict(options, bar_core="off"), capital, snapshot_row=row + 1,
              snapshot_sink=snaps.append)
    positions = _book(snaps[0].payload["state"], portfolio)
    if positions:  # one position rebuilt at half size, one removed
        positions[0] = dict(positions[0], quantity=positions[0]["quantity"] / 2)
        positions = positions[:-1] if len(positions) > 1 else positions
    fills = []
    for si, records in enumerate(base.trades):
        strategy = portfolio.strategies[si]
        if strategy.is_tracker or strategy.position_mode == "target":
            continue
        later = [r for r in records if row < int(r["entry_date"]) < d - 1]
        if later:
            fills.append({"order_key": _entry_key(portfolio, si, later[0]), "filled_quantity": 0.0,
                          "average_fill_price": None})
    equity = float(base.equity_curves[row + 1, 0])
    inputs = {
        "seed": {"bar": portfolio.bar_dates[row], "positions": positions},
        "account_value": {portfolio.bar_dates[row + 1]: 1.05 * equity} if equity > 0.0 else {},
        "fill_corrections": fills,
    }
    stale_bar = portfolio.bar_dates[row + 1]
    inputs["stale_symbols"] = {stale_bar: [stale_symbol]}
    try:
        _, cored, _ = _dual(strategies, frame, dict(options, **inputs), capital)
    except ValueError as exc:
        if not ("not supported" in str(exc) or "splits between" in str(exc) or "no close" in str(exc)):
            raise
        # A refused seed (Daily-only symbols): the other inputs still run.
        del inputs["seed"]
        _, cored, _ = _dual(strategies, frame, dict(options, **inputs), capital)
    # 8b A: a scope-account EntrySetup runs on the loop (_dual still compares it with the loop run)
    assert cored.core_path == "core" or is_a_loop_path(cored.core_path)


@pytest.mark.parametrize("seed", seeds(2, "STEP_INPUT_SEEDS"))
@pytest.mark.parametrize("builder", [item for item in _family_builders() if not item[0].startswith("coarse")],
                         ids=lambda item: item[0])
def test_seed_rebuild_equals_the_engines_own_marks(builder, seed: int) -> None:
    """For every held account-owner position, the seed rebuild from its entry bar and price
    gives the bars held, trailing marks and excursions the bar loop carries (coarse symbols
    are refused). Trackers are analytical positions, not seedable account owners."""
    strategies, frame, options, capital = builder[1](seed)
    captured: dict = {}
    snaps: list = []
    committed_entries: set[tuple[int, int, int]] = set()
    entry_bar_ranges: set[tuple[int, int, int]] = set()

    def nested_codes(code: CodeType):
        yield code
        for value in code.co_consts:
            if isinstance(value, CodeType):
                yield from nested_codes(value)

    simulation_code_ids = {
        id(code) for code in nested_codes(_REAL.__code__)
        if code.co_name in {"_check_and_commit_fill", "_update_trailing_watermarks_for_bar"}
    }

    def capture_entry_phase(frame, event, value):
        code = frame.f_code
        if event not in ("call", "return") or id(code) not in simulation_code_ids:
            return
        locals_ = frame.f_locals
        if code.co_name == "_check_and_commit_fill" and event == "return":
            result = value
            if isinstance(result, tuple) and result and bool(result[0]):
                entry_key = (
                    int(locals_["si_"]), int(locals_["j_"]), int(locals_["t"])
                )
                entry_bar_ranges.discard(entry_key)
                committed_entries.add(entry_key)
        elif code.co_name == "_update_trailing_watermarks_for_bar" and event == "call":
            if locals_.get("close_only_", False):
                return  # close observations do not imply inclusion of the entry's H/L range
            state_ = locals_.get("state")
            if state_ is None:
                return
            current_bar = frame.f_back.f_locals.get("t") if frame.f_back else None
            strategy_rows = locals_.get("strategy_rows_")
            skip_cells = locals_.get("skip_cells_")
            for si_, j_, entry_bar in committed_entries:
                if current_bar != entry_bar:
                    continue
                if not state_.active[si_, j_] or int(state_.entry_bar_idx[si_, j_]) != entry_bar:
                    continue
                if strategy_rows is not None and not strategy_rows[si_]:
                    continue
                if skip_cells is not None and skip_cells[si_, j_]:
                    continue
                entry_bar_ranges.add((si_, j_, entry_bar))

    def begin_entry_phase_capture(locals_: dict) -> None:
        captured.update(locals_)
        sys.setprofile(capture_entry_phase)

    def wrapper(portfolio, **kwargs):
        d, start = len(portfolio.bar_dates), int(portfolio.start_idx)
        options_ = dict(kwargs.pop("options") or {}, _setup_locals_sink=begin_entry_phase_capture)
        try:
            return _REAL(
                portfolio,
                options=options_,
                snapshot_row=start + (2 * (d - start)) // 3,
                snapshot_sink=snaps.append,
                **kwargs,
            )
        finally:
            sys.setprofile(previous_profile)

    run_module.run_simulation = wrapper
    previous_profile = sys.getprofile()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_module.run_backtest(strategies, frame, capital, dict(options, bar_core="off"))
    finally:
        sys.setprofile(previous_profile)
        run_module.run_simulation = _REAL
    portfolio, marks = captured["portfolio"], captured["_seed_marks"]
    state, row = snaps[0].payload["state"], snaps[0].row

    def extremes(j, entry, first, price):
        """H/L keep their fill anchor/range timing; C includes all completed entry-onward closes."""
        high = low = price
        for r in range(first, row):
            h, l = (float(captured[name][r, j]) for name in ("h", "l"))
            high = max(high, h) if np.isfinite(h) else high
            low = min(low, l) if np.isfinite(l) else low
        closes = np.asarray(captured["c"][entry:row, j], dtype=float)
        closes = closes[np.isfinite(closes)]
        close_high = float(np.max(closes)) if len(closes) else np.nan
        close_low = float(np.min(closes)) if len(closes) else np.nan
        return [high, low, close_high, close_low]

    checked = 0
    held_entries_including_entry_bar = 0
    held_entries_excluding_entry_bar = 0
    for si, j in zip(*np.nonzero(state["active"])):
        strategy = portfolio.strategies[si]
        if strategy.is_tracker or strategy.position_mode == "target" or (
            state["pyramid_level"] is not None and state["pyramid_level"][si, j] > 0
        ):
            continue  # not seeded; pyramids also blend their entry price
        entry = int(state["entry_bar_idx"][si, j])
        price = float(state["fill_price"][si, j])
        got = marks(int(si), int(j), entry, price, row - 1, str(snaps[0].payload["carry"]["entry_kind_open"][si, j]))
        want = [int(state["bars_held"][si, j])] + [
            float(state[name][si, j])
            for name in ("high_since_entry", "low_since_entry", "close_high_since_entry", "close_low_since_entry")
        ]
        assert got[0] == want[0], ("bars held", si, j)
        key = (int(si), int(j), entry)
        if key in entry_bar_ranges:
            held_entries_including_entry_bar += 1
        else:
            held_entries_excluding_entry_bar += 1
        expected = extremes(j, entry, entry if key in entry_bar_ranges else entry + 1, price)
        assert want[1:] == expected, ("entry-bar extrema", si, j, key in entry_bar_ranges)
        assert list(got[1:5]) == expected, ("seed-rebuilt extrema", si, j)
        if state["trade_mae"] is not None and price == float(state["fill_price_exec"][si, j]):
            assert got[5:] == (float(state["trade_mae"][si, j]), float(state["trade_mfe"][si, j]))
        checked += 1
    print(
        f"entry-extrema verified-held builder={builder[0]} seed={seed} checked={checked} "
        f"includes_entry_bar={held_entries_including_entry_bar} "
        f"excludes_entry_bar={held_entries_excluding_entry_bar} "
        f"committed_entries={len(committed_entries)}"
    )
    if not checked:
        pytest.skip("no position held at the snapshot")


@pytest.mark.parametrize("case", [case for case in CORPUS if case.name != "daily_extern_skip_pyramid_costs"],
                         ids=lambda case: case.name)
def test_orders_runs_on_the_core_equal_the_loop(case) -> None:
    """The core runs every bar before the synthetic Orders bar; orders and state match the loop."""
    strategies, frame, options = case.build()
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    data = frame[frame.index.get_level_values(0) <= dates[int(len(dates) * 0.6)]].copy()
    runs = {}
    for core in ("off", "auto"):
        captured = {}

        def wrapper(portfolio, **kwargs):
            captured["state"] = _REAL(portfolio, **kwargs)
            return captured["state"]

        run_module.run_simulation = wrapper
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                orders = emit_next_bar_orders(strategies, data, case.initial_capital, dict(options, bar_core=core))
        finally:
            run_module.run_simulation = _REAL
        runs[core] = (captured["state"], orders)
    (looped, loop_orders), (cored, core_orders) = runs["off"], runs["auto"]
    assert cored.core_path == "core"
    assert _digest(cored) == _digest(looped)
    for field in ("orders", "positions", "targets"):
        pd.testing.assert_frame_equal(getattr(core_orders, field), getattr(loop_orders, field))
