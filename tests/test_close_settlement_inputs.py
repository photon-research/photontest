"""Stage 5 close inputs (engine.step_inputs; Stage 5 design v3 sections 2-3, S5.1).

``close_decision_bar`` (E1) lets a provisional live step see the close decisions of a
covered bar; ``close_settlements`` replaces named close-phase cells with proven fills
through the engine's own exit and entry mutation; ``missed_open_rows`` keeps open
market exits pending where no pre-open order was sent. These cases run the Python loop
(tests/test_rust_orders_missed_open.py and tests/test_rust_close_inputs.py compare them on the Rust core);
absent, nothing changes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.session import StepSession
from photontest.engine.state_digest import state_digest
from photontest.engine.step_inputs import order_key
from tests.engine_corpus import _random_walk_frame

CAPITAL = 100_000.0
OPTIONS = {"allocator_mode": "realtest", "selector_mode": "realtest", "qty_round_step": 0}
SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
INDEX = pd.bdate_range("2024-01-02", periods=30)
_REAL = run_module.run_simulation


def _frame(**cells) -> pd.DataFrame:
    """A random walk with signal columns: ``name=[(row, symbol), ...]`` sets name to 1 there."""
    frame = _random_walk_frame(INDEX, SYMBOLS, seed=5)
    dates, symbols = frame.index.get_level_values(0), frame.index.get_level_values(1)
    for column in ("go", "go2", "out"):
        frame[column] = 0.0
    for column, places in cells.items():
        for row, symbol in places:
            frame.loc[(dates == INDEX[row]) & (symbols == symbol), column] = 1.0
    return frame


def _tc(exit_time="this_close", exit_rule="BarsHeld >= 2", **updates):
    """ThisClose market entries on ``go`` (first bar of a run of signals only)."""
    values = dict(name="tc", side="long", entry_setup="go > 0 and go[1] == 0", entry_time="this_close",
                  exit_rule=exit_rule, exit_time=exit_time, qty_type="shares", quantity=100,
                  max_positions=10, max_per_turn=10, setup_score="1")
    values.update(updates)
    return AdvancedStrategy(**values)


def _hold():
    """NextOpen entries on ``go2``, ThisClose exits on ``out``."""
    return AdvancedStrategy(name="hold", side="long", entry_setup="go2 > 0", entry_time="next_open",
                            exit_rule="out > 0", exit_time="this_close", qty_type="shares", quantity=50,
                            max_positions=10, max_per_turn=10, setup_score="1")


def _run(strategies, frame, end, **inputs):
    """An Orders run on the data through bar ``end`` (a row of INDEX); returns (orders, state)."""
    data = frame[frame.index.get_level_values(0) <= INDEX[end]].copy()
    captured = {}

    def wrapper(portfolio, **kwargs):
        captured["state"] = _REAL(portfolio, **kwargs)
        return captured["state"]

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            orders = emit_next_bar_orders(strategies, data, CAPITAL, dict(OPTIONS, **inputs))
    finally:
        run_module.run_simulation = _REAL
    return orders, captured["state"]


def _digest(state) -> str:
    path, state.core_path = state.core_path, None
    try:
        return state_digest(state)
    finally:
        state.core_path = path


def _trades(state, names):
    return sorted((names[si], int(r["symbol_idx"]), int(r["entry_date"]), int(r["exit_date"]), float(r["shares"]),
                   float(r["entry_price"]), float(r["exit_price"]), float(r["commission"]),
                   float(r["entry_commission"]), r["exit_kind"])
                  for si, records in enumerate(state.trades) for r in records)


def _cover(row, owner="tc", symbol="DDD"):
    """Fill feedback that covers bar ``row``: a zero fill for an order that has no signal."""
    return [{"order_key": order_key(owner, symbol, INDEX[row], "entry", "buy", "market"),
             "filled_quantity": 0.0, "average_fill_price": None}]


def _leg(row, owner, symbol, action, settled, intended=None, side="long"):
    buying = (side == "long") == (action == "entry")
    return {"close_event": f"close-{INDEX[row].date()}", "owner": owner, "symbol": symbol, "action": action,
            "side": side, "settled": float(settled),
            "intended": float(settled if intended is None else intended),
            "order_key": order_key(owner, symbol, INDEX[row], action, "buy" if buying else "sell", "market")}


def _held(orders):
    return {(row.owner, row.symbol): (row.quantity, row.entry_ts) for row in orders.positions.itertuples()}


def _equity(state):
    return np.asarray(state.equity_curves[:, 0])


# ---------------------------------------------------------------------------
# E1: close_decision_bar
# ---------------------------------------------------------------------------


def test_e1_a_covered_decision_row_admits_this_close_entries_and_records_them() -> None:
    frame = _frame(go=[(20, "AAA"), (20, "BBB")])
    strategies = [_tc()]
    refused, _ = _run(strategies, frame, 20, fill_corrections=_cover(20))
    assert refused.positions.empty  # coverage refuses the unreported ThisClose entries (fill_correction)
    assert refused.close_decisions.empty
    decided, state = _run(strategies, frame, 20, fill_corrections=_cover(20), close_decision_bar=INDEX[20])
    assert _held(decided) == {("tc", "AAA"): (100.0, INDEX[20]), ("tc", "BBB"): (100.0, INDEX[20])}
    rows = decided.close_decisions
    assert rows[["owner", "symbol", "action", "side", "quantity"]].values.tolist() == [
        ["tc", "AAA", "entry", "long", 100.0], ["tc", "BBB", "entry", "long", 100.0]]
    assert rows["order_key"].tolist() == [order_key("tc", s, INDEX[20], "entry", "buy", "market")
                                          for s in ("AAA", "BBB")]
    closes = frame.xs(INDEX[20], level=0)["C"].astype(np.float32)  # the engine's price matrices
    assert rows["price"].tolist() == [float(closes["AAA"]), float(closes["BBB"])]
    assert (rows["bar"] == INDEX[20]).all()


def test_e1_records_valid_empty_and_exit_decisions_and_leaves_the_orders_frame() -> None:
    frame = _frame(go=[(18, "AAA"), (20, "BBB")], go2=[(16, "CCC"), (17, "DDD")], out=[(20, "DDD")])
    strategies = [_tc(exit_rule="BarsHeld >= 2"), _hold()]
    plain, plain_state = _run(strategies, frame, 20)
    decided, state = _run(strategies, frame, 20, close_decision_bar=INDEX[20])
    # without coverage the decision bar is native: the same book, orders and state
    pd.testing.assert_frame_equal(decided.orders, plain.orders)
    pd.testing.assert_frame_equal(decided.positions, plain.positions)
    assert _digest(state) == _digest(plain_state)
    rows = decided.close_decisions.set_index(["owner", "symbol", "action"])
    assert sorted(rows.index) == [("hold", "CCC", "exit"), ("hold", "DDD", "exit"),
                                  ("tc", "AAA", "exit"), ("tc", "BBB", "entry")]
    assert rows.loc[("hold", "CCC", "exit"), "quantity"] == 0.0  # valid-empty: held, no exit
    assert rows.loc[("hold", "CCC", "exit"), "held"] == 50.0
    assert rows.loc[("hold", "CCC", "exit"), "entry_ts"] == INDEX[17]
    assert rows.loc[("hold", "DDD", "exit"), "quantity"] == 50.0
    assert rows.loc[("tc", "AAA", "exit"), ["quantity", "held", "entry_ts"]].tolist() == [100.0, 100.0, INDEX[18]]
    # E1 adds no rows to the synthetic orders frame: covered, its orders equal the uncovered run's
    covered, _ = _run(strategies, frame, 20, fill_corrections=_cover(20, "hold"), close_decision_bar=INDEX[20])
    pd.testing.assert_frame_equal(covered.orders, plain.orders)


def test_e1_step_resumes_from_the_session_snapshot() -> None:
    frame = _frame(go=[(20, "AAA")], go2=[(15, "CCC")])
    strategies = [_tc(), _hold()]
    inputs: dict = {}

    def cycle(end):
        return _run(strategies, frame, end, **inputs)[0]

    session = StepSession(cycle)
    session.advance(19)
    inputs.update(fill_corrections=_cover(20), close_decision_bar=INDEX[20])
    report = session.advance(20)
    assert report.resumed_from is not None and report.fallback is None
    full = cycle(20)
    pd.testing.assert_frame_equal(session.result.close_decisions, full.close_decisions)
    pd.testing.assert_frame_equal(session.result.orders, full.orders)
    assert ("tc", "AAA", "entry") in set(map(tuple, full.close_decisions[["owner", "symbol", "action"]].values))


# ---------------------------------------------------------------------------
# close_settlements
# ---------------------------------------------------------------------------


def _identity_book():
    frame = _frame(go=[(18, "AAA"), (20, "BBB")], go2=[(16, "CCC"), (17, "DDD")], out=[(20, "DDD")])
    return [_tc(), _hold()], frame


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_settlement_equal_to_the_native_decisions_changes_nothing(bar_core) -> None:
    strategies, frame = _identity_book()
    plain, plain_state = _run(strategies, frame, 23, bar_core=bar_core)
    decided, _ = _run(strategies, frame, 23, close_decision_bar=INDEX[20], bar_core=bar_core)
    legs = [_leg(20, row.owner, row.symbol, row.action, row.quantity) for row in decided.close_decisions.itertuples()]
    assert len(legs) == 4
    settled, state = _run(strategies, frame, 23, close_settlements={INDEX[20]: legs}, bar_core=bar_core)
    assert _digest(state) == _digest(plain_state)
    assert _trades(state, ["tc", "hold"]) == _trades(plain_state, ["tc", "hold"])
    assert np.array_equal(_equity(state), _equity(plain_state))
    for name in ("orders", "positions", "targets", "without_bar"):
        pd.testing.assert_frame_equal(getattr(settled, name), getattr(plain, name))
    assert [leg["status"] for leg in settled.basis["close_settlements"]] == ["applied"] * 4
    assert "close_settlements" not in plain.basis


def test_thisclose_release_keeps_the_settled_orders_slot() -> None:
    frame = _frame(go=[(20, "AAA"), (20, "BBB")], go2=[(19, "DDD")])
    frame["rank"] = (frame.index.get_level_values("symbol") == "AAA").astype(float)
    strategies = [
        _tc(max_positions=1, setup_score="rank"),
        AdvancedStrategy(name="miss", side="long", entry_setup="go2 > 0", entry_time="next_open",
                         entry_limit="1", exit_rule="0", qty_type="shares", quantity=1),
    ]
    settled, _ = _run(strategies, frame, 21, bar_core="off", close_settlements={
        INDEX[20]: [_leg(20, "tc", "AAA", "entry", 100)],
    })
    assert [leg["status"] for leg in settled.basis["close_settlements"]] == ["applied"]
    assert _held(settled) == {("tc", "AAA"): (100.0, INDEX[20])}


def test_a_partial_exit_settlement_keeps_the_rest_with_its_history() -> None:
    frame = _frame(go=[(18, "AAA")])
    strategy = _tc(exit_rule="BarsHeld == 2")  # exits at 20 only
    plain, plain_state = _run([strategy], frame, 20)
    kept, kept_state = _run([_tc(exit_rule="False")], frame, 20)  # control: no exit at all
    settled, state = _run([strategy], frame, 20,
                          close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "exit", 7, 100)]})
    assert plain.positions.empty
    assert _held(settled) == {("tc", "AAA"): (93.0, INDEX[18])}  # exactly: 7/100 * 100 is not 7
    assert settled.positions["entry_price"].tolist() == kept.positions["entry_price"].tolist()
    j = SYMBOLS.index("AAA")
    for name in ("bars_held", "entry_bar_idx", "high_since_entry", "low_since_entry", "fill_price_exec"):
        assert getattr(state, name)[0, j] == getattr(kept_state, name)[0, j], name
    (record,) = state.trades[0]
    assert (record["shares"], record["exit_date"], record["partial"]) == (7.0, 20, True)
    assert record["raw_exit_price"] == float(np.float32(frame.xs(INDEX[20], level=0)["C"]["AAA"]))


def test_a_zero_exit_settlement_keeps_the_position_and_its_slot() -> None:
    frame = _frame(go=[(18, "AAA"), (21, "BBB")])
    strategy = _tc(max_positions=1, exit_rule="BarsHeld == 2")
    native, _ = _run([strategy], frame, 22)
    assert set(_held(native)) == {("tc", "BBB")}  # the freed slot admits BBB at 21
    settled, _ = _run([strategy], frame, 22, close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "exit", 0, 100)]})
    assert _held(settled) == {("tc", "AAA"): (100.0, INDEX[18])}


def test_a_named_valid_empty_cell_suppresses_a_final_only_exit_and_unnamed_exits_stay_native() -> None:
    strategies, frame = _identity_book()
    settled, _ = _run(strategies, frame, 20, close_settlements={INDEX[20]: [_leg(20, "hold", "DDD", "exit", 0, 0)]})
    held = _held(settled)
    assert held[("hold", "DDD")] == (50.0, INDEX[18])  # its final-bar exit is not taken
    assert ("tc", "AAA") not in held  # the unnamed close exit of AAA is native
    other, _ = _run(strategies, frame, 20, close_settlements={INDEX[20]: [_leg(20, "hold", "CCC", "exit", 0, 0)]})
    assert ("hold", "DDD") not in _held(other)  # unnamed: its final-only exit stays native


def test_a_named_entry_without_a_final_signal_enters_like_the_native_fill() -> None:
    options = {"fee_model": "commission", "commission_rate": 0.001}
    signalled = _frame(go=[(20, "BBB")])
    unsignalled = _frame()
    native, native_state = _run([_tc()], signalled, 22, **options)
    settled, state = _run([_tc()], unsignalled, 22, **options,
                          close_settlements={INDEX[20]: [_leg(20, "tc", "BBB", "entry", 100)]})
    assert _trades(state, ["tc"]) == _trades(native_state, ["tc"])
    assert _trades(state, ["tc"])[0][8] > 0.0  # the native entry commission
    assert np.array_equal(_equity(state), _equity(native_state))
    pd.testing.assert_frame_equal(settled.positions, native.positions)


def test_a_named_zero_entry_takes_no_native_close_entry() -> None:
    frame = _frame(go=[(20, "AAA"), (20, "BBB")])
    native, _ = _run([_tc()], frame, 20)
    assert set(_held(native)) == {("tc", "AAA"), ("tc", "BBB")}  # uncovered: both enter natively
    settled, _ = _run([_tc()], frame, 20, close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", 0, 100)]})
    assert set(_held(settled)) == {("tc", "BBB")}


def test_an_unnamed_final_only_entry_is_refused_by_coverage() -> None:
    frame = _frame(go=[(20, "AAA"), (20, "BBB")])
    settled, _ = _run([_tc()], frame, 20, fill_corrections=_cover(20),
                      close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", 100)]})
    assert set(_held(settled)) == {("tc", "AAA")}


def test_an_overnight_settled_entry_exits_exactly_its_settled_quantity_next_open() -> None:
    frame = _frame(go=[(20, "AAA")])
    strategy = _tc(exit_time="next_open", exit_rule="BarsHeld >= 1")
    settled, _ = _run([strategy], frame, 20, fill_corrections=_cover(20),
                      close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", 40, 100)]})
    exits = settled.orders[(settled.orders["action"] == "exit") & (settled.orders["boundary"] == "open")]
    assert exits[["strategy", "symbol", "order_type", "quantity"]].values.tolist() == [["tc", "AAA", "market", 40.0]]


@pytest.mark.parametrize("gate", ["max_positions", "zero_volume", "participation", "group_max_entries"])
def test_a_proven_entry_is_not_resized_by_capacity_volume_or_group_caps(gate) -> None:
    frame = _frame(go=[(20, "BBB")])
    options, strategy = {}, _tc(exit_rule="False")
    if gate == "max_positions":
        strategy = _tc(exit_rule="False", max_positions=1)  # AAA fills the one slot
    elif gate == "zero_volume":
        dates, symbols = frame.index.get_level_values(0), frame.index.get_level_values(1)
        frame.loc[(dates == INDEX[20]) & (symbols == "BBB"), "V"] = 0.0
        options = {"rt_skip_zero_volume_fills": True}
    elif gate == "participation":
        options = {"max_volume_participation": 0.0001}
    else:
        options = {"stats_groups": {"g": {"strategies": ["tc"], "max_entries": "0"}}}
    held = {INDEX[18]: [_leg(18, "tc", "AAA", "entry", 100)]}
    native, _ = _run([strategy], frame, 20, **options, close_settlements=held)
    assert _held(native).get(("tc", "BBB"), (0.0,))[0] < 100.0  # the gate refuses or cuts the native entry
    settled, _ = _run([strategy], frame, 20, **options,
                      close_settlements={**held, INDEX[20]: [_leg(20, "tc", "BBB", "entry", 100)]})
    assert _held(settled) == {("tc", "AAA"): (100.0, INDEX[18]), ("tc", "BBB"): (100.0, INDEX[20])}
    assert [leg["status"] for leg in settled.basis["close_settlements"]] == ["applied", "applied"]


def test_an_entry_on_an_occupied_slot_fails_and_leaves_the_cell_unchanged() -> None:
    frame = _frame(go=[(18, "AAA")])
    native, _ = _run([_tc()], frame, 20)
    assert native.positions.empty  # AAA exits natively at 20
    settled, _ = _run([_tc()], frame, 20, close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", 50)]})
    assert _held(settled) == {("tc", "AAA"): (100.0, INDEX[18])}  # no native close action either
    (report,) = settled.basis["close_settlements"]
    assert (report["status"], report["reason"], report["bar"]) == ("failed", "slot_occupied", INDEX[20])


def test_settlements_on_consecutive_rows_apply_in_row_order() -> None:
    frame = _frame()
    legs = {INDEX[21]: [_leg(21, "tc", "BBB", "exit", 100)], INDEX[20]: [_leg(20, "tc", "BBB", "entry", 100)]}
    settled, state = _run([_tc(exit_rule="False")], frame, 22, close_settlements=legs)
    assert settled.positions.empty
    (record,) = state.trades[0]
    assert (record["entry_date"], record["exit_date"], record["shares"]) == (20, 21, 100.0)
    assert [(leg["bar"], leg["status"]) for leg in settled.basis["close_settlements"]] == [
        (INDEX[20], "applied"), (INDEX[21], "applied")]


def test_malformed_legs_are_refused_and_unknown_cells_fail() -> None:
    frame = _frame()
    bad = dict(_leg(20, "tc", "AAA", "entry", 10), order_key=order_key("tc", "AAA", INDEX[21], "entry", "buy",
                                                                         "market"))
    with pytest.raises(ValueError, match="order key"):
        _run([_tc()], frame, 22, close_settlements={INDEX[20]: [bad]})
    with pytest.raises(ValueError, match="negative"):
        _run([_tc()], frame, 22, close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", -1)]})
    with pytest.raises(ValueError, match="twice"):
        _run([_tc()], frame, 22, close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", 1)],
                                                    str(INDEX[20].date()): [_leg(20, "tc", "BBB", "entry", 1)]})
    settled, _ = _run([_tc(), _hold()], frame, 22, close_settlements={INDEX[20]: [
        _leg(20, "nobody", "AAA", "entry", 10), _leg(20, "tc", "ZZZ", "entry", 10),
        _leg(20, "tc", "AAA", "exit", 10), _leg(20, "hold", "BBB", "entry", 10)]})
    assert [(leg["status"], leg["reason"]) for leg in settled.basis["close_settlements"]] == [
        ("failed", "unknown_owner"), ("failed", "unknown_symbol"), ("failed", "settled_above_held"),
        ("failed", "owner_without_this_close_entries")]
    assert settled.positions.empty


def test_broker_exit_fills_are_compared_without_the_settled_exit() -> None:
    """An unmodeled broker exit of 30 earlier on the bar and a settled close exit of 40 leave 30."""
    frame = _frame(go=[(18, "AAA")])
    price = float(frame.xs(INDEX[20], level=0)["L"]["AAA"])
    fills = [{"order_key": order_key("tc", "AAA", INDEX[20], "exit", "sell", "stop"), "filled_quantity": 30.0,
              "average_fill_price": price}]
    settled, state = _run([_tc(exit_rule="False")], frame, 20, fill_corrections=fills,
                          close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "exit", 40, 40)]})
    assert _held(settled) == {("tc", "AAA"): (30.0, INDEX[18])}
    assert sorted(record["shares"] for record in state.trades[0]) == [30.0, 40.0]


# ---------------------------------------------------------------------------
# missed_open_rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exit_family", ["rule", "limit"])
def test_a_missed_open_keeps_the_market_exit_pending_for_the_next_open(exit_family) -> None:
    frame = _frame(go=[(20, "AAA")])
    if exit_family == "rule":  # the rule holds at 21's open only, so only the pending exit can fill later
        strategy = _tc(exit_time="next_open", exit_rule="BarsHeld == 1")
    else:  # a NextOpen limit the decision close crosses at 20 only (a market order at the open)
        strategy = _tc(exit_rule="False", exit_limit="IF(BarsHeld == 1, C * 0.5, C * 100)",
                       exit_limit_time="next_open")
    settle = {INDEX[20]: [_leg(20, "tc", "AAA", "entry", 40, 100)]}
    inputs = dict(fill_corrections=_cover(20), close_settlements=settle)
    today, _ = _run([strategy], frame, 21, **inputs)
    assert today.positions.empty  # the model exits at 21's open
    missed, _ = _run([strategy], frame, 21, **inputs, missed_open_rows=[INDEX[21]])
    assert _held(missed) == {("tc", "AAA"): (40.0, INDEX[20])}
    exits = missed.orders[missed.orders["action"] == "exit"]
    assert exits[["symbol", "boundary", "order_type", "quantity"]].values.tolist() == [["AAA", "open", "market", 40.0]]
    assert exits["order_key"].tolist() == [order_key("tc", "AAA", INDEX[22], "exit", "sell", "market")]
    # through the next real open: the pending exit fills there, at 22's open
    _, state = _run([strategy], frame, 22, **inputs, missed_open_rows=[INDEX[21]])
    (record,) = state.trades[0]
    assert (record["exit_date"], record["shares"]) == (22, 40.0)
    assert record["raw_exit_price"] == float(np.float32(frame.xs(INDEX[22], level=0)["O"]["AAA"]))


# ---------------------------------------------------------------------------
# Absent options, the core handoff and the Rust refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["close_decision_bar", "close_settlements", "missed_open_rows"])
def test_inputs_on_the_last_real_row_leave_earlier_rows_on_the_core(name) -> None:
    strategies, frame = _identity_book()
    plain_stops = []
    _run(strategies, frame, 23, bar_core="auto",
         _phase_timing_checkpoint=lambda phase, **meta: plain_stops.append((phase, meta)))
    assert [meta["stop_bar"] for phase, meta in plain_stops if phase == "run_simulation_core"][-1] == 24
    value = {"close_decision_bar": INDEX[23], "missed_open_rows": [INDEX[23]],
             "close_settlements": {INDEX[23]: [_leg(23, "tc", "CCC", "entry", 10)]}}[name]
    stops = []
    looped, loop_state = _run(strategies, frame, 23, bar_core="off", **{name: value})
    cored, core_state = _run(strategies, frame, 23, bar_core="auto", **{name: value},
                             _phase_timing_checkpoint=lambda phase, **meta: stops.append((phase, meta)))
    core_runs = [meta for phase, meta in stops if phase == "run_simulation_core"]
    assert core_runs and all(meta["stop_bar"] <= 23 for meta in core_runs)
    assert core_runs[-1]["stop_bar"] == 23
    assert _digest(core_state) == _digest(loop_state)
    pd.testing.assert_frame_equal(cored.close_decisions, looped.close_decisions)


@pytest.mark.parametrize("name, value", [
    ("close_decision_bar", INDEX[20]),
    ("close_settlements", {INDEX[20]: [_leg(20, "tc", "AAA", "entry", 1)]}),
    ("missed_open_rows", [INDEX[20]]),
])
def test_an_ordinary_rust_backtest_refuses_the_close_inputs(name, value) -> None:
    """Outside Orders mode the live step inputs stay off the Rust core (Orders mode runs them:
    tests/test_rust_close_inputs.py, tests/test_rust_orders_missed_open.py)."""
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import _check_options

    with pytest.raises(RustUnsupported, match=name):
        _check_options({name: value})


def test_close_inputs_refuse_the_loop_features_they_cannot_see() -> None:
    frame = _frame(go=[(20, "AAA")])
    with warnings.catch_warnings(), pytest.raises(ValueError, match="close_settlements do not support: fill_latency"):
        warnings.simplefilter("ignore")
        run_module.run_backtest([_tc()], frame, CAPITAL, dict(
            OPTIONS, fill_latency_bars=1, close_settlements={INDEX[20]: [_leg(20, "tc", "AAA", "entry", 10)]}))
