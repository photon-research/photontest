"""WS3.2.c: FuturesMargin posting + non-silent liquidation-risk warning.

Default OFF => byte-identical. With futures_margin>0 and equity < maintenance, the engine emits a
structured WARN (never a silent no-op), but does NOT auto-liquidate (warn-only this slice).
"""
from __future__ import annotations

import warnings as _w

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


def _run(*, closes, futures_margin=0.0, maint=0.5, d=None, margin_key="futures_margin", extra=None, volumes=None, include_tracker=False, strategy_slippage=None, entry_bars=(0,)):
    # margin_key lets us drive both the snake-case and RT-cased ("FuturesMargin") spellings.
    closes = list(closes); d = d or len(closes)
    n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool); entry[list(entry_bars), 0] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}
    if volumes is not None:
        mats["V"] = np.asarray(volumes, dtype=np.float64).reshape(d, n)

    class _S:
        name = "s"; max_positions = 1; side = "long"; qty_type = "shares"; quantity = 10.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.slippage = strategy_slippage
    _S.slippage_mode = 'price'
    class _Tracker(_S):
        name = "tracker"
        quantity = 100.0
        is_tracker = True
    strategies = [_S(), _Tracker()] if include_tracker else [_S()]
    p = compile_portfolio(strategies, mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    # Capture warnings ROBUSTLY: wire a structured _warning_sink (so we see the payload even if a sink
    # is present) AND keep catch_warnings for the no-sink fallthrough path.
    sink_payloads = []
    opts = {"liquidate_on_end": True, "_warning_sink": sink_payloads.append}
    if futures_margin:
        opts[margin_key] = futures_margin
        opts["maintenance_margin_frac"] = maint
    if extra:
        opts.update(extra)
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        st = run_simulation(p, selector_mode="realtest", options=opts)
    msgs = " ".join(str(x.message) for x in caught) + " " + " ".join(
        str(pl.get("message", "")) + " " + str(pl.get("handler", "")) for pl in sink_payloads)
    return st, msgs


def test_off_is_byte_identical():
    flat = [100.0] * 6
    on, _ = _run(closes=flat, futures_margin=0.0)
    bare, _ = _run(closes=flat, futures_margin=0.0)
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)


def test_no_warning_when_solvent():
    _, msgs = _run(closes=[100.0] * 6, futures_margin=50.0, maint=0.5)
    assert "liquidation" not in msgs.lower()


def test_liquidation_warning_when_equity_below_maintenance():
    # 10 sh long @100, then price collapses to 5 => equity ~ cash(0)+10*5=50 << maintenance
    # (10 contracts * futures_margin 50 * maint 0.5 = 250). A warning must be emitted, not silent.
    _, msgs = _run(closes=[100.0, 100.0, 5.0, 5.0], futures_margin=50.0, maint=0.5)
    assert "liquidation" in msgs.lower() or "maintenance" in msgs.lower()


def test_warning_does_not_change_equity_curve():
    # warn-only: emitting the warning must not alter positions/equity vs futures_margin off
    crash = [100.0, 100.0, 5.0, 5.0]
    warned, _ = _run(closes=crash, futures_margin=50.0, maint=0.5)
    off, _ = _run(closes=crash, futures_margin=0.0)
    np.testing.assert_array_equal(warned.equity_curves, off.equity_curves)


def test_conservative_mode_records_reduction_proposal_without_mutating_positions():
    crash = [100.0, 100.0, 5.0, 5.0]
    proposed, _ = _run(
        closes=crash,
        futures_margin=50.0,
        maint=0.5,
        extra={"maintenance_action_mode": "propose_conservative", "liquidate_on_end": False},
    )
    warned, _ = _run(
        closes=crash,
        futures_margin=50.0,
        maint=0.5,
        extra={"liquidate_on_end": False},
    )

    np.testing.assert_array_equal(proposed.equity_curves, warned.equity_curves)
    np.testing.assert_array_equal(proposed.shares, warned.shares)
    assert proposed.maintenance_decisions
    breach = next(
        decision
        for decision in proposed.maintenance_decisions
        if decision.status != "satisfied"
    )
    assert breach.status == "actions_proposed"
    assert breach.proposed_actions[0].strategy_index == 0
    assert breach.proposed_actions[0].symbol_index == 0
    assert breach.proposed_actions[0].reduction_only is True


def test_unknown_maintenance_action_mode_fails_closed():
    with pytest.raises(ValueError, match="maintenance_action_mode"):
        _run(
            closes=[100.0] * 3,
            futures_margin=50.0,
            extra={"maintenance_action_mode": "liquidate_everything"},
        )
    with pytest.raises(ValueError, match="maintenance_action_mode"):
        validate_photon_options({"maintenance_action_mode": "liquidate_everything"})


def test_public_validator_preserves_explicit_proposal_mode():
    out = validate_photon_options(
        {"maintenance_action_mode": " Propose_Conservative "}
    )
    assert out["maintenance_action_mode"] == "propose_conservative"
    scheduled = validate_photon_options(
        {
            "maintenance_action_mode": " Schedule_Conservative ",
            "maintenance_max_attempts": 4,
        }
    )
    assert scheduled["maintenance_action_mode"] == "schedule_conservative"
    assert scheduled["maintenance_max_attempts"] == 4


def test_scheduled_maintenance_liquidation_uses_next_bar_exit_lifecycle():
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 5.0, 5.0],
        futures_margin=50.0,
        maint=0.5,
        extra={
            "maintenance_action_mode": "schedule_conservative",
            "liquidate_on_end": False,
        },
    )

    assert not state.active.any()
    assert state.maintenance_exit_pending is not None
    assert not state.maintenance_exit_pending.any()
    assert state.maintenance_terminal_status is None
    assert any(
        trade["exit_kind"] == "maintenance_liquidation"
        for trade in state.trades[0]
    )


def test_scheduled_maintenance_liquidation_has_bounded_unfilled_terminal_state():
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 5.0, 5.0, 5.0],
        volumes=[1.0] * 6,
        futures_margin=50.0,
        maint=0.5,
        extra={
            "maintenance_action_mode": "schedule_conservative",
            "maintenance_max_attempts": 2,
            "exit_volume_participation": 0.1,
            "liquidate_on_end": False,
        },
    )

    assert state.maintenance_terminal_status == "max_attempts_exhausted"
    assert state.maintenance_exit_attempts is not None
    assert int(state.maintenance_exit_attempts.max()) == 2
    maintenance_trades = [
        trade
        for trade in state.trades[0]
        if trade["exit_kind"] == "maintenance_liquidation"
    ]
    assert len(maintenance_trades) == 2
    assert sum(trade["shares"] for trade in maintenance_trades) == pytest.approx(0.2)


def test_successful_liquidation_resets_the_attempt_count_for_a_later_breach():
    # MM-3: after a filled liquidation the cell is flat; re-entering and breaching again must
    # liquidate again rather than exhaust at once on the old attempt count.
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 100.0, 100.0, 100.0, 5.0, 5.0, 5.0],
        futures_margin=50.0,
        maint=0.5,
        entry_bars=(0, 4),
        extra={
            "maintenance_action_mode": "schedule_conservative",
            "maintenance_max_attempts": 1,
            "liquidate_on_end": False,
        },
    )

    maintenance_trades = [
        trade for trade in state.trades[0] if trade["exit_kind"] == "maintenance_liquidation"
    ]
    assert len(maintenance_trades) == 2
    assert state.maintenance_terminal_status is None
    assert not state.active.any()


def test_maintenance_rechecks_breach_while_partial_liquidation_is_pending():
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 5.0, 5.0, 5.0],
        volumes=[1.0] * 6,
        futures_margin=50.0,
        maint=0.5,
        extra={
            "maintenance_action_mode": "schedule_conservative",
            "maintenance_max_attempts": 2,
            "exit_volume_participation": 0.1,
            "liquidate_on_end": False,
        },
    )
    breaches = [
        decision
        for decision in state.maintenance_decisions or []
        if decision.status != "satisfied"
    ]
    assert len(breaches) >= 2


def test_tracker_positions_do_not_count_as_maintenance_or_liquidation_relief():
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 5.0],
        futures_margin=50.0,
        maint=0.5,
        include_tracker=True,
        extra={
            "maintenance_action_mode": "propose_conservative",
            "liquidate_on_end": False,
        },
    )
    breach = next(
        decision
        for decision in state.maintenance_decisions or []
        if decision.status != "satisfied"
    )
    assert breach.requirement == pytest.approx(250.0)
    assert {action.strategy_index for action in breach.proposed_actions} == {0}


def test_final_bar_breach_records_end_of_data_queue_disposition():
    state, _ = _run(
        closes=[100.0, 100.0, 5.0],
        futures_margin=50.0,
        maint=0.5,
        extra={
            "maintenance_action_mode": "schedule_conservative",
            "liquidate_on_end": False,
        },
    )
    assert state.maintenance_terminal_status == "end_of_data_pending"
    assert state.maintenance_exit_pending is not None
    assert state.maintenance_exit_pending.any()
    assert state.active.any()


def test_rt_cased_FuturesMargin_normalizes_via_validate():
    # Codex finding: the RT-cased "FuturesMargin" must normalize to snake-case "futures_margin" in
    # validate_photon_options (the driver reads only snake-case). validate is the run_backtest path.
    out = validate_photon_options({"FuturesMargin": 50.0, "maintenance_margin_frac": 0.5})
    assert out["futures_margin"] == pytest.approx(50.0)
    # snake-case wins if both supplied
    out2 = validate_photon_options({"FuturesMargin": 99.0, "futures_margin": 50.0})
    assert out2["futures_margin"] == pytest.approx(50.0)


def test_rt_cased_FuturesMargin_warns_through_run_backtest():
    # End-to-end through the PUBLIC entry: FuturesMargin (cased) must trigger the breach warning,
    # proving the cased key is honored, not a silent no-op. run_backtest validates options.
    import pandas as pd

    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine.run import run_backtest

    # 4-bar single-symbol price crash: enter long bar 0 @100, collapse to 5 => equity << maintenance.
    crash = [100.0, 100.0, 5.0, 5.0]
    dates = pd.date_range("2021-01-01", periods=len(crash), freq="D")
    rows = [(dt, "AAA", c, c, c, c, 1_000_000.0) for dt, c in zip(dates, crash)]
    df = (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
          .set_index(["date", "symbol"]).sort_index())

    # Enter on bar 0 (C>0 always true here), never exit (warn-only path keeps the position open).
    strat = AdvancedStrategy(name="fm", side="long", entry_setup="O > 0", exit_rule="0",
                             max_positions=1, qty_type="shares", quantity=10.0)
    res = run_backtest(
        [strat], df, initial_capital=1000.0,
        options={
            "FuturesMargin": 50.0, "maintenance_margin_frac": 0.5,
            "liquidate_on_end": True, "use_prev_bar_for_entries": False,
        },
    )
    result = res[0] if isinstance(res, list) else res
    # The validated options must have normalized the cased key onto snake-case for the driver.
    assert validate_photon_options(
        {"FuturesMargin": 50.0, "maintenance_margin_frac": 0.5})["futures_margin"] == pytest.approx(50.0)
    # run_backtest routes engine runtime warnings through its own collector and surfaces them on the
    # PUBLIC result as engine_warning_details. The breach must appear there (cased key honored, not a
    # silent no-op), proving FuturesMargin reaches the driver's end-of-bar maintenance check.
    details = result.get("engine_warning_details", [])
    assert any(
        "liquidation" in str(p.get("message", "")).lower()
        or "maintenance" in str(p.get("message", "")).lower()
        for p in details
    ), f"expected a liquidation/maintenance breach payload through run_backtest; got {details!r}"


def test_maintenance_slippage_uses_fill_bar_barsheld_before_increment() -> None:
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 5.0, 5.0],
        futures_margin=50.0,
        maint=0.5,
        strategy_slippage='IF(IsExit, BarsHeld, 0)',
        extra={
            'maintenance_action_mode': 'schedule_conservative',
            'liquidate_on_end': False,
        },
    )
    trade = next(
        trade
        for trade in state.trades[0]
        if trade['exit_kind'] == 'maintenance_liquidation'
    )
    # Maintenance closes before the fill bar's live counter increment. The formula
    # must still observe fill_bar - entry_bar = 3, not a counter-derived value.
    assert trade['entry_date'] == 0
    assert trade['exit_date'] == 3
    assert trade['bars'] == 3
    assert trade['raw_exit_price'] == pytest.approx(5.0)
    assert trade['exit_price'] == pytest.approx(2.0)


def _run_book(closes, sizes, *, side="long", extra=None, futures_margin=50.0, maint=0.5, volumes=None):
    # one strategy per column, each holding sizes[k] contracts from bar 0
    C = np.asarray(closes, dtype=np.float64)
    d, n = C.shape
    entry = np.zeros((d, n), dtype=bool); entry[0, :] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}
    if volumes is not None:
        mats["V"] = np.asarray(volumes, dtype=np.float64)
    strategies = []
    for k, size in enumerate(sizes):
        class _S:
            max_positions = 1; qty_type = "shares"; entry_setup = "entry"; setup_score = "1"
            entry_limit = None; entry_stop = None; exit_rule = "0"
        _S.name = f"s{k}"; _S.side = side; _S.quantity = float(size); _S.symbols = [f"X{k}"]
        strategies.append(_S())
    p = compile_portfolio(strategies, mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1000.0, symbols=[f"X{k}" for k in range(n)])
    opts = {"liquidate_on_end": False, "futures_margin": futures_margin, "maintenance_margin_frac": maint,
            **(extra or {})}
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        return run_simulation(p, selector_mode="realtest", options=opts)


def test_maintenance_reductions_take_the_largest_relief_first():
    # MM-6: the engine estimates no liquidation cost, so the "relief per cost" ranking was a
    # no-op and reductions went in (strategy, symbol) order; now the largest relief goes first.
    state = _run_book([[100.0, 100.0], [100.0, 100.0], [70.0, 70.0]], [2, 6], futures_margin=200.0,
                      extra={"maintenance_action_mode": "propose_conservative"})
    breach = next(d for d in state.maintenance_decisions if d.status == "actions_proposed")
    assert [(a.strategy_index, a.symbol_index) for a in breach.proposed_actions][0] == (1, 1)


def test_unrestorable_breach_liquidates_every_position_and_does_not_latch():
    # MM-1: a short book whose equity goes negative cannot be restored by reductions; the
    # breach used to latch "unrestorable" (no liquidation, all new exposure blocked for the
    # rest of the run). Every position is now queued for liquidation at the next open.
    state = _run_book([[100.0], [100.0], [250.0], [250.0], [250.0]], [10], side="short",
                      extra={"maintenance_action_mode": "schedule_conservative"})
    assert any(d.status == "unrestorable" for d in state.maintenance_decisions)
    assert [t["exit_kind"] for t in state.trades[0]] == ["maintenance_liquidation"]
    assert not state.active.any()


def test_an_exhausted_cell_is_given_up_without_stopping_the_other_cells():
    # MM-2: X0 has almost no volume, so its liquidation fills 0.1 contract and exhausts the
    # single attempt. That used to set the account terminal status and stop the pass before
    # X1 was reached; X1 is now liquidated, and only X0 is given up.
    volumes = [[1.0, 1e6]] * 5
    state = _run_book([[100.0, 100.0], [100.0, 100.0], [5.0, 5.0], [5.0, 5.0], [5.0, 5.0]], [5, 5],
                      volumes=volumes,
                      extra={"maintenance_action_mode": "schedule_conservative",
                             "maintenance_max_attempts": 1, "exit_volume_participation": 0.1})
    assert [t["exit_kind"] for t in state.trades[1]] == ["maintenance_liquidation"]
    assert not state.active[1, 1]
    assert state.active[0, 0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_maintenance_liquidation_takes_the_open_slippage(bar_core) -> None:
    # MM-11: a maintenance liquidation is a market order at the open but took the generic
    # slippage_bps (its fill type matched no fill-type branch), not open_slip_bps.
    state, _ = _run(
        closes=[100.0, 100.0, 5.0, 5.0, 5.0],
        futures_margin=50.0,
        maint=0.5,
        extra={'maintenance_action_mode': 'schedule_conservative', 'liquidate_on_end': False,
               'open_slip_bps': 100.0, 'slippage_bps': 0.0, 'bar_core': bar_core},
    )
    trade = next(t for t in state.trades[0] if t['exit_kind'] == 'maintenance_liquidation')
    assert trade['raw_exit_price'] == pytest.approx(5.0)
    assert trade['exit_price'] == pytest.approx(5.0 * (1 - 0.01))


def _tracker_wipe_run(bar_core):
    C = np.array([100.0, 100.0, 5.0, 5.0, 5.0]).reshape(5, 1)
    entry = np.zeros((5, 1), dtype=bool); entry[0, 0] = True
    entry2 = np.zeros((5, 1), dtype=bool); entry2[2, 0] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((5, 1), dtype=bool), "entry": entry, "entry2": entry2}

    class _S:
        name = "s"; max_positions = 1; side = "long"; qty_type = "shares"; quantity = 10.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"

    class _Tracker(_S):
        name = "tracker"; entry_setup = "entry2"; is_tracker = True
    p = compile_portfolio([_S(), _Tracker()], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1000.0)
    opts = {"liquidate_on_end": False, "futures_margin": 50.0, "maintenance_margin_frac": 0.5,
            "maintenance_action_mode": "schedule_conservative", "fill_latency_bars": 1,
            "bar_core": bar_core}
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        return run_simulation(p, selector_mode="realtest", options=opts)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_maintenance_wipe_leaves_tracker_orders(bar_core) -> None:
    # MM-5: a scheduled maintenance reduction wiped every pending and latent entry,
    # trackers' included, so a tracker curve changed with the real book's margin.
    state = _tracker_wipe_run(bar_core)
    assert any(t["exit_kind"] == "maintenance_liquidation" for t in state.trades[0])
    assert bool(state.active[1, 0])  # the tracker's latent order from bar 2 filled


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_maintenance_is_not_checked_on_a_held_bad_close(bar_core) -> None:
    # MM-12: on a bar whose held close is missing (warn mode) the account equity falls
    # back to cash, so maintenance saw a spurious breach and queued a liquidation.
    closes = [100.0, 100.0, np.nan, 100.0, 100.0]
    state, _ = _run(closes=closes, futures_margin=50.0, maint=0.5,
                    extra={"maintenance_action_mode": "schedule_conservative", "liquidate_on_end": False,
                           "data_validation_mode": "warn", "bar_core": bar_core})
    assert not any(t["exit_kind"] == "maintenance_liquidation" for t in state.trades[0])
    assert all(d.status == "satisfied" for d in state.maintenance_decisions or [])


def _queued_ending_run(bar_core, *, append=False, lifecycle=False):
    # X0 breaches on bar 2 (close 5) and its data stops there; X1's affordable entry signals on bar 4.
    # append: X0 has one more bar on row 5, so rows 3-4 are a gap, not an ending.
    nan = np.nan
    C = np.asarray([[100.0, 100.0], [100.0, 100.0], [5.0, 100.0], [nan, 100.0], [nan, 100.0],
                    [5.0 if append else nan, 100.0]])
    entry = np.zeros(C.shape, dtype=bool)
    entry[0, 0] = True
    entry[4, 1] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones(C.shape, dtype=bool), "entry": entry}
    strategies = []
    for k in range(2):
        class _S:
            max_positions = 1; qty_type = "shares"; entry_setup = "entry"; setup_score = "1"
            entry_limit = None; entry_stop = None; exit_rule = "0"; side = "long"; quantity = 10.0
        _S.name = f"s{k}"; _S.symbols = [f"X{k}"]
        # E5 realizes X0's loss; the later entry must fit the remaining margin.
        _S.quantity = 10.0 if k == 0 else 1.0
        strategies.append(_S())
    p = compile_portfolio(strategies, mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=2000.0, symbols=["X0", "X1"])
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        state = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": False, "futures_margin": 400.0, "maintenance_margin_frac": 0.5,
            "maintenance_action_mode": "schedule_conservative", "data_validation_mode": "warn",
            "rt_source_lifecycle": lifecycle, "bar_core": bar_core})
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
    return state


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_queued_maintenance_cell_on_an_unknown_ending_stays_queued(bar_core) -> None:
    """Q5: an unknown ending is held at its last close, so the queued maintenance exit has
    no price to fill at and stays queued to the end (was: E5 094ea761 settled the ended
    cell at its last bar). G3: it stays queued on every later row too, so the account stays
    blocked and X1's bar-4 entry does not fill (was: MM-4 dropped the cell once the symbol
    was past its last valid row, judged from the whole file, and X1 entered; with one more
    X0 bar the same rows were a gap, the cell stayed queued and X1 did not enter)."""
    state = _queued_ending_run(bar_core)
    assert state.maintenance_exit_pending.tolist() == [[True, False], [False, False]]
    assert state.maintenance_terminal_status == "end_of_data_pending"
    assert state.trades[0] == [] and state.trades[1] == []
    assert bool(state.active[0, 0])  # X0 held at its last close 5.0
    np.testing.assert_array_equal(state.equity_curves[:, 0], [2000, 2000, 1050, 1050, 1050, 1050])
    assert not bool(state.active[1, 1])  # X1's entry is blocked while X0's exit is queued


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_queued_maintenance_cell_ending_or_gap_agree_before_the_later_bar(bar_core) -> None:
    # G3 control: before row 5 the engine cannot tell the ending from the gap
    ended = _queued_ending_run(bar_core, lifecycle=True)
    gapped = _queued_ending_run(bar_core, append=True, lifecycle=True)
    np.testing.assert_array_equal(ended.equity_curves[:5], gapped.equity_curves[:5])
    assert not bool(ended.active[1, 1]) and not bool(gapped.active[1, 1])
    assert [(t["exit_date"], t["exit_kind"]) for t in gapped.trades[0]] == [(5, "maintenance_liquidation")]


def test_warn_only_records_its_maintenance_decisions() -> None:
    # MM-10: warn-only records one decision per checked bar, as the other modes do
    state, _ = _run(closes=[100.0, 100.0, 5.0, 5.0], futures_margin=50.0, maint=0.5)
    decisions = state.maintenance_decisions
    assert decisions is not None and len(decisions) == 4
    assert [d.status for d in decisions] == ["satisfied", "satisfied", "breach_warn_only", "satisfied"]
    assert all(d.ordering_policy == "none" and not d.proposed_actions for d in decisions)
    off, _ = _run(closes=[100.0, 100.0, 5.0, 5.0])
    assert off.maintenance_decisions is None  # no margin, no decisions


def test_full_relief_restores_a_breach_short_by_rounding_only() -> None:
    # MM-14: 6 + 8 + 1 contracts; the requirement is the pairwise sum times the margin, the
    # reliefs a running sum of per-cell products that lands one ulp short at zero equity
    from photontest.engine.driver_accounting import (
        MaintenanceCandidate, MaintenancePolicy, MaintenanceSnapshot, evaluate_maintenance,
    )

    contracts = [8.0, 6.0, 1.0]
    requirement = float(np.sum(contracts)) * 1111.1 * 0.5
    candidates = tuple(
        MaintenanceCandidate(0, j, q, q * 1111.1 * 0.5, 0.0) for j, q in enumerate(contracts))
    running = 0.0
    for c in candidates:
        running += c.maintenance_relief
    assert running < requirement  # the rounding edge
    decision = evaluate_maintenance(
        MaintenanceSnapshot(observed_at=0, equity=0.0, requirement=requirement, candidates=candidates),
        MaintenancePolicy(mode="propose_conservative", ordering_policy="relief_per_cost_desc"),
    )
    assert decision.status == "actions_proposed"
    assert len(decision.proposed_actions) == 3
