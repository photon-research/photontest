from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _make_strategy(**overrides):
    defaults = dict(
        name="event_short",
        side="short",
        max_positions=1,
        qty_type="shares",
        quantity=10.0,
        entry_setup="entry",
        setup_score="1",
        exit_rule=None,
    )
    defaults.update(overrides)
    return type("_S", (), defaults)()


def _build_mats(**extra):
    o = np.asarray([[10.0], [9.5]], dtype=np.float64)
    h = np.asarray([[10.5], [9.8]], dtype=np.float64)
    l = np.asarray([[9.5], [8.8]], dtype=np.float64)
    c = np.asarray([[9.7], [9.0]], dtype=np.float64)
    entry = np.asarray([[True], [False]], dtype=bool)
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "V": np.asarray([[10_000.0], [10_000.0]], dtype=np.float64),
        "entry": entry,
        "is_in_universe": np.ones((2, 1), dtype=bool),
    }
    mats.update(extra)
    return mats


def _realism_mats(
    *,
    spread_bps: float = 0.0,
    halt_state: float = 0.0,
    luld_state: float = 0.0,
    can_short: float = 1.0,
    borrow_fee: float = 0.0,
    ssr_active: float = 0.0,
):
    return {
        "SpreadBps": np.full((2, 1), spread_bps, dtype=np.float64),
        "HaltState": np.full((2, 1), halt_state, dtype=np.float64),
        "LuldState": np.full((2, 1), luld_state, dtype=np.float64),
        "CanShort": np.full((2, 1), can_short, dtype=np.float64),
        "BorrowFee": np.full((2, 1), borrow_fee, dtype=np.float64),
        "SsrActive": np.full((2, 1), ssr_active, dtype=np.float64),
    }


def _run(mats, strategy, **runtime_opts):
    runtime_opts.setdefault("liquidate_on_end", True)
    portfolio = compile_portfolio(
        [strategy],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    return run_simulation(portfolio, selector_mode="sequential", options=runtime_opts)


def test_event_realism_fail_closed_for_missing_short_inputs():
    with pytest.raises(ValueError, match="CanShort"):
        _run(_build_mats(), _make_strategy(), event_realism=True)


def test_event_realism_disabled_preserves_short_fill_behavior():
    state = _run(_build_mats(), _make_strategy(), event_realism=False)

    assert len(state.trades[0]) == 1
    assert state.trades[0][0]["side"] == -1


def test_event_realism_long_only_does_not_require_short_matrices():
    state = _run(
        _build_mats(
            SpreadBps=np.zeros((2, 1), dtype=np.float64),
            HaltState=np.zeros((2, 1), dtype=np.float64),
            LuldState=np.zeros((2, 1), dtype=np.float64),
        ),
        _make_strategy(name="event_long", side="long"),
        event_realism=True,
    )

    assert len(state.trades[0]) == 1
    assert state.trades[0][0]["side"] == 1


@pytest.mark.parametrize(
    ("extra_mats", "expected_reason"),
    [
        (
            {
                "SpreadBps": np.zeros((2, 1), dtype=np.float64),
                "HaltState": np.zeros((2, 1), dtype=np.float64),
                "LuldState": np.zeros((2, 1), dtype=np.float64),
                "CanShort": np.zeros((2, 1), dtype=np.float64),
                "BorrowFee": np.full((2, 1), 15.0, dtype=np.float64),
                "SsrActive": np.zeros((2, 1), dtype=np.float64),
            },
            "cannot_short",
        ),
        (
            {
                "SpreadBps": np.zeros((2, 1), dtype=np.float64),
                "HaltState": np.zeros((2, 1), dtype=np.float64),
                "LuldState": np.zeros((2, 1), dtype=np.float64),
                "CanShort": np.ones((2, 1), dtype=np.float64),
                "BorrowFee": np.full((2, 1), 15.0, dtype=np.float64),
                "SsrActive": np.asarray([[1.0], [0.0]], dtype=np.float64),
            },
            "ssr_active",
        ),
    ],
)
def test_event_realism_blocks_short_entries(extra_mats, expected_reason):
    state = _run(_build_mats(**extra_mats), _make_strategy(), event_realism=True)

    assert len(state.trades[0]) == 0
    assert expected_reason in {"cannot_short", "ssr_active"}


@pytest.mark.parametrize(
    ("halt_state", "luld_state"),
    [
        (1.0, 0.0),
        (0.0, 1.0),
    ],
)
def test_event_realism_blocks_entry_fills_when_event_state_is_active(halt_state, luld_state):
    state = _run(
        _build_mats(
            SpreadBps=np.zeros((2, 1), dtype=np.float64),
            HaltState=np.full((2, 1), halt_state, dtype=np.float64),
            LuldState=np.full((2, 1), luld_state, dtype=np.float64),
        ),
        _make_strategy(name="event_long", side="long"),
        event_realism=True,
    )

    assert len(state.trades[0]) == 0


def test_event_realism_blocks_exit_fills_when_halt_state_turns_on():
    exit_ = np.asarray([[False], [True]], dtype=bool)
    state = _run(
        _build_mats(
            exit=exit_,
            SpreadBps=np.zeros((2, 1), dtype=np.float64),
            HaltState=np.asarray([[0.0], [1.0]], dtype=np.float64),
            LuldState=np.zeros((2, 1), dtype=np.float64),
        ),
        _make_strategy(name="event_long", side="long", exit_rule="exit"),
        event_realism=True,
    )

    assert len(state.trades[0]) == 0
    assert bool(state.active[0, 0]) is True


def test_event_realism_adds_spread_borrow_and_participation_costs_to_short_entry_price():
    # D8: the participation cost reads the previous bar's volume, so the entry follows a lead bar.
    mats = _build_mats(**_realism_mats(spread_bps=40.0, borrow_fee=20.0))
    mats = {key: np.concatenate([np.zeros_like(value[:1]) if key == "entry" else value[:1], value])
            for key, value in mats.items()}
    mats["O"][1, 0] = 10.0
    state = _run(
        mats,
        _make_strategy(quantity=10.0),
        event_realism=True,
        event_realism_spread_slippage_factor=0.5,
        event_realism_participation_bps=50.0,
    )

    assert len(state.trades[0]) == 1
    trade = state.trades[0][0]
    assert trade["raw_entry_price"] == pytest.approx(10.0)
    assert trade["entry_price"] == pytest.approx(9.95995)


def test_event_realism_ambiguity_mode_overrides_global_ambiguity_setting():
    mats = {
        "O": np.asarray([[10.0], [10.0]], dtype=np.float64),
        "H": np.asarray([[10.0], [11.0]], dtype=np.float64),
        "L": np.asarray([[10.0], [8.0]], dtype=np.float64),
        "C": np.asarray([[10.0], [10.5]], dtype=np.float64),
        "V": np.asarray([[10_000.0], [10_000.0]], dtype=np.float64),
        "entry": np.asarray([[True], [False]], dtype=bool),
        # Prior-bar levels: exit_order_expr_timing='current_bar' is refused (Wave Q4).
        "stop_exit": np.asarray([[9.0], [9.0]], dtype=np.float64),
        "limit_exit": np.asarray([[10.8], [10.8]], dtype=np.float64),
        "is_in_universe": np.ones((2, 1), dtype=bool),
        "SpreadBps": np.zeros((2, 1), dtype=np.float64),
        "HaltState": np.zeros((2, 1), dtype=np.float64),
        "LuldState": np.zeros((2, 1), dtype=np.float64),
    }

    state = _run(
        mats,
        _make_strategy(
            name="event_long",
            side="long",
            quantity=1.0,
            exit_rule=None,
            exit_stop="stop_exit",
            exit_limit="limit_exit",
        ),
        event_realism=True,
        ambiguity_mode="target",
        event_realism_ambiguity_mode="stop",
        event_realism_participation_bps=0.0,
    )

    assert len(state.trades[0]) == 1
    trade = state.trades[0][0]
    assert trade["exit_kind"] == "stop"
    assert trade["raw_exit_price"] == pytest.approx(9.0)

@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_end_of_data_close_on_a_row_without_event_state(bar_core):
    # EVT-2: the forced end-of-data close read a NaN HaltState on a wholly missing row and
    # raised; such a row now counts as not halted (a halted row still blocks, as pinned by
    # test_event_realism_blocks_exit_fills_when_halt_state_turns_on).
    state = _run(
        _build_mats(
            SpreadBps=np.zeros((2, 1), dtype=np.float64),
            HaltState=np.asarray([[0.0], [np.nan]], dtype=np.float64),
            LuldState=np.asarray([[0.0], [np.nan]], dtype=np.float64),
        ),
        _make_strategy(name="event_long", side="long", exit_rule="0"),
        event_realism=True,
        bar_core=bar_core,
    )
    assert [t["exit_kind"] for t in state.trades[0]] == ["eod"]
    assert bool(state.active[0, 0]) is False


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_zero_volume_bar_skips_fills_under_participation_cost(bar_core):
    # EVT-1: with the participation cost on (default 25 bps), a zero or NaN volume bar
    # used to raise "requires positive finite V". RealTest skips zero-volume fills, so
    # now no fill happens on that bar: the entry waits for a bar with volume, and so
    # does the exit.
    n = 5
    o = np.asarray([[10.0], [10.1], [10.2], [10.3], [10.4]], dtype=np.float64)
    mats = {
        "O": o,
        "H": o + 0.5,
        "L": o - 0.5,
        "C": o + 0.1,
        "V": np.asarray([[0.0], [10_000.0], [np.nan], [10_000.0], [10_000.0]], dtype=np.float64),
        "entry": np.asarray([[True], [True], [False], [False], [False]], dtype=bool),
        "exit_now": np.asarray([[False], [False], [True], [True], [True]], dtype=bool),
        "is_in_universe": np.ones((n, 1), dtype=bool),
        "SpreadBps": np.zeros((n, 1), dtype=np.float64),
        "HaltState": np.zeros((n, 1), dtype=np.float64),
        "LuldState": np.zeros((n, 1), dtype=np.float64),
    }
    state = _run(
        mats,
        _make_strategy(name="event_long", side="long", exit_rule="exit_now"),
        event_realism=True,
        bar_core=bar_core,
    )
    trades = state.trades[0]
    assert len(trades) == 1
    assert trades[0]["entry_date"] == 1
    assert trades[0]["exit_date"] == 3


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_resting_fill_time_order_waits_out_an_event_blocked_bar(bar_core):
    # EVT-3: a fill_time working order was event-blocked only under fill latency, so a
    # resting limit filled on a halted bar. It now waits for an unblocked bar.
    n = 4
    o = np.asarray([[10.0], [10.0], [10.0], [10.0]], dtype=np.float64)
    mats = {
        "O": o,
        "H": o + 0.5,
        "L": np.asarray([[9.8], [9.0], [9.0], [9.8]], dtype=np.float64),
        "C": o,
        "V": np.full((n, 1), 10_000.0),
        "entry": np.asarray([[True], [False], [False], [False]], dtype=bool),
        "is_in_universe": np.ones((n, 1), dtype=bool),
        "SpreadBps": np.zeros((n, 1), dtype=np.float64),
        "HaltState": np.asarray([[0.0], [1.0], [0.0], [0.0]], dtype=np.float64),
        "LuldState": np.zeros((n, 1), dtype=np.float64),
    }
    state = _run(
        mats,
        _make_strategy(name="event_long", side="long", exit_rule="0", entry_limit="9.5"),
        event_realism=True,
        entry_order_days=5,
        bar_core=bar_core,
    )
    trades = state.trades[0]
    assert len(trades) == 1
    assert trades[0]["entry_date"] == 2
