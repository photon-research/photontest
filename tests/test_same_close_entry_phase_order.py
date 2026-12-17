from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _same_close_portfolio(
    *,
    working_orders_mode: str = "creation_time",
    candidate_qty_final: str | None = None,
    candidate_entry_skip: str = "Extern(@Held, PositionSum(1)) > 0",
):
    price = np.full((4, 2), 100.0)
    matrices = {
        "O": price.copy(),
        "H": price.copy(),
        "L": price.copy(),
        "C": price.copy(),
        "V": np.full_like(price, 1_000_000.0),
        "is_in_universe": np.ones_like(price, dtype=np.bool_),
        "held_signal": np.asarray(
            [[True, False], [False, False], [False, False], [False, False]]
        ),
        "candidate_signal": np.asarray(
            [[False, False], [False, True], [False, False], [False, False]]
        ),
        "held_exit": np.asarray(
            [[False, False], [True, False], [False, False], [False, False]]
        ),
        # True on the candidate's entry bar and the following bar. A late close
        # entry must survive its own event, then exit on the next close.
        "candidate_exit": np.asarray(
            [[False, False], [False, True], [False, True], [False, False]]
        ),
    }
    strategies = [
        AdvancedStrategy(
            name="Held",
            side="long",
            symbols=["A"],
            entry_setup="held_signal",
            entry_time="this_close",
            exit_rule="held_exit",
            exit_time="this_close",
            max_positions=1,
            qty_type="shares",
            quantity=900.0,
        ),
        AdvancedStrategy(
            name="Candidate",
            side="long",
            symbols=["B"],
            entry_setup="candidate_signal",
            entry_time="this_close",
            entry_skip=candidate_entry_skip,
            exit_rule="candidate_exit",
            exit_time="this_close",
            max_positions=1,
            qty_type="percent",
            quantity=0.5,
            qty_final=candidate_qty_final,
        ),
    ]
    options = {
        "use_prev_bar_for_entries": False,
        "working_orders_mode": working_orders_mode,
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "allow_multi_strategy_same_symbol": True,
        "liquidate_on_end": False,
        "qty_round_step": 0.0,
        "fee_bps": 0.0,
        "slippage_bps": 0.0,
    }
    return (
        compile_portfolio(
            strategies,
            matrices,
            options=options,
            initial_capital=100_000.0,
            symbols=["A", "B"],
        ),
        options,
    )


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_realtest_this_close_entry_observes_close_exit_without_using_its_proceeds(
    working_orders_mode: str,
) -> None:
    portfolio, options = _same_close_portfolio(
        working_orders_mode=working_orders_mode
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options=options,
    )

    held_trade = state.trades[0][0]
    candidate_trade = state.trades[1][0]
    assert (held_trade["entry_date"], held_trade["exit_date"]) == (0, 1)
    # EntrySkip observes Held after its close exit, so the admitted candidate fills.
    assert candidate_trade["entry_date"] == 1
    # The old position tied up $90k at admission. The deferred fill keeps the
    # pre-close cash-constrained 100-share size instead of resizing to 500 shares.
    assert candidate_trade["shares"] == pytest.approx(100.0)
    # The close entry is materialized after close exits and cannot exit itself on
    # the same event even though its ExitRule is already true.
    assert candidate_trade["exit_date"] == 2


def test_python_selector_keeps_existing_entry_before_close_exit_order() -> None:
    portfolio, options = _same_close_portfolio()

    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={**options, "selector_mode": "sequential"},
    )

    assert len(state.trades[0]) == 1
    assert state.trades[1] == []


def test_fill_time_qty_final_keeps_preclose_cash_context() -> None:
    portfolio, options = _same_close_portfolio(
        candidate_qty_final="Cash / 100",
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options=options,
    )

    # The held position leaves $10k available at admission. Its close releases
    # $90k, but late QtyFinal evaluation retains the admitted cash context.
    assert state.trades[1][0]["shares"] == pytest.approx(100.0)


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_deferred_close_entry_skip_uses_direct_exposure_after_close_exit(
    working_orders_mode: str,
) -> None:
    portfolio, options = _same_close_portfolio(
        working_orders_mode=working_orders_mode,
        candidate_entry_skip="LongExp > 0.5",
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options=options,
    )

    assert state.trades[0][0]["exit_date"] == 1
    assert state.trades[1][0]["entry_date"] == 1


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_deferred_close_entry_skip_sees_earlier_deferred_fill(
    working_orders_mode: str,
) -> None:
    price = np.full((3, 2), 100.0)
    matrices = {
        "O": price.copy(),
        "H": price.copy(),
        "L": price.copy(),
        "C": price.copy(),
        "V": np.full_like(price, 1_000_000.0),
        "is_in_universe": np.ones_like(price, dtype=np.bool_),
        "first_signal": np.asarray(
            [[True, False], [False, False], [False, False]]
        ),
        "second_signal": np.asarray(
            [[False, True], [False, False], [False, False]]
        ),
    }
    strategies = [
        AdvancedStrategy(
            name="First",
            side="long",
            symbols=["A"],
            entry_setup="first_signal",
            entry_time="this_close",
            exit_rule="False",
            max_positions=1,
            qty_type="percent",
            quantity=0.1,
        ),
        AdvancedStrategy(
            name="Second",
            side="long",
            symbols=["B"],
            entry_setup="second_signal",
            entry_time="this_close",
            entry_skip="LongExp > 0.05",
            exit_rule="False",
            max_positions=1,
            qty_type="percent",
            quantity=0.1,
        ),
    ]
    options = {
        "use_prev_bar_for_entries": False,
        "working_orders_mode": working_orders_mode,
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "liquidate_on_end": False,
        "qty_round_step": 0.0,
    }
    state = run_simulation(
        compile_portfolio(
            strategies,
            matrices,
            options=options,
            initial_capital=100_000.0,
            symbols=["A", "B"],
        ),
        selector_mode="realtest",
        options=options,
    )

    assert state.active[0].tolist() == [True, False]
    assert state.active[1].tolist() == [False, False]


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_deferred_close_category_reservation_survives_intraday_reentry_pass(
    working_orders_mode: str,
) -> None:
    price = np.full((4, 3), 100.0)
    low = price.copy()
    low[1, 0] = 99.0
    matrices = {
        "O": price.copy(),
        "H": price.copy(),
        "L": low,
        "C": price.copy(),
        "V": np.full_like(price, 1_000_000.0),
        "is_in_universe": np.ones_like(price, dtype=np.bool_),
        "trigger_signal": np.asarray(
            [[True, False, False], [False, False, False], [False] * 3, [False] * 3]
        ),
        "close_signal": np.asarray(
            [[False] * 3, [False, True, True], [False] * 3, [False] * 3]
        ),
    }
    strategies = [
        AdvancedStrategy(
            name="IntradayTrigger",
            side="long",
            symbols=["A"],
            entry_setup="trigger_signal",
            entry_time="this_close",
            exit_rule="False",
            exit_stop="99.5",
            exit_stop_time="intraday",
            max_positions=1,
            qty_type="shares",
            quantity=1.0,
        ),
        AdvancedStrategy(
            name="CloseCategory",
            side="long",
            symbols=["B", "C"],
            entry_setup="close_signal",
            entry_time="this_close",
            exit_rule="False",
            max_positions=2,
            qty_type="shares",
            quantity=1.0,
            category="1",
            max_same_cat=1,
        ),
    ]
    options = {
        "use_prev_bar_for_entries": False,
        "working_orders_mode": working_orders_mode,
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "liquidate_on_end": False,
        "qty_round_step": 0.0,
    }
    state = run_simulation(
        compile_portfolio(
            strategies,
            matrices,
            options=options,
            initial_capital=100_000.0,
            symbols=["A", "B", "C"],
        ),
        selector_mode="realtest",
        options=options,
    )

    # The stop creates an intraday reentry pass after the main allocation. The
    # admitted B close order retains category 1 while deferred, so C cannot be
    # newly admitted from the released slot/capacity.
    assert state.active[1].tolist() == [False, True, False]
    assert state.entry_category[1].tolist() == [0, 1, 0]


def test_reentry_pass_counts_deferred_close_fills_against_max_positions() -> None:
    # FTC-1: corpus mode_case(2), bar 8: the main pass admits a ThisClose cell (deferred to
    # the close) into strategy 2's only slot; a later exit starts the re-entry pass, which
    # must count the deferred cell as held. It used to admit a second cell (2 > MaxPositions 1).
    import warnings

    import photontest.engine.run as run_module
    from photontest.engine.core.corpus import mode_case

    strategies, frame, options, capital = mode_case(2)
    over: list[tuple[int, int]] = []

    def sink(bar: int, state) -> None:
        for si, count in enumerate(state.active.sum(axis=1)):
            if count > strategies[si].max_positions:
                over.append((bar, si))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_module.run_backtest(strategies, frame, capital,
                                dict(options, bar_core="off", _bar_digest_sink=sink))
    assert over == []


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_this_close_entry_watermark_starts_at_the_entry(bar_core):
    # TCL-3: the close-phase watermark update ran over the new ThisClose position, so its
    # high since entry took the entry bar's high before the entry (110 > the 100 close) and a
    # 3% trailing stop hit on the next bar although the price never left 99-100.
    o = np.asarray([[100.0], [100.0], [100.0], [100.0]])
    h = np.asarray([[100.0], [110.0], [100.0], [100.0]])
    l = np.asarray([[100.0], [100.0], [99.0], [99.0]])
    matrices = {"O": o, "H": h, "L": l, "C": o.copy(), "V": np.full_like(o, 1e6),
                "is_in_universe": np.ones_like(o, dtype=np.bool_),
                "sig": np.asarray([[False], [True], [False], [False]])}
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time="this_close",
                                exit_rule="0", exit_stop="high_since_entry * 0.97", max_positions=1,
                                qty_type="shares", quantity=10.0)
    portfolio = compile_portfolio([strategy], matrices, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode="realtest",
                           options={"liquidate_on_end": False, "bar_core": bar_core})
    assert bool(state.active[0, 0])
    assert state.trades[0] == []


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_this_close_entry_does_not_fill_at_a_missing_close(bar_core, working_orders_mode):
    # TCL-9: a finite open admitted a ThisClose candidate whose close was NaN; it filled at
    # NaN, cash went NaN and the accounting audit raised. No market fill at a missing price.
    price = np.full((4, 1), 100.0)
    close = price.copy()
    close[1, 0] = np.nan
    matrices = {"O": price.copy(), "H": price.copy(), "L": price.copy(), "C": close,
                "V": np.full_like(price, 1e6), "is_in_universe": np.ones_like(price, dtype=np.bool_),
                "sig": np.asarray([[False], [True], [False], [False]])}
    strategy = AdvancedStrategy(name="TC", side="long", entry_setup="sig", entry_time="this_close",
                                exit_rule="False", qty_type="shares", quantity=1.0)
    options = {"use_prev_bar_for_entries": False, "working_orders_mode": working_orders_mode,
               "liquidate_on_end": False, "data_validation_mode": "warn", "bar_core": bar_core}
    portfolio = compile_portfolio([strategy], matrices, options=options, initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert state.trades[0] == []
    assert float(state.cash[0]) == 100_000.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("entry_time", ["this_close", "next_close"])
def test_close_entry_cash_clip_uses_the_close(bar_core, entry_time):
    # TCL-1, NC-6: under RealTest fill_time the allocator clipped a close-filled long's size
    # to the cash at the OPEN price while the fill is at the close: 100,000 of cash bought
    # 909.09 shares at a 110 open although the 100 close affords 1,000.
    o = np.asarray([[100.0], [110.0], [100.0], [100.0]])
    c = np.asarray([[100.0], [100.0], [100.0], [100.0]])
    sig = np.asarray([[False], [True], [False], [False]]) if entry_time == "this_close" else \
        np.asarray([[True], [False], [False], [False]])
    matrices = {"O": o, "H": np.maximum(o, c), "L": np.minimum(o, c), "C": c, "V": np.full_like(o, 1e7),
                "is_in_universe": np.ones_like(o, dtype=np.bool_), "sig": sig}
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time=entry_time,
                                exit_rule="False", max_positions=1, qty_type="percent", quantity=1.0)
    options = {"use_prev_bar_for_entries": False, "liquidate_on_end": False, "bar_core": bar_core}
    portfolio = compile_portfolio([strategy], matrices, options=options, initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert float(state.shares[0, 0]) == pytest.approx(1000.0)


def test_this_close_fill_stats_group_mark_is_the_close():
    # TCL-7: when the close phase finalized a filled ThisClose cell's StatsGroup reservation,
    # it marked the position at the open (100) instead of the close it filled at (200).
    import sys

    o = np.asarray([[100.0], [100.0], [200.0], [200.0]])
    c = np.asarray([[100.0], [200.0], [200.0], [200.0]])
    matrices = {"O": o, "H": np.maximum(o, c), "L": np.minimum(o, c), "C": c, "V": np.full_like(o, 1e7),
                "is_in_universe": np.ones_like(o, dtype=np.bool_),
                "sig": np.asarray([[False], [True], [False], [False]])}
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time="this_close",
                                exit_rule="False", max_positions=1, qty_type="shares", quantity=10.0)
    seen = {}

    def sink(bar, state):
        if bar == 1:
            seen["long"] = float(sys._getframe(1).f_locals["stats_group_cap_long_values"][0])

    options = {"use_prev_bar_for_entries": False, "liquidate_on_end": False, "_bar_digest_sink": sink}
    portfolio = compile_portfolio(
        [strategy], matrices, initial_capital=100_000.0,
        options={**options, "stats_groups": {"G": {"members": "ALL", "max_long_invested": 1e9}}})
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert float(state.shares[0, 0]) == 10.0
    assert seen["long"] == pytest.approx(2000.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_fill_time_close_qty_final_is_clamped_to_the_live_cash(bar_core):
    # FTC-2: a deferred ThisClose fill's QtyFinal was clamped to the cash before the bar's
    # fills, ignoring the bar's earlier fills, and overdrew cash. It is now clamped to the
    # smaller of that and the live cash: A's 600 shares leave 40,000, so B gets 400.
    price = np.full((3, 2), 100.0)
    matrices = {"O": price.copy(), "H": price.copy(), "L": price.copy(), "C": price.copy(),
                "V": np.full_like(price, 1e7), "is_in_universe": np.ones_like(price, dtype=np.bool_),
                "sig": np.asarray([[False, False], [True, True], [False, False]])}
    strategies = [
        AdvancedStrategy(name="A", side="long", symbols=["A"], entry_setup="sig", entry_time="this_close",
                         exit_rule="False", max_positions=1, qty_type="shares", quantity=600.0),
        AdvancedStrategy(name="B", side="long", symbols=["B"], entry_setup="sig", entry_time="this_close",
                         exit_rule="False", max_positions=1, qty_type="shares", quantity=1.0,
                         qty_final="100000"),
    ]
    options = {"use_prev_bar_for_entries": False, "liquidate_on_end": False, "qty_round_step": 0.0, "fee_bps": 0.0, "slippage_bps": 0.0,
               "bar_core": bar_core}
    portfolio = compile_portfolio(strategies, matrices, options=options, initial_capital=100_000.0,
                                  symbols=["A", "B"])
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
    assert float(state.shares[0, 0]) == pytest.approx(600.0)
    assert float(state.shares[1, 1]) == pytest.approx(400.0)
    assert float(state.cash[0]) == pytest.approx(0.0, abs=1e-6)
