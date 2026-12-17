"""Tests for exit_time='next_open' option in the Photon engine."""
from __future__ import annotations
import numpy as np
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

RUNTIME_OPTS = {"exit_time", "liquidate_on_end", "allow_multi_strategy_same_symbol",
                "block_same_bar_reentry", "allow_opposite_same_sym", "entry_order_days",
                "working_orders_mode", "entry_require_flat_prev_close",
                "price_on_market", "slippage_bps", "shared_cash", "use_combined_equity",
                "alloc_base_mode", "alloc_minus_orders", "alloc_uses_prev_close_equity",
                "exit_order_expr_timing", "bar_core"}


def _make_strategy(**overrides):
    defaults = dict(
        name="s", side="long", max_positions=5, qty_type="shares",
        quantity=1.0, entry_setup="entry", setup_score="1",
        entry_limit=None, entry_stop=None, exit_rule="exit",
    )
    defaults.update(overrides)
    return type("_S", (), defaults)()


def _run(mats, strategies, *, initial_capital=10000.0, **all_opts):
    if not isinstance(strategies, list):
        strategies = [strategies]
    compile_opts = {"use_prev_bar_for_entries": False}
    runtime_opts = {}
    for k, v in all_opts.items():
        if k in RUNTIME_OPTS:
            runtime_opts[k] = v
        else:
            compile_opts[k] = v
    p = compile_portfolio(strategies, mats, options=compile_opts, initial_capital=initial_capital)
    return run_simulation(p, selector_mode="sequential", options=runtime_opts)


def _build_mats(o, h, l, c, entry, exit_, **extra):
    d, n = o.shape
    mats = {
        "O": o, "H": h, "L": l, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry, "exit": exit_,
    }
    mats.update(extra)
    return mats


class TestNextOpenExitTiming:
    """Exit rule fires bar t -> position exits at bar t+1 open (not bar t close)."""

    def test_exit_price_is_next_open(self):
        """With exit_time='next_open', exit fills at the next bar's open price."""
        d, n = 5, 1
        o = np.asarray([[100], [102], [105], [110], [115]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[101], [104], [108], [112], [118]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[2, 0] = True  # exit rule fires bar 2

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(), exit_time="next_open")

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["entry_date"] == 0
        assert tr["exit_date"] == 3
        assert tr["raw_exit_price"] == 110.0  # bar 3's open
        assert tr["exit_kind"] == "market"

    def test_this_close_exit_for_comparison(self):
        """With default this_close, exit fills at bar 2's close."""
        d, n = 5, 1
        o = np.asarray([[100], [102], [105], [110], [115]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[101], [104], [108], [112], [118]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[2, 0] = True

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(), exit_time="this_close")

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 2
        assert tr["raw_exit_price"] == 108.0  # bar 2's close

    def test_next_open_frees_capacity_for_reentry(self):
        """After NextOpen exit fills at bar t+1's open, the freed slot is
        available for new entries on the same bar through main allocation."""
        d, n = 8, 1
        o = np.full((d, n), 100.0, dtype=np.float64)
        h = np.full((d, n), 110.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.full((d, n), 100.0, dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # first entry
        entry[3, 0] = True  # re-entry after exit fills at bar 3's open
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[2, 0] = True  # exit rule fires bar 2 → fills bar 3
        exit_[5, 0] = True  # exit rule fires bar 5 → fills bar 6

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(max_positions=1), exit_time="next_open",
                  liquidate_on_end=True)

        assert len(st.trades[0]) == 2
        assert st.trades[0][0]["entry_date"] == 0
        assert st.trades[0][0]["exit_date"] == 3  # exit fires bar 2, fills bar 3
        assert st.trades[0][1]["entry_date"] == 3  # re-entry on bar 3
        assert st.trades[0][1]["exit_date"] == 6  # exit fires bar 5, fills bar 6

    def test_bars_held_correct_at_exit(self):
        """BarsHeld should match: entry bar=1, incremented each subsequent bar,
        NOT incremented for the exit-pending bar."""
        d, n = 6, 1
        o = np.full((d, n), 100.0, dtype=np.float64)
        h = np.full((d, n), 110.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.full((d, n), 100.0, dtype=np.float64)
        # Use BarsHeld-based exit: exit when BarsHeld >= 3
        bh_exit = np.zeros((d, n), dtype=np.float64)
        for bar in range(d):
            bh_exit[bar, 0] = 1.0 if bar >= 2 else 0.0
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        mats = _build_mats(o, h, l, c, entry, exit_, bh_exit=bh_exit)
        st = _run(mats, _make_strategy(exit_rule="bh_exit"), exit_time="next_open")

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["entry_date"] == 0
        # Exit fires bar 2 (BarsHeld=3), fills at bar 3's open
        assert tr["exit_date"] == 3

    def test_next_open_exit_rule_uses_prior_close_barsheld_runtime(self):
        """BarsHeld-based next_open exits should use the prior-close runtime snapshot."""
        d, n = 4, 1
        o = np.asarray([[100], [101], [102], [103]], dtype=np.float64)
        h = o.copy()
        l = o.copy()
        c = o.copy()
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(
            mats,
            _make_strategy(exit_rule="BarsHeld == 1"),
            exit_time="next_open",
            liquidate_on_end=True,
        )

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 1
        assert tr["raw_exit_price"] == 101.0
        assert tr["exit_kind"] == "market"

    def test_next_open_trailing_high_uses_prior_close_snapshot(self):
        """Next-open watermark exits must not look through the current bar before the open."""
        d, n = 4, 1
        o = np.asarray([[100], [100], [105], [115]], dtype=np.float64)
        h = np.asarray([[100], [120], [130], [115]], dtype=np.float64)
        l = np.asarray([[100], [95], [100], [115]], dtype=np.float64)
        c = np.asarray([[100], [110], [125], [115]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(
            mats,
            _make_strategy(exit_rule="high_since_entry >= 130"),
            exit_time="next_open",
            liquidate_on_end=True,
        )

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 3
        assert tr["raw_exit_price"] == 115.0
        assert tr["exit_kind"] == "market"

    def test_last_bar_exit_rule_with_liquidate_on_end(self):
        """If exit rule fires on the last bar, there's no next bar.
        With liquidate_on_end=True, the position should still be closed."""
        d, n = 4, 1
        o = np.asarray([[100], [105], [110], [115]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[102], [107], [112], [117]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[3, 0] = True  # exit rule fires on last bar

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(), exit_time="next_open", liquidate_on_end=True)

        # liquidate_on_end should close at the last bar's close
        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 3
        assert tr["raw_exit_price"] == 117.0  # last bar close (eod liquidation)

    def test_next_open_liquidate_on_end_closes_without_exit_rule(self):
        """With liquidate_on_end=True, an open next_open position is force-closed
        at the final bar close even if no exit rule ever fired."""
        d, n = 4, 1
        o = np.asarray([[100], [105], [110], [115]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[102], [107], [112], [117]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(), exit_time="next_open", liquidate_on_end=True)

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 3
        assert tr["raw_exit_price"] == 117.0

    def test_next_open_queued_market_exit_beats_same_bar_stop(self):
        """A market exit queued from the prior bar fills at the next open before
        intrabar stop logic can run on that bar."""
        d, n = 4, 1
        o = np.asarray([[100], [100], [120], [120]], dtype=np.float64)
        h = np.full((d, n), 125.0, dtype=np.float64)
        l = np.asarray([[95], [95], [70], [95]], dtype=np.float64)
        c = np.asarray([[100], [101], [119], [118]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[1, 0] = True  # queue market exit for bar 2 open
        stop_px = np.full((d, n), 90.0, dtype=np.float64)

        mats = _build_mats(o, h, l, c, entry, exit_, stop_px=stop_px)
        st = _run(mats, _make_strategy(exit_stop="stop_px"), exit_time="next_open")

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 2
        assert tr["exit_kind"] == "market"
        assert tr["raw_exit_price"] == 120.0

    def test_same_bar_intrabar_stop_beats_new_next_open_market_exit(self):
        """If stop/limit and market-exit rule both trigger on the same bar, the
        intrabar stop/limit exit wins and no next-open market exit remains queued."""
        d, n = 4, 1
        o = np.asarray([[100], [100], [105], [110]], dtype=np.float64)
        h = np.full((d, n), 125.0, dtype=np.float64)
        l = np.asarray([[95], [80], [95], [95]], dtype=np.float64)
        c = np.asarray([[100], [101], [106], [111]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[1, 0] = True
        stop_px = np.full((d, n), 90.0, dtype=np.float64)

        mats = _build_mats(o, h, l, c, entry, exit_, stop_px=stop_px)
        st = _run(mats, _make_strategy(exit_stop="stop_px"), exit_time="next_open")

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 1
        assert tr["exit_kind"] == "stop"
        assert tr["raw_exit_price"] == 90.0

    def test_next_open_one_bar_trade_edge_case(self):
        """An exit rule that fires on the entry bar under next_open should create
        a one-bar trade that exits on the following bar's open without leaving the
        position active or leaking capital."""
        d, n = 3, 1
        o = np.asarray([[100], [103], [106]], dtype=np.float64)
        h = np.full((d, n), 110.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[101], [104], [107]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[0, 0] = True

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(), exit_time="next_open", liquidate_on_end=True)

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["entry_date"] == 0
        assert tr["exit_date"] == 1
        assert tr["raw_exit_price"] == 103.0
        assert not bool(np.any(st.active))

    def test_next_open_partial_market_exit_fills_queued_quantity_and_keeps_remainder_active(self):
        """Queued next-open market exits must close only the requested fraction.

        The remaining shares stay active, keep accruing BarsHeld, and the queue
        must be cleared after the open fill.
        """
        d, n = 5, 1
        o = np.asarray([[100], [101], [105], [106], [107]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[100], [102], [104], [105], [106]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[1, 0] = True

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(
            mats,
            _make_strategy(quantity=10.0, exit_qty="0.5"),
            exit_time="next_open",
        )

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["partial"] is True
        assert tr["shares"] == 5.0
        assert tr["exit_date"] == 2
        assert tr["raw_exit_price"] == 105.0
        assert bool(st.active[0, 0]) is True
        assert st.shares[0, 0] == 5.0
        assert st.bars_held[0, 0] == 5
        assert bool(st.pend_next_open_exits[0, 0]) is False
        assert st.pend_next_open_exit_qty_pct[0, 0] == 1.0
        assert st.cash[0] == 9525.0

    def test_next_open_partial_market_exit_updates_cash_strat_when_cash_is_per_strategy(self):
        """Open-fill partial exits must update both portfolio and strategy cash.

        This guards the next-open fill path specifically when ``shared_cash`` is disabled.
        """
        d, n = 5, 1
        o = np.asarray([[100], [101], [105], [106], [107]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[100], [102], [104], [105], [106]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[1, 0] = True

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(
            mats,
            _make_strategy(quantity=10.0, exit_qty="0.5"),
            exit_time="next_open",
            shared_cash=False,
            use_combined_equity=False,
        )

        assert st.cash[0] == 9525.0
        assert st.cash_strat is not None
        assert st.cash_strat[0] == 9525.0
        assert st.shares[0, 0] == 5.0

    def test_next_open_exit_gap_loss_is_not_in_the_same_bar_alloc_base(self):
        """Same-bar allocation after an open exit sizes from the previous close.

        Strategy A exits at bar 2 open after a 50% gap loss, leaving $5,000 cash.
        Strategy B enters short on a different symbol on that same bar with
        `quantity=1.0` percent sizing. RealTest sizes from S.Alloc, the account at
        the previous close ($10,000; jobs 23b0e684, afa29b90), so B sells 200, not 100.
        """
        d, n = 4, 2
        o = np.asarray([[100, 50], [100, 50], [50, 50], [50, 50]], dtype=np.float64)
        h = np.asarray([[110, 55], [110, 55], [55, 55], [55, 55]], dtype=np.float64)
        l = np.asarray([[90, 45], [90, 45], [45, 45], [45, 45]], dtype=np.float64)
        c = np.asarray([[100, 50], [100, 50], [50, 50], [50, 50]], dtype=np.float64)

        entry_a = np.zeros((d, n), dtype=bool)
        entry_a[0, 0] = True
        exit_a = np.zeros((d, n), dtype=bool)
        exit_a[1, 0] = True
        entry_b = np.zeros((d, n), dtype=bool)
        entry_b[2, 1] = True
        exit_b = np.zeros((d, n), dtype=bool)

        mats = {
            "O": o,
            "H": h,
            "L": l,
            "C": c,
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry_a": entry_a,
            "exit_a": exit_a,
            "entry_b": entry_b,
            "exit_b": exit_b,
        }
        sa = _make_strategy(
            name="a",
            side="long",
            qty_type="shares",
            quantity=100.0,
            entry_setup="entry_a",
            exit_rule="exit_a",
        )
        sb = _make_strategy(
            name="b",
            side="short",
            qty_type="percent",
            quantity=1.0,
            entry_setup="entry_b",
            exit_rule="exit_b",
        )

        p = compile_portfolio(
            [sa, sb],
            mats,
            options={"use_prev_bar_for_entries": False},
            initial_capital=10000.0,
        )
        st = run_simulation(
            p,
            selector_mode="sequential",
            options={
                "exit_time": "next_open",
                "shared_cash": True,
                "use_combined_equity": True,
            },
        )

        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["exit_date"] == 2
        assert st.trades[0][0]["raw_exit_price"] == 50.0
        assert bool(st.active[1, 1]) is True
        assert st.shares[1, 1] == 200.0

    def test_next_open_zero_exit_qty_does_not_leave_a_stuck_pending_exit(self):
        """A zero-sized queued exit is a no-op and must not stay pending forever."""
        d, n = 5, 1
        o = np.asarray([[100], [101], [105], [106], [107]], dtype=np.float64)
        h = np.full((d, n), 120.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[100], [102], [104], [105], [106]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        exit_[1, 0] = True

        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(
            mats,
            _make_strategy(quantity=10.0, exit_qty="0.0"),
            exit_time="next_open",
        )

        assert len(st.trades[0]) == 0
        assert bool(st.active[0, 0]) is True
        assert st.shares[0, 0] == 10.0
        assert bool(st.pend_next_open_exits[0, 0]) is False
        assert st.pend_next_open_exit_qty_pct[0, 0] == 1.0

    def test_intrabar_stop_exit_unaffected_by_exit_time(self):
        """Intrabar stop/limit exits should work normally regardless of exit_time."""
        d, n = 5, 1
        o = np.full((d, n), 100.0, dtype=np.float64)
        h = np.full((d, n), 110.0, dtype=np.float64)
        l = np.asarray([[95], [95], [80], [95], [95]], dtype=np.float64)
        c = np.full((d, n), 100.0, dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        mats = _build_mats(o, h, l, c, entry, exit_)
        st = _run(mats, _make_strategy(exit_rule="exit"), exit_time="next_open")
        # No exit rule fires, no stop → position stays open (no crash)

    def test_intrabar_exit_stop_uses_prior_bar_expression_by_default(self):
        d, n = 4, 1
        o = np.full((d, n), 100.0, dtype=np.float64)
        h = np.asarray([[100], [107], [106], [100]], dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.full((d, n), 100.0, dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        stop_px = np.asarray([[110], [105], [105], [105]], dtype=np.float64)

        mats = _build_mats(o, h, l, c, entry, exit_, stop_px=stop_px)
        st = _run(
            mats,
            _make_strategy(side="short", exit_rule="0", exit_stop="stop_px"),
            exit_time="next_open",
        )

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 2
        assert tr["exit_kind"] == "stop"
        assert tr["raw_exit_price"] == 105.0

    def test_intrabar_exit_stop_can_use_prior_bar_expression_for_realtest_orders(self):
        d, n = 4, 1
        o = np.full((d, n), 100.0, dtype=np.float64)
        h = np.asarray([[100], [107], [106], [100]], dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.full((d, n), 100.0, dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool)
        stop_px = np.asarray([[110], [105], [105], [105]], dtype=np.float64)

        mats = _build_mats(o, h, l, c, entry, exit_, stop_px=stop_px)
        st = _run(
            mats,
            _make_strategy(side="short", exit_rule="0", exit_stop="stop_px"),
            exit_time="next_open",
            exit_order_expr_timing="prior_bar",
        )

        assert len(st.trades[0]) == 1
        tr = st.trades[0][0]
        assert tr["exit_date"] == 2
        assert tr["exit_kind"] == "stop"
        assert tr["raw_exit_price"] == 105.0

    def test_multiple_strategies_next_open(self):
        """Two strategies with different exit timing should work correctly."""
        d, n = 6, 1
        o = np.asarray([[100], [102], [105], [110], [115], [120]], dtype=np.float64)
        h = np.full((d, n), 130.0, dtype=np.float64)
        l = np.full((d, n), 90.0, dtype=np.float64)
        c = np.asarray([[101], [104], [108], [112], [118], [122]], dtype=np.float64)
        entry_a = np.zeros((d, n), dtype=bool)
        entry_a[0, 0] = True
        entry_b = np.zeros((d, n), dtype=bool)
        entry_b[1, 0] = True
        exit_a = np.zeros((d, n), dtype=bool)
        exit_a[2, 0] = True  # strategy A exits bar 2 → fills bar 3
        exit_b = np.zeros((d, n), dtype=bool)
        exit_b[3, 0] = True  # strategy B exits bar 3 → fills bar 4

        mats = {
            "O": o, "H": h, "L": l, "C": c,
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry_a": entry_a, "entry_b": entry_b,
            "exit_a": exit_a, "exit_b": exit_b,
        }
        sa = _make_strategy(name="a", entry_setup="entry_a", exit_rule="exit_a")
        sb = _make_strategy(name="b", side="short", entry_setup="entry_b", exit_rule="exit_b")

        p = compile_portfolio([sa, sb], mats,
                              options={"use_prev_bar_for_entries": False},
                              initial_capital=10000.0)
        st = run_simulation(p, selector_mode="sequential",
                            options={"exit_time": "next_open",
                                     "allow_multi_strategy_same_symbol": True,
                                     "allow_opposite_same_sym": True})

        # Strategy A: enter bar 0, exit rule bar 2 → fills bar 3
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["exit_date"] == 3
        assert st.trades[0][0]["raw_exit_price"] == 110.0

        # Strategy B: enter bar 1, exit rule bar 3 → fills bar 4
        assert len(st.trades[1]) == 1
        assert st.trades[1][0]["exit_date"] == 4
        assert st.trades[1][0]["raw_exit_price"] == 115.0


def _queued_zero_exit_mats(d=9):
    # the exit rule holds from row 1; bar 2's open is missing, so the exit is queued
    o = np.full((d, 1), 100.0)
    o[2, 0] = np.nan
    h = np.full((d, 1), 120.0)
    l = np.full((d, 1), 90.0)
    c = np.full((d, 1), 101.0)
    entry = np.zeros((d, 1), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, 1), dtype=bool)
    exit_[1:, 0] = True
    return _build_mats(o, h, l, c, entry, exit_)


def test_queued_zero_fraction_next_open_exit_clears():
    # A queued next-open exit whose ExitQty fraction was 0 retried (and failed) on
    # every open and blocked the position's next-open rule for good. It clears instead, so
    # the rule fires again once its fraction is 1.
    for core in ("off", "auto"):
        st = _run(_queued_zero_exit_mats(), _make_strategy(quantity=10.0, exit_qty="bars_held >= 4"),
                  exit_time="next_open", bar_core=core)
        assert [int(t["exit_date"]) for t in st.trades[0]] == [5], core
        assert not bool(st.active[0, 0])
        assert not bool(st.pend_next_open_exits[0, 0])


def test_queued_next_open_exit_that_closes_lowers_poscount():
    # A queued next-open exit that fully closed did not lower PosCount, so later
    # symbols' next-open rules on that bar still counted the closed position.
    d = 8
    o = np.full((d, 2), 100.0)
    o[2, 0] = np.nan  # symbol 0's exit (rule row 1) is queued at bar 2 and fills at bar 3
    h = np.full((d, 2), 120.0)
    l = np.full((d, 2), 90.0)
    c = np.full((d, 2), 101.0)
    entry = np.zeros((d, 2), dtype=bool)
    entry[0, :] = True
    exit_ = np.zeros((d, 2), dtype=bool)
    exit_[1, 0] = True
    mats = _build_mats(o, h, l, c, entry, exit_)
    for core in ("off", "auto"):
        st = _run(mats, _make_strategy(quantity=10.0, exit_rule="exit or PosCount <= 1"),
                  exit_time="next_open", bar_core=core)
        exits = {int(t["symbol_idx"]): int(t["exit_date"]) for t in st.trades[0]}
        assert exits == {0: 3, 1: 3}, core


def test_next_close_rule_exit_at_a_missing_close_is_carried():
    # A next_close rule exit whose fill close was missing was dropped (the rule
    # held only on row 1, so the position was never closed); it is now queued like a
    # next_open exit and fills at the next available close (bar 3).
    d = 6
    o = np.full((d, 1), 100.0)
    h = np.full((d, 1), 120.0)
    l = np.full((d, 1), 90.0)
    c = np.full((d, 1), 101.0)
    c[2, 0] = np.nan
    entry = np.zeros((d, 1), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, 1), dtype=bool)
    exit_[1, 0] = True
    mats = _build_mats(o, h, l, c, entry, exit_)
    for core in ("off", "auto"):
        p = compile_portfolio([_make_strategy(quantity=10.0)], mats,
                              options={"use_prev_bar_for_entries": False}, initial_capital=10000.0)
        st = run_simulation(p, selector_mode="sequential", options={
            "exit_time": "next_close", "liquidate_on_end": False, "data_validation_mode": "warn",
            "bar_core": core})
        assert [int(t["exit_date"]) for t in st.trades[0]] == [3], core
        assert st.trades[0][0]["raw_exit_price"] == 101.0, core
        assert not bool(st.active[0, 0]), core
        assert not bool(st.pend_next_open_exits[0, 0]), core
        if core == "auto":
            assert st.core_path == "core", st.core_path
