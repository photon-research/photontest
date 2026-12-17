from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _make_mats(opens, highs=None, lows=None, closes=None):
    o = np.array(opens, dtype=np.float64)
    if o.ndim == 1:
        o = o.reshape(-1, 1)
    h = np.array(highs if highs is not None else o, dtype=np.float64)
    l = np.array(lows if lows is not None else o, dtype=np.float64)
    c = np.array(closes if closes is not None else o, dtype=np.float64)
    if h.ndim == 1:
        h = h.reshape(-1, 1)
    if l.ndim == 1:
        l = l.reshape(-1, 1)
    if c.ndim == 1:
        c = c.reshape(-1, 1)
    d, n = o.shape
    return {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
    }


def _constant_mats(d: int, n: int, price: float):
    px = np.full((d, n), price, dtype=np.float64)
    return _make_mats(px)


def _simple_strategy(
    name: str = "s",
    *,
    side: str = "long",
    max_pos: int = 10,
    qty: float = 1.0,
    qty_type: str = "shares",
    entry_setup: str = "entry",
    setup_score: str = "1",
    exit_rule: str | None = None,
    **kwargs,
):
    class _S:
        pass

    strat = _S()
    strat.name = name
    strat.side = side
    strat.max_positions = max_pos
    strat.qty_type = qty_type
    strat.quantity = qty
    strat.entry_setup = entry_setup
    strat.setup_score = setup_score
    strat.entry_limit = kwargs.pop("entry_limit", None)
    strat.entry_stop = kwargs.pop("entry_stop", None)
    strat.exit_rule = exit_rule
    for key, value in kwargs.items():
        setattr(strat, key, value)
    return strat


def test_entry_score_and_qty_final_interact_under_cash_pressure():
    d, n = 2, 3
    mats = _constant_mats(d, n, price=10.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry

    setup_score = np.zeros((d, n), dtype=np.float64)
    setup_score[0, :] = [3.0, 2.0, 1.0]
    mats["setup_score"] = setup_score

    entry_score = np.zeros((d, n), dtype=np.float64)
    entry_score[0, :] = [1.0, 2.0, 3.0]
    mats["entry_score"] = entry_score

    final_qty = np.zeros((d, n), dtype=np.float64)
    final_qty[0, :] = [1.0, 2.0, 3.0]
    mats["final_qty"] = final_qty

    strat = _simple_strategy(
        qty=1.0,
        setup_score="setup_score",
        entry_score="entry_score",
        qty_final="final_qty",
    )
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=30.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"slippage_bps": 0.0, "fee_bps": 0.0},
    )

    filled = set(np.where(state.active[0])[0])
    assert filled == {2}
    assert state.shares[0, 2] == pytest.approx(3.0)


def test_mae_mfe_persist_through_partial_exits():
    mats = _make_mats(
        opens=[100.0, 100.0, 100.0, 100.0, 100.0],
        highs=[100.0, 105.0, 115.0, 100.0, 100.0],
        lows=[100.0, 90.0, 95.0, 100.0, 100.0],
        closes=[100.0, 100.0, 100.0, 100.0, 100.0],
    )
    entry = np.zeros((5, 1), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry

    strat = _simple_strategy(
        qty=100.0,
        exit_rule="bars_held >= 2",
        exit_qty="if(exit_num >= 1, 1.0, 0.5)",
    )
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000_000.0,
    )
    state = run_simulation(
        portfolio,
        options={"slippage_bps": 0.0, "fee_bps": 0.0, "track_excursions": True, "exit_time": "this_close"},
    )

    trades = state.trades[0]
    assert len(trades) == 2
    assert trades[0]["partial"] is True
    assert trades[-1]["partial"] is False
    assert all("mae" in trade and "mfe" in trade for trade in trades)
    assert trades[-1]["mae"] == pytest.approx(-0.10)
    assert trades[-1]["mfe"] == pytest.approx(0.15)


def test_split_adjustment_preserves_excursion_tracking():
    mats = _make_mats(
        opens=[[200.0], [200.0], [100.0], [110.0], [110.0], [110.0]],
        highs=[[200.0], [200.0], [110.0], [110.0], [110.0], [110.0]],
        lows=[[200.0], [200.0], [90.0], [90.0], [110.0], [110.0]],
        closes=[[200.0], [200.0], [100.0], [110.0], [110.0], [110.0]],
    )
    entry = np.zeros((6, 1), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry

    split = np.ones((6, 1), dtype=np.float64)
    split[2, 0] = 2.0

    strat = _simple_strategy(qty=100.0, exit_rule="bars_held >= 4")
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000_000.0,
    )
    state = run_simulation(
        portfolio,
        options={
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
            "track_excursions": True,
            "split_matrix": split,
        },
    )

    trades = state.trades[0]
    assert len(trades) == 1
    trade = trades[0]
    assert trade["shares"] == pytest.approx(200.0)
    assert trade["entry_price"] == pytest.approx(100.0)
    assert trade["mae"] == pytest.approx(-0.10)
    assert trade["mfe"] == pytest.approx(0.10)


def test_split_adjustment_preserves_trailing_watermark_snapshot():
    mats = _make_mats(
        opens=[[200.0], [200.0], [100.0], [100.0]],
        highs=[[200.0], [200.0], [100.0], [100.0]],
        lows=[[200.0], [200.0], [100.0], [100.0]],
        closes=[[200.0], [200.0], [100.0], [100.0]],
    )
    entry = np.zeros((4, 1), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry

    split = np.ones((4, 1), dtype=np.float64)
    split[2, 0] = 2.0

    strat = _simple_strategy(qty=1.0, exit_rule="high_since_entry < 150")
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000_000.0,
    )
    state = run_simulation(
        portfolio,
        options={
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
            "split_matrix": split,
            "exit_time": "next_open",
        },
    )

    trades = state.trades[0]
    assert len(trades) == 1
    trade = trades[0]
    # 8b C: the bar-1 decision read the high since entry in its own units (200, not the split's 100): the exit is
    # decided at the bar-2 close (100 < 150) and fills at the bar-3 open (it was bar 2 with the mixed units)
    assert trade["exit_date"] == 3
    assert trade["raw_exit_price"] == pytest.approx(100.0)


def test_all_landed_phase_h_features_work_together():
    mats = _make_mats(
        opens=[
            [200.0, 200.0],
            [200.0, 200.0],
            [200.0, 100.0],
            [200.0, 110.0],
            [200.0, 110.0],
        ],
        highs=[
            [200.0, 200.0],
            [200.0, 200.0],
            [200.0, 120.0],
            [200.0, 110.0],
            [200.0, 110.0],
        ],
        lows=[
            [200.0, 200.0],
            [200.0, 200.0],
            [200.0, 90.0],
            [200.0, 100.0],
            [200.0, 110.0],
        ],
        closes=[
            [200.0, 200.0],
            [200.0, 200.0],
            [200.0, 100.0],
            [200.0, 110.0],
            [200.0, 110.0],
        ],
    )
    entry = np.zeros((5, 2), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry

    setup_score = np.zeros((5, 2), dtype=np.float64)
    setup_score[0, :] = [3.0, 1.0]
    mats["setup_score"] = setup_score

    entry_score = np.zeros((5, 2), dtype=np.float64)
    entry_score[0, :] = [1.0, 2.0]
    mats["entry_score"] = entry_score

    final_qty = np.zeros((5, 2), dtype=np.float64)
    final_qty[0, :] = [4.0, 4.0]
    mats["final_qty"] = final_qty

    split = np.ones((5, 2), dtype=np.float64)
    split[2, 1] = 2.0

    strat = _simple_strategy(
        qty=1.0,
        setup_score="setup_score",
        entry_score="entry_score",
        qty_final="final_qty",
        exit_rule="bars_held >= 3",
        exit_qty="if((fill_qty >= 8) & (exit_num == 0), 0.5, 1.0)",
    )
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=800.0,
    )
    state = run_simulation(
        portfolio,
        options={
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
            "track_excursions": True,
            "split_matrix": split,
        },
    )

    trades = state.trades[0]
    assert len(trades) == 2
    assert trades[0]["partial"] is True
    assert trades[0]["shares"] == pytest.approx(4.0)
    assert trades[-1]["partial"] is False
    assert trades[-1]["shares"] == pytest.approx(4.0)
    assert trades[-1]["entry_price"] == pytest.approx(100.0)
    assert trades[-1]["mae"] == pytest.approx(-0.10)
    assert trades[-1]["mfe"] == pytest.approx(0.20)


def test_entry_score_is_respected_with_realtest_allocator():
    d, n = 2, 3
    mats = _constant_mats(d, n, price=50.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry

    setup_score = np.zeros((d, n), dtype=np.float64)
    setup_score[0, :] = [3.0, 2.0, 1.0]
    mats["setup_score"] = setup_score

    entry_score = np.zeros((d, n), dtype=np.float64)
    entry_score[0, :] = [1.0, 2.0, 3.0]
    mats["entry_score"] = entry_score

    strat = _simple_strategy(qty=1.0, setup_score="setup_score", entry_score="entry_score")
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={"slippage_bps": 0.0, "fee_bps": 0.0},
    )

    filled = set(np.where(state.active[0])[0])
    assert filled == {1, 2}


def test_qty_final_uses_adjusted_size_with_commission_model():
    mats = _constant_mats(4, 1, price=100.0)
    entry = np.zeros((4, 1), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry

    strat = _simple_strategy(qty=10.0, exit_rule="bars_held >= 2", qty_final="2")
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    state = run_simulation(
        portfolio,
        options={
            "fee_model": "commission",
            "entry_fee_rate": 100.0,
            "exit_fee_rate": 100.0,
            "commission_fixed": 0.0,
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
        },
    )

    trades = state.trades[0]
    assert len(trades) == 1
    assert trades[0]["shares"] == pytest.approx(2.0)
    assert float(state.cash[0]) == pytest.approx(996.0, rel=1e-6)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(("qty_type", "qty", "qty_final", "expected"), [
    ("shares", 10.0, "7.8", 7.0),      # shares: the value itself, floored to the step
    ("percent", 0.1, "0.078", 78.0),   # 7.8% of 100,000 at 100
    ("money", 10_000.0, "7.8", 0.0),   # $7.8 at 100 floors to 0: no entry
    ("money", 10_000.0, "7800", 78.0),
])
def test_qty_final_is_in_the_qty_type_units(bar_core, qty_type, qty, qty_final, expected):
    # SB-8 (RealTest job 3194a4b8): QtyFinal is in QtyType units, converted like Quantity
    # before the step floor; it used to be read as shares whatever the QtyType.
    mats = _constant_mats(4, 1, price=100.0)
    entry = np.zeros((4, 1), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    strat = _simple_strategy(qty=qty, qty_type=qty_type, exit_rule="bars_held >= 2",
                             qty_final=qty_final)
    portfolio = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0)
    state = run_simulation(portfolio, options={"slippage_bps": 0.0, "fee_bps": 0.0,
                                               "qty_round_step": 1.0, "bar_core": bar_core})
    shares = [t["shares"] for t in state.trades[0]]
    assert shares == ([expected] if expected else [])
    assert state.core_path == ("core" if bar_core == "auto" else None) or bar_core == "off"


def test_split_adjusts_pending_orders_in_creation_time_mode():
    mats = _make_mats(
        opens=[[200.0], [200.0], [100.0], [100.0], [120.0], [120.0]],
        highs=[[200.0], [200.0], [100.0], [100.0], [120.0], [120.0]],
        lows=[[200.0], [200.0], [100.0], [100.0], [120.0], [120.0]],
        closes=[[200.0], [200.0], [100.0], [100.0], [120.0], [120.0]],
    )
    entry = np.zeros((6, 1), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry

    entry_stop = np.full((6, 1), np.nan, dtype=np.float64)
    entry_stop[0, 0] = 210.0
    mats["entry_stop"] = entry_stop

    split = np.ones((6, 1), dtype=np.float64)
    split[2, 0] = 2.0

    strat = _simple_strategy(
        qty=100.0,
        entry_stop="entry_stop",
        # R3: split coverage preserves the original one-complete-bar hold scenario.
        exit_rule="bars_held >= 1",
    )
    portfolio = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False, "entry_order_days": 5},
        initial_capital=1_000_000.0,
    )
    state = run_simulation(
        portfolio,
        options={
            "split_matrix": split,
            "working_orders_mode": "creation_time",
            "entry_order_days": 5,
            "exit_time": "this_close",
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
        },
    )

    trades = state.trades[0]
    assert len(trades) == 1
    assert trades[0]["shares"] == pytest.approx(200.0)
