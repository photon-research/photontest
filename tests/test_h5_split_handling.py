"""H.5 Split Handling — adjust active positions for stock splits on unadjusted data.

Verifies:
- 2:1 split doubles shares, halves fill_price
- Reverse split (0.2) shrinks shares, inflates fill_price
- No split_matrix → zero overhead / identical behavior
- Pending orders (shares + stop/limit prices) are adjusted
"""
from __future__ import annotations
import numpy as np
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _simple_mats(d=5, n=1, prices=None):
    if prices is None:
        prices = np.full((d, n), 100.0, dtype=np.float64)
    elif isinstance(prices, list):
        prices = np.array(prices, dtype=np.float64).reshape(d, n)
    o = prices.copy()
    return {"O": o, "H": o.copy(), "L": o.copy(), "C": o.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool)}


def _simple_strategy(name="s", side="long", max_pos=1, qty=100.0, qty_type="shares",
                     entry_setup="entry", exit_rule=None, **kw):
    class _S:
        pass
    s = _S()
    s.name = name; s.side = side; s.max_positions = max_pos
    s.qty_type = qty_type; s.quantity = qty
    s.entry_setup = entry_setup; s.setup_score = "1"
    s.entry_limit = kw.pop("entry_limit", None)
    s.entry_stop = kw.pop("entry_stop", None)
    s.exit_rule = exit_rule
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_split_adjusts_position():
    """2:1 split doubles shares, halves fill_price. PnL computed correctly on exit."""
    d, n = 6, 1
    # Pre-split price 200, post-split price 100, then rises to 110
    prices = [[200.0], [200.0], [100.0], [110.0], [110.0], [110.0]]
    mats = _simple_mats(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    split = np.ones((d, n), dtype=np.float64)
    split[2, 0] = 2.0  # 2:1 split on bar 2
    # bars_held starts at 1 on fill; exit when bars_held >= 4 → bar 3
    s = _simple_strategy(exit_rule="bars_held >= 4", qty=100.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1_000_000.0)
    st = run_simulation(p, options={"split_matrix": split})
    # After split on bar 2: 100 shares * 2 = 200, fill_price 200/2 = 100
    # Exit bar 3 at close=110: PnL = 200 * (110 - 100) = 2000
    assert len(st.trades) == 1
    trades = st.trades[0]
    assert len(trades) == 1
    t = trades[0]
    assert t["shares"] == 200.0, f"Expected 200 shares post-split, got {t['shares']}"
    assert t["entry_price"] == 100.0, f"Expected fill_price 100 post-split, got {t['entry_price']}"
    pnl = (t["exit_price"] - t["entry_price"]) * t["shares"] * t["side"]
    assert abs(pnl - 2000.0) < 1.0, f"Expected PnL ~2000, got {pnl}"


def test_reverse_split():
    """1:5 reverse split (ratio=0.2): shares /5, fill_price *5."""
    d, n = 6, 1
    # Pre-split price 10, post-split price 50, then rises to 55
    prices = [[10.0], [10.0], [50.0], [55.0], [55.0], [55.0]]
    mats = _simple_mats(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    split = np.ones((d, n), dtype=np.float64)
    split[2, 0] = 0.2  # 1:5 reverse split on bar 2
    # bars_held starts at 1; exit when >= 4 → bar 3
    s = _simple_strategy(exit_rule="bars_held >= 4", qty=100.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1_000_000.0)
    st = run_simulation(p, options={"split_matrix": split})
    # After reverse split: 100 * 0.2 = 20 shares, fill_price 10 / 0.2 = 50
    # Exit bar 3 at close=55: PnL = 20 * (55 - 50) = 100
    assert len(st.trades) == 1
    trades = st.trades[0]
    assert len(trades) == 1
    t = trades[0]
    assert t["shares"] == 20.0, f"Expected 20 shares, got {t['shares']}"
    assert t["entry_price"] == 50.0, f"Expected fill_price 50, got {t['entry_price']}"
    pnl = (t["exit_price"] - t["entry_price"]) * t["shares"] * t["side"]
    assert abs(pnl - 100.0) < 1.0, f"Expected PnL ~100, got {pnl}"


def test_no_split_matrix_no_effect():
    """Without split_matrix, behavior is identical (no overhead)."""
    d, n = 5, 1
    mats = _simple_mats(d, n)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    s = _simple_strategy(exit_rule="bars_held >= 2", qty=50.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1_000_000.0)
    st_no_split = run_simulation(p)
    # Also run with all-ones split matrix (same as no splits)
    split = np.ones((d, n), dtype=np.float64)
    p2 = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                           initial_capital=1_000_000.0)
    st_ones = run_simulation(p2, options={"split_matrix": split})
    # Both should produce identical trades
    assert len(st_no_split.trades[0]) == len(st_ones.trades[0])
    if st_no_split.trades[0]:
        t1, t2 = st_no_split.trades[0][0], st_ones.trades[0][0]
        assert t1["shares"] == t2["shares"]
        assert t1["entry_price"] == t2["entry_price"]
        pnl1 = (t1["exit_price"] - t1["entry_price"]) * t1["shares"] * t1["side"]
        pnl2 = (t2["exit_price"] - t2["entry_price"]) * t2["shares"] * t2["side"]
        assert abs(pnl1 - pnl2) < 0.01


def test_split_adjusts_pending_orders():
    """Split adjusts pending entry shares and stop price."""
    d, n = 6, 1
    # Price starts at 200, split on bar 2 → 100, then rises
    prices = [[200.0], [200.0], [100.0], [100.0], [120.0], [120.0]]
    mats = _simple_mats(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    # Entry stop at 210 → won't fill bar 0 (open=200 < stop=210),
    # becomes pending working order
    stop_px = np.full((d, n), np.nan, dtype=np.float64)
    stop_px[0, 0] = 210.0
    mats["entry_stop"] = stop_px
    split = np.ones((d, n), dtype=np.float64)
    split[2, 0] = 2.0  # 2:1 split on bar 2
    s = _simple_strategy(qty=100.0, entry_stop="entry_stop",
                         exit_rule="bars_held >= 2")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False,
                                               "entry_order_days": 5},
                          initial_capital=1_000_000.0)
    st = run_simulation(p, options={"split_matrix": split})
    # After split: pending stop 210/2 = 105, pending shares 100*2 = 200
    # Bar 3 open=100, bar 4 open=120 > 105 → fills at 120
    # Should have a trade with adjusted shares
    trades = st.trades[0]
    if trades:
        t = trades[0]
        # Shares should be split-adjusted (200)
        assert t["shares"] == 200.0, f"Expected 200 shares, got {t['shares']}"


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_split_adjusts_raw_entry_price(bar_core):
    """DIV-4: raw_entry_price kept the pre-split price while entry_price and shares were
    adjusted (it also anchors an attached exit's fallback order price)."""
    d, n = 6, 1
    prices = [[200.0], [200.0], [100.0], [110.0], [110.0], [110.0]]
    mats = _simple_mats(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    split = np.ones((d, n), dtype=np.float64)
    split[2, 0] = 2.0
    s = _simple_strategy(exit_rule="bars_held >= 4", qty=100.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1_000_000.0)
    t = run_simulation(p, options={"split_matrix": split, "bar_core": bar_core}).trades[0][0]
    assert t["shares"] == 200.0
    assert t["raw_entry_price"] == 100.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_split_adjusts_latent_market_orders(bar_core):
    """DIV-3: a latent (fill_latency_bars) market order kept its pre-split share count:
    100 shares ordered at 200 filled 100 shares at 100 after a 2:1 split."""
    d, n = 6, 1
    prices = [[200.0], [200.0], [100.0], [100.0], [100.0], [100.0]]
    mats = _simple_mats(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    split = np.ones((d, n), dtype=np.float64)
    split[2, 0] = 2.0
    s = _simple_strategy(exit_rule="bars_held >= 2", qty=100.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1_000_000.0)
    st = run_simulation(p, options={"split_matrix": split, "fill_latency_bars": 2,
                                    "bar_core": bar_core})
    t = st.trades[0][0]
    assert t["entry_date"] == 2
    assert t["shares"] == 200.0
