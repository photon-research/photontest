"""Phase 2 (3.a): order-price minimum-lookback engine option.

`entry_order_price_min_lookback` controls how many prior bars an order-price expression's lookback
function (Highest/Lowest/HHV/LLV) needs before the order arms, under the RT entry-time defaults with the opt-in
`entry_order_price_requires_full_lookback=True` (off by default since 1h: RealTest holds no such price):
  * "full" (default)  — require the authored window (current RT behavior, byte-identical).
  * int n             — arm once n prior bars exist (the "min 20 of 50" control).
  * int 0             — no masking; arm from the first bar.
Multiple lookback functions OR together → masked until the largest requirement is met.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio


def _entry_stop_prices(min_lb, rows: int = 6):
    """Compile a one-symbol strategy whose entry_stop is Highest(H,3); return its per-bar stops.

    `highest_H_3` is supplied as a distinct ramp (100,101,…) so masked vs armed rows are obvious.
    """
    h = np.arange(10.0, 10.0 + rows, dtype=np.float64).reshape(rows, 1)
    hh3 = (100.0 + np.arange(rows, dtype=np.float64)).reshape(rows, 1)
    mats = {"C": np.ones((rows, 1), dtype=np.float64), "H": h, "highest_H_3": hh3}

    class _S:
        name = "s"; side = "long"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "C > 0"; setup_score = None
        entry_limit = None; entry_stop = "Highest(H,3)"
        entry_time = None; exit_rule = "0"

    opts = {"use_prev_bar_for_entries": False, "allocator_mode": "realtest",
            "entry_order_price_requires_full_lookback": True}
    if min_lb is not None:
        opts["entry_order_price_min_lookback"] = min_lb
    p = compile_portfolio([_S()], mats, options=opts, initial_capital=1000.0)
    return p.strategies[0].entry_stop[:, 0]


# NOTE: entry orders use the prior bar's computed price, so entry_stop[i] = resolved[i-1]
# (index 0 is always NaN from that structural shift). The min-lookback masking sets additional early
# rows to NaN; these assertions check the resulting armed/masked pattern after that shift.
def test_full_default_masks_until_authored_window():
    px = _entry_stop_prices("full")
    assert np.isnan(px[0]) and np.isnan(px[1]) and np.isnan(px[2])  # window 3 → masked through bar 2
    assert px[3] == 102.0 and px[4] == 103.0 and px[5] == 104.0      # armed from bar 3


def test_option_absent_is_byte_identical_to_full():
    absent = _entry_stop_prices(None)
    full = _entry_stop_prices("full")
    assert np.array_equal(np.isnan(absent), np.isnan(full))
    assert np.array_equal(np.nan_to_num(absent), np.nan_to_num(full))


def test_min_lookback_arms_earlier_than_window():
    px = _entry_stop_prices(2)
    assert np.isnan(px[0]) and np.isnan(px[1])  # require 2 → masked through bar 1
    assert px[2] == 101.0 and px[3] == 102.0    # armed one bar earlier than "full"


def test_min_lookback_zero_arms_as_early_as_possible():
    px = _entry_stop_prices(0)
    # no lookback masking; only the structural prior-bar shift leaves bar 0 NaN.
    assert np.isnan(px[0])
    assert px[1] == 100.0 and px[2] == 101.0 and px[3] == 102.0


def test_min_lookback_larger_than_window_delays_arming():
    px = _entry_stop_prices(5)
    assert all(np.isnan(px[i]) for i in range(5))  # require 5 → masked through bar 4
    assert px[5] == 104.0                            # armed at bar 5 (later than "full")


def test_invalid_min_lookback_raises():
    with pytest.raises(ValueError, match="entry_order_price_min_lookback"):
        _entry_stop_prices(-1)
    with pytest.raises(ValueError, match="entry_order_price_min_lookback"):
        _entry_stop_prices("twenty")
    with pytest.raises(ValueError, match="entry_order_price_min_lookback"):
        _entry_stop_prices(True)  # bool must not be silently treated as 1


def test_multi_lookback_uses_max_requirement():
    rows = 7
    h = np.arange(10.0, 10.0 + rows, dtype=np.float64).reshape(rows, 1)
    l = np.arange(5.0, 5.0 + rows, dtype=np.float64).reshape(rows, 1)
    mats = {
        "C": np.ones((rows, 1), dtype=np.float64), "H": h, "L": l,
        "highest_H_5": (100.0 + np.arange(rows, dtype=np.float64)).reshape(rows, 1),
        "lowest_L_2": (50.0 + np.arange(rows, dtype=np.float64)).reshape(rows, 1),
    }

    class _S:
        name = "s"; side = "long"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "C > 0"; setup_score = None
        entry_limit = None; entry_stop = "Highest(H,5) - Lowest(L,2)"
        entry_time = None; exit_rule = "0"

    p = compile_portfolio(
        [_S()], mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest",
                 "entry_order_price_requires_full_lookback": True},
        initial_capital=1000.0,
    )
    px = p.strategies[0].entry_stop[:, 0]
    # "full" → max(window) = H's 5 dominates: masked rows 0..4, armed 5,6.
    assert all(np.isnan(px[i]) for i in range(5))
    assert np.isfinite(px[5]) and np.isfinite(px[6])


def test_min_lookback_deterministic():
    a = _entry_stop_prices(2)
    b = _entry_stop_prices(2)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(np.nan_to_num(a), np.nan_to_num(b))
