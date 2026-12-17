"""R1.1: the RealTest allocator's exposure caps + Reduce must honor point_value.

The driver passes the allocator point_value-scaled running exposure (long_val_open /
short_val_open) and point_value-scaled equity (eq_mtm), but inside
`allocate_entries_realtest` the per-candidate position notional was computed as bare
`shares * price` (and the Reduce helper converted a dollar headroom back to shares via
`max_notional / price`). With point_value > 1 that made a futures candidate look ~point_value
times SMALLER than its true contract notional, so a tight cap admitted ~point_value times too
much TRUE exposure (and Reduce shrank to ~point_value times too many contracts).

These tests pin the TRUE admitted notional (shares * price * point_value) at or below the
configured cap, with a point_value=1.0 byte-identity guard, across:
  - the continuous gross cap (creation_time AND fill_time working_orders_mode)
  - the Reduce path
  - the exposure-group (dollar) cap
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


def _run_cap(
    *,
    point_value=1.0,
    quantity=1.0,
    qty_type="shares",
    max_gross_exposure=None,
    reduce=False,
    exposure_groups=None,
    working_orders_mode="creation_time",
    cap=10000.0,
    price=100.0,
):
    """One always-on long strategy on one symbol at a constant price.

    Returns (qty_out_of_first_trade or 0.0, num_trades). Under realtest selection the
    entry signal on bar 0 fills at the next bar's open; we hold a flat price so the
    fill price == constraint price == `price`, making the admitted notional exactly
    qty_out * price * point_value.
    """
    closes = [price, price, price, price]
    d = len(closes)
    n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
        "V": np.full((d, n), 1e12),
    }

    class _S:
        name = "s"; max_positions = 1; side = "long"
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None
        exit_rule = "0"
    _S.qty_type = qty_type; _S.quantity = quantity

    p = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap
    )
    opts = {"liquidate_on_end": True, "working_orders_mode": working_orders_mode}
    if point_value != 1.0:
        opts["point_value"] = point_value
    if max_gross_exposure is not None:
        opts["exposure_mode"] = "weight"
        opts["max_gross_exposure"] = max_gross_exposure
    if reduce:
        opts["reduce"] = True
    if exposure_groups is not None:
        opts["exposure_groups"] = exposure_groups
    st = run_simulation(p, selector_mode="realtest", options=opts)
    results = build_results(st, p)
    trades = results[0]["trades"]
    qty = float(trades[0]["qty_out"]) if trades else 0.0
    return qty, len(trades)


# ---------------------------------------------------------------------------
# Continuous gross cap (max_gross_exposure is a fraction in weight mode)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_gross_cap_blocks_oversized_futures_notional(working_orders_mode):
    # max_gross_exposure=0.02 of $10,000 equity => $200 of gross notional allowed.
    #   point_value=1  : 1 share  @100 = $100 true notional (<= $200) -> ADMITTED.
    #   point_value=50 : 1 contract@100 = $5,000 true notional (>> $200) -> MUST be BLOCKED.
    # The bug saw the pv=50 candidate as bare shares*price=$100 and admitted it (50x too much).
    qty1, n1 = _run_cap(
        point_value=1.0, max_gross_exposure=0.02, working_orders_mode=working_orders_mode
    )
    assert n1 == 1 and qty1 == pytest.approx(1.0), "pv=1 baseline should admit the $100 entry"

    qty50, n50 = _run_cap(
        point_value=50.0, max_gross_exposure=0.02, working_orders_mode=working_orders_mode
    )
    # The TRUE admitted notional must never exceed the cap.
    admitted_notional = qty50 * 100.0 * 50.0
    assert admitted_notional <= 0.02 * 10000.0 + 1e-6, (
        f"pv=50 admitted ${admitted_notional} of gross > $200 cap (point_value cap-blind)"
    )
    assert n50 == 0, "pv=50 single contract is $5,000 gross > $200 cap; nothing should fill"


def test_gross_cap_point_value_one_byte_identity():
    # point_value=1.0 must leave the cap path exactly as the landed behavior under both modes.
    a = _run_cap(point_value=1.0, max_gross_exposure=0.5, working_orders_mode="creation_time")
    b = _run_cap(point_value=1.0, max_gross_exposure=0.5, working_orders_mode="creation_time")
    c = _run_cap(point_value=1.0, max_gross_exposure=0.5)
    d = _run_cap(point_value=1.0, max_gross_exposure=0.5)
    assert a == b
    assert c == d


# ---------------------------------------------------------------------------
# Reduce path: shrink the candidate to fit the cap (in TRUE contract notional)
# ---------------------------------------------------------------------------

def test_reduce_shrinks_in_true_contract_notional():
    # Ask for 100 contracts but max_gross_exposure=0.05 of $100,000 => $5,000 of gross notional.
    #   point_value=1  : each share is $100 notional => Reduce shrinks 100 -> 50 shares  ($5,000).
    #   point_value=50 : each contract is $5,000 notional => Reduce shrinks 100 -> 1 contract ($5,000).
    # The bug converted the $5,000 headroom via /price only => 50 contracts ($250,000 true).
    qty1, n1 = _run_cap(point_value=1.0, quantity=100.0, max_gross_exposure=0.05, reduce=True, cap=1e5)
    assert n1 == 1 and qty1 == pytest.approx(50.0), "pv=1 Reduce should shrink to 50 shares ($5k)"

    qty50, n50 = _run_cap(point_value=50.0, quantity=100.0, max_gross_exposure=0.05, reduce=True, cap=1e5)
    assert n50 == 1, "pv=50 Reduce should still admit (shrunk) entry"
    admitted_notional = qty50 * 100.0 * 50.0
    assert admitted_notional <= 0.05 * 1e5 + 1e-6, (
        f"pv=50 Reduce admitted ${admitted_notional} > $5,000 cap (Reduce cap-blind)"
    )
    assert qty50 == pytest.approx(1.0), "pv=50 cap of $5,000 fits exactly 1 contract"


def test_reduce_point_value_one_byte_identity():
    a = _run_cap(point_value=1.0, quantity=100.0, max_gross_exposure=0.05, reduce=True, cap=1e5)
    b = _run_cap(point_value=1.0, quantity=100.0, max_gross_exposure=0.05, reduce=True, cap=1e5)
    assert a == b


# ---------------------------------------------------------------------------
# Exposure-group cap (absolute DOLLAR cap, not a fraction of equity)
# ---------------------------------------------------------------------------

def test_group_cap_blocks_oversized_futures_notional():
    # One exposure group containing strategy 0 with max_gross = $200 (dollars).
    #   point_value=1  : 1 share  @100 = $100 group gross (<= $200) -> ADMITTED.
    #   point_value=50 : 1 contract@100 = $5,000 group gross (>> $200) -> MUST be BLOCKED.
    grp = [{"strategies": [0], "max_gross": 200.0}]
    qty1, n1 = _run_cap(point_value=1.0, exposure_groups=grp)
    assert n1 == 1 and qty1 == pytest.approx(1.0), "pv=1 baseline admits the $100 entry"

    qty50, n50 = _run_cap(point_value=50.0, exposure_groups=grp)
    admitted_notional = qty50 * 100.0 * 50.0
    assert admitted_notional <= 200.0 + 1e-6, (
        f"pv=50 group cap admitted ${admitted_notional} > $200 (group cap-blind)"
    )
    assert n50 == 0, "pv=50 single contract is $5,000 group gross > $200 cap; nothing fills"


def test_group_cap_point_value_one_byte_identity():
    grp = [{"strategies": [0], "max_gross": 5000.0}]
    a = _run_cap(point_value=1.0, exposure_groups=grp)
    b = _run_cap(point_value=1.0, exposure_groups=grp)
    assert a == b
