"""Entry commissions must be charged on the RealTest creation-time frozen-share path.

Regression for the per-fill commission-quote change (08a2b4a9): the quote was
initialized to 0.0 and only computed inside the enforce_constraints_ block, but the
RealTest creation_time path commits fills with enforce_constraints_=False (the
allocator already froze the shares), so the 0.0 sentinel was treated as an
authoritative quote and EVERY entry commission was booked as $0 in exactly the
RT-parity configuration rts_import produces (fee_model="commission"). Exit
commissions still charged, so aggregates looked plausible while PnL was overstated
by the entry-side commissions. The sentinel is now None (= not yet quoted).
"""

from __future__ import annotations

import pandas as pd
import pytest

import photontest as ptmod
from photontest.engine.run import run_backtest
from photontest.rts_import import normalize_pt_expr


def _fixture() -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", "2024-01-31", freq="B")
    rows = [(day, "TEST", 100.0, 101.0, 99.0, 100.0, 1_000_000.0) for day in dates]
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(
        ["date", "symbol"]
    )


def _strategy(commission_expr: str) -> ptmod.AdvancedStrategy:
    return ptmod.AdvancedStrategy(
        name="ct_comm",
        side="long",
        entry_setup=normalize_pt_expr("BarDate = 20240110"),
        exit_rule=normalize_pt_expr("BarDate = 20240112"),
        qty_type="shares",
        quantity=100.0,
        max_positions=1,
        commission=normalize_pt_expr(commission_expr),
    )


@pytest.mark.parametrize(
    ("expression", "expected_roundtrip_commission"),
    [
        ("7", 14.0),               # per order: 7 entry + 7 exit
        ("0.01 * Shares", 2.0),    # per share: 1 entry + 1 exit on 100 shares
    ],
)
def test_creation_time_realtest_path_charges_entry_commission(
    expression: str, expected_roundtrip_commission: float
) -> None:
    """Constant-price fixture => trade profit is exactly minus total commission.

    Under the regression, profit was only minus the EXIT commission (entry booked $0),
    so per-order '7' produced -7.00 instead of -14.00.
    """
    options = {
        "fee_model": "commission",
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "working_orders_mode": "creation_time",
    }
    result = run_backtest(_strategy(expression), _fixture(), 100_000.0, options)
    trades = result.get("trades") or []
    assert len(trades) == 1, trades
    trade = trades[0]
    entry_c = float(trade["entry_commission"])
    exit_c = float(trade["exit_commission"])
    assert entry_c > 0.0, "entry commission booked as $0 on the creation-time path"
    total = entry_c + exit_c
    assert total == pytest.approx(expected_roundtrip_commission, abs=0.005), (
        f"round-trip commission {total} != {expected_roundtrip_commission} "
        f"(entry {entry_c}, exit {exit_c})"
    )


def test_creation_time_matches_default_path_commission() -> None:
    """The creation-time frozen-share path and the default path must charge the SAME
    commission for the same trade - two code paths, one economic quantity."""
    default_run = run_backtest(_strategy("7"), _fixture(), 100_000.0, {"fee_model": "commission"})
    ct_run = run_backtest(
        _strategy("7"),
        _fixture(),
        100_000.0,
        {
            "fee_model": "commission",
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
    )
    d_trades, c_trades = default_run.get("trades") or [], ct_run.get("trades") or []
    assert len(d_trades) == 1 and len(c_trades) == 1
    for key in ("entry_commission", "exit_commission"):
        assert float(c_trades[0][key]) == pytest.approx(float(d_trades[0][key]), abs=1e-9), key
