"""G-1: a solo run's headline equity curve must be the account curve, not the gross one.

`results.py` labels the single-strategy curve `equity_curve_role="account"`, but it was
sourced from the per-strategy **attribution** column, which the driver builds as
`init + realized + unrealized` with realized **gross** — commissions are debited straight from
cash instead. So the commonest research shape reported equity overstated by the entire
commission bill, and `metrics/calculator.py` consumed it.

Measured before the fix: a run paying 1,200.00 in commission reported 1,141,923.31 against a
true 1,140,723.31 — off by exactly the commission — while `closure_residual` reported
-1,200.00 and had zero consumers anywhere in the tree.

This is not an engine-economics change: the correct array (`port_curve`) was already computed
in the same function, so the fix selects it rather than recomputing anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.metrics import MetricsCalculator

INITIAL = 1_000_000.0


def _panel(bars: int = 60) -> pd.DataFrame:
    rows = []
    for s_i, sym in enumerate(("AAA", "BBB")):
        base = 50.0 + 10.0 * s_i
        for i in range(bars):
            c = base + np.sin(i / 3.0 + s_i) * 3.0 + i * 0.1
            rows.append(
                (pd.Timestamp("2021-01-01") + pd.Timedelta(days=i), sym,
                 c - 0.2, c + 0.6, c - 0.6, c, 1_000_000.0)
            )
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )


def _solo(**options):
    strat = AdvancedStrategy(
        name="solo", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 3",
        max_positions=2, qty_type="percent", quantity=0.3,
    )
    res = run_backtest(
        [strat], _panel(), initial_capital=INITIAL,
        options={"accounting_audit": True, "liquidate_on_end": True, **options},
    )
    return res[0] if isinstance(res, list) else res


def _commissions(result) -> float:
    return sum(
        float(t.get("entry_commission") or 0.0) + float(t.get("exit_commission") or 0.0)
        for t in (result.get("trades") or [])
    )


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"fee_model": "commission", "commission_fixed": 25.0}, id="commission_fixed"),
        pytest.param({"fee_model": "commission", "commission_fixed": 3.0}, id="small_commission"),
    ],
)
def test_solo_equity_curve_is_net_of_commission(options) -> None:
    """The headline curve must not be the gross column when costs are charged."""
    result = _solo(**options)
    paid = _commissions(result)

    assert paid > 0.0, "fixture charged no commission, so this proves nothing"
    assert result["equity_curve_role"] == "account"

    gross_end = float(result["equity_curve_alloc"][-1])
    account_end = float(result["equity_curve"][-1])

    assert account_end == pytest.approx(gross_end - paid, abs=1e-6), (
        f"headline curve is off by {gross_end - account_end:,.2f} against {paid:,.2f} of "
        "commission; it is still the gross attribution column"
    )
    assert float(result["final_equity"]) == pytest.approx(account_end, abs=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"fee_model": "commission", "commission_fixed": 25.0}, id="commission"),
        pytest.param({"slippage_bps": 10.0, "fee_bps": 5.0}, id="bps_costs"),
        pytest.param({}, id="no_costs"),
    ],
)
def test_closure_residual_is_zero_for_a_solo_account(options) -> None:
    """The detector that caught this must now agree.

    `closure_residual` equalled the omitted charge exactly, correctly signed, and nothing read
    it. It is the cheapest possible check that the headline curve really closes.
    """
    result = _solo(**options)
    summary = result.get("account_summary") or {}

    assert summary, "solo result carries no account_summary"
    assert summary.get("closure_status") == "closed", summary
    assert summary.get("closure_residual") == pytest.approx(0.0, abs=1e-6), (
        f"account does not close: residual {summary.get('closure_residual')}"
    )


def test_the_gross_attribution_column_is_still_available() -> None:
    """Attribution consumers must not lose the gross series.

    `tests/test_engine_realism_accounting_identity.py` pins the deliberately-gross
    per-strategy contract; this fix must not disturb it, only stop mislabelling it.
    """
    result = _solo(fee_model="commission", commission_fixed=25.0)

    alloc = result["equity_curve_alloc"]
    assert alloc and all(np.isfinite(alloc))
    assert float(alloc[-1]) > float(result["equity_curve"][-1]), (
        "the alloc column should still be the gross one, above the net account curve"
    )


def test_a_costless_run_leaves_both_curves_identical() -> None:
    """With nothing to deduct, the distinction must vanish — otherwise the fix moved numbers."""
    result = _solo()

    assert _commissions(result) == pytest.approx(0.0, abs=1e-9)
    assert float(result["equity_curve"][-1]) == pytest.approx(
        float(result["equity_curve_alloc"][-1]), abs=1e-6
    )


def test_trade_metrics_count_net_outcomes_after_commission() -> None:
    result = _solo(fee_model="commission", commission_fixed=1_000.0)
    trades = result["trades"]
    flipped = [trade for trade in trades if trade["gross_pnl"] > 0.0 > trade["pnl"]]

    assert flipped, "fixture has no gross winner turned into a net loser"
    assert all(
        trade["pnl"]
        == pytest.approx(trade["gross_pnl"] - trade["direct_costs"], abs=1e-8)
        for trade in trades
    )

    metrics = MetricsCalculator(result).calculate_all()
    net_wins = sum(trade["pnl"] > 0.0 for trade in trades)
    assert metrics["PctWins"] == pytest.approx(net_wins / len(trades))
