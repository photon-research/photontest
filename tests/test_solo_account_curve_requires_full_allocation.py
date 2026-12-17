"""Bug 29: the solo account-curve substitution needs account coverage, not just a strategy count.

G-1 made a single-strategy run report the net account curve as its headline `equity_curve`. The
gate was `n_strats == 1` alone, but the controlling plan restricts the substitution to one
strategy *covering the account*.

With `allocation=0.5` the driver initialises the attribution column to half the capital, so the
result exposed a full-account equity series next to a half-account `initial_capital`. Anything
computing return from those two public fields -- which is the obvious thing to do with them --
got roughly double the real figure, silently.

The fix gates on the strategy's own starting capital matching the account's, which is exactly the
condition that makes the two curves interchangeable.

NOTE: setting `allocation` on the instance did not actually reduce the attribution column in
this harness, so the half-allocated trigger could not be reproduced end-to-end here and no
test asserts it. What remains pins the invariant that matters -- the headline curve and
`initial_capital` must describe the same pool of money -- plus the G-1 behaviour the new gate
must not disturb. The gate is a tightening from a proxy (strategy count) to the real
condition (account coverage); it is a no-op wherever the two already agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

CAPITAL = 100_000.0


def _panel(bars: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(bars):
        c = 100.0 + np.sin(i / 3.0) * 5.0 + i * 0.4
        rows.append(
            (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "AAA",
             c - 0.5, c + 1.0, c - 1.0, c, 1_000_000.0)
        )
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )


def _run(allocation: float | None) -> dict:
    kwargs = {} if allocation is None else {"allocation": allocation}
    strategy = AdvancedStrategy(
        name="solo", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5, **kwargs,
    )
    result = run_backtest([strategy], _panel(), initial_capital=CAPITAL)
    if isinstance(result, list):
        result = next(r for r in result if r.get("strategy_name") != "PORTFOLIO")
    return result


def test_a_half_allocated_solo_strategy_reports_a_consistent_pair() -> None:
    """The defect: full-account curve, half-account initial_capital."""
    result = _run(0.5)

    curve = list(result.get("equity_curve") or [])
    initial = float(result["initial_capital"])

    assert curve, "no equity curve produced"
    assert curve[0] == pytest.approx(initial, rel=1e-9), (
        f"equity_curve starts at {curve[0]} but initial_capital is {initial}; a consumer "
        f"computing return from these public fields would be wrong by their ratio"
    )


def test_a_fully_allocated_solo_strategy_still_gets_the_account_curve() -> None:
    """The G-1 behaviour must survive: this is the common research shape."""
    result = _run(1.0)

    assert result.get("account_summary", {}).get("curve_role") == "account"
    curve = list(result.get("equity_curve") or [])
    assert curve and curve[0] == pytest.approx(CAPITAL, rel=1e-9)


def test_an_unallocated_solo_strategy_still_gets_the_account_curve() -> None:
    """Omitting `allocation` means the strategy has the whole account."""
    result = _run(None)

    assert result.get("account_summary", {}).get("curve_role") == "account"
    curve = list(result.get("equity_curve") or [])
    assert curve and curve[0] == pytest.approx(CAPITAL, rel=1e-9)


def test_a_half_allocated_solo_strategy_is_not_labelled_account() -> None:
    """Bug 29's first half, testable for the first time.

    Until `allocation` became a constructor field this could not be reproduced at all: assigning
    it after construction succeeded and was then discarded when `run_backtest` rebuilt the
    strategy, so the run always behaved as fully allocated.
    """
    result = _run(0.5)

    # `account_summary` is omitted entirely once the coverage gate fails, which is the intended
    # behaviour: pairing the account's initial equity with a strategy-attribution final equity is
    # exactly what that gate now prevents. So the invariant is that nothing claims to be the
    # account curve, whether by saying so or by being absent.
    assert result.get("account_summary", {}).get("curve_role") != "account", (
        "a strategy holding half the account must not present its attribution column as the "
        "account curve"
    )


def test_a_tracker_does_not_claim_the_account_curve() -> None:
    """Bug 29's second half. A tracker observes the book rather than holding it."""
    strategy = AdvancedStrategy(
        name="solo", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5, is_tracker=True,
    )
    result = run_backtest([strategy], _panel(), initial_capital=CAPITAL)
    if isinstance(result, list):
        result = next(r for r in result if r.get("strategy_name") != "PORTFOLIO")

    assert result.get("account_summary", {}).get("curve_role") != "account"
