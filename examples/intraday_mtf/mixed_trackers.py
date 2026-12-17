"""Offline mixed-clock example with an analytics-only Daily tracker.

The real ``Daily`` and ``Hourly`` strategies share the account.  ``DailyBuyHold``
uses the same V3 lifecycle and source bars, but ``is_tracker=True`` keeps its
analytic position and net performance out of the real account.

The source and engine recipe are imported from ``daily_daily_hourly.py`` so this
example stays a small mechanics demonstration without provider or broker input.
It is not a profitability claim.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.intraday_mtf.daily_daily_hourly import (
    ENGINE_OPTIONS as DAILY_ENGINE_OPTIONS,
    synthetic_hourly_data,
)
from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


INITIAL_CAPITAL = 100_000.0
REAL_STRATEGY_NAMES = ("Daily", "Hourly")
TRACKER_NAME = "DailyBuyHold"

# Reuse the established three-bar hourly session recipe.  The group describes
# account participants; the tracker keeps its own strategy-local limits without
# reserving account capacity.
ENGINE_OPTIONS: dict[str, Any] = deepcopy(DAILY_ENGINE_OPTIONS)
ENGINE_OPTIONS["stats_groups"]["Combined"]["members"] = list(REAL_STRATEGY_NAMES)


def _common_strategy_fields() -> dict[str, Any]:
    return {
        "side": "long",
        "qty_type": "shares",
        "quantity": 1,
        "max_positions": 1,
        "commission_fixed": 0.5,
        "slippage": "0",
    }


def strategies(*, include_tracker: bool = True) -> list[AdvancedStrategy]:
    """Build the two account strategies and, optionally, the Daily tracker."""
    common = _common_strategy_fields()
    real = [
        AdvancedStrategy(
            name="Daily",
            decision_timeframe="1d",
            entry_setup="BarDate == 20250106",
            entry_time="this_close",
            exit_rule="BarDate == 20250107",
            exit_time="this_close",
            **common,
        ),
        AdvancedStrategy(
            name="Hourly",
            decision_timeframe="1h",
            entry_setup="BarDate == 20250106 and BarTime == 900",
            entry_time="this_close",
            exit_rule="BarTime == 1000",
            exit_time="this_close",
            **common,
        ),
    ]
    if not include_tracker:
        return real
    return [
        *real,
        AdvancedStrategy(
            name=TRACKER_NAME,
            decision_timeframe="1d",
            entry_setup="BarDate == 20250106",
            entry_time="this_close",
            exit_rule="False",
            is_tracker=True,
            **common,
        ),
    ]


def _run(strat_list: list[AdvancedStrategy]) -> list[dict[str, Any]]:
    result = run_backtest(
        strat_list,
        synthetic_hourly_data(),
        initial_capital=INITIAL_CAPITAL,
        options=deepcopy(ENGINE_OPTIONS),
    )
    if not isinstance(result, list):
        raise TypeError(f"expected portfolio result list, got {type(result).__name__}")
    return result


def _by_name(results: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(result for result in results if result.get("strategy_name") == name)


def _assert_real_account_unchanged(
    baseline: list[dict[str, Any]], with_tracker: list[dict[str, Any]]
) -> None:
    """Require exact account parity when the analytics-only strategy is added."""
    baseline_portfolio = _by_name(baseline, "PORTFOLIO")
    tracker_portfolio = _by_name(with_tracker, "PORTFOLIO")
    np.testing.assert_array_equal(
        tracker_portfolio["equity_curve"], baseline_portfolio["equity_curve"]
    )
    assert tracker_portfolio["trades"] == baseline_portfolio["trades"]


def _net_profit(result: dict[str, Any]) -> float:
    """Return net performance on the result's declared capital basis."""
    return float(result["final_equity"]) - float(result["initial_capital"])


def run_example() -> list[dict[str, Any]]:
    """Run the mixed-clock account plus tracker and assert account isolation."""
    baseline = _run(strategies(include_tracker=False))
    with_tracker = _run(strategies())
    _assert_real_account_unchanged(baseline, with_tracker)

    tracker = _by_name(with_tracker, TRACKER_NAME)
    assert tracker["is_tracker"] is True
    assert tracker["trades"]
    return with_tracker


def main() -> None:
    results = run_example()
    real_account = _by_name(results, "PORTFOLIO")
    analytic_tracker = _by_name(results, TRACKER_NAME)
    print("Mixed-clock tracker example; synthetic mechanics only, not performance evidence.")
    print(
        f"Real account net profit: {_net_profit(real_account):+.2f} "
        f"(final equity {real_account['final_equity']:.2f})"
    )
    print(
        f"Tracker net profit: {_net_profit(analytic_tracker):+.2f} "
        f"(final equity {analytic_tracker['final_equity']:.2f})"
    )
    for name in (*REAL_STRATEGY_NAMES, TRACKER_NAME):
        row = _by_name(results, name)
        print(f"{name}: {len(row['trades'])} trade(s)")


if __name__ == "__main__":
    main()
