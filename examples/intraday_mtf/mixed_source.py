"""Offline mixed-source example for a fine symbol and a Daily-only symbol.

The ``known-open`` run uses Daily open/close boundaries for ``COARSE`` and
observed 30-minute bars for ``FINE`` in one shared ledger.  The second run
uses a Daily ``H``/``L`` range for the coarse exit.  A Daily range does not
identify the intraday touch, so PhotonTest labels that timestamp and fill
timing as modeled at the first eligible fine event.  Neither case claims a
native tick timestamp or a provider quote.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


INITIAL_CAPITAL = 100_000.0


def synthetic_fine_source() -> pd.DataFrame:
    """Return observed 30-minute bars for the fine-only symbol."""
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
        for day in (6, 7, 8)
        for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0))
    )
    frame = pd.DataFrame(
        {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product(
            [labels, ["FINE"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="30m", bar_label="end", session="short")
    return frame


def synthetic_daily_source() -> pd.DataFrame:
    """Return the authoritative Daily-only source for ``COARSE``."""
    labels = pd.DatetimeIndex(["2025-01-06", "2025-01-07", "2025-01-08"])
    frame = pd.DataFrame(
        {
            "O": [99.0, 101.0, 103.0],
            "H": [101.0, 106.0, 109.0],
            "L": [98.0, 100.0, 102.0],
            "C": [100.0, 105.0, 108.0],
            "V": 10_000.0,
        },
        index=pd.MultiIndex.from_product(
            [labels, ["COARSE"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="1d", bar_label="end", session="short")
    return frame


def _coarse_strategy(**updates: object) -> AdvancedStrategy:
    fields: dict[str, object] = {
        "name": "coarse",
        "side": "long",
        "symbols": ["COARSE"],
        "session": "short",
        "decision_timeframe": "1d",
        "entry_setup": "BarDate == 20250106",
        "entry_time": "next_open",
        "exit_rule": "BarDate == 20250107",
        "exit_time": "next_open",
        "qty_type": "shares",
        "quantity": 100,
        "max_positions": 1,
    }
    fields.update(updates)
    return AdvancedStrategy(**fields)


def _fine_candidate() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="fine_candidate",
        side="long",
        symbols=["FINE"],
        decision_timeframe="30m",
        session="short",
        entry_setup="BarDate == 20250108 and BarTime == 830",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )


def _options(daily: pd.DataFrame) -> dict[str, Any]:
    return {
        "timeframe": "30m",
        "bars_per_session": 4,
        "sessions": {"short": "08:00 - 10:00"},
        "tf_data": {"1d": daily},
        "allocator_mode": "realtest",
        "selector_mode": "realtest",  # the Python engine keeps max_positions of a group only with it
        "stats_groups": [
            {
                "name": "Combined",
                "members": ["coarse", "fine_candidate"],
                "max_positions": 1,
            }
        ],
        "liquidate_on_end": True,
        "accounting_audit": True,
        "account_ledger_audit": True,
        "time_index_guard": "off",
    }


def run_known_open_example() -> list[dict[str, Any]]:
    """Run the known Daily-open/close control with the fine candidate."""
    result = run_backtest(
        [_coarse_strategy(), _fine_candidate()],
        synthetic_fine_source(),
        initial_capital=INITIAL_CAPITAL,
        options=_options(synthetic_daily_source()),
    )
    if not isinstance(result, list):
        raise TypeError(f"expected portfolio result list, got {type(result).__name__}")
    return result


def run_modeled_range_example() -> list[dict[str, Any]]:
    """Run the Daily-range control with explicitly modeled touch timing."""
    daily = synthetic_daily_source().copy()
    # Jan 7 closes below the limit; Jan 8's Daily high crosses it.  Daily H/L
    # cannot reveal the touch time, so the engine labels the first fine event.
    daily.loc[(pd.Timestamp("2025-01-07"), "COARSE"), ["H", "C"]] = [104.0, 104.0]
    return run_backtest(
        [
            _coarse_strategy(
                exit_rule="False", exit_limit="105", exit_limit_time="intraday"
            ),
            _fine_candidate(),
        ],
        synthetic_fine_source(),
        initial_capital=INITIAL_CAPITAL,
        options=_options(daily),
    )


def _by_name(results: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(result for result in results if result.get("strategy_name") == name)


def main() -> None:
    known = run_known_open_example()
    known_coarse = _by_name(known, "coarse")["trades"][0]
    known_fine = _by_name(known, "fine_candidate")["trades"][0]
    print("Mixed fine/Daily-only example; synthetic mechanics only.")
    print(
        "known-open: coarse "
        f"{known_coarse['entry_timestamp']} -> {known_coarse['exit_timestamp']} "
        f"({known_coarse['entry_timing_basis']}, {known_coarse['exit_timing_basis']}); "
        f"fine entry {known_fine['entry_timestamp']}"
    )

    modeled = run_modeled_range_example()
    modeled_coarse = _by_name(modeled, "coarse")["trades"][0]
    print(
        "modeled-range: Daily H/L cannot establish a fine touch timestamp; "
        f"first eligible fine event {modeled_coarse['exit_timestamp']} is labeled "
        f"{modeled_coarse['exit_timing_basis']}"
    )
    portfolio = _by_name(modeled, "PORTFOLIO")
    print(f"modeled-range final equity: {portfolio['final_equity']:.2f}")


if __name__ == "__main__":
    main()
