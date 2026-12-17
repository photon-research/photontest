"""Runnable mixed-clock example using one deterministic hourly source.

The three strategies share one account and a Combined MaxSameSym cap:

* ``DailyLimit`` creates a daily decision with a resting intraday limit.
* ``DailyNextOpen`` creates a daily decision filled at the next session open.
* ``Hourly`` evaluates and fills at an hourly boundary.

Run from the PhotonTest checkout with ``.venv/bin/python
examples/intraday_mtf/daily_daily_hourly.py``.  The prices are synthetic and
there is no provider, broker, or native RealTest dependency.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategies_from_config,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.run import run_backtest
from photontest.rts_import import import_rts


RTS_PATH = Path(__file__).with_name("daily_daily_hourly.rts")
INITIAL_CAPITAL = 100_000.0
# The source has three end-labelled hourly bars per synthetic session.  The
# explicit session convention keeps the example independent of a provider.
ENGINE_OPTIONS: dict[str, Any] = {
    "timeframe": "1h",
    "bars_per_session": 3,
    "time_index_guard": "off",
    "liquidate_on_end": True,
    "allocator_mode": "realtest",
    "selector_mode": "realtest",
    "fee_model": "commission",
    "stats_groups": {
        "Combined": {
            "members": ["DailyLimit", "DailyNextOpen", "Hourly"],
            "max_same_symbol": 2,
        }
    },
}


def synthetic_hourly_data() -> pd.DataFrame:
    """Return nine end-labelled hourly bars over three identical sessions."""
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:00"
        for day in (6, 7, 8)
        for hour in (9, 10, 11)
    )
    # Day 2's second bar touches DailyLimit's 98 limit, proving the order rests
    # past the first source bar. Day 3 opens at 106 for DailyNextOpen. The first
    # session proves the hourly trade separately.
    frame = pd.DataFrame(
        {
            "O": [100, 101, 102, 103, 104, 105, 106, 107, 108],
            "H": [101, 102, 104, 105, 106, 107, 108, 109, 110],
            "L": [99, 100, 101, 102, 98, 104, 105, 106, 107],
            "C": [100, 101, 103, 104, 105, 106, 107, 108, 109],
            "V": [1000.0] * len(labels),
        },
        index=pd.MultiIndex.from_product(
            [labels, ["SYNTH"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _common_strategy_fields() -> dict[str, Any]:
    return {
        "side": "long",
        "qty_type": "shares",
        "quantity": 1,
        "max_positions": 1,
        "commission_fixed": 0.5,
        "slippage": "0",
    }


def python_strategies() -> list[AdvancedStrategy]:
    """Build the Python form of the imported RTS strategies."""
    common = _common_strategy_fields()
    return [
        AdvancedStrategy(
            name="DailyLimit",
            decision_timeframe="1d",
            daily_setup="V > 0",
            entry_setup="C > 100",
            entry_time="intraday",
            entry_limit="C - 5",
            exit_rule="BarDate == 20250107",
            exit_time="this_close",
            **common,
        ),
        AdvancedStrategy(
            name="DailyNextOpen",
            decision_timeframe="1d",
            daily_setup="V > 0",
            entry_setup="BarDate == 20250107 and C > 100",
            entry_time="next_open",
            exit_rule="BarDate == 20250108",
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


def _run(strategies: list[AdvancedStrategy], options: dict[str, Any]) -> list[dict[str, Any]]:
    result = run_backtest(
        strategies,
        synthetic_hourly_data(),
        initial_capital=INITIAL_CAPITAL,
        options=options,
    )
    if not isinstance(result, list):
        raise TypeError(f"expected portfolio result list, got {type(result).__name__}")
    return result


def run_python_example() -> list[dict[str, Any]]:
    """Run the direct Python form."""
    return _run(python_strategies(), dict(ENGINE_OPTIONS))


def run_rts_example() -> tuple[dict[str, Any], list[dict[str, Any]], list[Any]]:
    """Import and run the equivalent RTS form on the same source."""
    imported, notes = import_rts(RTS_PATH)
    errors = [note for note in notes if note.level == "error"]
    if errors:
        detail = "; ".join(f"{note.path}: {note.message}" for note in errors)
        raise RuntimeError(f"RTS example import rejected: {detail}")
    config = PortfolioConfig.from_dict(imported)
    strategies = build_advanced_strategies_from_config(config)
    options = dict(ENGINE_OPTIONS)
    options.update(config.engine_options)
    # The recipe is part of this synthetic source, rather than an RTS provider
    # setting, so keep the same explicit session shape in both runs.
    options["bars_per_session"] = ENGINE_OPTIONS["bars_per_session"]
    options["time_index_guard"] = ENGINE_OPTIONS["time_index_guard"]
    return imported, _run(strategies, options), notes


def _trade_rows(results: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for result in results:
        if result.get("strategy_name") in {"PORTFOLIO", "UNALLOCATED_CASH"}:
            continue
        for trade in result.get("trades", []):
            rows.append(
                (
                    result["strategy_name"],
                    trade["entry_timestamp"],
                    trade["entry_price"],
                    trade["exit_timestamp"],
                    trade["exit_price"],
                    trade["entry_kind"],
                    trade["pnl"],
                )
            )
    return sorted(rows, key=lambda row: (row[1], row[0]))


def main() -> None:
    python_results = run_python_example()
    imported, rts_results, notes = run_rts_example()
    print("Synthetic mixed-clock example; this is a mechanics demonstration, not performance evidence.")
    print(f"Imported RTS strategies: {[row['name'] for row in imported['strategies']]}")
    print(f"Importer notes: {len(notes)}")
    for row in _trade_rows(python_results):
        print(f"{row[0]}: {row[1]} {row[2]:g} -> {row[3]} {row[4]:g} ({row[5]}, pnl={row[6]:g})")
    portfolio = next(row for row in python_results if row.get("strategy_name") == "PORTFOLIO")
    imported_portfolio = next(row for row in rts_results if row.get("strategy_name") == "PORTFOLIO")
    print(f"Python portfolio final equity: {portfolio['final_equity']:.2f}")
    print(f"RTS portfolio final equity: {imported_portfolio['final_equity']:.2f}")


if __name__ == "__main__":
    main()
