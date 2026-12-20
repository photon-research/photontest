"""Event-timed targets: one target owner that holds overnight and, on some days, during the day.

A textbook split of a long holding into its overnight and day parts on the offline demo data:

- overnight: hold 50% of equity from every close to the next open;
- day: on the trading day after a Friday, also hold 30% from the open to the close.

One owner with `target_events` trades the netted change at each event: at that open the overnight exit
(50% -> 0) and the day entry (0 -> 30%) are one sale of the difference. Rust core, backtest only.

Run: python examples/target_events_overnight_day.py
"""
from __future__ import annotations

import photontest as pt
from photontest.examples.research_journey import demo_data

# The PortfolioConfig form of the strategy (validate_portfolio / start_run accept it as it is).
STRATEGY = {
    "name": "overnight_day",
    "position_mode": "target",
    "entry_setup": "",
    "exit_rule": "",
    "qty_type": "weight",
    "target_events": {
        # decided at the close of row t-1 for the open of bar t: the day part after a Friday
        "next_open": "IIF(DayOfWeek == 5, 0.3, 0)",
        # decided at the close of row t: the overnight part
        "this_close": "0.5",
    },
}
OPTIONS = {"core": "rust_only"}


def strategy() -> pt.AdvancedStrategy:
    return pt.AdvancedStrategy(side="long", **STRATEGY)


def main() -> dict:
    result = pt.run_backtest_advanced_fast(strategy(), demo_data(), initial_capital=100_000, options=dict(OPTIONS))
    assert result["core_path"] == "rust"
    fills = result["target"]["external_fills"]
    for fill in fills[:8]:
        print(fill["bar_index"], fill["execution_boundary"], fill["signed_quantity"], fill["execution_price"])
    print(pt.summary(result))
    return result


if __name__ == "__main__":
    main()
