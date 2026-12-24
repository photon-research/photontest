"""The sample book's three sleeves with more library blocks (made-up data): run it to print its fills.

    python examples/weight_books/library_book.py

Each block is a pure function the tree applies in order (docs/reference/WEIGHT_BOOKS_REFERENCE.md section 2): the trend
node scales by its own volatility regime, trims Fridays and caps its gross; the day node steps down when the index's
range widens; the book holds each slot until a weight moves by 1 %, caps every symbol at 25 %, hedges a long index
exposure beyond a band, caps each event's gross on its own and cuts the whole book in steps as its model equity
falls. Needs the Rust core. A teaching example, not a recommended strategy.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the sample leaves and the data maker sit beside this file

import photontest as pt  # noqa: E402
from photontest import tree as t  # noqa: E402
from sample_book import HEDGE, day_reversal, overnight_strength, trend  # noqa: E402

LIBRARY_BOOK = t.book(
    t.node("trend", t.leaf(trend, lookback=60), slot="close_to_close", weight=0.6,
           overlays=[t.vol_ratio(short=5, long=60, min_scale=0.75, max_scale=1.25), t.weekday_scale({"Fri": 0.9}),
                     t.gross_cap(1.0)]),
    t.node("day", t.leaf(day_reversal, top=2), slot="day", weight=0.3,
           overlays=[t.atr_gate(HEDGE, short=5, long=60, rules=[[1.2, 0.5], [1.4, 0.25]])]),
    t.node("night", t.leaf(overnight_strength, top=2), slot="overnight", weight=0.3),
    event_overlays=[t.min_change(absolute=0.01), t.symbol_caps(long=0.25, short=0.25),
                    t.hedge(HEDGE, lookback=60, threshold=0.002, side="long", vol_lookbacks=[20, 60]),
                    t.interval_cap(overnight=1.0, day=1.2, separate=True),
                    t.drawdown_ladder(triggers=[0.05, 0.10], sizes=[0.75, 0.5], buffer=0.02)],
)


def main() -> None:
    from make_sample_data import made_up_data

    result = pt.run_backtest_advanced_fast(pt.weights("Core", LIBRARY_BOOK), made_up_data(), initial_capital=1_000_000,
                                           options={"fee_model": "commission", "commission_rate": 5.0})
    results = result if isinstance(result, list) else [result]
    assert all(item.get("core_path") == "rust" for item in results)
    metrics = next(item for item in results if item.get("strategy_name") == "Core")["target"]["metrics"]
    print(f"Core   fills {metrics['fill_count']:6d}  turnover {metrics['turnover']:8.1f}x equity")


if __name__ == "__main__":
    main()
