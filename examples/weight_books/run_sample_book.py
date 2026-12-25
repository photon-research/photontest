"""Run the sample weights book beside a sleeve of limit orders on one account, on made-up data, print the results and
write the report page.

    python examples/weight_books/run_sample_book.py

Needs the Rust core (event-timed targets run on it only). The data is a seeded random walk: eight stocks and an
index (IDX, the hedge), from make_sample_data.py. A teaching example, not a recommended strategy.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the book module sits beside this file

import photontest as pt  # noqa: E402
from make_sample_data import made_up_data  # noqa: E402
from sample_book import SAMPLE_BOOK  # noqa: E402


def main() -> None:
    data = made_up_data()
    # one account, split 60 / 40: the book's weights times 0.6, and two dips of 50 % each times 0.4
    core = pt.weights("Core", SAMPLE_BOOK, weight=0.6, trackers=True)  # one analytic tracker per node
    rules = pt.AdvancedStrategy(name="Dip", side="long", entry_setup="C < MA(C, 20) and C > MA(C, 200)",
                                entry_limit="C * 0.99", exit_rule="bars_held >= 5", max_positions=2,
                                qty_type="percent", quantity=0.4 * 0.5)
    result = pt.run_backtest_advanced_fast([core, rules], data, initial_capital=1_000_000,
                                           options={"fee_model": "commission", "commission_rate": 5.0})
    results = result if isinstance(result, list) else [result]
    assert all(item.get("core_path") == "rust" for item in results)
    print(pt.summary(result))
    for item in results:
        name = item.get("strategy_name")
        if not name or name == "PORTFOLIO" or item.get("is_tracker"):
            continue
        target = item.get("target") or {}
        if target:  # a target sleeve: its fills and turnover are in the target payload
            metrics = target["metrics"]
            print(f"{name:6s} fills {metrics['fill_count']:6d}  turnover {metrics['turnover']:8.1f}x equity")
        else:
            print(f"{name:6s} trades {len(item.get('trades') or []):5d}")
    print("\nThe book's weights after the last close and after the next open:")
    print(pt.latest_weights(core, data).round(3))
    report = pt.write_report(result, "sample_book_report", data=data, benchmark="IDX")  # beside the index, bought and held
    print(f"\nOpen in your browser: {report}")


if __name__ == "__main__":
    main()
