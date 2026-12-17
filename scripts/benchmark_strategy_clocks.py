"""Fixed same-host performance fixture for default-off and mixed strategy clocks."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import tracemalloc

import pandas as pd

from photontest import AdvancedStrategy, run_backtest_advanced_fast
from photontest.engine.expression_preparation import prepare_expressions
from photontest.shared_cache import SharedDataCache


def _frame(*, rows: int, symbol_count: int) -> pd.DataFrame:
    dates = pd.bdate_range("2018-01-01", periods=rows)
    symbols = [f"S{index:02d}" for index in range(symbol_count)]
    records = []
    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            close = 100.0 + symbol_index + date_index * 0.01
            records.append(
                (date, symbol, close, close + 1, close - 1, close, 100_000.0)
            )
    return pd.DataFrame(
        records, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])


def _strategies(scenario: str) -> list[AdvancedStrategy]:
    daily = AdvancedStrategy(
        name="daily",
        side="long",
        entry_setup="C > MA(C, 20)",
        exit_rule="bars_held >= 10",
        qty_type="shares",
        quantity=1,
        max_positions=4,
    )
    if scenario == "daily":
        return [daily]
    return [
        daily,
        AdvancedStrategy(
            name="weekly",
            side="long",
            bar_size="weekly",
            entry_setup="C > MA(C, 20)",
            exit_rule="bars_held >= 2",
            qty_type="shares",
            quantity=1,
            max_positions=4,
        ),
        AdvancedStrategy(
            name="monthly",
            side="long",
            bar_size="monthly",
            entry_setup="C > MA(C, 6)",
            exit_rule="bars_held >= 1",
            qty_type="shares",
            quantity=1,
            max_positions=4,
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("daily", "mixed"), required=True)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--symbols", type=int, default=12)
    parser.add_argument("--trace-memory", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 5:
        raise SystemExit("strategy-clock benchmarks require at least five repetitions")

    frame = _frame(rows=args.rows, symbol_count=args.symbols)
    strategies = _strategies(args.scenario)
    cache = SharedDataCache.from_df(frame)
    prepared = prepare_expressions(strategies, {}, cache, options={"timeframe": "1d"})

    def run_once():
        subject = strategies[0] if len(strategies) == 1 else strategies
        return run_backtest_advanced_fast(
            subject, cache, options={"liquidate_on_end": True}
        )

    run_once()
    elapsed = []
    result = None
    for _ in range(args.repetitions):
        started = time.perf_counter()
        result = run_once()
        elapsed.append(time.perf_counter() - started)

    peak_bytes = None
    if args.trace_memory:
        tracemalloc.start()
        run_once()
        peak_bytes = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

    rows = result if isinstance(result, list) else [result]
    strategy_rows = [row for row in rows if row["strategy_name"] != "PORTFOLIO"]
    payload = {
        "scenario": args.scenario,
        "runtime_median_seconds": statistics.median(elapsed),
        "runs": len(elapsed),
        "input_rows": len(frame),
        "daily_event_rows": len(strategy_rows[0]["bar_dates"]),
        "strategy_results": len(strategy_rows),
        "prepared_request_count": prepared.resource_statistics.prepared_request_count,
        "generated_matrix_count": prepared.resource_statistics.generated_matrix_count,
        "generated_matrix_bytes": prepared.resource_statistics.generated_matrix_bytes,
    }
    if peak_bytes is not None:
        payload["peak_bytes"] = peak_bytes
    if args.scenario == "daily":
        identity = {
            "equity_curve": strategy_rows[0]["equity_curve"],
            "trades": strategy_rows[0]["trades"],
            "final_equity": strategy_rows[0]["final_equity"],
        }
        payload["identity_sha256"] = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
