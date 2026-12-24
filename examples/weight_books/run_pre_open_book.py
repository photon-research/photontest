"""Run a weights book that decides at the open on an input known only shortly before it, and print the results.

    python examples/weight_books/run_pre_open_book.py

The input is a made-up overnight move (for example a futures move measured at 09:10), one row a day that a data job
adds with ``pt.write_series_value`` before the open. The series is declared ``at: "open"`` (the value dated d is read
by the open target of the row before d, in the ``day`` slot only) and ``stale: "missing"`` (a day without a value buys
nothing). Live, the schedule key ``pre_open_minutes`` sets the open event's time, and rows taken after it are
ignored. Needs the Rust core. A teaching example, not a recommended strategy.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the book module sits beside this file

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import photontest as pt  # noqa: E402
from make_sample_data import made_up_data  # noqa: E402
from series_book import PRE_OPEN_BOOK  # noqa: E402


def main() -> None:
    data = made_up_data()
    days = data.index.get_level_values(0).unique()
    moves = pd.Series(np.random.default_rng(5).normal(0.0, 0.5, len(days)), index=days).drop(days[100])  # one gap
    path = Path(tempfile.mkdtemp()) / "overnight_move.parquet"
    pd.DataFrame({"date": moves.index[:-1], "value": moves.to_numpy()[:-1]}).to_parquet(path)  # the history
    pt.write_series_value(path, moves.index[-1], float(moves.iloc[-1]))  # what the data job adds before the open
    result = pt.run_backtest_advanced_fast(pt.weights("Gap", PRE_OPEN_BOOK), data, initial_capital=1_000_000, options={
        "series": {"Move": {"path": str(path), "at": "open", "stale": "missing"}},
        "fee_model": "commission", "commission_rate": 5.0})
    results = result if isinstance(result, list) else [result]
    assert all(item.get("core_path") == "rust" for item in results)
    print(pt.summary(result))
    owner = next(item for item in results if item.get("strategy_name") == "Gap")
    print(f"Gap    fills {owner['target']['metrics']['fill_count']:6d}")


if __name__ == "__main__":
    main()
