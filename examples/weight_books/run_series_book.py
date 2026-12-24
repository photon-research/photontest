"""Run a weights book that reads a dated series (a made-up volatility index) and print the results.

    python examples/weight_books/run_series_book.py

The series file is what a daily data job keeps: its history, then one row per day added with
``pt.write_series_value`` (stamped with the time it was taken; live trading ignores rows taken after an event's
decision time). Needs the Rust core. A teaching example, not a recommended strategy.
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
from series_book import SERIES_BOOK  # noqa: E402


def made_up_index(end: pd.Timestamp, seed: int = 11) -> pd.Series:
    """A positive, mean-reverting index on business days from 2018 (before the stocks start in 2020)."""
    days = pd.bdate_range("2018-01-02", end)
    rng = np.random.default_rng(seed)
    level = np.empty(len(days))
    level[0] = 18.0
    for i in range(1, len(days)):
        level[i] = level[i - 1] + 0.05 * (18.0 - level[i - 1]) + rng.normal(0.0, 1.0)
    return pd.Series(np.maximum(level, 9.0), index=days)


def main() -> None:
    data = made_up_data()
    index = made_up_index(data.index.get_level_values(0).max())
    path = Path(tempfile.mkdtemp()) / "vol_index.parquet"
    pd.DataFrame({"date": index.index[:-1], "value": index.to_numpy()[:-1]}).to_parquet(path)  # the history
    pt.write_series_value(path, index.index[-1], float(index.iloc[-1]))  # what the data job adds each day
    result = pt.run_backtest_advanced_fast(pt.weights("Calm", SERIES_BOOK), data, initial_capital=1_000_000, options={
        "series": {"VolIdx": {"path": str(path)}},
        "fee_model": "commission", "commission_rate": 5.0})
    results = result if isinstance(result, list) else [result]
    assert all(item.get("core_path") == "rust" for item in results)
    print(pt.summary(result))
    owner = next(item for item in results if item.get("strategy_name") == "Calm")
    print(f"Calm   fills {owner['target']['metrics']['fill_count']:6d}")


if __name__ == "__main__":
    main()
