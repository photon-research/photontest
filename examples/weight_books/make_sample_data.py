"""make_sample_data.py: made-up daily bars for the weight-book example (an index IDX and eight stocks).

    python examples/weight_books/make_sample_data.py      # writes weight_book_demo.csv beside this file
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def made_up_data(days: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Daily bars, (date, symbol) index: an index and eight stocks that follow it (beta 0.6 to 1.4) plus noise."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=days)
    index_moves = rng.normal(0.0003, 0.010, days)
    betas = np.linspace(0.6, 1.4, 8)
    moves = np.column_stack([index_moves] + [b * index_moves + rng.normal(0.0002, 0.012, days) for b in betas])
    close = 100.0 * np.exp(np.cumsum(moves, axis=0))
    open_ = close * (1 + rng.normal(0.0, 0.004, close.shape))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, 0.006, close.shape)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, 0.006, close.shape)))
    symbols = ["IDX"] + [f"STK{i}" for i in range(1, 9)]
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.DataFrame({"O": open_.ravel(), "H": high.ravel(), "L": low.ravel(), "C": close.ravel(),
                         "V": np.full(close.size, 1_000_000.0)}, index=index)


if __name__ == "__main__":
    frame = made_up_data().reset_index()
    frame = frame.rename(columns={"date": "Date", "symbol": "Symbol", "O": "Open", "H": "High", "L": "Low",
                                  "C": "Close", "V": "Volume"})
    frame["Date"] = frame["Date"].dt.strftime("%Y-%m-%d")
    frame.round(4).to_csv(Path(__file__).with_name("weight_book_demo.csv"), index=False)
