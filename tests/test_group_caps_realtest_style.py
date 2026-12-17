import pytest
import numpy as np
import pandas as pd

import photontest as pt
from photontest.engine_advanced_fast import run_backtest_advanced_fast

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*allocator_mode=.*deprecated.*:DeprecationWarning"
)


def _dummy_ohlcv_df(n_bars: int = 20, symbols=None) -> pd.DataFrame:
    if symbols is None:
        symbols = ["AAA", "BBB"]
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="D")
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    df = pd.DataFrame(index=idx)
    base = np.arange(n_bars, dtype=float)
    df["O"] = np.tile(base + 100.0, len(symbols))
    df["H"] = df["O"] + 1.0
    df["L"] = df["O"] - 1.0
    df["C"] = df["O"] + 0.5
    df["V"] = 1000.0
    return df


