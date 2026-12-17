import numpy as np
import pandas as pd

from photontest.shared_cache import SharedDataCache
from photontest.engine_advanced_fast import run_backtest_advanced_fast
import photontest as pt


def _make_df_with_extra() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    symbols = ["AAA", "BBB", "CCC"]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    df = pd.DataFrame(index=idx)
    # Simple OHLCV
    df["O"] = 100.0
    df["H"] = 101.0
    df["L"] = 99.0
    df["C"] = 100.5
    df["V"] = 1000.0
    # Extra column: different per symbol, constant over time
    extra_map = {"AAA": 1.0, "BBB": 2.0, "CCC": 3.0}
    df["Extra"] = [extra_map[sym] for _, sym in idx]
    return df


def test_shared_cache_preserves_extra_columns():
    df = _make_df_with_extra()
    cache = SharedDataCache.from_df(df)
    assert cache.extra_matrices is not None
    assert "Extra" in cache.extra_matrices
    extra_mat = cache.extra_matrices["Extra"]
    D, N = cache.C.shape
    assert extra_mat.shape == (D, N)
    # Each column should be constant over time and match extra_map ordering
    symbols = cache.symbols
    extra_map = {"AAA": 1.0, "BBB": 2.0, "CCC": 3.0}
    for j, sym in enumerate(symbols):
        col = extra_mat[:, j]
        assert np.allclose(col[~np.isnan(col)], extra_map[sym])
