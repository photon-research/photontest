"""Optimizer workers share one read-only copy of the cache matrices (shared_cache.file_backed_cache_pickle)."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from photontest.shared_cache import SharedDataCache, file_backed_cache_pickle


def _cache():
    dates = pd.date_range("2024-01-01", periods=6)
    idx = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    rng = np.random.default_rng(3)
    close = 10 + rng.random(len(idx))
    frame = pd.DataFrame({"O": close, "H": close + 1, "L": close - 1, "C": close, "V": 1e5,
                          "FEAT": rng.random(len(idx)), "sector": ["x", "y"] * 6}, index=idx)
    return SharedDataCache.from_df(frame)


def test_round_trip_maps_equal_read_only_matrices(tmp_path):
    cache = _cache()
    payload = file_backed_cache_pickle(cache, str(tmp_path))
    assert len(payload) < 4096  # references, not the data
    loaded = pickle.loads(payload)
    for name in "OHLCV":
        original, mapped = getattr(cache, name), getattr(loaded, name)
        assert type(mapped) is np.ndarray and not mapped.flags.writeable
        np.testing.assert_array_equal(mapped, original)
        assert mapped.dtype == original.dtype
    assert set(loaded.extra_matrices) == set(cache.extra_matrices)
    for name, original in cache.extra_matrices.items():
        np.testing.assert_array_equal(loaded.extra_matrices[name], original)
    assert loaded.symbols == cache.symbols and loaded.all_dates.equals(cache.all_dates)
    assert loaded.build_metadata == cache.build_metadata
    assert sorted(p.name for p in tmp_path.glob("*.npy")) == sorted(
        [f"{n}.npy" for n in "OHLCV"] + [f"extra_{i}.npy" for i in range(len(cache.extra_matrices))])
