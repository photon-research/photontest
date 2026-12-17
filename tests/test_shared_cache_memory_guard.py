import pandas as pd
import pytest

from photontest.shared_cache import SharedDataCache


def make_df(n_dates: int = 4, n_symbols: int = 3) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i}" for i in range(n_symbols)]
    rows = []
    for date in dates:
        for symbol in symbols:
            rows.append((date, symbol, 10.0, 11.0, 9.0, 10.5, 1000.0))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def test_shared_cache_memory_guard_raises_when_estimate_exceeds_limit() -> None:
    df = make_df()

    with pytest.raises(MemoryError, match="estimated shared cache size"):
        SharedDataCache.from_df(df, dtype="float32", max_estimated_bytes=200, memory_guard_mode="strict")


def test_shared_cache_memory_guard_allows_build_when_limit_is_sufficient() -> None:
    df = make_df()

    cache = SharedDataCache.from_df(df, dtype="float32", max_estimated_bytes=1024, memory_guard_mode="strict")

    assert cache.C.shape == (4, 3)


def test_shared_cache_memory_guard_can_warn_instead_of_raise() -> None:
    df = make_df()

    with pytest.warns(UserWarning, match="estimated shared cache size"):
        cache = SharedDataCache.from_df(df, dtype="float32", max_estimated_bytes=200, memory_guard_mode="warn")

    assert cache.C.shape == (4, 3)
