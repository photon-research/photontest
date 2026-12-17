import numpy as np
import pandas as pd
import pytest

import photontest.shared_cache as shared_cache_module
from photontest.shared_cache import SharedDataCache


def _fail_symbol_column(monkeypatch, *, column: int, error: Exception) -> None:
    """Make one symbol's materialization fail (the second symbol, BBB, is column 1)."""
    original = shared_cache_module._materialize_symbol

    def flaky(targets, values, date_rows, positions, column_):
        if column_ == column:
            # A partial write before the failure must not survive the skip.
            for matrix in targets.values():
                matrix[:, column_] = 1.0
            raise error
        return original(targets, values, date_rows, positions, column_)

    monkeypatch.setattr(shared_cache_module, "_materialize_symbol", flaky)


def _sample_df() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    rows = []
    for symbol, base in [("AAA", 10.0), ("BBB", 20.0)]:
        for i, dt in enumerate(dates):
            px = base + float(i)
            rows.append((dt, symbol, px, px + 0.5, px - 0.5, px + 0.25, 100.0))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def test_symbol_skip_warn_mode_surfaces_skipped_symbol(monkeypatch) -> None:
    df = _sample_df()
    _fail_symbol_column(monkeypatch, column=1, error=KeyError("forced failure for BBB"))

    with pytest.warns(UserWarning, match="BBB"):
        cache = SharedDataCache.from_df(df, symbol_skip_mode="warn")

    assert cache.build_metadata["skipped_symbols"] == ["BBB"]
    assert cache.build_metadata["skipped_symbol_count"] == 1
    assert cache.symbols == ["AAA", "BBB"]
    assert np.isnan(cache.C[:, cache.symbol_to_col["BBB"]]).all()


def test_symbol_skip_strict_mode_raises(monkeypatch) -> None:
    df = _sample_df()
    _fail_symbol_column(monkeypatch, column=1, error=RuntimeError("boom"))

    with pytest.raises(ValueError, match="BBB"):
        SharedDataCache.from_df(df, symbol_skip_mode="strict")


def test_symbol_skip_threshold_raises_even_in_warn_mode(monkeypatch) -> None:
    df = _sample_df()
    _fail_symbol_column(monkeypatch, column=1, error=RuntimeError("threshold"))

    with pytest.raises(ValueError, match="max_skipped_symbols=0"):
        SharedDataCache.from_df(
            df,
            symbol_skip_mode="warn",
            max_skipped_symbols=0,
        )
