"""Engine-boundary OHLC sanity validation (Photon V3).

Covers the paths that previously bypassed loader-level validation:
1. validate_ohlcv_matrices: matrix-level invariant checks (H>=L, L<=O/C<=H,
   positive prices, non-negative volume) tolerant of NaN-padded warmup cells.
2. coerce_to_cache with a pre-built SharedDataCache: validated at engine entry.
3. coerce_to_cache strict mode: validation errors fail closed instead of being
   silently routed through unvalidated fallback constructors.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.data_validation import validate_ohlcv_frame, validate_ohlcv_matrices
from photontest.engine.run import coerce_to_cache
from photontest.shared_cache import SharedDataCache


def _clean_matrices(d: int = 5, n: int = 2):
    base = np.linspace(10.0, 20.0, d).reshape(d, 1) * np.ones((1, n))
    O = base.copy()
    H = base + 1.0
    L = base - 1.0
    C = base + 0.5
    V = np.full((d, n), 1000.0)
    return O, H, L, C, V


def _clean_df(d: int = 6) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    rows = []
    for i, date in enumerate(dates):
        close = 10.0 + i
        rows.append((date, "AAA", close - 0.1, close + 0.5, close - 0.5, close, 1000.0))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


class TestValidateOhlcvMatrices:
    def test_clean_matrices_pass(self):
        O, H, L, C, V = _clean_matrices()
        assert validate_ohlcv_matrices(O, H, L, C, V, mode="strict") is True

    def test_nan_padded_warmup_cells_pass(self):
        O, H, L, C, V = _clean_matrices()
        # Simulate warmup / out-of-universe padding: all-NaN cells must be ignored.
        for m in (O, H, L, C, V):
            m[0, :] = np.nan
            m[:, 1] = np.nan
        assert validate_ohlcv_matrices(O, H, L, C, V, mode="strict") is True

    @pytest.mark.parametrize("field", ["O", "H", "L", "C"])
    def test_partial_ohlc_cell_raises_strict(self, field):
        O, H, L, C, V = _clean_matrices()
        matrices = {"O": O, "H": H, "L": L, "C": C}
        matrices[field][2, 0] = np.nan

        with pytest.raises(ValueError, match="partial or non-finite OHLC"):
            validate_ohlcv_matrices(O, H, L, C, V, mode="strict")

    @pytest.mark.parametrize("field", ["O", "H", "L", "C"])
    def test_infinite_ohlc_cell_raises_strict(self, field):
        O, H, L, C, V = _clean_matrices()
        matrices = {"O": O, "H": H, "L": L, "C": C}
        matrices[field][2, 0] = np.inf

        with pytest.raises(ValueError, match="partial or non-finite OHLC"):
            validate_ohlcv_matrices(O, H, L, C, V, mode="strict")

    def test_high_below_low_raises_strict(self):
        O, H, L, C, V = _clean_matrices()
        H[2, 0], L[2, 0] = L[2, 0], H[2, 0]  # swap → H < L
        O[2, 0] = C[2, 0] = (H[2, 0] + L[2, 0]) / 2.0
        with pytest.raises(ValueError, match="OHLC invariants"):
            validate_ohlcv_matrices(O, H, L, C, V, mode="strict")

    def test_close_outside_range_raises_strict(self):
        O, H, L, C, V = _clean_matrices()
        C[3, 1] = H[3, 1] + 5.0
        with pytest.raises(ValueError, match="OHLC invariants"):
            validate_ohlcv_matrices(O, H, L, C, V, mode="strict")

    def test_non_positive_price_raises_strict(self):
        O, H, L, C, V = _clean_matrices()
        L[1, 0] = -0.5
        O[1, 0] = C[1, 0] = 0.5
        with pytest.raises(ValueError, match="non-positive prices"):
            validate_ohlcv_matrices(O, H, L, C, V, mode="strict")

    def test_negative_volume_raises_strict(self):
        O, H, L, C, V = _clean_matrices()
        V[4, 0] = -10.0
        with pytest.raises(ValueError, match="negative volume"):
            validate_ohlcv_matrices(O, H, L, C, V, mode="strict")

    def test_warn_mode_emits_userwarning(self):
        O, H, L, C, V = _clean_matrices()
        C[3, 1] = H[3, 1] + 5.0
        with pytest.warns(UserWarning, match="OHLC invariants"):
            assert validate_ohlcv_matrices(O, H, L, C, V, mode="warn") is False

    def test_off_mode_skips(self):
        O, H, L, C, V = _clean_matrices()
        C[3, 1] = H[3, 1] + 5.0
        assert validate_ohlcv_matrices(O, H, L, C, V, mode="off") is True


class TestValidateOhlcvFrame:
    def test_open_close_only_row_raises_strict(self):
        df = _clean_df()
        df.loc[df.index[2], ["H", "L"]] = np.nan

        with pytest.raises(ValueError, match="partial OHLC"):
            validate_ohlcv_frame(df, mode="strict")

    def test_open_close_only_row_warns(self):
        df = _clean_df()
        df.loc[df.index[2], ["H", "L"]] = np.nan

        with pytest.warns(UserWarning, match="partial OHLC"):
            assert validate_ohlcv_frame(df, mode="warn") is False

    def test_all_ohlc_nan_padding_row_passes(self):
        df = _clean_df()
        df.loc[df.index[2], ["O", "H", "L", "C", "V"]] = np.nan

        assert validate_ohlcv_frame(df, mode="strict") is True


class TestCoerceToCachePrebuiltValidation:
    def _corrupt_cache(self) -> SharedDataCache:
        cache = SharedDataCache.from_df(_clean_df(), validation_mode="off")
        # Corrupt a bar after construction (simulates a bad cache loaded from disk).
        cache.C[2, 0] = cache.H[2, 0] + 50.0
        return cache

    def test_prebuilt_cache_strict_default_raises(self):
        # P1.4: native/live default is strict (fail-closed) — empty options
        # rejects a corrupt prebuilt cache rather than warn-and-continue.
        cache = self._corrupt_cache()
        with pytest.raises(ValueError, match="OHLC invariants"):
            coerce_to_cache(cache, {})

    def test_prebuilt_partial_cache_strict_default_raises(self):
        cache = SharedDataCache.from_df(_clean_df(), validation_mode="off")
        cache.H[2, 0] = np.nan

        with pytest.raises(ValueError, match="partial or non-finite OHLC"):
            coerce_to_cache(cache, {})

    def test_prebuilt_cache_explicit_warn(self):
        cache = self._corrupt_cache()
        with pytest.warns(UserWarning, match="OHLC invariants"):
            out = coerce_to_cache(cache, {"data_validation_mode": "warn"})
        assert out is cache

    def test_prebuilt_cache_strict_raises(self):
        cache = self._corrupt_cache()
        with pytest.raises(ValueError, match="OHLC invariants"):
            coerce_to_cache(cache, {"data_validation_mode": "strict"})

    def test_prebuilt_cache_off_skips(self):
        cache = self._corrupt_cache()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = coerce_to_cache(cache, {"data_validation_mode": "off"})
        assert out is cache

    def test_prebuilt_clean_cache_passes_strict(self):
        cache = SharedDataCache.from_df(_clean_df(), validation_mode="strict")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = coerce_to_cache(cache, {"data_validation_mode": "strict"})
        assert out is cache


class TestCoerceToCacheFailClosed:
    def test_strict_dataframe_validation_error_propagates(self):
        # Previously a strict validation failure in from_df was swallowed and the
        # data silently routed through unvalidated fallback constructors.
        df = _clean_df()
        df = df.copy()
        df.iloc[2, df.columns.get_loc("H")] = 0.5  # H far below L/O/C
        with pytest.raises(ValueError):
            coerce_to_cache(df, {"data_validation_mode": "strict"})

    def test_warn_dataframe_still_builds_cache(self):
        df = _clean_df().copy()
        df.iloc[2, df.columns.get_loc("H")] = 0.5
        with pytest.warns(UserWarning):
            out = coerce_to_cache(df, {"data_validation_mode": "warn"})
        assert out is not None


def test_canonical_frame_normalization_reuses_input_and_encoding_does_not_mutate_it():
    from photontest.engine.run import _normalize_df_for_cache

    frame = _clean_df()
    frame["enabled"] = [True, False] * 3
    frame["sector"] = ["B", "A"] * 3
    before = frame.copy(deep=True)
    assert _normalize_df_for_cache(frame) is frame
    cache = coerce_to_cache(frame, {"data_validation_mode": "strict"})
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_array_equal(cache.extra_matrices["enabled"][:, 0], [1, 0] * 3)
    np.testing.assert_array_equal(cache.extra_matrices["sector"][:, 0], [2, 1] * 3)


def test_noncanonical_index_still_normalizes_to_the_same_cache():
    canonical = _clean_df()
    raw = canonical.reset_index()
    raw["date"] = raw["date"].astype(str)
    raw["symbol"] = 12
    raw = raw.set_index(["date", "symbol"])
    normalized = canonical.reset_index()
    normalized["symbol"] = "12"
    normalized = normalized.set_index(["date", "symbol"])
    for options in ({"data_validation_mode": "strict"}, {"data_validation_mode": "off"}):
        first, second = coerce_to_cache(raw, options), coerce_to_cache(normalized, options)
        assert first.symbols == second.symbols
        for field in ("all_dates", "O", "H", "L", "C", "V"):
            np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
