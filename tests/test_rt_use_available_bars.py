import numpy as np
import pandas as pd

from photontest.shared_cache import SharedDataCache
from photontest.engine.indicators import compute_indicators
from photontest.indicators_v2 import IndicatorCacheV2, adx_2d, rma_2d


def _df_one_symbol(vals: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=len(vals), freq="D")
    rows = []
    for i, d in enumerate(dates):
        c = float(vals[i])
        rows.append((d, "AAA", c, c, c, c, 1.0))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()


def _df_one_symbol_ohlc(ohlc: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=len(ohlc), freq="D")
    rows = [(d, "AAA", float(o), float(h), float(l), float(c), 1.0) for d, (o, h, l, c) in zip(dates, ohlc)]
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()


def test_use_available_bars_false_requires_full_window_for_ma_dollar():
    df = _df_one_symbol([10, 11, 12, 13, 14])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(cache, {"ma_dollar": {3}}, use_available_bars=False, dtype=np.float64)
    md = ind.matrices["ma_dollar_3"][:, 0].astype(float)
    assert np.isnan(md[0])
    assert np.isnan(md[1])
    assert np.isfinite(md[2])


def test_use_available_bars_true_allows_partial_window_for_ma_dollar():
    df = _df_one_symbol([10, 11, 12, 13, 14])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(cache, {"ma_dollar": {3}}, use_available_bars=True, dtype=np.float64)
    md = ind.matrices["ma_dollar_3"][:, 0].astype(float)
    assert np.isfinite(md[0])
    assert np.isfinite(md[1])
    assert np.isfinite(md[2])


def test_generated_atr_waits_until_after_full_seed_bar():
    df = _df_one_symbol([10, 12, 13, 12, 15])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(cache, {"atr": {3}}, use_available_bars=True, dtype=np.float64)
    atr = ind.matrices["atr_3"][:, 0].astype(float)

    assert np.isnan(atr[0])
    assert np.isnan(atr[1])
    assert np.isnan(atr[2])
    assert np.isfinite(atr[3])


def test_use_available_bars_true_allows_partial_window_for_stddev_base():
    df = _df_one_symbol([1, 2, 3, 4, 5])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(cache, {"stddev_base": {"C": {3}}}, use_available_bars=True, dtype=np.float64)
    stddev = ind.matrices["stddev_C_3"][:, 0].astype(float)
    assert np.isnan(stddev[0])
    assert np.isfinite(stddev[1])
    assert np.isfinite(stddev[2])


def test_use_available_bars_false_requires_full_window_for_stddev_base():
    df = _df_one_symbol([1, 2, 3, 4, 5])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(cache, {"stddev_base": {"C": {3}}}, use_available_bars=False, dtype=np.float64)
    stddev = ind.matrices["stddev_C_3"][:, 0].astype(float)
    assert np.isnan(stddev[0])
    assert np.isnan(stddev[1])
    assert np.isfinite(stddev[2])


def test_use_available_bars_true_allows_partial_window_for_bollinger_family():
    df = _df_one_symbol([1, 2, 3, 4, 5])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(
        cache, {"bb": {(3, 2.0)}, "bbpct": {(3, 2.0)}, "bbwidth": {(3, 2.0)}}, use_available_bars=True,
    )

    bbtop = ind.matrices["bbtop_3_2.0"][:, 0].astype(float)
    bbpct = ind.matrices["bbpct_3_2.0"][:, 0].astype(float)
    bbwidth = ind.matrices["bbwidth_3_2.0"][:, 0].astype(float)

    assert np.isnan(bbtop[0])
    assert np.isfinite(bbtop[1])
    assert np.isfinite(bbtop[2])
    assert np.isnan(bbpct[0])
    assert np.isfinite(bbpct[1])
    assert np.isnan(bbwidth[0])
    assert np.isfinite(bbwidth[1])


def test_use_available_bars_false_requires_full_window_for_bollinger_family():
    df = _df_one_symbol([1, 2, 3, 4, 5])
    cache = SharedDataCache.from_df(df, dtype="float64")
    ind = IndicatorCacheV2.from_cache(
        cache, {"bb": {(3, 2.0)}, "bbpct": {(3, 2.0)}, "bbwidth": {(3, 2.0)}}, use_available_bars=False,
    )

    bbtop = ind.matrices["bbtop_3_2.0"][:, 0].astype(float)
    bbpct = ind.matrices["bbpct_3_2.0"][:, 0].astype(float)
    bbwidth = ind.matrices["bbwidth_3_2.0"][:, 0].astype(float)

    assert np.isnan(bbtop[0])
    assert np.isnan(bbtop[1])
    assert np.isfinite(bbtop[2])
    assert np.isnan(bbpct[0])
    assert np.isnan(bbpct[1])
    assert np.isnan(bbwidth[0])
    assert np.isnan(bbwidth[1])


def test_v2_adx_honors_use_available_bars_for_wilder_warmup():
    df = _df_one_symbol_ohlc(
        [
            (10, 11, 9, 10),
            (10, 12, 9, 11),
            (11, 13, 10, 12),
            (12, 14, 11, 13),
            (13, 15, 12, 14),
            (14, 14, 10, 11),
            (11, 12, 8, 9),
            (9, 11, 7, 10),
        ]
    )
    cache = SharedDataCache.from_df(df, dtype="float64")

    full_adx, _, _ = adx_2d(cache.H, cache.L, cache.C, 3, use_available_bars=False)
    avail_adx, _, _ = adx_2d(cache.H, cache.L, cache.C, 3, use_available_bars=True)
    # The former shared_indicators._adx_2d values (float32) for both warmups.
    later = [69.33333587646484, 62.61264419555664, 62.38981628417969]
    expected_full = np.array([np.nan] * 5 + later).reshape(-1, 1)
    expected_avail = np.array([np.nan, 100.0, 100.0, 100.0, 100.0, *later]).reshape(-1, 1)

    np.testing.assert_allclose(full_adx, expected_full, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(avail_adx, expected_avail, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert np.isnan(full_adx[1, 0])
    assert np.isfinite(avail_adx[1, 0])

    ind_full = IndicatorCacheV2.from_cache(cache, {"adx": {3}}, use_available_bars=False)
    ind_avail = IndicatorCacheV2.from_cache(cache, {"adx": {3}}, use_available_bars=True)
    np.testing.assert_allclose(ind_full.matrices["adx_3"], expected_full, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(ind_avail.matrices["adx_3"], expected_avail, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_v2_adx_can_override_global_use_available_bars():
    df = _df_one_symbol_ohlc(
        [
            (10, 11, 9, 10),
            (10, 12, 9, 11),
            (11, 13, 10, 12),
            (12, 14, 11, 13),
            (13, 15, 12, 14),
            (14, 14, 10, 11),
            (11, 12, 8, 9),
            (9, 11, 7, 10),
        ]
    )
    cache = SharedDataCache.from_df(df, dtype="float64")

    full_adx, _, _ = adx_2d(cache.H, cache.L, cache.C, 3, use_available_bars=False)
    available_adx, _, _ = adx_2d(cache.H, cache.L, cache.C, 3, use_available_bars=True)
    overridden = IndicatorCacheV2.from_cache(
        cache,
        {"adx": {3}, "ma": {3}},
        use_available_bars=True,
        adx_use_available_bars=False,
    )
    engine_overridden = compute_indicators(
        cache,
        {"adx": {3}, "ma": {3}},
        use_available_bars=True,
        adx_use_available_bars=False,
    )

    np.testing.assert_allclose(overridden.matrices["adx_3"], full_adx, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(engine_overridden["adx_3"], full_adx, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert not np.allclose(
        overridden.matrices["adx_3"],
        available_adx,
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


def test_v2_wilder_rma_full_seed_waits_for_period_finite_values():
    arr = np.array([[1.0], [np.nan], [2.0], [3.0], [4.0]], dtype=np.float32)

    full = rma_2d(arr, 3, use_available_bars=False)[:, 0]
    available = rma_2d(arr, 3, use_available_bars=True)[:, 0]

    assert np.isnan(full[0])
    assert np.isnan(full[1])
    assert np.isnan(full[2])
    np.testing.assert_allclose(full[3], 2.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(full[4], (2.0 * 2.0 + 4.0) / 3.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(available[:4], [1.0, 1.0, 1.5, 2.0], rtol=1e-6, atol=1e-6)


def test_v2_adx_ignores_leading_symbol_padding_rows():
    H = np.array([[11.0], [12.0], [13.0], [14.0], [15.0], [14.0], [12.0], [11.0]], dtype=np.float32)
    L = np.array([[9.0], [9.0], [10.0], [11.0], [12.0], [10.0], [8.0], [7.0]], dtype=np.float32)
    C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [11.0], [9.0], [10.0]], dtype=np.float32)
    pad = np.full((5, 1), np.nan, dtype=np.float32)

    compact_adx, compact_pdi, compact_mdi = adx_2d(H, L, C, 3, use_available_bars=False)
    padded_adx, padded_pdi, padded_mdi = adx_2d(
        np.vstack([pad, H]),
        np.vstack([pad, L]),
        np.vstack([pad, C]),
        3,
        use_available_bars=False,
    )

    np.testing.assert_allclose(padded_adx[5:, 0], compact_adx[:, 0], rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(padded_pdi[5:, 0], compact_pdi[:, 0], rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(padded_mdi[5:, 0], compact_mdi[:, 0], rtol=1e-6, atol=1e-6, equal_nan=True)
