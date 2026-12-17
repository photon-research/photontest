"""Review P1-3: indicators survive mid-history gaps and late listings.

On a union calendar a symbol has NaN rows before it lists and on dates it did
not trade. Each indicator must read, on the symbol's own bars, exactly what it
reads when computed on those bars alone (IND-00..IND-05, IND-09).
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import indicators_v2 as v2

D = 70
LATE, GAPPY = 1, 2


def _close() -> np.ndarray:
    rng = np.random.default_rng(7)
    C = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(D, 3)), axis=0))
    C[:15, LATE] = np.nan  # listed at row 15
    C[[25, 40, 41], GAPPY] = np.nan  # missing bars mid-history
    return C.astype(np.float32)


def _cache(C: np.ndarray) -> SimpleNamespace:
    V = 1000.0 + np.round(C * 10.0) % 13  # NaN on missing bars, ties included
    return SimpleNamespace(O=C, H=C * 1.01, L=C * 0.99, C=C, V=V.astype(np.float32))


def _v2_matrix(name: str, requests: dict):
    return lambda C: v2.IndicatorCacheV2.from_cache(_cache(C), requests).matrices[name]


INDICATORS = {
    "v2_ema": lambda C: v2.ema_2d(C, 5),
    "v2_dema": lambda C: v2.dema_2d(C, 5),
    "v2_tema": lambda C: v2.tema_2d(C, 5),
    "v2_esd": lambda C: v2.esd_2d(C, 5),
    "v2_athc": v2.athc_2d,
    "v2_rsi": lambda C: v2.rsi_2d(C, 5),
    "v2_macds": _v2_matrix("macds_3_6_4", {"macds": {(3, 6, 4)}}),
    "v2_macdh": _v2_matrix("macdh_3_6_4", {"macdh": {(3, 6, 4)}}),
    "v2_percentrank": _v2_matrix("percentrank_C_5", {"percentrank_base": {"C": {5}}}),
    "v2_vol_rank": lambda C: v2.vol_rank_2d(_cache(C).V, 5),
    "kernel_ema": lambda C: v2._ema_2d(C, 5, np.float32),
    "kernel_esd": lambda C: v2._esd_2d(C, 5, np.float32),
    "kernel_athc": lambda C: v2._athc_2d(C, np.float32),
    "kernel_rsi_available": lambda C: v2._rsi_wilder_2d(C, 5, np.float32, use_available_bars=True),
    "kernel_rsi_full": lambda C: v2._rsi_wilder_2d(C, 5, np.float32, use_available_bars=False),
    "kernel_percentrank": lambda C: v2._percentrank_2d(C, 5, np.float32),
    "kernel_vol_rank": lambda C: v2._vol_rank_2d(_cache(C).V, 5, np.float32),
}


@pytest.mark.parametrize("name", sorted(INDICATORS))
@pytest.mark.parametrize("column", [0, LATE, GAPPY])
def test_union_calendar_value_equals_own_bar_value(name, column):
    C = _close()
    present = np.isfinite(C[:, column])
    union = INDICATORS[name](C)[:, column]
    own = INDICATORS[name](C[present][:, [column]])[:, 0]
    np.testing.assert_array_equal(union[present], own)
    assert np.isnan(union[: int(np.argmax(present))]).all()
    assert np.isfinite(own[-5:]).all()


def test_crsi_late_listing_matches_own_bars_and_is_not_ready_on_listing_day():
    C = _close()
    present = np.isfinite(C[:, LATE])
    union = v2.crsi_2d(C, 3, 2, 5)[:, LATE]
    own = v2.crsi_2d(C[present][:, [LATE]], 3, 2, 5)[:, 0]
    np.testing.assert_array_equal(union[present], own)
    assert np.isnan(union[:20]).all()


def test_streak_is_nan_on_missing_bars_and_continues_across_a_gap():
    C = np.array([[np.nan], [1.0], [2.0], [np.nan], [3.0], [2.0]], dtype=np.float32)
    streak = v2._streak_2d(C)[:, 0]
    np.testing.assert_array_equal(streak, [np.nan, 0.0, 1.0, np.nan, 2.0, -1.0])


def test_ema_carries_its_value_over_a_missing_bar():
    C = np.array([[1.0], [2.0], [np.nan], [4.0], [5.0]], dtype=np.float32)
    for ema in (v2.ema_2d(C, 3)[:, 0], v2._ema_2d(C, 3, np.float32)[:, 0]):
        assert ema[2] == ema[1]
        # Wave D16: the first 3 present values seed the EMA with their mean, the gap skipped.
        assert ema[3] == np.float32((1.0 + 2.0 + 4.0) / 3.0)
        assert ema[4] == np.float32(0.5 * 5.0 + 0.5 * ((1.0 + 2.0 + 4.0) / 3.0))


def test_vol_rank_on_a_missing_bar_is_nan_in_both_stacks():
    V = np.array([[5.0], [3.0], [4.0], [np.nan], [6.0]], dtype=np.float32)
    assert np.isnan(v2.vol_rank_2d(V, 3)[3, 0])
    assert np.isnan(v2._vol_rank_2d(V, 3, np.float32)[3, 0])


def test_percentrank_ties_agree_across_stacks():
    x = np.array([2, 2, 2, 1, 5, 5, 3, 4], dtype=np.float32).reshape(-1, 1)
    base = v2.IndicatorCacheV2.from_cache(
        _cache(x), {"percentrank_base": {"C": {3}}}
    ).matrices["percentrank_C_3"]
    np.testing.assert_array_equal(base, v2._percentrank_2d(x, 3, np.float32))


def test_pandas_ta_error_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("pandas-ta changed")

    fake = SimpleNamespace(hma=broken, psar=broken)
    monkeypatch.setattr(v2, "_import_pandas_ta", lambda: fake)
    C = np.arange(1.0, 31.0, dtype=np.float32).reshape(-1, 1)
    with pytest.raises(RuntimeError, match="pandas-ta changed"):
        v2.hma_2d(C, 5)
    with pytest.raises(RuntimeError, match="pandas-ta changed"):
        v2.sar_2d(C * 1.01, C * 0.99, C, 0.02, 0.2)


def test_pandas_ta_short_series_stays_nan():
    C = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    assert np.isnan(v2.hma_2d(C, 10)).all()
    # A late listing shorter than the length: pandas-ta's EMA-seeded TSI raises
    # IndexError; that column stays NaN while a full column computes.
    C = np.cumsum(np.ones((60, 2), dtype=np.float32), axis=0) + 100.0
    C[:40, 1] = np.nan
    tsi = v2.tsi_2d(C, 25, 13)
    assert np.isnan(tsi[:, 1]).all() and np.isfinite(tsi[-1, 0])


def test_correl_beta_rsquared_flat_window_is_nan():
    # Native RealTest 2.0.99.22 settles Correl(C, BarNum, 10) on a flat close as NaN
    # (IsNan true; "= 0" and "< 0.3" false). Beta and RSquared follow Correl.
    from photontest.engine import rt_funcs

    flat = np.full((15, 1), 5.0)
    trend = np.arange(15.0).reshape(-1, 1)
    assert np.isnan(v2._correl_2d(flat, trend, 10, np.float64)[-1, 0])
    assert np.isnan(rt_funcs.correl_2d(flat, trend, window=10)[-1, 0])
    assert np.isnan(v2._beta_2d(trend, flat, 10, np.float64)[-1, 0])
    assert np.isnan(rt_funcs.beta_2d(trend, flat, window=10)[-1, 0])
    assert np.isnan(v2._rsquared_2d(flat, 10, np.float64)[-1, 0])
    assert v2._correl_2d(trend, trend, 10, np.float64)[-1, 0] == pytest.approx(1.0)
