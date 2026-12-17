from __future__ import annotations

import numpy as np

from tests.engine_fixtures import make_cache


def _attach_is_in_universe(cache, uni: np.ndarray):
    if hasattr(cache, "with_extra"):
        try:
            return cache.with_extra({"is_in_universe": uni})
        except Exception:
            pass
    try:
        setattr(cache, "is_in_universe", uni)
        return cache
    except Exception:
        pass
    extra = getattr(cache, "extra_matrices", None)
    if isinstance(extra, dict):
        extra["is_in_universe"] = uni
        return cache
    return cache


def test_compute_indicators_rsi_ma_and_universe_mask():
    from photontest.engine.indicators import compute_indicators

    cache = make_cache(n_bars=60, symbols=("AAA", "BBB"), seed=7)
    D, N = cache.C.shape
    uni = np.ones((D, N), dtype=bool)
    uni[25:35, 0] = False
    cache = _attach_is_in_universe(cache, uni)

    req = {"rsi": {14}, "ma": {5}}
    mats = compute_indicators(cache, req, use_available_bars=True)

    assert "rsi_14" in mats
    assert "ma_5" in mats
    assert "is_in_universe" in mats

    rsi = mats["rsi_14"]
    ma = mats["ma_5"]
    assert rsi.shape == (D, N)
    assert ma.shape == (D, N)

    masked = ~uni
    assert np.isnan(rsi[masked]).all()
    assert np.isnan(ma[masked]).all()
    assert np.isfinite(rsi[uni]).any()
    assert np.isfinite(ma[uni]).any()


def test_compute_indicators_atr_waits_until_after_full_seed_bar():
    from photontest.engine.indicators import compute_indicators

    cache = make_cache(n_bars=5, symbols=("AAA",), seed=17)
    vals = np.asarray([10.0, 12.0, 13.0, 12.0, 15.0], dtype=np.float32)
    cache.O[:, 0] = vals
    cache.H[:, 0] = vals
    cache.L[:, 0] = vals
    cache.C[:, 0] = vals
    cache.V[:, 0] = 1.0

    mats = compute_indicators(cache, {"atr": {3}}, use_available_bars=True)
    atr = mats["atr_3"][:, 0]

    assert np.isnan(atr[0])
    assert np.isnan(atr[1])
    assert np.isnan(atr[2])
    assert np.isfinite(atr[3])


def test_compute_indicators_roc_uses_price_history_before_universe_entry():
    from photontest.engine.indicators import compute_indicators

    cache = make_cache(n_bars=20, symbols=("AAA",), seed=11)
    cache.C[:, 0] = np.linspace(10.0, 29.0, 20, dtype=np.float32)
    uni = np.ones((20, 1), dtype=bool)
    uni[:10, 0] = False
    cache = _attach_is_in_universe(cache, uni)

    mats = compute_indicators(cache, {"roc": {10}}, use_available_bars=True)
    roc = mats["roc_10"][:, 0]

    assert np.isnan(roc[:10]).all()
    assert np.isfinite(roc[10])
    assert np.isclose(roc[10], ((20.0 - 10.0) / 10.0) * 100.0)
