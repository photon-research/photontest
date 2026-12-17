from __future__ import annotations

import numpy as np
import pandas as pd

from examples.strategy_library.crypto.btc_regime_recipe import (
    build_btc_regime_library,
    create_btc_regime_portfolio,
)
from photontest.engine.library import preprocess_library, resolve_library
from photontest.shared_cache import SharedDataCache
from photontest.indicators_v2 import _ker_2d, _sma_2d


def _make_btc_recipe_cache() -> SharedDataCache:
    d = 140
    dates = pd.bdate_range("2024-01-01", periods=d, freq="B")
    symbols = ["ETHUSDT", "BTCUSDT", "SOLUSDT"]

    idx = np.arange(d, dtype=np.float64)
    eth = 50.0 + 0.15 * idx + 1.5 * np.sin(idx / 5.0)
    btc = np.where(idx < 120, 100.0 + 0.5 * idx, 160.0 - 2.0 * (idx - 120))
    sol = 30.0 + 0.10 * idx + 1.2 * np.cos(idx / 6.0)

    c = np.column_stack([eth, btc, sol]).astype(np.float64)
    o = np.vstack([c[0], c[:-1]])
    h = np.maximum(o, c) + 0.75
    l = np.minimum(o, c) - 0.75
    v = np.tile(np.asarray([[1500.0, 5000.0, 1200.0]], dtype=np.float64), (d, 1))

    return SharedDataCache(
        O=o,
        H=h,
        L=l,
        C=c,
        V=v,
        all_dates=dates.to_numpy(),
        symbols=symbols,
        date_to_row={pd.Timestamp(day): i for i, day in enumerate(dates)},
        symbol_to_col={symbol: i for i, symbol in enumerate(symbols)},
        dtype="float64",
        extra_matrices=None,
    )


def test_btc_regime_recipe_requests_and_meaning():
    cache = _make_btc_recipe_cache()
    library = build_btc_regime_library()
    requests, parsed, classifications = preprocess_library(library)
    assert requests["ma"] == {100}
    assert requests["ker"] == {15}

    mats = {
        "O": cache.O.copy(), "H": cache.H.copy(), "L": cache.L.copy(), "C": cache.C.copy(), "V": cache.V.copy(),
        "ma_100": _sma_2d(cache.C, 100, np.float64, use_available_bars=False),
        "ker_15": _ker_2d(cache.C, 15, np.float64),
    }
    out = resolve_library(library, mats, parsed_asts=parsed, classifications=classifications,
                          symbols=list(cache.symbols), use_available_bars=False, dtype=np.float64)
    # BTC's signals are broadcast to every symbol.
    btc = list(cache.symbols).index("BTCUSDT")
    ma = mats["ma_100"][:, btc]
    ker = mats["ker_15"][:, btc]
    warm = np.isnan(ma)
    for col in range(len(cache.symbols)):
        np.testing.assert_array_equal(out["btc_above_average"][~warm, col], cache.C[~warm, btc] > ma[~warm])
        np.testing.assert_array_equal(out["btc_below_average"][~warm, col], cache.C[~warm, btc] < ma[~warm])
        np.testing.assert_array_equal(out["btc_trend_quality"][~warm, col], ker[~warm] > 0.4)
    assert out["btc_above_average"].any()
    assert out["btc_below_average"].any()
    assert out["btc_trend_quality"].any()
    assert not out["btc_trend_quality"][~warm].all()


def test_btc_regime_recipe_example_builds_portfolio_config():
    portfolio = create_btc_regime_portfolio()

    assert portfolio.engine_options["use_library_data_block"] is True
    assert portfolio.engine_options["rt_library_use_available_bars"] is True
    assert portfolio.library == build_btc_regime_library()
    assert "BTCUSDT" in portfolio.library["btc_above_average"]
    assert "btc_above_average" in portfolio.strategies[0].entry_setup
    assert "btc_trend_quality" in portfolio.strategies[0].entry_setup
    assert "btc_below_average" in portfolio.strategies[0].exit_rule
