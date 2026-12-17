from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.expr_analysis import collect_indicator_requests
from photontest.indicators_v2 import IndicatorCacheV2
from tests.engine_fixtures import make_cache, make_ohlcv


def test_shared_cache_supports_high_value_slice2_public_families():
    df = make_ohlcv(n_bars=80, symbols=("AAA", "BBB"), seed=321)
    cache = make_cache(df)
    strategy = AdvancedStrategy(
        name="slice2_public",
        side="long",
        entry_setup=(
            "TR() > 0 & HMA(10) > KAMA(10) & ZLEMA(10) > AEMA(10) & "
            "MFI(14) > 0 & CMF(14) == CMF(14) & ADL() == ADL() & "
            "CRSI(3, 2, 20) >= 0 & STOCHRSI(14, 14, 3) >= 0 & "
            "SuperTrend(7, 3) == SuperTrend(7, 3) & SAR(0.02, 0.2) == SAR(0.02, 0.2)"
        ),
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    requests = collect_indicator_requests([strategy])
    indicators = IndicatorCacheV2.from_cache(cache, requests)

    expected = {
        "TR",
        "TrueRange",
        "hma_10",
        "kama_10",
        "aema_10",
        "zlema_10",
        "mfi_14",
        "cmf_14",
        "adl",
        "crsi_3_2_20",
        "stochrsi_14_14_3_3",
        "supertrend_7_3.0",
        "sar_0.02_0.2",
    }
    assert expected <= set(indicators.matrices)

    for key in expected:
        assert indicators.matrices[key].shape == cache.C.shape

    assert np.isfinite(indicators.matrices["TR"][1:]).any()
    assert np.isfinite(indicators.matrices["hma_10"]).any()
    assert np.isfinite(indicators.matrices["mfi_14"]).any()
    assert np.isfinite(indicators.matrices["supertrend_7_3.0"]).any()