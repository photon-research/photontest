from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.indicators_v2 import donchian_2d, hvol_2d, kc_2d, natr_2d
from tests.engine_fixtures import make_ohlcv


def test_volatility_channel_helpers_return_expected_shapes():
    h = np.asarray([[11.0], [12.0], [13.0], [15.0], [16.0]], dtype=np.float64)
    l = np.asarray([[10.0], [10.5], [11.0], [12.0], [13.5]], dtype=np.float64)
    c = np.asarray([[10.5], [11.2], [12.4], [14.0], [15.2]], dtype=np.float64)

    hvol = hvol_2d(c, 2, use_available_bars=True)
    natr = natr_2d(h, l, c, 2)
    kcbot, kcmid, kctop = kc_2d(h, l, c, 2, 2.0)
    dcbot, dcmid, dctop = donchian_2d(h, l, 2)

    for arr in (hvol, natr, kctop, kcbot, kcmid, dctop, dcbot, dcmid):
        assert arr.shape == c.shape
    assert np.isfinite(hvol[1:, 0]).any()
    assert np.isfinite(natr[1:, 0]).any()
    assert np.isfinite(kctop[1:, 0]).any()
    assert np.isfinite(dctop[1:, 0]).any()


def test_run_backtest_photon_supports_remaining_volatility_channel_block():
    df = make_ohlcv(n_bars=120, symbols=("AAA", "BBB"), seed=81)
    strat = AdvancedStrategy(
        name="volatility_channel_block",
        side="long",
        entry_setup=(
            "NATR(14) == NATR(14) & HVOL(20) == HVOL(20) & "
            "KCTOP(20, 2) >= KCBOT(20, 2) & KCMID(20, 2) == KCMID(20, 2) & "
            "DCTOP(20) >= DCBOT(20) & DCMID(20) == DCMID(20)"
        ),
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "volatility_channel_block"
    assert len(out["equity_curve"]) == 120