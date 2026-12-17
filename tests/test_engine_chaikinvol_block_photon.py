from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.indicators_v2 import chaikinvol_2d
from tests.engine_fixtures import make_ohlcv


def test_chaikinvol_returns_percent_change_of_ema_range():
    h = np.asarray([[11.0], [12.0], [13.0], [14.0], [16.0]], dtype=np.float64)
    l = np.asarray([[10.0], [10.5], [11.0], [11.5], [12.0]], dtype=np.float64)
    out = chaikinvol_2d(h, l, 2)
    assert out.shape == h.shape
    assert np.isnan(out[0, 0])
    assert np.isnan(out[1, 0])
    assert np.isfinite(out[2:, 0]).all()


def test_run_backtest_photon_supports_chaikinvol_block():
    df = make_ohlcv(n_bars=96, symbols=("AAA", "BBB"), seed=73)
    strat = AdvancedStrategy(
        name="chaikinvol_block",
        side="long",
        entry_setup="ChaikinVol(10) == ChaikinVol(10)",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "chaikinvol_block"
    assert len(out["equity_curve"]) == 96