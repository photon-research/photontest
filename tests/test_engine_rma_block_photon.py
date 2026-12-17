from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.indicators_v2 import _rma_2d
from tests.engine_fixtures import make_ohlcv


def test_rma_helper_matches_available_bar_wilder_semantics():
    c = np.asarray([[10.0], [11.0], [13.0], [12.0], [15.0]], dtype=np.float64)

    rma = _rma_2d(c, 3, np.float64, use_available_bars=True)

    assert rma.shape == c.shape
    np.testing.assert_allclose(rma[:3, 0], np.asarray([10.0, 10.5, 11.333333333333334]))
    assert np.isfinite(rma[:, 0]).all()


def test_run_backtest_photon_supports_rma_block():
    df = make_ohlcv(n_bars=120, symbols=("AAA", "BBB"), seed=82)
    strat = AdvancedStrategy(
        name="rma_block",
        side="long",
        entry_setup="RMA(14) == RMA(14) & RMA(C - O, 10) == RMA(C - O, 10)",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "rma_block"
    assert len(out["equity_curve"]) == 120
