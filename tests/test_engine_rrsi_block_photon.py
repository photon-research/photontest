from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.indicators_v2 import _rrsi_2d, _rsi_wilder_2d
from tests.engine_fixtures import make_ohlcv


def test_rrsi_helper_hits_requested_level_bar_by_bar():
    close = np.asarray(
        [[10.0], [11.0], [13.0], [12.0], [15.0], [14.0]],
        dtype=np.float64,
    )
    target = np.asarray(
        [[50.0], [50.0], [60.0], [40.0], [55.0], [35.0]],
        dtype=np.float64,
    )

    rrsi = _rrsi_2d(close, 2, target, np.float64, use_available_bars=True)

    for i, j in np.argwhere(np.isfinite(rrsi)):
        adjusted = close.copy()
        adjusted[i, j] = rrsi[i, j]
        realized = _rsi_wilder_2d(adjusted, 2, np.float64, use_available_bars=True)
        assert realized[i, j] == pytest.approx(target[i, j])


def test_run_backtest_photon_supports_rrsi_entry_limit_block():
    df = make_ohlcv(n_bars=120, symbols=("AAA", "BBB"), seed=83)
    strat = AdvancedStrategy(
        name="rrsi_block",
        side="long",
        entry_setup="C > 0",
        entry_limit="RRSI(2, If(C > O, 60, 40))",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "rrsi_block"
    assert len(out["equity_curve"]) == 120