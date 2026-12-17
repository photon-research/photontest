from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine.indicator_registry import apply_post_process
from photontest.indicators_v2 import _skewness_2d
from tests.engine_fixtures import make_ohlcv


def test_skewness_2d_returns_zero_for_symmetric_series():
    series = np.asarray([[1.0], [2.0], [3.0]], dtype=np.float64)
    out = _skewness_2d(series, 3, np.float64)
    assert np.isnan(out[1, 0])
    assert out[2, 0] == pytest.approx(0.0)


def test_apply_post_process_supports_skewness_for_arbitrary_series():
    inner = np.asarray([[1.0], [2.0], [3.0]], dtype=np.float64)
    out = apply_post_process("skewness", inner, 3, dtype=np.float64, use_available_bars=True)
    assert out.shape == inner.shape
    assert out[2, 0] == pytest.approx(0.0)


def test_run_backtest_photon_supports_skewness_over_arbitrary_series():
    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=19)
    strat = AdvancedStrategy(
        name="skewness_expr",
        side="long",
        entry_setup="Skewness(C - O, 3) >= -10",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "skewness_expr"
    assert len(out["equity_curve"]) == 12