from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine.analysis import analyze_portfolio
from photontest.engine.rt_funcs import spearman_2d
from tests.engine_fixtures import make_ohlcv


def test_spearman_2d_returns_one_for_monotonic_series():
    left = np.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    right = np.asarray([[10.0], [20.0], [30.0], [40.0]], dtype=np.float64)
    out = spearman_2d(left, right, window=4)
    assert np.isnan(out[2, 0])
    assert out[3, 0] == pytest.approx(1.0)


def test_analysis_rewrites_spearman_requests_for_arbitrary_series():
    strat = AdvancedStrategy(
        name="spearman_rewrite",
        side="long",
        entry_setup="Spearman(C - O, H - L, 3) > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    analysis = analyze_portfolio([strat], options={})
    assert len(analysis.spearman_requests) == 1
    req = analysis.spearman_requests[0]
    assert req.left_expr == "(C - O)"
    assert req.right_expr == "(H - L)"
    assert req.count == 3
    assert "_spearman_" in analysis.strategies_rewritten[0].entry_setup


def test_run_backtest_photon_supports_spearman_over_arbitrary_series():
    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=17)
    strat = AdvancedStrategy(
        name="spearman_expr",
        side="long",
        entry_setup="Spearman(C - O, H - L, 3) >= -1",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "spearman_expr"
    assert len(out["equity_curve"]) == 12