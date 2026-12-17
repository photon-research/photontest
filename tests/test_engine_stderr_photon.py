from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine.analysis import analyze_portfolio
from photontest.engine.rt_funcs import stderr_2d
from photontest.indicators_v2 import _stderr_2d, _stderr_pair_2d
from tests.engine_fixtures import make_ohlcv


def test_stderr_2d_returns_regression_standard_error():
    right = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    left = 2.0 * right + 1.0
    out = stderr_2d(left, right, window=4)
    assert np.isnan(out[2, 0])
    assert out[3, 0] == pytest.approx(0.0)


def test_shared_indicator_stderr_matches_expected_zero_error():
    series = np.asarray([[1.0], [3.0], [5.0], [7.0]], dtype=np.float64)
    out = _stderr_2d(series, 4, np.float64)
    assert out[3, 0] == pytest.approx(0.0)


def test_shared_indicator_stderr_pair_matches_expected_zero_error():
    x = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    y = 4.0 * x - 2.0
    out = _stderr_pair_2d(y, x, 4, np.float64)
    assert out[3, 0] == pytest.approx(0.0)


def test_analysis_rewrites_stderr_requests_for_arbitrary_pair_series():
    strat = AdvancedStrategy(
        name="stderr_rewrite",
        side="long",
        entry_setup="StdErr(C - O, H - L, 3) >= 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    analysis = analyze_portfolio([strat], options={})
    assert len(analysis.stderr_requests) == 1
    req = analysis.stderr_requests[0]
    assert req.left_expr == "(C - O)"
    assert req.right_expr == "(H - L)"
    assert req.count == 3
    assert "_stderr_" in analysis.strategies_rewritten[0].entry_setup


def test_run_backtest_photon_supports_stderr_over_arbitrary_pair_series():
    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=31)
    strat = AdvancedStrategy(
        name="stderr_expr",
        side="long",
        entry_setup="StdErr(C - O, H - L, 3) >= 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "stderr_expr"
    assert len(out["equity_curve"]) == 12