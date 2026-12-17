from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine.analysis import analyze_portfolio
from photontest.engine.rt_funcs import percentrankn_2d
from tests.engine_fixtures import make_ohlcv


def test_percentrankn_returns_order_statistic():
    # Window=3 values: [10, 20, 30] => pctl=100 -> max=30, pctl=0 -> min=10
    x = np.asarray([[10.0], [20.0], [30.0]], dtype=np.float64)
    out_hi = percentrankn_2d(x, pctl=100.0, window=3)
    out_lo = percentrankn_2d(x, pctl=0.0, window=3)
    assert np.isnan(out_hi[1, 0])
    assert out_hi[2, 0] == 30.0
    assert out_lo[2, 0] == 10.0


def test_analysis_rewrites_percentrankn_requests_for_arbitrary_series():
    strat = AdvancedStrategy(
        name="prn_rewrite",
        side="long",
        entry_setup="PercentRankN(90, C - O, 3) > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    analysis = analyze_portfolio([strat], options={})
    assert len(analysis.percentrankn_requests) == 1
    req = analysis.percentrankn_requests[0]
    assert req.pctl == 90.0
    assert req.count == 3
    assert req.inner_expr == "(C - O)"
    assert "_prn_" in analysis.strategies_rewritten[0].entry_setup


def test_run_backtest_photon_supports_percentrankn_over_arbitrary_series():
    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=19)
    strat = AdvancedStrategy(
        name="prn_expr",
        side="long",
        entry_setup="PercentRankN(90, C - O, 3) == PercentRankN(90, C - O, 3)",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "prn_expr"
    assert len(out["equity_curve"]) == 12

