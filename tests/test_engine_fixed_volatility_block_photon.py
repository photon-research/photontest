from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from tests.engine_fixtures import make_ohlcv


def test_run_backtest_photon_supports_fixed_volatility_block():
    df = make_ohlcv(n_bars=96, symbols=("AAA", "BBB"), seed=44)
    strat = AdvancedStrategy(
        name="fixed_vol_block",
        side="long",
        entry_setup=(
            "Variance(C - O, 20) == Variance(C - O, 20) & "
            "ESD(C - O, 20) == ESD(C - O, 20) & "
            "BBTrend(20, 50, 2) == BBTrend(20, 50, 2)"
        ),
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "fixed_vol_block"
    assert len(out["equity_curve"]) == 96