from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from tests.engine_fixtures import make_ohlcv


def test_run_backtest_photon_supports_medium_oscillator_block():
    df = make_ohlcv(n_bars=48, symbols=("AAA", "BBB"), seed=41)
    strat = AdvancedStrategy(
        name="osc_block",
        side="long",
        entry_setup=(
            "WILLR(14) <= 0 & CMO(14) == CMO(14) & "
            "TSI(25, 13) == TSI(25, 13) & TRIX(15) == TRIX(15) & "
            "PPO(12, 26) == PPO(12, 26) & UO(7, 14, 28) >= 0"
        ),
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "osc_block"
    assert len(out["equity_curve"]) == 48