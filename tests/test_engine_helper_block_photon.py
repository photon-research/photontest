from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from tests.engine_fixtures import make_ohlcv


def test_run_backtest_photon_supports_helper_indicator_block():
    df = make_ohlcv(n_bars=48, symbols=("AAA", "BBB"), seed=44)
    strat = AdvancedStrategy(
        name="helper_block",
        side="long",
        entry_setup="KER(10) > 0.2 & ATHC() >= ATHC()[1]",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "helper_block"
    assert len(out["equity_curve"]) == 48