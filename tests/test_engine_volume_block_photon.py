from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from tests.engine_fixtures import make_ohlcv


def test_run_backtest_photon_supports_medium_volume_block():
    df = make_ohlcv(n_bars=48, symbols=("AAA", "BBB"), seed=43)
    strat = AdvancedStrategy(
        name="volume_block",
        side="long",
        entry_setup=(
            "PVT() == PVT() & EOM(14) == EOM(14) & "
            "VO(12, 26) == VO(12, 26) & ChaikinOsc(3, 10) == ChaikinOsc(3, 10)"
        ),
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "volume_block"
    assert len(out["equity_curve"]) == 48