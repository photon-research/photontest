from __future__ import annotations

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from tests.engine_fixtures import make_ohlcv


@pytest.mark.parametrize(
    ("name", "entry_setup"),
    [
        ("cdf_expr", "CDF(C - O) > 0.1"),
        ("icdf_expr", "ICDF(0.95) > 0"),
        ("minn_expr", "MinN(2, C, O, H) > 0"),
    ],
)
def test_run_backtest_photon_supports_scalar_helper_public_functions(name: str, entry_setup: str):
    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=37)
    strat = AdvancedStrategy(
        name=name,
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == name
    assert len(out["equity_curve"]) == 12