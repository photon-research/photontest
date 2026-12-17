from __future__ import annotations

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import run_backtest
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.data import prepare_multiindex_data


def test_managed_run_propagates_excursion_tracking_to_non_placeholder_results():
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "O": [100.0] * 6,
            "H": [100.0, 110.0, 115.0, 105.0, 100.0, 100.0],
            "L": [100.0, 90.0, 85.0, 95.0, 100.0, 100.0],
            "C": [100.0] * 6,
            "V": [10_000] * 6,
            "symbol": ["AAA"] * 6,
        },
    ).set_index("date")
    data = prepare_multiindex_data([frame])
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1.0},
    }
    portfolio = PortfolioConfig(
        name="Excursions",
        strategies=[
            StrategyConfig(
                name="Hold",
                entry_setup="C == 100",
                exit_rule="bars_held >= 2",
                max_positions=1,
                qty_type="shares",
                quantity=10,
            ),
        ],
    )
    spec = RunSpec(
        "Excursions",
        "synthetic",
        "2024-01-01",
        "2024-01-06",
        engine_options={
            "engine": "photon",
            "use_portfolio_config": True,
            "track_excursions": True,
            "use_prev_bar_for_entries": False,
            "price_on_market": "close",
            "liquidate_on_end": True,
        },
    )

    result = run_backtest(spec, data, portfolio_config=portfolio)

    assert result["trades"]
    trade = result["trades"][0]
    assert trade["mae_pnl"] < 0
    assert trade["mfe_pnl"] > 0
    # Units pin: excursions are signed fractions of the entry value, not money (PhotonDesk
    # turns them into money for its MAE $ / R columns). Entry 100 x 10 shares; the held bar's
    # low 90 / high 110 (money would be -100 / +100).
    assert trade["mae_pnl"] == pytest.approx(-0.10)
    assert trade["mfe_pnl"] == pytest.approx(0.10)
