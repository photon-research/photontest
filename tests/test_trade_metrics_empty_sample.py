import numpy as np
import pytest

from photontest.metrics import MetricsCalculator


TRADE_STATISTICS = (
    "PctWins", "Expectancy", "Expectancy_1Y", "AvgWin", "AvgLoss",
    "WinLen", "LossLen", "ProfitFactor", "TharpSQN", "MAE", "MFE",
)


@pytest.mark.parametrize("bars", [0, 1, 20])
def test_no_closed_trades_has_counts_but_no_trade_statistics(bars):
    curve = np.linspace(1000., 1200., bars).tolist()
    metrics = MetricsCalculator({"equity_curve": curve, "trades": [],
                                 "initial_capital": 1000., "final_equity": 1200.,
                                 "gross_exposure_frac": [0.5] * bars}).calculate_all()
    for key in TRADE_STATISTICS:
        assert np.isnan(metrics[key]), key
    for key in ("Exits", "Trades", "Trades_per_year", "_wins", "_losses"):
        assert metrics[key] == 0, key
    if bars:
        assert metrics["AvgExp"] == 50.


@pytest.mark.parametrize("pnl", [10., -10.])
def test_empty_win_or_loss_subsample_is_unavailable(pnl):
    trade = {"pnl": pnl, "entry_price": 100., "shares": 1., "bars_held": 2}
    metrics = MetricsCalculator({"equity_curve": [1000., 1000. + pnl],
                                 "initial_capital": 1000., "trades": [trade]}).calculate_all()
    missing = ("AvgLoss", "LossLen") if pnl > 0 else ("AvgWin", "WinLen")
    assert all(np.isnan(metrics[key]) for key in missing)
    assert np.isnan(metrics["TharpSQN"])
    assert metrics["PctWins"] == (1. if pnl > 0 else 0.)
    assert metrics["Expectancy"] == pnl


def test_flat_trade_has_zero_expectancy_but_undefined_profit_factor():
    metrics = MetricsCalculator({"equity_curve": [1000., 1000.], "initial_capital": 1000.,
                                 "trades": [{"pnl": 0., "entry_price": 100., "shares": 1.}]}).calculate_all()
    assert metrics["Expectancy"] == 0.
    assert metrics["PctWins"] == 0.
    assert np.isnan(metrics["ProfitFactor"])
    assert np.isnan(metrics["MAE"]) and np.isnan(metrics["MFE"])  # not recorded


def test_metrics_fallback_does_not_invent_an_empty_win_rate(monkeypatch):
    from photontest.app_services.adapters.photontest_adapter import calculate_metrics_safe

    def fail(self):
        raise ValueError("fixture: full metrics unavailable")

    monkeypatch.setattr(MetricsCalculator, "calculate_all", fail)
    metrics = calculate_metrics_safe({"equity_curve": [1000.], "trades": []})
    assert metrics["Trades"] == 0
    assert np.isnan(metrics["PctWins"])


def test_mae_mfe_turn_engine_fractions_into_money():
    # The engine's mae_pnl/mfe_pnl are fractions of the entry value: -15% of 10 x 100 = -150,
    # i.e. 15% of the 1,000 capital (the old read divided the fraction itself: 0.015%).
    trade = {"pnl": 50., "entry_price": 100., "shares": 10., "bars_held": 2,
             "mae_pnl": -0.15, "mfe_pnl": 0.2, "point_value": 1.0}
    metrics = MetricsCalculator({"equity_curve": [1000., 1050.], "initial_capital": 1000.,
                                 "trades": [trade]}).calculate_all()
    assert metrics["MAE"] == pytest.approx(15.0)
    assert metrics["MFE"] == pytest.approx(20.0)
