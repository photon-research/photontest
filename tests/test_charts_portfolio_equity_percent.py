import numpy as np

from photontest.charts import create_portfolio_equity_percent


def test_portfolio_equity_percent_uses_tweq_when_present():
    # Strategy with equity_curve and a different TWEQ curve
    s1 = {
        "strategy_name": "s1",
        "equity_curve": [100.0, 200.0],
        "equity_curve_tweq": [100.0, 150.0],  # +50% instead of +100%
        "tweq_weight": 0.5,
    }
    s2 = {
        "strategy_name": "s2",
        "equity_curve": [100.0, 110.0],
        "equity_curve_tweq": [100.0, 110.0],
        "tweq_weight": 0.5,
    }
    fig = create_portfolio_equity_percent(
        [s1, s2],
        portfolio_result=None,
        show_components=True,
        weight_mode="standalone",
    )
    # First two traces should correspond to s1 and s2 TWEQ returns
    y_s1 = np.array(fig.data[0].y, dtype=float)
    y_s2 = np.array(fig.data[1].y, dtype=float)
    # s1: 100 -> 150 => +50% return
    assert np.isclose(y_s1[-1], 0.5, atol=1e-6)
    # s2: 100 -> 110 => +10% return
    assert np.isclose(y_s2[-1], 0.1, atol=1e-6)


def test_portfolio_equity_percent_weighted_mode_scales_by_weight():
    # Two simple TWEQ curves, weights 0.2 and 0.8
    s1 = {
        "strategy_name": "s1",
        "equity_curve_tweq": [100.0, 120.0],  # +20%
        "equity_curve": [100.0, 120.0],
        "tweq_weight": 0.2,
    }
    s2 = {
        "strategy_name": "s2",
        "equity_curve_tweq": [100.0, 110.0],  # +10%
        "equity_curve": [100.0, 110.0],
        "tweq_weight": 0.8,
    }
    fig = create_portfolio_equity_percent(
        [s1, s2],
        portfolio_result=None,
        show_components=True,
        weight_mode="weighted",
    )
    y_s1 = np.array(fig.data[0].y, dtype=float)
    y_s2 = np.array(fig.data[1].y, dtype=float)
    # Weighted contributions: 0.2*20% = 4%, 0.8*10% = 8%
    assert np.isclose(y_s1[-1], 0.04, atol=1e-6)
    assert np.isclose(y_s2[-1], 0.08, atol=1e-6)
