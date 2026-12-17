"""
Tests for exposure metric calculation in MetricsCalculator.

Verifies that AvgExposure/MaxExposure report actual portfolio exposure
(as % of equity) rather than raw position counts.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from photontest.metrics.calculator import MetricsCalculator


def _make_results(
    equity_curve,
    position_history=None,
    trades=None,
    initial_capital=100000.0,
    qty_type="",
    quantity=0.0,
    max_positions=0,
):
    """Helper to build a minimal results dict."""
    r = {
        "equity_curve": list(equity_curve),
        "initial_capital": initial_capital,
        "final_equity": equity_curve[-1] if len(equity_curve) else initial_capital,
        "trades": trades or [],
    }
    if position_history is not None:
        r["position_history"] = list(position_history)
    if qty_type:
        r["qty_type"] = qty_type
        r["quantity"] = quantity
    if max_positions:
        r["max_positions"] = max_positions
    return r


class TestExposureFromPositionHistory:
    """When only position_history (counts) is available."""

    def test_percent_qty_type(self):
        """5 positions × 0.2 qty → 100% exposure, not 500%."""
        eq = [100000.0] * 100
        pos = [5] * 100  # 5 positions every bar
        results = _make_results(eq, pos, qty_type="percent", quantity=0.2)
        calc = MetricsCalculator(results)
        # exposure should be 5 * 0.2 = 1.0 (100%)
        assert np.allclose(calc.exposure, 1.0), f"Expected 1.0, got {calc.exposure[0]}"
        metrics = calc.calculate_all()
        avg_exp = metrics["AvgExp"]
        max_exp = metrics["MaxExp"]
        assert abs(avg_exp - 100.0) < 1.0, f"AvgExposure should be ~100%, got {avg_exp}%"
        assert abs(max_exp - 100.0) < 1.0, f"MaxExposure should be ~100%, got {max_exp}%"

    def test_zero_positions(self):
        """No positions → 0% exposure."""
        eq = [100000.0] * 50
        pos = [0] * 50
        results = _make_results(eq, pos, qty_type="percent", quantity=0.2)
        calc = MetricsCalculator(results)
        assert np.allclose(calc.exposure, 0.0)
        metrics = calc.calculate_all()
        assert metrics["AvgExp"] == 0.0
        assert metrics["MaxExp"] == 0.0

    def test_partial_positions(self):
        """3 positions × 0.2 = 60% exposure."""
        eq = [100000.0] * 50
        pos = [3] * 50
        results = _make_results(eq, pos, qty_type="percent", quantity=0.2)
        calc = MetricsCalculator(results)
        assert np.allclose(calc.exposure, 0.6)
        metrics = calc.calculate_all()
        assert abs(metrics["AvgExp"] - 60.0) < 1.0

    def test_max_positions_fallback(self):
        """When qty_type not set but max_positions=5, assume 1/5 = 20% per pos."""
        eq = [100000.0] * 50
        pos = [5] * 50
        results = _make_results(eq, pos, max_positions=5)
        calc = MetricsCalculator(results)
        # 5 * (1/5) = 1.0
        assert np.allclose(calc.exposure, 1.0)

    def test_varying_position_count(self):
        """Mixed position counts yield correct time-varying exposure."""
        eq = [100000.0] * 10
        pos = [0, 1, 2, 3, 4, 5, 4, 3, 2, 0]
        results = _make_results(eq, pos, qty_type="percent", quantity=0.2)
        calc = MetricsCalculator(results)
        expected = np.array(pos) * 0.2
        assert np.allclose(calc.exposure, expected)
        metrics = calc.calculate_all()
        assert abs(metrics["MaxExp"] - 100.0) < 1.0  # max 5*0.2=1.0 → 100%
        assert abs(metrics["AvgExp"] - np.mean(expected) * 100) < 1.0


class TestExposureFromTrades:
    """When trade-level data with bar indices is available."""

    def test_single_trade_exposure(self):
        """One trade: $20k position on $100k equity = 20%."""
        eq = [100000.0] * 10
        trades = [{
            "entry_bar_idx": 2,
            "exit_bar_idx": 5,
            "shares": 200,
            "entry_price": 100.0,  # 200 × $100 = $20,000
            "pnl": 500.0,
        }]
        results = _make_results(eq, trades=trades)
        calc = MetricsCalculator(results)
        # Bars 2-5 should have 20% exposure, rest 0
        assert calc.exposure[0] == 0.0
        assert calc.exposure[1] == 0.0
        assert abs(calc.exposure[2] - 0.2) < 0.01
        assert abs(calc.exposure[5] - 0.2) < 0.01
        assert calc.exposure[6] == 0.0

    def test_overlapping_trades(self):
        """Two overlapping trades: combined exposure."""
        eq = [100000.0] * 10
        trades = [
            {"entry_bar_idx": 1, "exit_bar_idx": 6, "shares": 200, "entry_price": 100.0},
            {"entry_bar_idx": 3, "exit_bar_idx": 8, "shares": 300, "entry_price": 100.0},
        ]
        results = _make_results(eq, trades=trades)
        calc = MetricsCalculator(results)
        # Bar 1-2: only trade 1 → $20k/100k = 0.2
        assert abs(calc.exposure[1] - 0.2) < 0.01
        # Bar 3-6: both → ($20k+$30k)/100k = 0.5
        assert abs(calc.exposure[4] - 0.5) < 0.01
        # Bar 7-8: only trade 2 → $30k/100k = 0.3
        assert abs(calc.exposure[7] - 0.3) < 0.01

    def test_datetime_trades_fallback(self):
        """Trades with string dates should fall back to position_history."""
        eq = [100000.0] * 10
        pos = [2] * 10
        trades = [
            {"entry_date": "2024-01-01", "exit_date": "2024-01-05", "shares": 100, "entry_price": 50},
        ]
        results = _make_results(eq, pos, trades=trades, qty_type="percent", quantity=0.25)
        calc = MetricsCalculator(results)
        # Should fall back to position_history path since trade dates are strings
        assert np.allclose(calc.exposure, 0.5)  # 2 * 0.25


class TestExposureOldBugRegression:
    """Regression: the old bug returned position counts as exposure."""

    def test_max_5_positions_not_500_percent(self):
        """The exact scenario that triggered the bug report.

        max_positions=5, qty_type=percent, quantity=0.2 → max should be 100%, not 500%.
        """
        eq = [100000.0] * 200
        # Simulate varying positions over time
        pos = [0] * 20 + [3] * 60 + [5] * 80 + [2] * 40
        results = _make_results(eq, pos, qty_type="percent", quantity=0.2, max_positions=5)
        calc = MetricsCalculator(results)
        metrics = calc.calculate_all()
        # Old bug: MaxExposure would be 500.0 (5 * 100)
        # Fixed: MaxExposure should be 100.0 (5 * 0.2 * 100)
        assert metrics["MaxExp"] <= 100.0 + 1e-6, \
            f"MaxExposure should be ≤100%, got {metrics['MaxExposure']}%"
        assert metrics["AvgExp"] < 100.0, \
            f"AvgExposure should be <100%, got {metrics['AvgExposure']}%"
        # Verify exact values
        expected_avg = np.mean(np.array(pos) * 0.2) * 100
        assert abs(metrics["AvgExp"] - expected_avg) < 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
