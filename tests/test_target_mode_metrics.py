from __future__ import annotations

import pytest

from tests.test_target_mode_results import _portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


def test_target_metrics_use_actual_fills_and_final_tracking_error() -> None:
    portfolio = _portfolio(target=True)
    state = run_simulation(portfolio, options={"liquidate_on_end": False})

    metrics = build_results(state, portfolio)[0]["target"]["metrics"]

    assert metrics["requested_notional"] == pytest.approx(440.0)
    assert metrics["ordered_notional"] == pytest.approx(440.0)
    assert metrics["filled_notional"] == pytest.approx(440.0)
    assert metrics["turnover"] == pytest.approx(0.44)
    assert metrics["tracking_error_notional"] == 0.0
    assert metrics["suppression_count"] == 0
    assert metrics["external_gross_notional"] == 0.0


def test_partial_fill_reports_tracking_error_and_filled_notional_only() -> None:
    # D8: the volume cap reads the previous bar's volume, so the targets start after a lead bar.
    portfolio = _portfolio(target=True, lead_bar=True)
    state = run_simulation(
        portfolio,
        options={"max_volume_participation": 0.001, "liquidate_on_end": False},
    )

    metrics = build_results(state, portfolio)[0]["target"]["metrics"]

    assert metrics["filled_notional"] < metrics["ordered_notional"]
    assert metrics["tracking_error_notional"] > 0.0
