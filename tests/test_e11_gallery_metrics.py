"""Independent checks for the gallery's metric calculation regressions."""
import numpy as np
import pytest
from scipy.stats import linregress

from photontest.metrics.calculator import MetricsCalculator


def _result(equity, **extra):
    return {"equity_curve": equity, "initial_capital": equity[0],
            "final_equity": equity[-1], "trades": [], **extra}


def test_k_ratio_2013_uses_slope_standard_error_and_observation_count():
    equity = [100., 103., 101., 108., 106., 112., 115.]
    regression = linregress(np.arange(len(equity)), np.log(equity))
    expected = regression.slope / regression.stderr * np.sqrt(252) / len(equity)
    metrics = MetricsCalculator(_result(equity)).calculate_all()
    assert metrics["KRatio2013"] == pytest.approx(expected)


@pytest.mark.parametrize("periods_per_year", [4, 12])
def test_ror_ulcer_uses_equal_units_and_the_same_annual_return(periods_per_year):
    equity = [100., 110., 99., 115.]
    metrics = MetricsCalculator(_result(equity), periods_per_year=periods_per_year).calculate_all()
    assert metrics["RorToUlcerIndex"] == pytest.approx(
        metrics["ROR"] * 100 / metrics["_UlcerIndex_Overall"])
    assert metrics["RorToUlcerIndex_1y"] == pytest.approx(
        metrics["ROR_1y"] * 100 / metrics["_UlcerIndex_1y"])


def test_intraday_exposure_includes_positions_closed_before_session_end():
    results = _result([100.] * 6, is_intraday=True,
        bar_dates=["2026-01-05 10:00", "2026-01-05 11:00", "2026-01-05 12:00",
                   "2026-01-06 10:00", "2026-01-06 11:00", "2026-01-06 12:00"],
        session_policy={"kind": "calendar_day"},
        gross_exposure_frac=[0., .6, 0., .3, .9, 0.])
    metrics = MetricsCalculator(results).calculate_all()
    assert metrics["Periods"] == 2
    assert metrics["AvgExp"] == pytest.approx(30.)
    assert metrics["AvgExp_1y"] == pytest.approx(30.)
    assert metrics["MaxExp"] == pytest.approx(90.)


def test_commissions_do_not_create_a_phantom_unallocated_cash_row():
    from tests.test_tracker_isolation_r2_results_layer import _dense, REAL
    from copy import deepcopy
    a, b = deepcopy(REAL), deepcopy(REAL)
    a.name, b.name = "A", "B"
    a.allocation = b.allocation = .5
    _, results = _dense([a, b], "off")
    assert "UNALLOCATED_CASH" not in {r["strategy_name"] for r in results}


def test_real_unallocated_cash_remains_visible():
    from tests.test_tracker_isolation_r2_results_layer import _dense, REAL
    from copy import deepcopy
    a, b = deepcopy(REAL), deepcopy(REAL)
    a.name, b.name = "A", "B"
    a.allocation = b.allocation = .25
    _, results = _dense([a, b], "off")
    cash = next(r for r in results if r["strategy_name"] == "UNALLOCATED_CASH")
    assert cash["equity_curve_alloc_net"] == pytest.approx([50_000.] * 5)


def test_rounding_remainder_on_a_large_book_is_not_cash():
    import numpy as np
    from photontest.engine.results import _holds_unallocated_cash
    book = [1_000_000.0, 5_800_000.0]
    assert not _holds_unallocated_cash(np.array([0.0, 1.4e-8]), book)   # P1: noise, was a -300% DD row
    assert _holds_unallocated_cash(np.array([0.0, 50_000.0]), book)
