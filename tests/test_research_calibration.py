"""P2-D6: cost-calibration loop (slippage param recovery from fills)."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.research.calibration import (
    calibrate_slippage, realized_slippage_bps, SlippageCalibration,
)


def test_realized_slippage_sign_aware():
    # buy filled 10 bps above reference => +10 adverse
    assert realized_slippage_bps(100.10, 100.0, "buy") == pytest.approx(10.0, abs=1e-6)
    # sell filled 10 bps below reference => +10 adverse (sign flips)
    assert realized_slippage_bps(99.90, 100.0, "sell") == pytest.approx(10.0, abs=1e-6)
    # buy with price improvement (below ref) => negative (favorable)
    assert realized_slippage_bps(99.95, 100.0, "long") == pytest.approx(-5.0, abs=1e-6)
    # unusable inputs => None
    assert realized_slippage_bps(100.0, 0.0, "buy") is None
    assert realized_slippage_bps("x", 100.0, "buy") is None
    assert realized_slippage_bps(100.0, 100.0, "???") is None


def _fills_with_known_slippage(known_bps, n, ref=100.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        side = "buy" if i % 2 == 0 else "sell"
        sign = 1.0 if side == "buy" else -1.0
        noise = rng.normal(0.0, 0.5)  # small bps noise
        eff = known_bps + noise
        ex = ref * (1.0 + sign * eff / 1e4)
        out.append({"executed_price": ex, "reference_price": ref, "side": side})
    return out


def test_calibration_recovers_known_slippage():
    cal = calibrate_slippage(_fills_with_known_slippage(8.0, 400), min_fills=10)
    assert cal.status == "ok" and cal.n_fills == 400
    assert cal.median_bps == pytest.approx(8.0, abs=0.5)
    assert cal.proposed_slippage_bps == pytest.approx(8.0, abs=0.5)


def test_calibration_median_robust_to_outliers():
    fills = _fills_with_known_slippage(5.0, 200, seed=1)
    # inject a few wild outliers; the median proposal must stay near the true 5 bps
    fills += [{"executed_price": 100.0 * (1 + 5.0), "reference_price": 100.0, "side": "buy"}] * 5
    cal = calibrate_slippage(fills)
    assert cal.proposed_slippage_bps == pytest.approx(5.0, abs=1.0)
    assert cal.mean_bps > cal.median_bps  # mean is dragged by the outliers, median isn't


def test_calibration_proposal_non_negative():
    # consistent price improvement (negative realized) => proposed cost clamped to 0
    fills = [{"executed_price": 99.95, "reference_price": 100.0, "side": "buy"}] * 50
    cal = calibrate_slippage(fills)
    assert cal.median_bps < 0 and cal.proposed_slippage_bps == 0.0


def test_calibration_insufficient_data():
    cal = calibrate_slippage(_fills_with_known_slippage(5.0, 4), min_fills=10)
    assert cal.status == "insufficient_data" and cal.proposed_slippage_bps is None


def test_calibration_skips_unusable_rows_without_raising():
    fills = (_fills_with_known_slippage(6.0, 20)
             + [{"executed_price": None, "reference_price": 100.0, "side": "buy"},
                {"executed_price": 100.0, "reference_price": 0.0, "side": "sell"},
                {"reference_price": 100.0, "side": "buy"}])  # missing executed_price
    cal = calibrate_slippage(fills)
    assert cal.status == "ok" and cal.n_fills == 20  # only the 20 valid rows counted
