from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.beta_policy import (
    beta_capacity_scale,
    beta_exposure,
    calculate_beta_policy,
    distance_from_interval,
    normalize_beta_policy,
)


def _prices_from_returns(returns: list[float]) -> np.ndarray:
    prices = [100.0]
    for value in returns:
        prices.append(prices[-1] * (1.0 + value))
    return np.asarray(prices)


def test_calculates_paired_observation_beta_and_structural_benchmark() -> None:
    benchmark = _prices_from_returns([0.01, -0.02, 0.03, 0.01])
    asset = _prices_from_returns([0.02, -0.04, 0.06, 0.02])
    result = calculate_beta_policy(
        np.column_stack([asset, benchmark]),
        symbols=["AAA", "SPY"],
        dates=range(5),
        policy={"benchmark": "spy", "lookback": 4, "min_periods": 3, "max_net_beta_exposure": 1.0},
    )

    assert result.values[-1, 0] == pytest.approx(2.0)
    assert result.sources[-1, 0] == "rolling"
    assert result.values[1, 1] == 1.0
    assert result.sources[1, 1] == "benchmark"


def test_paired_missing_observations_override_and_zero_variance() -> None:
    closes = np.asarray(
        [[100.0, 100.0, 100.0], [102.0, 101.0, 100.0], [np.nan, 102.0, 100.0], [106.0, 103.0, 100.0]]
    )
    result = calculate_beta_policy(
        closes,
        symbols=["VXX", "SPY", "FLAT"],
        dates=range(4),
        policy={
            "benchmark": "SPY",
            "lookback": 3,
            "min_periods": 2,
            "max_gross_beta_exposure": 2.0,
            "overrides": {"vxx": -4.0},
        },
    )

    assert result.values[1, 0] == -4.0
    assert result.sources[1, 0] == "override"
    assert np.isnan(result.values[-1, 0])
    assert result.values[-1, 2] == 0.0

    zero_variance = calculate_beta_policy(
        np.column_stack([np.arange(100.0, 104.0), np.full(4, 100.0)]),
        symbols=["AAA", "SPY"],
        dates=range(4),
        policy={"benchmark": "SPY", "lookback": 3, "min_periods": 2, "max_net_beta_exposure": 1.0},
    )
    assert np.isnan(zero_variance.values[-1, 0])


def test_decision_timing_uses_only_available_completed_close() -> None:
    benchmark = _prices_from_returns([0.01, 0.02, -0.01])
    result = calculate_beta_policy(
        np.column_stack([benchmark * 1.5, benchmark]),
        symbols=["AAA", "SPY"],
        dates=["d0", "d1", "d2", "d3"],
        policy={"benchmark": "SPY", "lookback": 3, "min_periods": 2, "max_net_beta_exposure": 1.0},
    )

    _, _, next_open_date = result.row_for_decision(2, execution_boundary="next_open")
    _, _, preclose_date = result.row_for_decision(2, execution_boundary="this_close")
    _, _, postclose_date = result.row_for_decision(2, execution_boundary="this_close", post_close=True)
    assert (next_open_date, preclose_date, postclose_date) == ("d2", "d1", "d2")


def test_rejects_independent_instrument_only_sessions() -> None:
    closes = np.asarray(
        [[100.0, 100.0], [101.0, 101.0], [102.0, np.nan]],
        dtype=np.float64,
    )

    with pytest.raises(ValueError, match="unsupported calendar or stale benchmark"):
        calculate_beta_policy(
            closes,
            symbols=("BTC", "SPY"),
            dates=("friday-1", "friday", "saturday"),
            policy={
                "benchmark": "SPY",
                "lookback": 2,
                "min_periods": 2,
                "max_net_beta_exposure": 1.0,
            },
        )


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ({"max_net_beta_exposure": 1.0}, "benchmark"),
        ({"benchmark": "SPY"}, "at least one"),
        ({"benchmark": "SPY", "lookback": 2, "min_periods": 3, "max_net_beta_exposure": 1.0}, "min_periods"),
        ({"benchmark": "SPY", "min_net_beta_exposure": 1.0, "max_net_beta_exposure": 0.0}, "cannot exceed"),
        ({"benchmark": "SPY", "max_net_beta_exposure": 1.0, "overrides": {"SPY": 2.0}}, "cannot override"),
        ({"benchmark": "SPY", "max_net_beta_exposure": 1.0, "overrides": {"VXX": np.inf}}, "finite"),
    ],
)
def test_policy_validation_fails_closed(policy: dict, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        normalize_beta_policy(policy)


def test_exposure_and_interval_distance_use_signed_beta_contributions() -> None:
    net, gross, unknown = beta_exposure([1.0, 0.1, 0.2], [1.0, -4.0, np.nan])
    assert net == pytest.approx(0.6)
    assert gross == pytest.approx(1.4)
    assert unknown == pytest.approx(0.2)
    assert distance_from_interval(0.6, -0.5, 1.0) == 0.0
    assert distance_from_interval(-0.7, -0.5, 1.0) == pytest.approx(0.2)


def test_beta_capacity_scale_clips_and_allows_breach_reduction() -> None:
    assert beta_capacity_scale(
        current_net=0.0,
        current_gross=0.0,
        net_delta=0.4,
        gross_delta=0.4,
        unknown_notional=0.0,
        min_net=None,
        max_net=0.3,
        max_gross=None,
    ) == pytest.approx(0.75)
    assert beta_capacity_scale(
        current_net=0.5,
        current_gross=0.5,
        net_delta=-0.1,
        gross_delta=0.1,
        unknown_notional=0.0,
        min_net=None,
        max_net=0.3,
        max_gross=None,
    ) == 1.0


def test_beta_capacity_scale_is_conservative_with_unknown_exposure() -> None:
    assert beta_capacity_scale(
        current_net=0.0,
        current_gross=0.2,
        net_delta=0.1,
        gross_delta=0.1,
        unknown_notional=0.3,
        min_net=-0.5,
        max_net=0.5,
        max_gross=1.0,
    ) == pytest.approx(0.0, abs=1e-12)
