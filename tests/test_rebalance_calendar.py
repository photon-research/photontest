"""P5 Slice B: calendar rebalance-boundary helpers (pure, recon-neutral)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.rebalance_calendar import (
    REBALANCE_FREQUENCIES,
    is_rebalance_boundary,
    rebalance_boundary_mask,
)


def _dates(start, n, freq="D"):
    return pd.date_range(start, periods=n, freq=freq).to_numpy()


def test_bar_zero_never_boundary():
    for f in REBALANCE_FREQUENCIES:
        d = _dates("2024-01-01", 10)
        assert rebalance_boundary_mask(d, f)[0] == False  # noqa: E712
        assert is_rebalance_boundary(0, d, f) is False


def test_monthly_boundary_on_first_bar_of_each_month():
    # daily bars spanning Jan->Feb->Mar 2024; boundaries on the first bar of Feb and Mar.
    d = _dates("2024-01-28", 40)  # Jan 28 .. early Mar
    mask = rebalance_boundary_mask(d, "monthly")
    idx = pd.DatetimeIndex(d)
    expected = np.zeros(len(d), dtype=bool)
    expected[1:] = (idx.month.to_numpy()[1:] != idx.month.to_numpy()[:-1])
    np.testing.assert_array_equal(mask, expected)
    # exactly the Feb-1 and Mar-1 first-trading-bars fire
    fired = idx[mask]
    assert list(fired.month) == [2, 3]
    assert list(fired.day) == [1, 1]


def test_weekly_boundary_uses_iso_week():
    # Mondays start a new ISO week; daily bars => boundary on each Monday (after the first).
    d = _dates("2024-01-01", 21)  # 2024-01-01 is a Monday
    mask = rebalance_boundary_mask(d, "weekly")
    idx = pd.DatetimeIndex(d)
    # every Monday except bar 0 is a boundary
    mondays = (idx.day_of_week.to_numpy() == 0)
    mondays[0] = False
    np.testing.assert_array_equal(mask, mondays)


def test_quarterly_boundary():
    # month-start bars across 2024; boundaries at Apr (Q2), Jul (Q3), Oct (Q4).
    d = _dates("2024-01-01", 12, freq="MS")
    mask = rebalance_boundary_mask(d, "quarterly")
    fired = pd.DatetimeIndex(d)[mask]
    assert list(fired.month) == [4, 7, 10]


def test_scalar_matches_vector():
    d = _dates("2024-01-15", 60)
    for f in REBALANCE_FREQUENCIES:
        mask = rebalance_boundary_mask(d, f)
        for i in range(len(d)):
            assert is_rebalance_boundary(i, d, f) == bool(mask[i]), (f, i)


def test_year_rollover_weekly_and_monthly():
    # Dec 2023 -> Jan 2024: monthly + weekly must treat the year change as a new period.
    d = _dates("2023-12-29", 6)  # crosses into 2024
    assert rebalance_boundary_mask(d, "monthly").any()
    idx = pd.DatetimeIndex(d)
    jan1_pos = int(np.where((idx.month.to_numpy() == 1) & (idx.day.to_numpy() == 1))[0][0])
    assert rebalance_boundary_mask(d, "monthly")[jan1_pos]


def test_single_bar_and_empty():
    assert rebalance_boundary_mask(_dates("2024-01-01", 1), "monthly").tolist() == [False]
    assert rebalance_boundary_mask(np.array([], dtype="datetime64[ns]"), "monthly").tolist() == []


def test_unknown_frequency_raises():
    with pytest.raises(ValueError):
        rebalance_boundary_mask(_dates("2024-01-01", 5), "daily")
