"""Raw settlement rates on the bar that ends at the settlement (UTC)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources import binance_funding_rates as funding


def _events(times, rates):
    return pd.DataFrame(
        {"funding_rate": rates}, index=pd.to_datetime(times, utc=True, format="mixed")
    )


@pytest.mark.parametrize("bar_label", ["start", "end"])
def test_boundary_event_belongs_to_bar_ending_at_settlement(bar_label):
    ends = pd.date_range("2024-01-01 07:00", periods=3, freq="h", tz="UTC")
    bars = ends - pd.Timedelta(hours=1) if bar_label == "start" else ends
    events = _events(["2024-01-01 08:00Z"], [0.002])

    actual = funding.funding_rate_per_bar(events, bars, bar_label)

    pd.testing.assert_series_equal(
        actual, pd.Series([0.0, 0.002, 0.0], index=bars, name="funding_rate")
    )


@pytest.mark.parametrize("bar_label", ["start", "end"])
def test_two_events_sum_once_and_outside_events_are_dropped(bar_label):
    ends = pd.date_range("2024-01-01 07:00", periods=3, freq="h", tz="UTC")
    bars = ends - pd.Timedelta(hours=1) if bar_label == "start" else ends
    events = _events(
        ["2024-01-01 06:00Z", "2024-01-01 07:15Z", "2024-01-01 08:00Z",
         "2024-01-01 09:00Z", "2024-01-01 09:00:00.000000001Z"],
        [0.99, 0.003, -0.001, 0.004, 0.99],
    )

    actual = funding.funding_rate_per_bar(events, bars, bar_label)

    np.testing.assert_allclose(actual, [0.0, 0.002, 0.004])
    assert actual.index.equals(bars)


def test_timezone_aware_bars_and_naive_utc_events_align():
    bars = pd.date_range("2024-01-01 08:00", periods=3, freq="h", tz="Europe/Prague")
    bars.name = "date"
    events = pd.DataFrame(
        {"funding_rate": [0.002]}, index=pd.to_datetime(["2024-01-01 08:00"])
    )

    actual = funding.funding_rate_per_bar(events, bars, "end")

    pd.testing.assert_series_equal(
        actual, pd.Series([0.0, 0.002, 0.0], index=bars, name="funding_rate")
    )


def test_regular_grid_without_frequency_metadata():
    bars = pd.DatetimeIndex(["2024-01-01 06:00", "2024-01-01 06:15", "2024-01-01 06:30"])
    events = _events(["2024-01-01 06:15Z"], [0.002])

    actual = funding.funding_rate_per_bar(events, bars, "start")

    np.testing.assert_array_equal(actual, [0.002, 0.0, 0.0])


@pytest.mark.parametrize("periods", [0, 1, 3])
def test_empty_events_return_zero_on_the_original_bar_grid(periods):
    bars = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")
    events = pd.DataFrame({"funding_rate": []}, index=pd.DatetimeIndex([]))

    actual = funding.funding_rate_per_bar(events, bars, "start")

    pd.testing.assert_series_equal(
        actual, pd.Series(0.0, index=bars, name="funding_rate")
    )


def test_single_bar_with_explicit_frequency():
    bars = pd.date_range("2024-01-01 07:00", periods=1, freq="h", tz="UTC")
    events = _events(["2024-01-01 08:00Z"], [0.002])
    assert funding.funding_rate_per_bar(events, bars, "start").iloc[0] == 0.002


@pytest.mark.parametrize("bar_label", ["middle", "", None])
def test_invalid_bar_label_is_refused(bar_label):
    bars = pd.date_range("2024-01-01", periods=3, freq="h")
    with pytest.raises(ValueError, match="bar_label"):
        funding.funding_rate_per_bar(_events([], []), bars, bar_label)


@pytest.mark.parametrize("times", [
    ["2024-01-01 07:00"],
    ["2024-01-01 07:00", "2024-01-01 07:00"],
    ["2024-01-01 08:00", "2024-01-01 07:00"],
    ["2024-01-01 07:00", "2024-01-01 08:00", "2024-01-01 10:00"],
])
def test_ambiguous_or_non_regular_grid_is_refused(times):
    bars = pd.DatetimeIndex(times)
    with pytest.raises(ValueError, match="regular|frequency|increasing"):
        funding.funding_rate_per_bar(_events(["2024-01-01 08:00Z"], [0.002]), bars, "start")
