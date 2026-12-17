"""Orders mode with ``bar_offset_minutes``: same decision, synthetic and fill rows on both cores.

[PY] reads ``bar_offset_minutes`` only into the result's temporal contract; the shifted bars are the data's own
timestamps. A feature provider's outputs on a timezone-aware panel are on the input's own calendar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust import spec
from photontest.engine.rust.dispatch import RustUnsupported
from tests.engine_corpus import _hourly_options, result_items
from tests.test_rust_orders_export import _compare_export, _orders, _strategy

_PROVIDER = "tests.test_rust_orders_export:build_target_offset_provider"


def _panel(dates):
    index = pd.MultiIndex.from_product([dates, ("A", "B")], names=["date", "symbol"])
    count = len(index)
    frame = pd.DataFrame({"O": 100. + np.sin(np.arange(count)), "C": 100. + np.cos(np.arange(count))}, index=index)
    frame["H"] = frame[["O", "C"]].max(axis=1) + 1.
    frame["L"] = frame[["O", "C"]].min(axis=1) - 1.
    frame["V"] = 1000.
    frame["X_SIGNAL_SPREAD"] = 2. + np.arange(count) % 3
    return frame


def _both(frame, step, **options):
    strategies = [_strategy("hold", entry_setup="X_TARGET_OFFSET > 2.5", exit_rule="bars_held >= 2")]
    python, rust = [_orders(strategies, frame, core=core, feature_providers=[_PROVIDER], **options)
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    dates = frame.index.get_level_values(0).unique()
    # decision bar, synthetic row
    assert rust.last_timestamp == python.last_timestamp == dates[-1]
    assert rust.timestamp == python.timestamp == dates[-1] + step
    py_item, rust_item = result_items(python.result)[0], result_items(rust.result)[0]
    assert list(rust_item["bar_dates"][-2:]) == list(py_item["bar_dates"][-2:]) == [dates[-1], rust.timestamp]
    assert (rust_item["temporal_contract"]["bar_offset_minutes"]
            == py_item["temporal_contract"]["bar_offset_minutes"] == options["bar_offset_minutes"])
    # fill rows
    assert ([(t["symbol"], t["entry_date"], t["exit_date"]) for t in rust_item["trades"]]
            == [(t["symbol"], t["entry_date"], t["exit_date"]) for t in py_item["trades"]])
    assert rust_item["trades"]
    assert not rust.orders.empty and set(rust.orders.timestamp) == {rust.timestamp}
    assert set(rust.feature_values["rows"]) == set(python.feature_values["rows"]) == {dates[-1], rust.timestamp}
    return python, rust


@pytest.mark.parametrize("offset", [-40, -1435])
def test_hourly_utc_panel_with_offset_and_provider(offset):
    dates = pd.date_range("2024-03-01", periods=30, freq="1h", tz="UTC") + pd.Timedelta(minutes=20)
    options = {key: value for key, value in _hourly_options().items()
               if key not in ("allocator_mode", "selector_mode", "liquidate_on_end", "qty_round_step")}
    _both(_panel(dates), pd.Timedelta(hours=1), bar_offset_minutes=offset, **options)


def test_daily_close_stamped_utc_panel_crypto_form():
    # Crypto book live: Daily bars close-stamped at 23:20 UTC (bar_offset_minutes=-40), every calendar day
    dates = pd.date_range("2024-03-01 23:20", periods=12, freq="1D", tz="UTC")
    python, rust = _both(_panel(dates), pd.Timedelta(days=1), bar_offset_minutes=-40)
    assert rust.timestamp_rule == python.timestamp_rule == "every_day"


def test_positive_offset_is_refused_on_both_cores():
    dates = pd.date_range("2024-03-01", periods=30, freq="1h", tz="UTC")
    for core in ("python", "rust_only"):
        with pytest.raises(ValueError, match="negative multiple of 5"):
            _orders([_strategy()], _panel(dates), core=core, timeframe="1h", bar_label="end",
                    time_index_guard="off", bar_offset_minutes=40)


def test_prepared_outputs_on_another_calendar_stay_refused():
    dates = pd.date_range("2024-03-01", periods=3, freq="1D", tz="UTC")
    # the core's grid is naive nanoseconds whatever the source unit (pandas 3 builds microseconds)
    data = {"grid": dates.tz_localize(None).as_unit("ns").asi8, "dates": dates, "symbols": ["A"],
            "offsets": np.array([0, 3]), "rows": np.arange(3)}
    prepared = {"dates": dates[:2], "symbols": ["A"], "outputs": {"X": np.ones((2, 1))}}
    with pytest.raises(RustUnsupported, match="prepared outputs on a calendar other than the input's"):
        spec._prepared_column(prepared, "X", data)
    prepared = {"dates": dates, "symbols": ["A"], "outputs": {"X": np.arange(3.).reshape(3, 1)}}
    assert list(spec._prepared_column(prepared, "X", data)) == [0., 1., 2.]
