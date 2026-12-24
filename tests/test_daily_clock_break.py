"""A Daily strategy on 30-minute bars of an exchange with a lunch break (Tokyo: 09:00-11:30, 12:30-15:00), no calendar given."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")
DAYS = pd.bdate_range("2024-03-04", periods=13)  # Monday to Wednesday of the second week after


def _bars(drop=(), parts=(("09:00", "11:30"), ("12:30", "15:00"))):
    index = [pd.date_range(f"{day:%Y-%m-%d} {a}", f"{day:%Y-%m-%d} {b}", freq="30min", inclusive="left") for day in DAYS for a, b in parts]
    index = index[0].append(index[1:]).drop(pd.DatetimeIndex(drop)).rename("date")
    day = np.searchsorted(DAYS, index.normalize())
    price = 100. + day + np.arange(len(index)) / 1000.  # each day's bars lie a point above the day before
    frame = pd.DataFrame({"O": price, "H": price, "L": price, "C": price, "V": 1000.}, index=index).assign(symbol="AAA")
    frame = frame.set_index("symbol", append=True)
    frame.attrs.update(timeframe="30m", bar_label="start")
    return frame


def _entry(core, frame, signal, clock="1d", **options):
    """The bar the position is entered on when ``signal`` asks for it at the end of a day."""
    strategy = AdvancedStrategy(name="D", side="long", decision_timeframe=clock, entry_setup=signal, exit_rule="False",
                                qty_type="shares", quantity=1, max_positions=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, frame, 100_000., {"timeframe": "30m", "core": core, "liquidate_on_end": True, **options})
    return [f"{pd.Timestamp(result['bar_dates'][t['entry_date']]):%m-%d %H:%M}" for t in result["trades"]]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_break_every_day_is_no_missing_data(core):
    third = "C > 102 and C[1] < 102"  # the third day, Wednesday 03-06
    assert _entry(core, _bars(), third, bars_per_session=10) == ["03-07 09:00"]
    assert _entry(core, _bars(), third) == ["03-07 09:30"]  # the day's length is not declared: known at the next day's first bar
    # the first day cannot tell its break from missing bars, so the first week decides nothing
    assert _entry(core, _bars(), "C > 104", clock="1w", bars_per_session=10) == ["03-18 09:00"]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_bar_missing_where_earlier_days_had_one_still_stops_that_days_decision(core):
    third = "C > 102 and C < 103"
    hole = _bars(drop=["2024-03-06 10:00"])
    assert _entry(core, hole, third, bars_per_session=9) == []
    # no day before the first says which of its holes is a break
    assert _entry(core, _bars(), "C < 101", bars_per_session=10) == []
    assert _entry(core, _bars(), "C > 101 and C < 102", bars_per_session=10) == ["03-06 09:00"]
