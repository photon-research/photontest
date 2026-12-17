"""B17: point-in-time earnings day counts (`earnings_days`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.events import earnings_days

DATES = pd.bdate_range("2024-01-08", periods=40)  # Mon 2024-01-08 onward
KNOWN = pd.Timestamp("2024-01-02")  # schedule public before the grid starts


def _events(rows):
    return pd.DataFrame(rows, columns=["symbol", "report_date", "timing", "known_date"])


def _at(out, day, symbol, column):
    return out.loc[(pd.Timestamp(day), symbol), column]


def _session(n):
    return DATES[n]


def test_reaction_sessions_by_timing():
    ev = _events([
        ("AAA", "2024-01-10", "before_open", KNOWN),
        ("BBB", "2024-01-10", "after_close", KNOWN),
        ("CCC", "2024-01-10", None, KNOWN),
    ])
    out = earnings_days(ev, DATES, ["AAA", "BBB", "CCC"])
    assert list(out.columns) == ["days_to_earnings", "days_since_earnings"]
    assert out.index.names == ["date", "symbol"] and len(out) == len(DATES) * 3
    assert _at(out, "2024-01-08", "AAA", "days_to_earnings") == 2
    assert _at(out, "2024-01-10", "AAA", "days_to_earnings") == 0
    assert _at(out, "2024-01-10", "AAA", "days_since_earnings") == 0
    assert _at(out, "2024-01-11", "AAA", "days_since_earnings") == 1
    assert np.isnan(_at(out, "2024-01-09", "AAA", "days_since_earnings"))
    assert np.isnan(_at(out, "2024-01-11", "AAA", "days_to_earnings"))
    assert _at(out, "2024-01-10", "BBB", "days_to_earnings") == 1
    assert np.isnan(_at(out, "2024-01-10", "BBB", "days_since_earnings"))
    assert _at(out, "2024-01-11", "BBB", "days_since_earnings") == 0
    assert _at(out, "2024-01-11", "BBB", "days_to_earnings") == 0
    assert _at(out, "2024-01-10", "CCC", "days_to_earnings") == 0
    assert np.isnan(_at(out, "2024-01-10", "CCC", "days_since_earnings"))
    assert _at(out, "2024-01-11", "CCC", "days_since_earnings") == 0
    assert np.isnan(_at(out, "2024-01-11", "CCC", "days_to_earnings"))


def test_max_ahead_cap():
    ev = _events([("AAA", _session(15), "before_open", KNOWN),
                  ("BBB", _session(10), "before_open", KNOWN)])
    out = earnings_days(ev, DATES, ["AAA", "BBB"])
    assert np.isnan(_at(out, DATES[0], "AAA", "days_to_earnings"))
    assert _at(out, DATES[5], "AAA", "days_to_earnings") == 10
    assert _at(out, DATES[0], "BBB", "days_to_earnings") == 10
    out3 = earnings_days(ev, DATES, ["BBB"], max_ahead=3)
    assert np.isnan(_at(out3, DATES[6], "BBB", "days_to_earnings"))
    assert _at(out3, DATES[7], "BBB", "days_to_earnings") == 3


def test_days_to_unavailable_without_dated_evidence():
    final_dates_only = pd.DataFrame({"symbol": ["AAA"], "report_date": [_session(5)],
                                     "timing": ["before_open"]})
    with pytest.warns(UserWarning, match="known_date"):
        out = earnings_days(final_dates_only, DATES, ["AAA"])
    assert out["days_to_earnings"].isna().all()
    assert _at(out, DATES[5], "AAA", "days_since_earnings") == 0
    undated_row = _events([("AAA", _session(5), "before_open", pd.NaT)])
    assert earnings_days(undated_row, DATES, ["AAA"])["days_to_earnings"].isna().all()


def test_announcement_unknown_at_d_cannot_affect_d():
    ev = _events([("AAA", _session(9), "before_open", _session(6))])
    out = earnings_days(ev, DATES, ["AAA"])
    assert out.loc[(DATES[:6], "AAA"), "days_to_earnings"].isna().all()
    assert _at(out, DATES[6], "AAA", "days_to_earnings") == 3


def test_schedule_revision_is_point_in_time():
    # One quarter: first scheduled for session 12 (known at session 2), postponed on session 8 to session 15.
    ev = pd.DataFrame({
        "symbol": ["AAA", "AAA", "BBB"],
        "period_end": pd.to_datetime(["2023-12-31", "2023-12-31", "2023-12-31"]),
        "report_date": [_session(12), _session(15), _session(4)],
        "timing": ["before_open", "before_open", "after_close"],
        "known_date": [_session(2), _session(8), KNOWN],
    })
    out = earnings_days(ev, DATES, ["AAA", "BBB"])
    assert np.isnan(_at(out, DATES[1], "AAA", "days_to_earnings"))
    assert _at(out, DATES[2], "AAA", "days_to_earnings") == 10
    assert _at(out, DATES[7], "AAA", "days_to_earnings") == 5
    assert _at(out, DATES[8], "AAA", "days_to_earnings") == 7
    # The superseded date never counts as a report.
    assert np.isnan(_at(out, DATES[13], "AAA", "days_since_earnings"))
    assert _at(out, DATES[15], "AAA", "days_since_earnings") == 0
    # Every day's value equals the value computed from only the rows known by that day.
    full = out["days_to_earnings"]
    for day in DATES:
        known_rows = ev[ev["known_date"] <= day]
        part = earnings_days(known_rows, DATES, ["AAA", "BBB"])["days_to_earnings"]
        pd.testing.assert_series_equal(full.xs(day, level="date"), part.xs(day, level="date"))


def test_days_since_point_in_time():
    ev = _events([("AAA", _session(n), "after_close" if n % 2 else "before_open", KNOWN)
                  for n in (3, 9, 16, 22, 30)])
    out = earnings_days(ev, DATES, ["AAA"])
    cut = DATES[17]
    trimmed = earnings_days(ev[pd.to_datetime(ev["report_date"]) <= cut], DATES, ["AAA"])
    up_to = out.index.get_level_values("date") <= cut
    pd.testing.assert_series_equal(out.loc[up_to, "days_since_earnings"],
                                   trimmed.loc[up_to, "days_since_earnings"])
    assert _at(out, DATES[10], "AAA", "days_since_earnings") == 0  # after_close on 9 reacts on 10
    assert _at(out, DATES[17], "AAA", "days_since_earnings") == 1  # before_open on 16


def test_assumed_schedule_is_labelled_proxy():
    ev = _events([("AAA", _session(10), "before_open", pd.NaT),
                  ("BBB", _session(10), "before_open", KNOWN)])
    out = earnings_days(ev, DATES, ["AAA", "BBB"], assumed_schedule=5)
    assert list(out.columns) == ["days_to_earnings", "days_since_earnings", "assumed_schedule"]
    assert np.isnan(_at(out, DATES[4], "AAA", "days_to_earnings"))
    assert _at(out, DATES[5], "AAA", "days_to_earnings") == 5
    assert _at(out, DATES[5], "AAA", "assumed_schedule") == 1.0
    assert _at(out, DATES[0], "BBB", "days_to_earnings") == 10
    assert _at(out, DATES[0], "BBB", "assumed_schedule") == 0.0
    assert _at(out, DATES[0], "AAA", "assumed_schedule") == 0.0


def test_bad_input_refused():
    with pytest.raises(ValueError, match="timing"):
        earnings_days(_events([("AAA", _session(3), "midday", KNOWN)]), DATES, ["AAA"])
    with pytest.raises(ValueError, match="report_date"):
        earnings_days(pd.DataFrame({"symbol": ["AAA"]}), DATES, ["AAA"])
    with pytest.raises(ValueError, match="increasing"):
        earnings_days(_events([]), DATES[::-1], ["AAA"])
