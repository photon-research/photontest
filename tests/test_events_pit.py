"""P4-E2: events / earnings PIT flag builder."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.events import normalize_events, build_earnings_flags


def test_normalize_drops_bad_and_dedups():
    df = pd.DataFrame([
        {"earnings_date": "2024-01-03", "symbol": "AAA"},
        {"earnings_date": "2024-01-03", "symbol": "AAA"},   # dup
        {"earnings_date": "bad", "symbol": "AAA"},          # bad date
        {"earnings_date": "2024-01-04", "symbol": ""},      # empty symbol
    ])
    clean = normalize_events(df)
    assert len(clean) == 1


def test_normalize_requires_columns():
    with pytest.raises(ValueError):
        normalize_events(pd.DataFrame([{"symbol": "AAA"}]))


def test_flags_placed_pit_and_binary():
    df = pd.DataFrame([
        {"earnings_date": "2024-01-03", "symbol": "AAA"},
        {"earnings_date": "2024-01-03", "symbol": "AAA"},  # duplicate same day -> still 1.0
        {"earnings_date": "2024-01-02", "symbol": "BBB"},
    ])
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    flags = build_earnings_flags(df, dates, ["AAA", "BBB"])["has_earnings_today"]
    assert flags.shape == (4, 2)
    assert flags[2, 0] == 1.0 and flags[1, 1] == 1.0   # AAA on 01-03, BBB on 01-02
    assert flags.sum() == 2.0                           # binary, no double-count
    assert flags[0, 0] == 0.0 and flags[3, 1] == 0.0   # no event => 0.0


def test_flags_offgrid_ignored_and_empty():
    df = pd.DataFrame([{"earnings_date": "2099-01-01", "symbol": "AAA"},
                       {"earnings_date": "2024-01-02", "symbol": "ZZZ"}])
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    flags = build_earnings_flags(df, dates, ["AAA"])["has_earnings_today"]
    assert (flags == 0.0).all()
    empty = build_earnings_flags(pd.DataFrame(), dates, ["AAA"])["has_earnings_today"]
    assert empty.shape == (3, 1) and (empty == 0.0).all()
