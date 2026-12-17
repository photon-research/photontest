"""Coarse (Daily-only) execution bindings across a DST fall-back hour.

Review P2 on 8be706fcc: the binding looked up the supplied session's start by a tz-aware local timestamp, and pandas 3
hashes the second (fold=1) 01:30 of 2025-11-02 in America/New_York like the first, so a Daily-only symbol beside a
named-session Daily strategy raised "Daily-only execution session does not map to one strategy period". Lookups are
keyed by the UTC instant; the trades are the ones the pre-8be706fcc vector comparison gave.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def test_daily_only_binding_maps_the_fall_back_hour_to_one_period():
    index = pd.date_range("2025-11-02 06:30", "2025-11-04 03:30", freq="30min", tz="UTC")
    close = 100 + np.arange(len(index)) * 0.01
    fine = pd.DataFrame({"O": close, "H": close + 0.2, "L": close - 0.2, "C": close, "V": 1000.0},
                        index=pd.MultiIndex.from_product([index, ["FINE"]], names=["date", "symbol"]))
    fine.attrs.update(timeframe="30m", bar_label="start")
    days = pd.DatetimeIndex(["2025-10-31", "2025-11-01", "2025-11-02", "2025-11-03"])
    daily = pd.DataFrame({"O": [50.0, 51, 52, 53], "H": [51.0, 52, 53, 54], "L": [49.0, 50, 51, 52],
                          "C": [50.5, 51.5, 52.5, 53.5], "V": 5e5},
                         index=pd.MultiIndex.from_product([days, ["COARSE"]], names=["date", "symbol"]))
    daily.attrs.update(timeframe="1d", bar_label="end")
    common = dict(side="long", decision_timeframe="1d", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                  qty_type="shares", quantity=10, max_positions=1)
    strategies = [AdvancedStrategy(name="coarse", symbols=["COARSE"], **common),
                  AdvancedStrategy(name="night", session="night", symbols=["FINE"], **common)]
    options = {"timeframe": "30m", "bar_label": "start", "timezone": "America/New_York",
               "sessions": {"night": "00:00 - 04:00"}, "tf_data": {"1d": daily}, "liquidate_on_end": True,
               "core": "python"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategies, fine, 1e6, options)
    trades = {row["strategy_name"]: [(t["symbol"], str(t["entry_timestamp"]), round(t["entry_price"], 4),
                                      str(t["exit_timestamp"]), round(t["exit_price"], 4), t["shares"])
                                     for t in row["trades"]]
              for row in result if row["strategy_name"] != "PORTFOLIO"}
    assert trades == {
        "coarse": [("COARSE", "2025-11-03 00:00:00-05:00", 53.0, "2025-11-03 23:00:00-05:00", 53.5, 10.0)],
        "night": [("FINE", "2025-11-03 00:00:00-05:00", 100.45, "2025-11-03 23:00:00-05:00", 100.9, 10.0)],
    }
