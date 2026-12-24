"""A Daily clock over hourly bars with liquidate_on_end: the end-of-data liquidation's BarsHeld.

The closing liquidation counts the day it fills in less the day of the entry, whatever hour the data ends (native agrees,
fixture daily_last_hour_fill), in the trade's Bars and in an exit formula reading BarsHeld (Commission). One symbol S, 24 hourly bars a day from
2022-01-01, close 100 + k; the Daily decision on the first day enters at the 2022-01-02 00:00 open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = dict(timeframe="1h", flexdata_timeframe="1h", bar_label="start", data_validation_mode="off",
               time_index_guard="off", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
               qty_round_step=0, fee_model="commission")
COMMISSION = "If(IsExit, 0.01 * BarsHeld, 0)"


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _frame(last_hours=24, days=6):
    rows = (days - 1) * 24 + last_hours
    dates = pd.date_range("2022-01-01", periods=rows, freq="h")
    close = 100. + np.arange(rows)
    return pd.DataFrame({"O": close - .5, "H": close + 1., "L": close - 1.5, "C": close, "V": 1e6},
                        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))


def _build(**fields):
    def build():
        spec = dict(name="D", side="long", entry_setup="BarNum <= 1", entry_time="next_open", exit_rule="False",
                    qty_type="shares", quantity=10., decision_timeframe="1d")
        spec.update(fields)
        return [AdvancedStrategy(**spec)]
    return build


def _both(build, frame, options=OPTIONS):
    reference = run_backtest(build(), frame.copy(), 100_000., {**options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(build(), frame.copy(), 100_000., {**options, "core": "rust"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    return reference, candidate


def _trade(result):
    trades = _rows(result)[0]["trades"]
    assert len(trades) == 1
    dates = pd.DatetimeIndex(_rows(result)[0]["bar_dates"])
    t = trades[0]
    return str(dates[t["entry_date"]]), str(dates[t["exit_date"]]), t["exit_kind"], t["bars_held"], t["exit_commission"]


def test_last_hour_liquidation_counts_the_days_after_the_entry():
    frame = _frame()
    reference, candidate = _both(_build(), frame)
    # bought on 01-02, sold on 01-06
    assert _trade(candidate) == ("2022-01-02 00:00:00", "2022-01-06 23:00:00", "eod", 4, 0.0)
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


@pytest.mark.parametrize("fields", [{}, {"commission": COMMISSION}], ids=["plain", "commission"])
def test_data_ending_mid_day_is_strict(fields):
    # the last row is 01-06 12:00: the same four days (and 0.04 charged)
    frame = _frame(last_hours=13)
    reference, candidate = _both(_build(**fields), frame)
    assert _trade(candidate)[:4] == ("2022-01-02 00:00:00", "2022-01-06 12:00:00", "eod", 4)
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_last_hour_liquidation_commission_reads_the_days_held_before_the_row():
    # hand value: Commission 0.01 * BarsHeld on the eod exit, BarsHeld 4
    reference, candidate = _both(_build(commission=COMMISSION), _frame())
    assert _trade(candidate) == ("2022-01-02 00:00:00", "2022-01-06 23:00:00", "eod", 4, 0.04)
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
