"""A Daily clock over hourly bars with liquidate_on_end: the end-of-data liquidation's BarsHeld (KNOWN_BUGS
Daily-Intraday-1 case 1, no engine change).

The closing liquidation on a day's last hour is an exit read during that row: Rust counts the closes held before it
(native agrees, fixture daily_last_hour_fill), [PY] counts the row's own close too, so the trade's Bars is one lower on
Rust and an exit formula reading BarsHeld (Commission) reads one day less. `daily_last_row_bars_held` allows exactly
that Bars difference (an exit on the symbol's last row of its day that is also the day's Daily decision row); every
other field, the curves and the accounting compare strictly against the Python loop (bar_core="off"). Data ending
mid-day decides no day on the exit row: both cores count the same, strictly. One symbol S, 24 hourly bars a day from
2022-01-01, close 100 + k; the Daily decision on the first day enters at the 2022-01-02 00:00 open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import daily_last_row_bars_held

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


def test_last_hour_liquidation_is_the_one_allowed_difference():
    frame = _frame()
    reference, candidate = _both(_build(), frame)
    # four closes held before the 01-06 23:00 row on Rust; [PY] counts that row's close too
    assert _trade(candidate) == ("2022-01-02 00:00:00", "2022-01-06 23:00:00", "eod", 4, 0.0)
    assert _trade(reference)[3] == 5
    assert not compare_results(reference, candidate, kind="case", exact=True).passed
    case1 = daily_last_row_bars_held(reference, candidate, frame, OPTIONS)
    assert len(case1) == 1
    report = compare_results(reference, candidate, kind="case", exact=True, expected=case1)
    assert report.passed, report.text()


@pytest.mark.parametrize("fields", [{}, {"commission": COMMISSION}], ids=["plain", "commission"])
def test_data_ending_mid_day_is_strict(fields):
    # the last row is 01-06 12:00: no day decides there, so both cores count the four days held (and charge 0.04)
    frame = _frame(last_hours=13)
    reference, candidate = _both(_build(**fields), frame)
    assert _trade(candidate)[:4] == ("2022-01-02 00:00:00", "2022-01-06 12:00:00", "eod", 4)
    assert daily_last_row_bars_held(reference, candidate, frame, OPTIONS) == []
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_last_hour_liquidation_commission_reads_the_days_held_before_the_row():
    # hand value: Commission 0.01 * BarsHeld on the eod exit, BarsHeld 4 on Rust (0.04); [PY] reads 5 (0.05)
    reference, candidate = _both(_build(commission=COMMISSION), _frame())
    assert _trade(candidate) == ("2022-01-02 00:00:00", "2022-01-06 23:00:00", "eod", 4, 0.04)
    assert _trade(reference)[3:] == (5, 0.05)
    rust, python = _rows(candidate)[0]["trades"][0], _rows(reference)[0]["trades"][0]
    assert rust["pnl"] == pytest.approx(python["pnl"] + 0.01, rel=0, abs=1e-9)
    same = ("entry_date", "exit_date", "entry_price", "exit_price", "shares", "exit_kind", "entry_commission")
    assert {k: rust[k] for k in same} == {k: python[k] for k in same}
