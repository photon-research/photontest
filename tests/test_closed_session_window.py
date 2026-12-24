"""Orders against a session of two windows (08:00-10:00, 12:00-14:00) on 30-minute bars around the clock, on both engines.

Every bar is flat at 110 (H 111, L 109), labelled by its end. A price touched at 11:00 is inside the break: no order of the
session may fill there; the same price at 13:00 may."""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")
BREAK = "08:00 - 10:00, 12:00 - 14:00"
SIGNAL = {"C 09:00": 100., "L 09:00": 99.}  # the hour ending 09:00 closes at 100; every rule below asks for that
AT_OPEN = dict(entry_time="next_open")
LIMIT = dict(entry_time="intraday", entry_limit="C - 10")
STOP = dict(entry_time="intraday", entry_stop="C + 30")
LOW, HIGH = {"L 11:00": 80., "L 13:00": 85.}, {"H 11:00": 140., "H 13:00": 135.}


def _run(core, cells, session=BREAK, closed_bars=True, options=None, **fields):
    index = pd.date_range("2025-01-06 00:30Z", "2025-01-08 00:00Z", freq="30min", name="date")
    frame = pd.DataFrame({"O": 110., "H": 111., "L": 109., "C": 110., "V": 1000.}, index=index)
    for cell, value in cells.items():
        column, *day, time = cell.split()
        frame.loc[pd.Timestamp(f"2025-01-0{day[0] if day else 6} {time}Z"), column] = value
    frame["H"], frame["L"] = frame[["O", "H", "C"]].max(axis=1), frame[["O", "L", "C"]].min(axis=1)
    if not closed_bars:
        frame = frame[[8 * 60 < t.hour * 60 + t.minute <= 600 or 720 < t.hour * 60 + t.minute <= 840 for t in index]]
    frame = frame.assign(symbol="AAA").set_index("symbol", append=True)
    frame.attrs.update(timeframe="30m", bar_label="end")
    strategy = AdvancedStrategy(**{**dict(name="S", side="long", decision_timeframe="1h", session="split", entry_setup="C == 100",
                                          exit_rule="False", qty_type="shares", quantity=1, max_positions=1), **fields})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, frame, 100_000., {"timeframe": "30m", "sessions": {"split": session}, "core": core,
                                                          "liquidate_on_end": True, "time_index_guard": "off", "bar_core": "off",
                                                          **(options or {})})
    bar = lambda row: f"{pd.Timestamp(result['bar_dates'][row]):%d %H:%M}"
    return result.get("core_path", "python"), [(bar(t["entry_date"]), t["entry_price"], bar(t["exit_date"]), t["exit_price"])
                                 for t in result["trades"]]


END = ("08 00:00", 110.)
RESTING = [  # an entry that rests across the break
    pytest.param({**SIGNAL, **LOW}, dict(LIMIT, entry_order_tif="day"), ("06 13:00", 90., *END), id="limit-day"),
    pytest.param({**SIGNAL, **HIGH}, dict(STOP, entry_order_tif="day"), ("06 13:00", 130., *END), id="stop-day"),
    pytest.param({**SIGNAL, **HIGH}, dict(side="short", entry_time="intraday", entry_limit="C + 30", entry_order_tif="day"),
                 ("06 13:00", 130., *END), id="short-limit-day"),
    pytest.param({**SIGNAL, **LOW}, dict(LIMIT, entry_order_tif="day", decision_timeframe=None), ("06 13:00", 90., *END),
                 id="limit-day-on-the-datas-clock"),
    pytest.param({"C 14:00": 100., "L 14:00": 99., "L 7 11:00": 80., "L 7 13:00": 85.}, dict(LIMIT, decision_timeframe="1d"),
                 ("07 13:00", 90., *END), id="daily-clock-limit"),
]
OTHERS = [  # right on both engines
    pytest.param({"C 10:00": 100., "L 10:00": 99., "L 11:00": 80., "L 12:30": 85.}, dict(LIMIT), ("06 12:30", 90., *END), id="limit-bar"),
    pytest.param({"C 10:00": 100., "L 10:00": 99., "O 10:30": 105., "O 12:30": 107.}, AT_OPEN, ("06 12:30", 107., *END), id="market"),
    pytest.param({**SIGNAL, **LOW}, dict(AT_OPEN, exit_stop="90"), ("06 09:30", 110., "06 13:00", 90.), id="exit-stop"),
    pytest.param({**SIGNAL, **HIGH}, dict(AT_OPEN, exit_limit="130"), ("06 09:30", 110., "06 13:00", 130.), id="exit-limit"),
    pytest.param({**SIGNAL, **LOW}, dict(AT_OPEN, exit_stop="90", exit_stop_tif="day"), ("06 09:30", 110., "06 13:00", 90.), id="exit-stop-day"),
    pytest.param({**SIGNAL, "O 10:30": 105., "O 12:30": 107.}, dict(AT_OPEN, exit_rule="BarsHeld >= 1"), ("06 09:30", 110., "06 12:30", 107.), id="exit-rule"),
]


@pytest.mark.parametrize("cells,fields,trade", RESTING)
def test_a_resting_entry_waits_for_the_next_window(cells, fields, trade):
    assert _run("python", cells, **fields) == ("python", [trade])
    assert _run("rust_only", cells, **fields) == ("rust", [trade])


@pytest.mark.parametrize("cells,fields,trade", OTHERS)
def test_every_other_order_skips_the_break_on_both_engines(cells, fields, trade):
    assert _run("python", cells, **fields) == ("python", [trade])
    assert _run("rust_only", cells, **fields) == ("rust", [trade])


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_without_bars_in_the_break_or_with_one_window_the_entry_stays_on_either_engine(core):
    day = dict(LIMIT, entry_order_tif="day")
    assert _run(core, {**SIGNAL, **LOW}, closed_bars=False, **day)[1] == [("06 13:00", 90., "07 14:00", 110.)]
    night = {"C 10:00": 100., "L 10:00": 99., "L 15:00": 80., "L 7 07:00": 80., "L 7 09:00": 85.}
    assert _run(core, night, session="08:00 - 10:00", **dict(LIMIT, decision_timeframe="1d"))[1] == [("07 09:00", 90., *END)]
    assert _run(core, {**SIGNAL, **LOW}, session="08:00 - 10:00", **day)[1] == []


@pytest.mark.parametrize("fields,cells,price", [
    pytest.param(LIMIT, {"L 10:00": 80., "L 10:30": 70., "L 11:00": 70., "L 12:30": 85., "L 13:00": 85.}, 90., id="limit"),
    pytest.param(AT_OPEN, {"O 09:30": 107., "O 10:00": 107., "O 10:30": 90., "O 11:00": 90., "O 12:30": 104.5}, 106.5, id="market"),
])
def test_an_order_filled_in_slices_takes_none_in_the_break(fields, cells, price):
    """250 shares, at most 100 a bar: two slices before the break (a limit: one), the rest after it."""
    slices = dict(options={"max_volume_participation": .1, "volume_overflow": "spill"}, entry_order_tif="day", quantity=250)
    ((entered, paid, *_),) = _run("python", {**SIGNAL, **cells}, **fields, **slices)[1]
    assert paid == pytest.approx(price)
    assert _run("rust_only", {**SIGNAL, **cells}, **fields, **slices)[1][0][1] == pytest.approx(price)
    slices["options"]["volume_overflow_remainder_policy"] = "cancel"  # nothing rests, both run
    assert _run("rust_only", {**SIGNAL, **cells}, **AT_OPEN, **slices)[1] == _run("python", {**SIGNAL, **cells}, **AT_OPEN, **slices)[1]
