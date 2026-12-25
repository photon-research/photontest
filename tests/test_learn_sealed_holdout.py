"""Learn scripts and a sealed holdout or an Optimize grid (Codex M1 fix check 2): bars inside the holdout change
nothing before it, also with ``RemoveLatest``; ``photontest -check --mode optimize`` refuses a test-date read that
only a candidate's parameters keep. The other holdout checks are in ``tests/test_learn_barrier.py``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from tests.test_learn_barrier import LEVEL_SCRIPT
from tests.test_learn_knobs import HEAD, _write, rts_folder  # noqa: F401  (the fixture writes bars.csv)


def _run(folder, monkeypatch, text, **kwargs):
    """(Fade forecasts, trades, first and last bar date) of ``text`` run as a Test on ``folder``'s bars.csv."""
    import photontest.learn.prepass as prepass
    from photontest.realtest_execution import run_rts

    seen = []
    original = prepass.run_learn

    def spy(*args, **inner):
        out = original(*args, **inner)
        seen.append(np.array(out[0]["Fade"]))
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_rts(_write(folder, text), engine_options={"core": "python"}, **kwargs)
    monkeypatch.setattr(prepass, "run_learn", original)
    out = result.results[0]
    return seen, pd.DataFrame(out["trades"]), (pd.Timestamp(out["bar_dates"][0]), pd.Timestamp(out["bar_dates"][-1]))


def test_remove_latest_drops_the_last_bar_before_a_sealed_holdout(rts_folder, monkeypatch):
    # RemoveLatest dropped the file's last day, inside the holdout, so the last visible day stayed and NumBars
    # counted from it: bars added only inside the holdout moved the test start and end by one day.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    bars = pd.read_csv(rts_folder / "bars.csv")
    days = sorted(bars["Date"].unique())
    cut = days[240]
    text = LEVEL_SCRIPT.replace("    BarSize: Daily", "    BarSize: Daily\n    RemoveLatest: True", 1).replace(
        "    EndDate: Latest", "    EndDate: Latest\n    NumBars: 150")
    runs = []
    for name, sample, holdout in (("cut file", bars[bars["Date"] < cut], None),
                                  ("short tail", bars[bars["Date"] < days[260]], cut), ("long tail", bars, cut)):
        folder = rts_folder / name.replace(" ", "_")
        folder.mkdir()
        sample.to_csv(folder / "bars.csv", index=False)
        runs.append(_run(folder, monkeypatch, text, **({"holdout_start": holdout} if holdout else {})))
    (forecasts, trades, span), *others = runs
    assert span[1] == pd.Timestamp(days[238]), span   # the cut file's last day is removed
    assert len(trades) > 5 and np.isfinite(forecasts[0]).sum() > 50
    for other_forecasts, other_trades, other_span in others:
        assert other_span == span
        assert len(other_forecasts) == len(forecasts)
        for mine, theirs in zip(forecasts, other_forecasts):
            np.testing.assert_array_equal(mine, theirs)
        pd.testing.assert_frame_equal(trades, other_trades)


def test_check_of_an_optimize_refuses_a_date_read_only_a_candidate_keeps(rts_folder, monkeypatch):
    # The default UseDate = 0 folds away the branch that reads ?EndDate, so -check passed; Optimize then stopped at
    # the candidate UseDate = 1. -check now reads each candidate's Learn inputs as that candidate imports them.
    from photontest.realtest_execution import run_rts
    from photontest.rts_check import check_rts

    level = "IF(UseDate, 0.01 + 0.02 * (?EndDate > 20170102), ATR(5) / C)"
    text = LEVEL_SCRIPT.replace("Library:", "    OptKeepNoTrades: True\n\nParameters:\n    UseDate: 0,1 {x}\n\n"
                                "Library:").replace("Barrier(Span(2),  ATR(5) / C, 5, side = short)",
                                                    f"Barrier({level}, 0.01, 5, side = short)")
    path = _write(rts_folder, text)
    found = [item.message for item in check_rts(path, mode="optimize") if item.severity == "error"]
    assert len(found) == 1 and "UseDate" in found[0] and "reads ?EndDate" in found[0], found
    with pytest.raises(RuntimeError, match=r"reads \?EndDate"):   # what Optimize itself does with it
        run_rts(path, mode="optimize", engine_options={"core": "python"})
    # A sequential search tries every value of its first parameter, whatever the scores.
    ordered = _write(rts_folder, text.replace("OptKeepNoTrades: True\n", "OptKeepNoTrades: True\n    OptimizeMode: Sequential\n"))
    assert any("UseDate" in item.message for item in check_rts(ordered, mode="optimize") if item.severity == "error")
    # A candidate that Optimize leaves out refuses nothing.
    skipped = _write(rts_folder, text.replace("OptKeepNoTrades: True\n", "OptKeepNoTrades: True\n    SkipTestIf: UseDate = 1\n"))
    assert not [item.message for item in check_rts(skipped, mode="optimize") if item.severity == "error"]
    # Without the date read in any candidate the check passes, and a grid of a parameter no Learn input reads is
    # not imported again for each value.
    plain = text.replace(level, "IF(UseDate, 0.02, ATR(5) / C)").replace(
        "UseDate: 0,1 {x}", "UseDate: 0,1 {x}\n    Hold: 4,5,6 {x}").replace("BarsHeld >= 5", "BarsHeld >= Hold")
    import photontest.realtest_execution as execution

    seen, original = [], execution.import_rts

    def spy(*args, **kwargs):
        seen.append(dict(kwargs.get("parameter_overrides") or {}))
        return original(*args, **kwargs)

    monkeypatch.setattr(execution, "import_rts", spy)
    assert not [item.message for item in check_rts(_write(rts_folder, plain), mode="optimize")
                if item.severity == "error"]
    candidates = [values for values in seen if values]  # the first import is the script as written
    assert {(values["UseDate"], values["Hold"]) for values in candidates} == {(0, 4), (1, 4)}, seen


def test_a_sealed_row_cannot_settle_the_date_order_of_a_csv(rts_folder, monkeypatch):
    # Codex final review: the generic CSV reader picked day-first or month-first from the whole file, sealed rows
    # included. Every visible date here fits both orders (no part above 12), so one sealed 13/.. row turned the
    # visible history from month-first into day-first: other dates, other forecasts. The order now comes only from
    # rows that lie before the holdout under both readings, so changing only the sealed tail changes nothing. The
    # script reads the CSV as a DataFile (the generic reader; an Import recipe reads MDY unless CSVDateFmt says DMY).
    from photontest.realtest_execution import load_ohlcv_csv

    assert LEVEL_SCRIPT.startswith(HEAD)
    script = ("Settings:\n    DataFile: bars.csv\n    StartDate: Earliest\n    EndDate: Latest\n"
              + LEVEL_SCRIPT[len(HEAD):].replace("retrain = 20, window = 150", "retrain = 10, window = 40"))
    assert "window = 40" in script

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    bars = pd.read_csv(rts_folder / "bars.csv")
    stamps = pd.to_datetime(bars["Date"])
    days = sorted(stamps[stamps.dt.day <= 12].unique())
    holdout = pd.Timestamp(days[int(len(days) * 0.8)])
    visible = bars[(stamps.dt.day <= 12) & (stamps < holdout)].assign(
        Date=lambda frame: pd.to_datetime(frame["Date"]).dt.strftime("%d/%m/%Y"))
    thirteenth = next(day for day in pd.date_range(holdout, periods=40) if day.day == 13)
    sealed = visible.tail(1).assign(Date=thirteenth.strftime("%d/%m/%Y"))
    runs, frames = [], []
    for name, sample in (("visible only", visible), ("sealed 13th", pd.concat([visible, sealed]))):
        folder = rts_folder / name.replace(" ", "_")
        folder.mkdir()
        sample.to_csv(folder / "bars.csv", index=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frames.append(load_ohlcv_csv(folder / "bars.csv", holdout_start=holdout.date().isoformat()))
        runs.append(_run(folder, monkeypatch, script, holdout_start=holdout.date().isoformat()))
    pd.testing.assert_frame_equal(*frames)
    (forecasts, trades, span), (other_forecasts, other_trades, other_span) = runs
    assert other_span == span
    assert np.isfinite(forecasts[0]).sum() > 0
    assert len(other_forecasts) == len(forecasts)
    for mine, theirs in zip(forecasts, other_forecasts):
        np.testing.assert_array_equal(mine, theirs)
    pd.testing.assert_frame_equal(trades, other_trades)
    # Without a holdout the same 13th settles the file as day-first, as before.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        whole = load_ohlcv_csv(rts_folder / "sealed_13th" / "bars.csv")
    assert whole.index.get_level_values("date").max() == thirteenth


DAY_FIRST_SCRIPT = """Settings:
    DataFile: bars.csv
    StartDate: Earliest
    EndDate: Latest
    AccountSize: 100000

Data:
    Fade: Learn(target = FwdRet(1), features = [C / O - 1], model = ridge, retrain = 10, window = 40)

Strategy: Book
    Side: Long
    EntrySetup: Fade > 0
    ExitRule: BarsHeld >= 2
    QtyType: Shares
    Quantity: 10
"""


def test_a_sealed_tail_cannot_move_the_test_window_of_a_day_first_csv(rts_folder, monkeypatch):
    # Claude's final review: the bar loader read this undeclared day-first file day-first, but the test-window reader
    # read each row on its own, month-first when it fits. 09/06/2023 became 6 September, past the holdout, so the
    # visible file's test ended on 6 June; a sealed 06/07/2023 became 7 June, so adding the sealed tail moved the
    # end to 9 June: other bars, trades and forecasts. The reader now takes the bar loader's date order.
    from photontest.rts_import import import_rts

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    holdout = "2023-06-10"
    days = pd.bdate_range("2023-01-02", "2023-12-29")   # days above 12 prove day-first before the holdout
    index = np.arange(len(days))
    close = 100.0 + 2.0 * np.sin(index / 6.0)
    bars = pd.DataFrame({"Date": days.strftime("%d/%m/%Y"), "Symbol": "XYZ", "Open": close + 0.2 * np.sin(index),
                         "High": close + 2.0, "Low": close - 2.0, "Close": close, "Volume": 100000})
    visible = bars[days < pd.Timestamp(holdout)]
    assert visible["Date"].iloc[-1] == "09/06/2023" and "06/07/2023" in set(bars["Date"])
    runs = []
    for name, sample in (("visible only", visible), ("sealed tail", bars)):
        folder = rts_folder / name.replace(" ", "_")
        folder.mkdir()
        sample.to_csv(folder / "bars.csv", index=False)
        runs.append(_run(folder, monkeypatch, DAY_FIRST_SCRIPT, holdout_start=holdout))
    (forecasts, trades, span), (other_forecasts, other_trades, other_span) = runs
    assert span == other_span == (pd.Timestamp("2023-01-02"), pd.Timestamp("2023-06-09")), (span, other_span)
    assert len(trades) > 5 and np.isfinite(forecasts[0]).sum() > 50
    assert len(other_forecasts) == len(forecasts)
    for mine, theirs in zip(forecasts, other_forecasts):
        np.testing.assert_array_equal(mine, theirs)
    pd.testing.assert_frame_equal(trades, other_trades)
    # Without a holdout the test window is the file's own first and last day, read day-first like its bars.
    config, _ = import_rts(_write(rts_folder / "visible_only", DAY_FIRST_SCRIPT))
    assert (config["start_date"], config["end_date"]) == ("2023-01-02", "2023-06-09")
