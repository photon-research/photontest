"""Hour/Minute/BarTime/BarDate read the bar end on start-labelled intraday bars, as the Python engine does."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")


def _frame(label, timeframe, timezone):
    duration = pd.Timedelta(timeframe)
    starts = pd.date_range("2024-01-02 20:00", periods=24 if timeframe == "30m" else 12,
                           freq=duration, tz=timezone)
    stamps = starts if label == "start" else starts + duration
    closes = 100. + np.arange(len(starts))
    frame = pd.DataFrame(dict(O=closes, H=closes + 1., L=closes - 1., C=closes, V=1000.),
                         index=pd.MultiIndex.from_product([stamps, ["A"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe=timeframe, bar_label=label)
    return frame


@pytest.mark.parametrize("setup", ["Hour = 23", "Minute = 0 and Hour = 1", "BarTime = 2200",
                                   "BarDate > 20240102 and Hour = 1", "Hour = 5",
                                   "BarTime = 2300 and Hour = 23", "Hour = 0 and SessionBarNum > 1",
                                   "BarDateTime = 202401030000",
                                   "BarDateTime >= 202401022300 and BarDateTime < 202401030200"])
@pytest.mark.parametrize("label", ["start", "end"])
@pytest.mark.parametrize("timeframe", ["1h", "30m"])
@pytest.mark.parametrize("timezone", [None, "Europe/Prague"])
def test_bar_time_reads_match_python(setup, label, timeframe, timezone):
    def build():
        return [AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="BarsHeld >= 1",
                                 qty_type="shares", quantity=1.)]
    options = dict(timeframe=timeframe, bar_label=label, allocator_mode="realtest", selector_mode="realtest",
                   liquidate_on_end=True, qty_round_step=0, time_index_guard="off", bar_core="off")
    reference = run_backtest(build(), _frame(label, timeframe, timezone), 10_000.0, {**options, "core": "python"})
    candidate = run_backtest(build(), _frame(label, timeframe, timezone), 10_000.0, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(not row.get("core_fallback") for row in rows), rows[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    ref_rows = reference if isinstance(reference, list) else [reference]
    assert ref_rows[0]["trades"], "the setup must trade"


def test_calendar_uses_declared_timezone_instead_of_index_timezone():
    frame = _frame("start", "1h", "UTC")
    frame.index = pd.MultiIndex.from_arrays([
        frame.index.get_level_values("date") + pd.Timedelta(hours=6),
        frame.index.get_level_values("symbol"),
    ], names=frame.index.names)
    frame.attrs["timezone"] = "America/New_York"
    options = dict(timeframe="1h", bar_label="start", bar_core="off", time_index_guard="off",
                   allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)

    def build():
        return [AdvancedStrategy(name="T", side="long", entry_setup="Hour = 5", exit_rule="BarsHeld >= 1",
                                 qty_type="shares", quantity=1.)]

    reference = run_backtest(build(), frame, 10_000., {**options, "core": "python"})
    candidate = run_backtest(build(), frame, 10_000., {**options, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert reference["trades"]


@pytest.mark.parametrize("forecast", ["EndOfDay", "EndOfWeek", "BarsLeft"])
@pytest.mark.parametrize("aliased", [False, True])
def test_observed_session_forecasts_preserve_python_refusal(forecast, aliased):
    options = dict(timeframe="1h", bar_label="start", bar_core="off", time_index_guard="off",
                   library={"Boundary": forecast} if aliased else {})
    setup = f"{'Boundary' if aliased else forecast} and Hour >= 0"
    for core in ("python", "rust"):
        strategy = AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="False")
        with pytest.raises(ValueError, match="requires declared calendar boundaries"):
            run_backtest([strategy], _frame("start", "1h", None), 10_000.0, {**options, "core": core})


def test_expression_clock_preparation_keeps_dvf_source_markers(tmp_path):
    from photontest.engine.rust.sessions import prepare

    strategy = AdvancedStrategy(name="T", side="long", entry_setup="Hour = 5", exit_rule="False")
    options = dict(timeframe="1h", bar_label="start", data_definitions={
        "Score": {"expression": "#DataValueFile", "bar_size": "1d", "value_file": str(tmp_path / "values.csv")},
    })
    sessions = prepare(_frame("start", "1h", None), [strategy], options)
    assert sessions.context is not None


@pytest.mark.parametrize("name", ["SessionOpen", "SessionHigh", "SessionLow", "SessionVWAP"])
def test_session_ohl_on_expression_clock_preserves_python_refusal(name):
    options = dict(timeframe="1h", bar_label="start", bar_core="off", time_index_guard="off")
    for core in ("python", "rust"):
        strategy = AdvancedStrategy(name="T", side="long", entry_setup=f"Hour >= 0 and {name} > 0",
                                    exit_rule="False")
        with pytest.raises(ValueError, match=f"{name} cannot be evaluated on the 1h strategy clock"):
            run_backtest([strategy], _frame("start", "1h", None), 10_000., {**options, "core": core})
