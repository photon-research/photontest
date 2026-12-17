"""DVF inputs retain the shared reader's parsing, alignment and clock rules."""
import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust.lower import Node, Program
from photontest.engine.rust.spec import prepare_static_inputs
from photontest.engine.rust.evalcheck import check_expressions


def test_prepared_columns_preserve_symbol_axis_fill_and_alignment(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text("Date,Symbol,Score\n2023-12-31,ZZZ,2\n2024-01-02,AAA,8\n"
                    "2024-01-02,AAA,9\n2024-01-02,AAA,\n2024-01-03,ZZZ,4\n")
    program = Program(nodes=[Node("dvf", (), (str(path), "#DataValueFile #DVFAlign #DVFFill", "score"))])
    dates = pd.date_range("2024-01-01", periods=4)
    valid = np.array([[True, False], [False, True], [True, True], [True, True]])
    columns = prepare_static_inputs(program, dates, ["ZZZ", "AAA"], valid, base_timeframe="1d")
    np.testing.assert_array_equal(columns[0][0], [2., np.nan, 4., 4.])
    np.testing.assert_array_equal(columns[0][1], [np.nan, 9., 9., 9.])


def test_prepared_daily_columns_use_producer_day_and_validity(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text("Date,Symbol,Score\n2024-01-01,AAA,3\n2024-01-02,AAA,7\n")
    program = Program(nodes=[Node("dvf", (), (str(path), "#DataValueFile #DVFFill", "score"), "1d")])
    dates = pd.date_range("2024-01-01", periods=72, freq="h")
    valid = np.ones((72, 1), dtype=bool)
    valid[24:48] = False
    columns = prepare_static_inputs(program, dates, ["AAA"], valid, base_timeframe="1h")
    np.testing.assert_array_equal(columns[0][0], [3., np.nan, 3.])


def test_hourly_dvf_timed_keys_name_completed_bar_end(tmp_path):
    path = tmp_path / "hourly.csv"
    path.write_text("Date,Time,Symbol,Score\n2024-01-01,00:00,AAA,2\n2024-01-01,02:00,AAA,7\n")
    program = Program(nodes=[Node("dvf", (), (str(path), "#DataValueFile", "score"))])
    columns = prepare_static_inputs(program, pd.date_range("2024-01-01", periods=3, freq="h"),
                                     ["AAA"], np.ones((3, 1), dtype=bool), base_timeframe="1h")
    np.testing.assert_array_equal(columns[0][0], [np.nan, 7., np.nan])


def test_unused_mixed_alignment_definition_keeps_reader_refusal(tmp_path):
    path = tmp_path / "mixed.csv"
    path.write_text("Date,Symbol,Score,Raw\n2024-01-02,AAA,3,3\n")
    tags = "#DataValueFile #DVFAlign #DVFFill"
    program = Program(nodes=[Node("dvf", (), (str(path), tags, "score"))])
    definitions = {"Score": {"expression": tags, "value_file": str(path)},
                   "Raw": {"expression": "#DataValueFile", "value_file": str(path)}}
    with pytest.raises(ValueError, match="mixed raw/Align"):
        prepare_static_inputs(program, pd.date_range("2024-01-01", periods=3), ["AAA"],
                              np.array([[True], [False], [True]]), data_definitions=definitions)


def test_evalcheck_passes_actual_timestamps_and_oracle_symbol_axis(monkeypatch):
    import photon_rust_core

    dates = pd.date_range("2024-03-15 06:00", periods=8, freq="h")
    index = pd.MultiIndex.from_product([dates, ["ZZZ", "AAA"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 10., "H": 11., "L": 9., "C": 10., "V": 50.}, index=index).sort_index()
    calls = []

    def capture(program, nodes, offsets, t, o, h, l, c, v, bar_ms, **kwargs):
        calls.append((t, kwargs))
        return [c.copy()]

    monkeypatch.setattr(photon_rust_core, "evaluate", capture)
    reports = check_expressions(["C"], frame, base_timeframe="1h", options={"time_index_guard": "off"})
    assert reports["C"].passed
    assert calls[0][1]["symbol_names"] == ["AAA", "ZZZ"]
    np.testing.assert_array_equal(calls[0][0], np.tile(dates.as_unit("ns").asi8 // 1_000_000, 2))


def test_daily_dvf_matches_engine_on_hourly_panel(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text("Date,Symbol,Score\n2024-01-01,AAA,3\n2024-01-03,AAA,7\n2024-01-02,LATE,11\n")
    dates = pd.date_range("2024-01-01", periods=120, freq="h")
    index = pd.MultiIndex.from_product([dates, ["AAA", "LATE"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 10., "H": 11., "L": 9., "C": 10., "V": 50.}, index=index)
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    frame.loc[(dates[:24], "LATE"), :] = np.nan
    frame.loc[(dates[48:72], "AAA"), :] = np.nan
    reports = check_expressions(["Score", "Score+1"], frame, base_timeframe="1h",
                                options={"data_validation_mode": "off", "time_index_guard": "off",
                                         "data_definitions": {"Score": {
                                             "expression": "#DataValueFile #DVFFill", "bar_size": "1d",
                                             "value_file": str(path)}}})
    assert all(r.passed for r in reports.values()), reports
    assert max(r.max_relative_difference for r in reports.values()) == 0.


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("tags", ["#DataValueFile", "#DataValueFile #DVFFill", "#DataValueFile #DVFAlign #DVFFill",
                                    "#DataValueFile #DVFPad"])
def test_dvf_matches_engine_on_declared_clock(tmp_path, timeframe, tags):
    path = tmp_path / "values.csv"
    if timeframe == "1h":
        path.write_text("Date,Time,Symbol,Score\n2024-01-01,00:00,AAA,2\n2024-01-02,00:00,AAA,7\n"
                        "2024-01-02,00:00,LATE,9\n")
    else:
        path.write_text("Date,Symbol,Score\n2024-01-01,AAA,2\n2024-01-03,AAA,7\n2024-01-03,LATE,9\n")
    dates = pd.date_range("2024-01-01", periods=72 if timeframe == "1h" else 8,
                          freq="h" if timeframe == "1h" else "D")
    index = pd.MultiIndex.from_product([dates, ["AAA", "LATE"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 10., "H": 11., "L": 9., "C": 10., "V": 50.}, index=index)
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    frame.loc[(dates[:3], "LATE"), :] = np.nan
    frame.loc[(dates[10] if timeframe == "1h" else dates[4], "AAA"), :] = np.nan
    frame.loc[(dates[11] if timeframe == "1h" else dates[5], "AAA"), "V"] = np.nan
    reports = check_expressions(["Score", "Score+1"], frame, base_timeframe=timeframe,
                                options={"data_validation_mode": "off", "time_index_guard": "off",
                                         "data_definitions": {"Score": {"expression": tags, "bar_size": timeframe,
                                                                          "value_file": str(path)}}})
    assert all(r.passed for r in reports.values()), reports
    assert max(r.max_relative_difference for r in reports.values()) == 0.


def test_dvf_backtest_glue_handles_compact_late_symbol_rows(tmp_path):
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    from photontest.engine.rust.compare import compare_results
    from photontest.engine.rust.spec import run

    path = tmp_path / "values.csv"
    path.write_text("Date,Symbol,Score\n2024-01-01,AAA,1\n2024-01-03,LATE,2\n")
    dates = pd.date_range("2024-01-01", periods=8)
    index = pd.MultiIndex.from_product([dates, ["AAA", "LATE"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 10., "H": 11., "L": 9., "C": 10., "V": 50.}, index=index)
    frame = frame.drop(index=[(date, "LATE") for date in dates[:2]])
    strategy = AdvancedStrategy(name="dvf", side="long", entry_setup="Score>0", entry_limit="C",
                                exit_rule="bars_held>=1", quantity=.1, max_positions=2)
    options = {"timeframe": "1d", "selector_mode": "realtest", "allocator_mode": "realtest", "bar_core": "off",
               "liquidate_on_end": True, "allow_negative_free_cash": True, "rt_source_lifecycle": True,
               "data_definitions": {"Score": {"expression": "#DataValueFile #DVFFill", "bar_size": "1d",
                                                "value_file": str(path)}}}
    reference = run_backtest(strategy, frame, 100_000., options)
    candidate = run(strategy, frame, 100_000., options)
    report = compare_results(reference, candidate, kind="case")
    assert report.reference_events > 0
    assert report.passed, report.text()


@pytest.mark.parametrize("current_close", [False, True])
def test_dvf_price_round_keeps_file_columns_opaque_and_checks_formula_dependencies(tmp_path, current_close):
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    from photontest.engine.rust.compare import compare_results

    path = tmp_path / "ticks.csv"
    path.write_text("Date,Symbol,Tick\n2024-01-01,AAA,0.25\n")
    frame = pd.DataFrame({"O": 100.03, "H": 101., "L": 99., "C": 100.13, "V": 1000.},
                         index=pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=4), ["AAA"]],
                                                          names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="dvf_round", side="long", entry_setup="BarNum == 1",
                                entry_limit="100.125", price_round="round_step", exit_rule="0",
                                qty_type="shares", quantity=1., max_positions=1)
    options = {"timeframe": "1d", "selector_mode": "realtest", "allocator_mode": "realtest",
               "bar_core": "off", "liquidate_on_end": True,
               "library": {"round_step": "Tick * if(Late > 100, 2, 1)" if current_close else "Tick"},
               "data_definitions": {
                   "Tick": {"expression": "#DataValueFile #DVFAlign #DVFFill", "bar_size": "1d",
                            "value_file": str(path)},
                   "Late": {"expression": "C", "bar_size": "1d"}}}
    # A step reading the bar's own close takes the previous observed bar's step (Wave Q3), on both cores.
    reference = run_backtest(strategy, frame, 1000., {**options, "core": "python"})
    candidate = run_backtest(strategy, frame, 1000., {**options, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.reference_events == report.candidate_events == 1
    assert report.passed, report.text()
