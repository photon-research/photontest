"""`pt.run_backtest` and `pt.run_rts` are the documented names; an option that changes nothing is named."""
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt

SCRIPT = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    AccountSize: 100000

Strategy: Trend
    Side: Long
    EntrySetup: C > MA(C, 5)
    ExitRule: C < MA(C, 5)
    Quantity: 100
    MaxPositions: 1
"""


def _panel(bars=120, symbols=("AAA", "BBB")):
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-01", periods=bars)
    frames = []
    for symbol in symbols:
        close = 50 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, bars)))
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close * 1.01, "L": close * 0.99,
                                    "C": close, "V": 1e6}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _strategy():
    return pt.AdvancedStrategy(name="T", side="long", entry_setup="C > MA(C, 5)", exit_rule="bars_held >= 3",
                               max_positions=1, qty_type="percent", quantity=0.5)


@pytest.fixture
def script(tmp_path):
    _panel().reset_index().rename(columns={"O": "open", "H": "high", "L": "low", "C": "close", "V": "volume"}).to_csv(
        tmp_path / "bars.csv", index=False, date_format="%Y-%m-%d")
    path = tmp_path / "trend.rts"
    path.write_text(SCRIPT)
    return path


def test_the_documented_names_are_the_functions_the_old_names_ran():
    from photontest.realtest_execution import run_rts

    assert pt.run_backtest is pt.run_backtest_advanced_fast
    assert pt.run_rts is run_rts
    assert pt.run_backtest(_strategy(), _panel(), options={"core": "rust_only"})["core_path"] == "rust"


def _entries(result):
    return pt.trades_frame(result)["entry_date"]


def _warned(strategy, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pt.run_backtest(strategy, None, options=options)
    return [str(row.message) for row in caught if "PeriodSelected" in str(row.message)]


def test_a_period_key_no_formula_reads_warns_once_with_what_to_use(monkeypatch):
    monkeypatch.setattr("photontest.engine.run_backtest", lambda *args: {})
    assert _warned(_strategy(), start_date="2024-03-01") == [
        "start_date only sets PeriodSelected; use analysis_start to start trading on a date"]
    assert _warned(_strategy(), end_date="2024-03-01") == [
        "end_date only sets PeriodSelected; cut the data after a date to end the test there"]
    assert _warned(_strategy(), start_date="2024-03-01", analysis_start="2024-03-01") == []
    reads = _strategy()
    reads.entry_setup = "PeriodSelected and C > MA(C, 5)"
    assert _warned(reads, start_date="2024-03-01", end_date="2024-05-01") == []
    library = {"InTest": "periodselected"}
    assert _warned(_strategy(), start_date="2024-03-01", library=library) == []


def test_the_documented_start_and_end_recipe():
    data, options = _panel(), {"core": "rust_only", "analysis_start": "2024-03-01"}
    data = data[data.index.get_level_values("date") <= "2024-04-30"]
    result = pt.run_backtest(_strategy(), data, options=options)
    # The bars before the start warm up MA(C, 5): the first bar of the test can already trade.
    assert _entries(result).min() == pd.Timestamp("2024-03-01")
    assert pd.Timestamp(result["bar_dates"][0]) == pd.Timestamp("2024-03-01")
    assert pd.Timestamp(result["bar_dates"][-1]) == pd.Timestamp("2024-04-30")


@pytest.mark.parametrize("mode", ["test", "scan", "optimize", "orders"])
def test_run_rts_refuses_an_unknown_option_in_every_mode(script, mode):
    with pytest.raises(ValueError, match="max_postions"):
        pt.run_rts(script, mode=mode, engine_options={"max_postions": 3})


def test_run_rts_reads_the_result_switches_from_engine_options_too(script):
    script.write_text(SCRIPT.replace("MaxPositions: 1", "MaxPositions: 1\n    EntryLimit: C * 1.01"))
    named = pt.run_rts(script, engine_options={"core": "rust_only"}, include_refused_entries=True)
    given = pt.run_rts(script, engine_options={"core": "rust_only", "include_refused_entries": True})
    assert named.results[0]["refused_entries"]
    assert given.results[0]["refused_entries"] == named.results[0]["refused_entries"]
