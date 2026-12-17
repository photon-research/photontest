"""RTS ``Settings Calendar: <name>`` (A6, a PhotonTest extension): the script sets the engine ``calendar``.

The same value given as an engine option is fine; a different value is an error naming both, never a silent pick.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts
from photontest.rts_import import import_rts

pytest.importorskip("pandas_market_calendars")


def _script(tmp_path, calendar_line="", extra=""):
    tmp_path.mkdir(parents=True, exist_ok=True)
    # NYSE days only: Good Friday 2024-03-29 is missing, so Thursday 2024-03-28 ends that week.
    dates = pd.bdate_range("2024-01-02", "2024-05-31").drop(pd.Timestamp("2024-03-29"))
    rng = np.random.default_rng(7)
    rows = []
    for k in range(2):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, len(dates))))
        rows += [(d.strftime("%m/%d/%Y"), f"S{k}", c, c * 1.01, c * 0.99, c, 1e6) for d, c in zip(dates, close)]
    csv = tmp_path / "bars.csv"
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(csv, index=False)
    text = f"""Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full
    SaveAs: cal.rtd

Settings:
    DataFile: cal.rtd
    AccountSize: 100000
{calendar_line}
Strategy: Weekly
    Side: Long
    EntrySetup: EndOfWeek
    ExitRule: BarsHeld >= 2
    QtyType: Percent
    Quantity: 10
{extra}"""
    script = tmp_path / "cal.rts"
    script.write_text(text)
    return script, csv


def _run(script, csv, **kwargs):
    return run_rts(script, file_bindings={str(csv): str(csv)}, **kwargs)


def _trades(result):
    return [t for r in result.results if r.get("strategy_name") == "Weekly" for t in r.get("trades") or []]


def _entry_days(result):
    dates = pd.DatetimeIndex(pd.to_datetime(result.results[0]["bar_dates"]))
    return {dates[int(t["entry_date"])].date().isoformat() for t in _trades(result)}


def _equity(result):
    row = next(r for r in result.results if r.get("strategy_name") == "Weekly")
    return np.asarray(row["portfolio_equity_curve"], dtype=float)


def test_calendar_setting_sets_engine_option(tmp_path):
    script, csv = _script(tmp_path / "a", "    Calendar: NYSE\n")
    authored = _run(script, csv, engine_options={"core": "python"})
    plain, plain_csv = _script(tmp_path / "b")
    option = _run(plain, plain_csv, engine_options={"core": "python", "calendar": "NYSE"})
    assert _trades(authored) and _trades(authored) == _trades(option)
    np.testing.assert_array_equal(_equity(authored), _equity(option))


@pytest.mark.parametrize("core", ["python", "rust"])
def test_calendar_setting_end_of_week_holiday(tmp_path, core):
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    with_calendar = _run(*_script(tmp_path / "a", "    Calendar: NYSE\n"), engine_options={"core": core})
    without = _run(*_script(tmp_path / "b"), engine_options={"core": core})
    if core == "rust":
        assert with_calendar.core_path == "rust" and without.core_path == "rust"
    # EndOfWeek on Thursday 2024-03-28 (Good Friday holiday) enters at the next open, Monday 2024-04-01.
    assert "2024-04-01" in _entry_days(with_calendar)
    assert "2024-04-01" not in _entry_days(without)


def test_calendar_setting_conflict(tmp_path):
    script, csv = _script(tmp_path, "    Calendar: NYSE\n")
    with pytest.raises(ValueError, match=r"(?s)NYSE.*XLON|XLON.*NYSE"):
        _run(script, csv, engine_options={"core": "python", "calendar": "XLON"})


def test_calendar_setting_unknown_name(tmp_path):
    script, csv = _script(tmp_path, "    Calendar: Mars\n")
    _cfg, notes = import_rts(script, file_bindings={str(csv): str(csv)}, read_bars=False)
    assert any(n.level == "error" and n.path == "_portfolio.settings.Calendar" and "Mars" in n.message for n in notes)
    diagnostics = check_rts(script, file_bindings={str(csv): str(csv)})
    assert any(d.severity == "error" and "Mars" in d.message for d in diagnostics)


def test_calendar_setting_equal_value_ok(tmp_path):
    script, csv = _script(tmp_path / "a", "    Calendar: NYSE\n")
    authored = _run(script, csv, engine_options={"core": "python"})
    both = _run(script, csv, engine_options={"core": "python", "calendar": "NYSE"})
    assert _trades(authored) == _trades(both)
    np.testing.assert_array_equal(_equity(authored), _equity(both))
    assert not [d for d in check_rts(script, file_bindings={str(csv): str(csv)}) if d.severity == "error"]


def test_calendar_setting_omitted_injects_nothing(tmp_path):
    script, csv = _script(tmp_path)
    config, notes = import_rts(script, file_bindings={str(csv): str(csv)}, read_bars=False)
    assert "calendar" not in config["engine_options"]
    assert not [n for n in notes if "Calendar" in n.path]
    script, csv = _script(tmp_path / "b", "    Calendar: NYSE\n")
    config, notes = import_rts(script, file_bindings={str(csv): str(csv)}, read_bars=False)
    assert config["engine_options"]["calendar"] == "NYSE"
    assert any(n.level == "info" and "PhotonTest extension" in n.message for n in notes
               if n.path == "_portfolio.settings.Calendar")


OPTIMIZE = """
Parameters:
    hold: 2, 3 def 2

Results:
    Score: S.Equity

OptimizeSettings:
    OptNoDialog: True
    OptimizeMode: Combinatorial
    OptScoreCol: Score
    OptSortResults: False
    OptKeepNoTrades: True
"""


def test_calendar_setting_optimize(tmp_path):
    script, csv = _script(tmp_path / "a", "    Calendar: NYSE\n", OPTIMIZE)
    script.write_text(script.read_text().replace("BarsHeld >= 2", "BarsHeld >= hold"))
    optimized = _run(script, csv, mode="optimize", engine_options={"core": "python"})
    trial = next(t for t in optimized.optimization.trials if t.config == {"hold": 2})
    plain = _run(script, csv, engine_options={"core": "python"})
    assert trial.trades == _trades(plain)
    days = pd.DatetimeIndex(pd.to_datetime(plain.results[0]["bar_dates"]))
    assert "2024-04-01" in {days[int(t["entry_date"])].date().isoformat() for t in trial.trades}
    with pytest.raises(ValueError, match=r"(?s)NYSE.*XLON|XLON.*NYSE"):
        _run(script, csv, mode="optimize", engine_options={"core": "python", "calendar": "XLON"})
