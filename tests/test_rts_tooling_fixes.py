"""RTS import and tooling bug fixes from the 2026-11 refactor review (Codex items, D5-D11)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_import import import_rts, parse_rts_text

STRATEGY = """Strategy: Hold
    Side: Long
    Quantity: 10
    QtyType: Shares
    EntrySetup: BarNum = 1
    ExitRule: 0
"""


@pytest.fixture(autouse=True)
def _no_user_default_data(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))


def _bars(path, *, days=30, funding=None):
    dates = pd.bdate_range("2025-01-06", periods=days)
    close = 100.0 + np.arange(days, dtype=float)
    frame = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Symbol": "AAA", "Open": close - 0.5, "High": close + 1,
                          "Low": close - 1, "Close": close, "Volume": 100000})
    if funding is not None:
        frame["funding_rate"] = funding
    frame.to_csv(path, index=False)
    return path


def _settings(extra=""):
    return ("Settings:\n    DataFile: bars.csv\n    StartDate: 2025-01-06\n    EndDate: Latest\n"
            f"    AccountSize: 100000\n{extra}")


# --- Codex 2: reference check and exports named by an Include -----------------------------------

def test_reference_check_keeps_a_report_named_by_an_include(tmp_path):
    from photontest.reference import _run_rts

    _bars(tmp_path / "bars.csv")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "out.rts").write_text("TestSettings:\n    SaveTradesAs: trades.csv\n")
    report = shared / "trades.csv"
    report.write_text("keep me\n")
    script = tmp_path / "main.rts"
    script.write_text(_settings() + "Include: shared/out.rts\n" + STRATEGY)
    results, _ = _run_rts(script, {}, None)
    assert results
    assert report.read_text() == "keep me\n"


# --- Codex 3: managed runs apply the authored funding formula -----------------------------------

@pytest.mark.parametrize("formula", ["FundingFee", "FundingFee * 2"])
def test_managed_run_charges_the_authored_funding_formula(tmp_path, formula):
    from photontest.app_services.adapters import photontest_adapter as adapter
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.realtest_execution import _rts_data_spec

    _bars(tmp_path / "bars.csv", funding=0.001)
    script = tmp_path / "main.rts"
    script.write_text(_settings(f"    Funding: {formula}\n") + STRATEGY)
    core = {"core": "python", "bar_core": "off"}
    standalone = run_rts(script, engine_options=core).results[0]
    config, notes = import_rts(script)
    assert not [n for n in notes if n.level == "error"]
    spec = _rts_data_spec(config, {**core, "instrument_metadata_by_symbol": {
        "AAA": {"price_currency": "USD", "point_value": 1}}})
    data = adapter.load_data(spec)
    raw_rates = data["funding_rate"].copy()
    managed = adapter.run_backtest(spec, data, portfolio_config=PortfolioConfig.from_json(json.dumps(config)))
    managed = managed[0] if isinstance(managed, list) else managed
    assert managed["final_equity"] == pytest.approx(standalone["final_equity"], rel=1e-9)
    # A sweep reuses this panel: the next candidate must read the original rates.
    pd.testing.assert_series_equal(data["funding_rate"], raw_rates)


@pytest.mark.parametrize("formula,refused", [("FundingFee", True), ("0.001 * C", False)])
def test_funding_without_a_rate_column_is_the_same_on_both_paths(tmp_path, formula, refused):
    from photontest.app_services.adapters import photontest_adapter as adapter
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.realtest_execution import _rts_data_spec

    _bars(tmp_path / "bars.csv")
    script = tmp_path / "main.rts"
    script.write_text(_settings(f"    Funding: {formula}\n") + STRATEGY)
    core = {"core": "python", "bar_core": "off"}
    config, _ = import_rts(script)
    spec = _rts_data_spec(config, {**core, "instrument_metadata_by_symbol": {
        "AAA": {"price_currency": "USD", "point_value": 1}}})
    managed = lambda: adapter.run_backtest(spec, adapter.load_data(spec),
                                           portfolio_config=PortfolioConfig.from_json(json.dumps(config)))
    if refused:
        for run in (lambda: run_rts(script, engine_options=core), managed):
            with pytest.raises(ValueError, match="FundingFee needs a funding_rate or funding column"):
                run()
    else:
        result = managed()
        result = result[0] if isinstance(result, list) else result
        assert result["final_equity"] == pytest.approx(run_rts(script, engine_options=core).results[0]["final_equity"],
                                                       rel=1e-9)


# --- Codex 4: a misspelled leading section ------------------------------------------------------

def test_misspelled_leading_settings_block_warns_and_still_runs(tmp_path):
    _bars(tmp_path / "bars.csv")
    script = tmp_path / "main.rts"
    script.write_text("Setings:\n    AccountSize: 50000\n" + _settings() + STRATEGY)
    with pytest.warns(UserWarning, match="Setings"):
        config, notes = import_rts(script, read_bars=False)
    assert not [n for n in notes if n.level == "error"]
    assert any(n.level == "warning" and "Setings" in n.message for n in notes)
    assert config["initial_capital"] == 100000


@pytest.mark.parametrize("lead", ["// a comment\n", "\n\n", "/* block\ncomment */\n", ""])
def test_clean_script_openings_are_not_refused(tmp_path, lead):
    _bars(tmp_path / "bars.csv")
    script = tmp_path / "main.rts"
    script.write_text(lead + _settings() + STRATEGY)
    _, notes = import_rts(script, read_bars=False)
    assert not [n for n in notes if n.level == "error"]


# --- Codex 5: quoted strings survive the block reader -------------------------------------------

def test_block_reader_keeps_whitespace_inside_quotes():
    parsed = parse_rts_text('Strategy: S\n    Side:   Long\n    EntrySetup: Length("  a  b  ")   =   8\n    ExitRule: 0\n')
    assert parsed.strategies[0].fields["EntrySetup"] == 'Length("  a  b  ") = 8'


def test_check_locates_formula_after_a_spaced_literal(tmp_path):
    from photontest.rts_check import SourceIndex

    text = 'Strategy: S\n    EntrySetup: Length("a   b") = 5 and Nope\n    ExitRule: 0\n'
    script = tmp_path / "main.rts"
    script.write_text(text)
    parsed = parse_rts_text(text, source_path=script)
    index = SourceIndex(parsed)
    entry = next(e for e in index.entries if e.key == "entrysetup")
    chars = index._value_chars(entry)
    value = "".join(char for char, _ in chars)
    assert value == parsed.strategies[0].fields["EntrySetup"]
    nope = value.index("Nope")
    assert chars[nope][1] == (entry.start, text.splitlines()[entry.start].index("Nope"))


# --- Codex 6: walk-forward does not score deposits as returns -----------------------------------

def test_walk_forward_returns_exclude_deposits():
    from photontest.research.rts_walk_forward import _daily_returns

    dates = pd.bdate_range("2025-01-06", periods=3)
    row = {"strategy_name": "PORTFOLIO", "initial_capital": 100000.0, "bar_dates": list(dates),
           "equity_curve": [100000.0, 110000.0, 111100.0], "realtest_compounded": True, "realtest_start_equity": 100000.0,
           "realtest_period_profit": [0.0, 0.0, 1100.0], "realtest_period_allocation": [100000.0, 100000.0, 110000.0]}
    returns = _daily_returns(SimpleNamespace(results=[row]))
    assert returns.tolist() == pytest.approx([0.0, 0.0, 0.01])


def test_variant_rows_carry_flow_free_returns(tmp_path):
    from photontest.rts_variants import run_variant


    _bars(tmp_path / "bars.csv", days=40)
    script = tmp_path / "main.rts"
    script.write_text(_settings() + STRATEGY.replace("    ExitRule: 0\n",
                      "    ExitRule: 0\n    CashInOut: If(BarDate = 20250131, 10000, 0)\n"))
    text = script.read_text()
    row = run_variant({"variant_id": "v", "path": str(script), "execution_text": text,
                       "engine_options": {"core": "python", "bar_core": "off"}})
    assert row["status"] == "completed", row.get("error")
    equity = pd.Series(row["equity"]["values"], index=pd.to_datetime(row["equity"]["dates"]))
    returns = pd.Series(row["equity"]["returns"], index=equity.index)
    assert (equity.pct_change().dropna() > 0.05).any()  # the deposit moves raw equity
    assert returns.max() < 0.05


# --- Codex 7: load_yfinance keeps timestamps ----------------------------------------------------

def test_load_yfinance_keeps_an_intraday_datetime_index(monkeypatch):
    import photontest.data as data_module
    from photontest.data import load_yfinance, prepare_multiindex_data

    stamps = pd.date_range("2025-01-06 14:30", periods=3, freq="h", tz="UTC", name="Datetime")
    history = pd.DataFrame({"Open": [1.0, 2, 3], "High": [2.0, 3, 4], "Low": [0.5, 1, 2], "Close": [1.5, 2.5, 3.5],
                            "Volume": [10, 20, 30]}, index=stamps)
    monkeypatch.setattr(data_module.yf, "Ticker", lambda symbol: SimpleNamespace(history=lambda **_: history))
    frame = load_yfinance("AAA", period="1d", interval="1h")
    assert list(frame.index) == list(stamps)
    panel = prepare_multiindex_data([frame])
    assert list(panel.index.get_level_values("date")) == list(stamps)


# --- Codex 8: PTS Boolean Python parameters ------------------------------------------------------

@pytest.mark.parametrize("value", [True, False])
def test_pts_round_trip_keeps_a_boolean_python_parameter(value):
    from photontest.python_strategy import PythonParameter, PythonStrategy
    from photontest.pts_parser import parse_pts
    from photontest.pts_writer import write_pts

    class Flagged(PythonStrategy):
        strategy_id = "tests.flagged"
        strategy_version = "1"
        parameter_schema = {"enabled": PythonParameter(bool, True)}

    config = {"name": "P", "strategies": [{"name": "S", "strategy_type": "python", "python_strategy_id": "tests.flagged",
                                           "python_parameters": {"enabled": value}}]}
    round_tripped, _ = parse_pts(write_pts(config))
    assert Flagged(**round_tripped["strategies"][0]["python_parameters"]).enabled is value


def test_text_python_parameter_keeps_the_word_false():
    from photontest.python_strategy import PythonParameter

    assert PythonParameter(str, "x").validate("mode", "false") == "false"


# --- Codex 9: -check reads quoted CSV headers ----------------------------------------------------

def test_check_accepts_a_quoted_csv_header(tmp_path):
    from photontest.rts_check import check_rts

    bars = tmp_path / "bars.csv"
    _bars(bars, funding=0.001)
    lines = bars.read_text().splitlines()
    lines[0] = ",".join(f'"{name}"' for name in lines[0].split(","))
    bars.write_text("\n".join(lines) + "\n")
    script = tmp_path / "main.rts"
    script.write_text(_settings("    Funding: FundingFee\n") + STRATEGY)
    assert not [d for d in check_rts(script) if d.severity == "error"]
    assert run_rts(script).results


# --- Codex 10: reference make hashes only data the run read -------------------------------------

def test_reference_make_ignores_an_unused_data_argument(tmp_path):
    from photontest.reference import make_pack

    _bars(tmp_path / "bars.csv")
    unused = tmp_path / "unused.csv"
    _bars(unused, days=5)
    script = tmp_path / "main.rts"
    script.write_text(_settings() + STRATEGY)
    pack = make_pack(tmp_path / "pack.json", script=str(script), builtins=[], bind={}, data=str(unused), name="p")
    case = pack["cases"][0]
    assert not [entry for entry in case["data"] if entry.get("source") == "--data"]
    assert any(str(entry.get("source", "")).endswith("bars.csv") for entry in case["data"])


# --- Codex 11: expand and quoted text -----------------------------------------------------------

def test_expand_ignores_run_mode_inside_a_quoted_string(tmp_path):
    from photontest.rts_expand import expand_rts

    _bars(tmp_path / "bars.csv")
    script = tmp_path / "main.rts"
    script.write_text(_settings() + STRATEGY.replace("BarNum = 1", 'Length("?RunMode") = 8'))
    assert '"?RunMode"' in expand_rts(script)


@pytest.mark.parametrize("body", ["If(?RunMode = 1, 1, 0)", "#ifdef test"])
def test_expand_still_refuses_a_real_mode_read(tmp_path, body):
    from photontest.rts_check import RtsRefusal
    from photontest.rts_expand import expand_rts

    _bars(tmp_path / "bars.csv")
    script = tmp_path / "main.rts"
    text = _settings() + (STRATEGY.replace("BarNum = 1", body) if body.startswith("If")
                          else STRATEGY + "#ifdef test\nTestSettings:\n    SaveTradesAs: t.csv\n#endif\n")
    script.write_text(text)
    with pytest.raises(RtsRefusal):
        expand_rts(script)


# --- Codex 12: audit of a working local CSV import ----------------------------------------------

def test_audit_reports_a_resolved_local_csv_import_as_translated(tmp_path):
    from photontest.rt_audit import audit_rts_file

    _bars(tmp_path / "bars.csv")
    script = tmp_path / "main.rts"
    script.write_text("Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n"
                      "    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n    BarSize: Daily\n    SaveAs: bars.rtd\n"
                      "Settings:\n    DataFile: bars.rtd\n    AccountSize: 100000\n" + STRATEGY)
    finding = next(f for f in audit_rts_file(script).findings if f.construct == "Import")
    assert finding.compatibility_class == "translated"
    assert "bars.csv" in finding.message


def test_audit_keeps_an_unresolved_import_as_recipe_required(tmp_path):
    from photontest.rt_audit import audit_rts_file

    script = tmp_path / "main.rts"
    script.write_text("Import:\n    DataSource: Norgate\n    IncludeList: .S&P 500\n    SaveAs: bars.rtd\n"
                      "Settings:\n    DataFile: bars.rtd\n" + STRATEGY)
    finding = next(f for f in audit_rts_file(script).findings if f.construct == "Import")
    assert finding.compatibility_class == "recipe-required"


# --- D5: the stats table sorts on real dates ----------------------------------------------------

def test_stats_table_keeps_dates_before_1969_in_order(tmp_path):
    dates = pd.bdate_range("1968-12-26", periods=8)
    close = 100.0 + np.arange(8.0)
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Symbol": "AAA", "Open": close, "High": close + 1,
                  "Low": close - 1, "Close": close, "Volume": 1000}).to_csv(tmp_path / "bars.csv", index=False)
    script = tmp_path / "main.rts"
    script.write_text("Settings:\n    DataFile: bars.csv\n    StartDate: 1968-12-26\n    EndDate: Latest\n"
                      "    AccountSize: 100000\n" + STRATEGY)
    stats = run_rts(script, engine_options={"core": "python", "bar_core": "off"}).tables["stats"]
    assert stats["Date"].tolist() == [f"{d.month}/{d.day}/{d.year % 100:02d}" for d in dates]


# --- D6: Optimize windows on intraday bars ------------------------------------------------------

def _hourly_panel():
    stamps = pd.date_range("2025-01-06 10:00", periods=3, freq="h").append(
        pd.date_range("2025-01-07 10:00", periods=3, freq="h"))
    index = pd.MultiIndex.from_product([stamps, ["AAA"]], names=["date", "symbol"])
    return pd.DataFrame({"C": 1.0}, index=index)


def test_optimize_window_includes_the_last_intraday_session():
    from photontest.realtest_execution import _rts_opt_windows

    windows = _rts_opt_windows({"end_date": "2025-01-07"}, _hourly_panel(), {})
    assert windows == [(pd.Timestamp("2025-01-06 10:00"), pd.Timestamp("2025-01-07 12:00"))]


@pytest.mark.parametrize("length,interval,anchor,expected", [
    # Native a1, a3, a6: days with bars by calendar date; the weekend is not counted.
    (2, 2, "None", [("01-06", "01-07"), ("01-08", "01-09"), ("01-10", "01-13"), ("01-14", "01-14")]),
    (2, 2, "Start", [("01-06", "01-07"), ("01-06", "01-09"), ("01-06", "01-13"), ("01-06", "01-14")]),
    (2, 1, "None", [("01-06", "01-07"), ("01-07", "01-08"), ("01-08", "01-09"), ("01-09", "01-10"),
                    ("01-10", "01-13"), ("01-13", "01-14"), ("01-14", "01-14")]),
])
def test_optimize_days_windows_count_days_on_intraday_bars(length, interval, anchor, expected):
    from photontest.realtest_execution import _rts_opt_windows

    days = pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13", "2025-01-14"])
    stamps = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in (10, 11, 12)])
    data = pd.DataFrame({"C": 1.0}, index=pd.MultiIndex.from_product([stamps, ["AAA"]], names=["date", "symbol"]))
    windows = _rts_opt_windows({}, data, {"OptTimeUnit": "Days", "OptTestLength": length, "OptTestInterval": interval,
                                          "OptAnchor": anchor})
    assert [(a.strftime("%m-%d"), b.strftime("%m-%d")) for a, b in windows] == expected
    assert all(a.hour == 10 for a, _ in windows) and all(b.hour == 12 for _, b in windows)


def test_optimize_window_reads_script_dates_on_the_bars_own_time_zone():
    from photontest.realtest_execution import _rts_opt_windows

    data = _hourly_panel().tz_localize("America/New_York", level="date")
    windows = _rts_opt_windows({"start_date": "2025-01-07", "end_date": "2025-01-07"}, data, {})
    assert windows == [tuple(pd.Timestamp(f"2025-01-07 {hour}:00", tz="America/New_York") for hour in (10, 12))]


def test_optimize_days_windows_still_run_on_daily_bars():
    from photontest.realtest_execution import _rts_opt_windows

    stamps = pd.bdate_range("2025-01-06", periods=4)
    data = pd.DataFrame({"C": 1.0}, index=pd.MultiIndex.from_product([stamps, ["AAA"]], names=["date", "symbol"]))
    windows = _rts_opt_windows({}, data, {"OptTimeUnit": "Days", "OptTestLength": 2, "OptTestInterval": 2})
    assert windows == [(stamps[0], stamps[1]), (stamps[2], stamps[3])]


# --- D7: day-first CSV dates without a declared format ------------------------------------------

def _dated_csv(path, tokens):
    close = 100.0 + np.arange(len(tokens), dtype=float)
    pd.DataFrame({"Date": tokens, "Symbol": "AAA", "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                  "Volume": 1000}).to_csv(path, index=False)
    return path


def _loaded_days(frame):
    return sorted({stamp.strftime("%Y-%m-%d") for stamp in frame.index.get_level_values("date")})


def test_undeclared_day_first_csv_reads_every_row_day_first(tmp_path):
    from photontest.realtest_execution import load_ohlcv_csv

    frame = load_ohlcv_csv(_dated_csv(tmp_path / "bars.csv", ["10/02/2024", "12/02/2024", "13/02/2024", "14/02/2024"]))
    assert _loaded_days(frame) == ["2024-02-10", "2024-02-12", "2024-02-13", "2024-02-14"]


@pytest.mark.parametrize("tokens,expected", [
    (["02/10/2024", "02/12/2024", "02/13/2024"], ["2024-02-10", "2024-02-12", "2024-02-13"]),
    (["2024-02-01", "2024-02-02"], ["2024-02-01", "2024-02-02"]),
])
def test_settled_month_first_and_iso_csv_dates_are_unchanged(tmp_path, tokens, expected):
    from photontest.realtest_execution import load_ohlcv_csv

    assert _loaded_days(load_ohlcv_csv(_dated_csv(tmp_path / "bars.csv", tokens))) == expected


def test_csv_dates_that_contradict_themselves_are_refused(tmp_path):
    from photontest.realtest_execution import ArtifactValidationError, load_ohlcv_csv

    with pytest.raises(ArtifactValidationError, match="CSVDateFmt"):
        load_ohlcv_csv(_dated_csv(tmp_path / "bars.csv", ["13/02/2024", "02/13/2024"]))


def test_csv_dates_that_fit_both_orders_stay_month_first_with_a_warning(tmp_path):
    from photontest.realtest_execution import load_ohlcv_csv

    with pytest.warns(UserWarning, match="CSVDateFmt"):
        frame = load_ohlcv_csv(_dated_csv(tmp_path / "bars.csv", ["01/02/2024", "01/03/2024"]))
    assert _loaded_days(frame) == ["2024-01-02", "2024-01-03"]


@pytest.mark.parametrize("declared,expected", [("MDY", "2024-01-02"), ("DMY", "2024-02-01")])
def test_a_declared_csv_date_format_settles_an_ambiguous_file(tmp_path, declared, expected):
    from photontest.realtest_execution import load_ohlcv_csv

    frame = load_ohlcv_csv(_dated_csv(tmp_path / "bars.csv", ["01/02/2024"]), csv_date_format=declared)
    assert _loaded_days(frame) == [expected]


# --- D8: dollar symbols survive the word rules ----------------------------------------------------

@pytest.mark.parametrize("symbol", ["R", "WEEK", "Month", "Year", "Symbol", "Contracts", "Range"])
def test_dollar_symbol_literal_keeps_its_ticker(symbol):
    from photontest.realtest_normalize import normalize_realtest_syntax

    assert f'rt_symbol_literal("{symbol}")' in normalize_realtest_syntax(f"Extern(${symbol}, C)")


def test_bare_words_are_still_rewritten_beside_a_dollar_symbol():
    from photontest.realtest_normalize import normalize_realtest_syntax

    text = normalize_realtest_syntax("Extern($R, C) > R and Month = 1")
    assert 'rt_symbol_literal("R")' in text and "(H - L)" in text and "DateMonth" in text


# --- D10: a run with no trades ------------------------------------------------------------------

def test_no_trade_testlist_row_matches_native(tmp_path):
    _bars(tmp_path / "bars.csv", days=20)
    script = tmp_path / "main.rts"
    script.write_text(_settings() + STRATEGY.replace("BarNum = 1", "0"))
    row = run_rts(script, engine_options={"core": "python", "bar_core": "off"}).tables["testlist"].iloc[0]
    # Native control tt_rules/a: ROR 0.00%, Periods one more than the dates.
    assert row["ROR"] == 0.0
    assert row["Periods"] == 21


# --- D11: one spelling per CSV symbol -----------------------------------------------------------

@pytest.mark.parametrize("keys,spelling", [(("DataPath", "CSVFile"), "aapl"), (("CSVFile", "DataPath"), "AAPL")])
def test_datapath_stem_and_csvfile_symbol_are_one_instrument(tmp_path, keys, spelling):
    # Native c1, c2: one instrument, spelled by the first declared source.
    from photontest.realtest_execution import load_ohlcv_csv

    folder = tmp_path / "bars"
    folder.mkdir()
    pd.DataFrame({"Date": ["2024-01-02"], "Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5],
                  "Volume": [10]}).to_csv(folder / "aapl.csv", index=False)
    combined = _dated_csv(tmp_path / "all.csv", ["2024-01-03"])
    text = combined.read_text().replace("AAA", "AAPL")
    combined.write_text(text)
    sources = {"DataPath": [str(folder)], "CSVFile": str(combined)}
    frame = load_ohlcv_csv(combined, recipe={key: sources[key] for key in keys})
    assert sorted(set(frame.index.get_level_values("symbol"))) == [spelling]
    assert len(frame) == 2
