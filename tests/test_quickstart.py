"""`photontest quickstart`: the first-run book, its data checks, the report and the CLI, offline (no network)."""
import importlib.util
import json
import re

import numpy as np
import pandas as pd
import pytest

from photontest import quickstart as demo
from photontest.quickstart import data as demo_data
from photontest.quickstart.data import SYMBOLS, QuickstartDataError, clean_download

needs_rust = pytest.mark.skipif(importlib.util.find_spec("photon_rust_core") is None, reason="needs the Rust core")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PHOTONDESK_SCRIPTS_DIR", raising=False)
    return tmp_path


def _yahoo_frame(sessions, *, broken=None):
    """A frame shaped like yfinance.download(group_by="ticker", auto_adjust=False)."""
    columns = pd.MultiIndex.from_product([SYMBOLS, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]])
    values = np.tile([10.0, 11.0, 9.0, 10.0, 9.5, 1000.0], (len(sessions), len(SYMBOLS)))
    frame = pd.DataFrame(values, index=sessions, columns=columns)
    for symbol, date, field in broken or []:
        frame.loc[date, (symbol, field)] = np.nan
    return frame


def test_clean_download_adjusts_prices_and_drops_an_unfinished_last_day():
    sessions = pd.bdate_range("2020-01-01", periods=320)
    raw = _yahoo_frame(sessions, broken=[("SPY", sessions[-1], "Close"), ("SPY", sessions[-1], "Adj Close")])
    panel = clean_download(raw, sessions)
    assert panel.index.names == ["date", "symbol"]
    assert panel.index.get_level_values("date").max() == sessions[-2]  # Yahoo's empty newest close is left out
    assert sorted(panel.index.get_level_values("symbol").unique()) == sorted(SYMBOLS)
    row = panel.loc[(sessions[0], "SPY")]
    assert row["C"] == pytest.approx(9.5) and row["O"] == pytest.approx(9.5) and row["V"] == 1000.0


@pytest.mark.parametrize("problem", ["gap", "missing_symbol", "too_old"])
def test_clean_download_refuses_bad_history(problem):
    sessions = pd.bdate_range("2020-01-01", periods=320)
    raw = _yahoo_frame(sessions, broken=[("QQQ", day, "Close") for day in sessions[100:104]] if problem == "gap" else None)
    if problem == "missing_symbol":
        raw = raw.drop(columns="SHY", level=0)
    if problem == "too_old":
        raw = raw.iloc[:-10]  # the newest ten sessions are missing for every fund
    with pytest.raises(QuickstartDataError):
        clean_download(raw, sessions)


def test_clean_download_leaves_out_a_day_yahoo_has_lost(tmp_path):
    # 22 December 2026: Yahoo's daily list had no bar of that day for any fund, and the first run stopped.
    sessions = pd.bdate_range("2020-01-01", periods=320)
    lost, half = sessions[-2], sessions[50]
    raw = _yahoo_frame(sessions, broken=[("GLD", half, "Close")]).drop(index=lost)
    panel = clean_download(raw, sessions)
    dates = panel.index.get_level_values("date").unique()
    assert set(sessions) - set(dates) == {lost, half} and len(panel) == len(dates) * len(SYMBOLS)
    demo_data.save_parquet(panel, tmp_path / "prices.parquet")
    saved = pd.read_parquet(tmp_path / "prices.parquet")  # a later run reads the saved prices and says it too
    for frame in (panel, saved):
        assert demo_data.lost_days_note(frame) == ("Yahoo Finance has no complete prices for 2020-03-11 and 2021-03-22, "
                                                   "so these days are left out")
    assert demo_data.lost_days_note(clean_download(_yahoo_frame(sessions), sessions)) == ""


def test_download_without_yfinance_says_how_to_install(home, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_yfinance(name, *args, **kwargs):
        if name == "yfinance":
            raise ImportError("No module named 'yfinance'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_yfinance)
    with pytest.raises(QuickstartDataError, match=r"photontest\[data\]") as info:
        demo_data.download(home / "prices.parquet")
    assert info.value.retry is False


def test_a_failed_download_prints_the_offline_command(home, monkeypatch, capsys):
    def fail(path, **_):
        raise QuickstartDataError("YFRateLimitError: Too Many Requests")

    monkeypatch.setattr(demo_data, "download", fail)
    assert demo.main(["--no-open"]) == 1
    err = capsys.readouterr().err
    assert "Too Many Requests" in err and "photontest quickstart --offline" in err
    assert demo.main(["--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


@needs_rust
def test_offline_demo_runs_the_book_and_writes_a_labelled_report(home, capsys):
    assert demo.main(["--offline", "--no-open"]) == 0
    out = capsys.readouterr().out
    assert "MADE-UP PRICES" in out and "fake SPY" in out and "Past results" not in out
    folder = home / "PhotonTest" / "reports" / "classic_etf_portfolio_made_up"
    page = (folder / "report.html").read_text()
    for text in ("MADE-UP PRICES", "SPY (made-up)", "Classic ETF Portfolio", "Year by year", "Costs: 3 bp a side",
                 "One session later", "<svg"):
        assert text in page
    for text in ("How we picked this book", "trailed SPY", "Yahoo"):
        assert text not in page  # nothing on the page reads as if the prices were real
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["made_up"] is True and summary["core_path"] == "rust"
    assert summary["book"]["trades"] > 100
    assert [w["label"] for w in summary["windows"]] == ["Full history", "From June 2008", "2018 onward"]
    # The real report folder and the real price file stay untouched; the user's copy is the packaged script.
    assert not (home / "PhotonTest" / "reports" / "classic_etf_portfolio").exists()
    scripts = home / "PhotonTest" / "scripts"
    assert not (scripts / demo.DATA_FILE).exists()
    assert (scripts / demo.SCRIPT_NAME).read_text() == demo.SCRIPT.read_text()


@needs_rust
def test_real_price_report_and_json_for_agents(home, capsys):
    """The real-price path, with generated bars standing in for the download (no network in tests)."""
    prices = home / "PhotonTest" / "scripts" / demo.DATA_FILE
    prices.parent.mkdir(parents=True)
    demo_data.made_up_panel().to_parquet(prices)
    assert demo.main(["--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "ok" and summary["made_up"] is False and summary["data"]["downloaded_now"] is False
    assert not any("<" in line for line in summary["rules"] + summary["next_steps"])  # plain text for agents
    assert set(summary["months_held"]) == set(SYMBOLS) and "returns" in summary["units"]
    page = (home / "PhotonTest" / "reports" / "classic_etf_portfolio" / "report.html").read_text()
    for text in ("How we picked this book", "Yahoo Finance", "From June 2008"):
        assert text in page
    assert "MADE-UP" not in page


@needs_rust
def test_leverage_1_writes_its_own_report_and_both_settings_agree(home, capsys):
    """An article quotes the book at Leverage 1, the script runs at 1.5: each report shows both, with the same numbers."""
    assert demo.main(["--offline", "--no-open"]) == 0
    assert "at Leverage 1.5" in (out := capsys.readouterr().out) and "At Leverage 1 instead of 1.5" in out
    assert demo.main(["--offline", "--no-open", "--leverage", "1"]) == 0
    assert "At Leverage 1.5 instead of 1" in capsys.readouterr().out
    reports = home / "PhotonTest" / "reports"
    own, plain = (json.loads((reports / name / "summary.json").read_text())
                  for name in ("classic_etf_portfolio_made_up", "classic_etf_portfolio_1x_made_up"))
    assert (own["leverage"]["setting"], plain["leverage"]["setting"]) == (1.5, 1)
    for run, twin in ((own, plain), (plain, own)):
        assert run["other_leverage"]["leverage"] == twin["leverage"]["setting"]
        for key in ("annual_return", "max_drawdown", "sharpe"):
            assert run["other_leverage"][key] == pytest.approx(twin["book"][key])
    assert plain["leverage"]["gross_max"] < own["leverage"]["gross_max"]
    assert "105% at most" in plain["rules"][0] and "1.5 times as big" in own["rules"][0]


@needs_rust
def test_the_book_in_python_and_its_script_write_the_same_report(home, monkeypatch, capsys):
    """Table by table. The script keeps the rotation's empty slots in a strategy of its own, Reserve, and counts the year from the
    first trade day, which ``realtest_compounded`` asks for in Python. Both round their shares, so one share in a trade can differ.
    The made-up prices grow by a session a day; here they end on a fixed one, because on 2026-12-24 that one share moved the rounded
    total on the page by 1."""
    import photontest as pt
    from examples.quickstart import classic_etf_portfolio as classic
    from photontest.cli import main

    panel, runs = demo_data.made_up_panel().loc[:"2026-12-23"], []

    def run(strategies, *args, **options):
        for strategy in strategies:
            strategy.realtest_compounded = True
        runs.append(pt.run_backtest(strategies, *args, **options))
        return runs[-1]

    monkeypatch.setattr(classic, "run_backtest", run)
    classic.run(panel)
    (home / demo.DATA_FILE).parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(home / demo.DATA_FILE)
    (script := home / demo.SCRIPT_NAME).write_text(demo.on_saved_prices(demo.SCRIPT.read_text()))
    assert main(["-test", str(script), "--core", "rust_only", "--output", str(home / "script")]) == 0
    capsys.readouterr()
    report = pt.write_report(runs[0], home / "python", title=script.stem, data=panel)

    names = ["equity.csv", "report.html", "strategy_equity.csv", "summary.csv", "trades.csv"]
    assert [sorted(path.name for path in (home / side).iterdir()) for side in ("script", "python")] == [names, names]
    (theirs, ours) = ({name: pd.read_csv(home / side / name) for name in names if name.endswith("csv")} for side in ("script", "python"))
    for side in (ours, theirs):
        side["trades.csv"] = side["trades.csv"].replace({"strategy": {"Reserve": "Rotation"}}).sort_values(
            ["entry_time", "strategy", "symbol"], ignore_index=True)
        curves = side["strategy_equity.csv"].set_index("time")  # each strategy's curve starts at an equal part of the money
        curves = (curves - curves.iloc[0]).rename(columns={"Reserve": "Rotation"})
        side["strategy_equity.csv"] = curves.T.groupby(level=0, sort=False).sum().T
        side["summary.csv"] = side["summary.csv"].set_index("result").drop(index=["Rotation", "Reserve"], errors="ignore").drop(columns="final_equity")
    within = {**dict.fromkeys(("drawdown_pct", "growth", "annual_return_pct", "max_drawdown_pct", "sharpe", "sortino"), 0.001),
              "entry_price": 1e-9, "exit_price": 1e-9, "quantity": 1, "commission": 0.02, "slippage_cost": 0.01}  # else dollars
    for name, table in ours.items():
        assert list(table) == list(theirs[name])
        for column in table:
            pd.testing.assert_series_equal(table[column], theirs[name][column], rtol=0, atol=within.get(column, 1.5), check_dtype=False)
    tiles = [re.findall(r'class="value">([^<]+)<', (home / side / "report.html").read_text()) for side in ("script", "python")]
    assert tiles[0] == tiles[1] and len(tiles[0]) == 4 and report["report"] == str(home / "python" / "report.html")


def test_months_held_counts_every_month_between_purchase_and_sale():
    dates = pd.bdate_range("2024-01-01", "2024-04-30")
    first = {month: int(dates.searchsorted(pd.Timestamp(2024, month, 1))) for month in (1, 2, 3, 4)}
    trades = [{"symbol": "SPY", "entry_date": first[1], "exit_date": first[4]},  # sold on April's first day
              {"symbol": "TLT", "entry_date": first[2], "exit_date": first[3]}]
    held = demo._holdings(trades, dates)
    assert held["SPY"] == 1.0 and held["TLT"] == pytest.approx(1 / 3)


@needs_rust
def test_rebalances_on_the_last_nyse_session_even_before_a_holiday(home):
    """May 31, 2010 was Memorial Day: May 28 is that month's last session, so June 1 is a rebalance."""
    panel = demo_data.made_up_panel()
    path = home / "prices.parquet"
    panel.to_parquet(path)
    from photontest.realtest_execution import run_rts

    result = run_rts(demo.SCRIPT, source_text=demo.on_saved_prices(demo.SCRIPT.read_text()), file_bindings={demo.DATA_FILE: str(path)},
                     engine_options={"core": "rust_only"})
    assert result.core_path == "rust"
    rotation = next(row for row in result.results if row.get("strategy_name") == "Rotation")
    sessions = pd.DatetimeIndex(rotation["bar_dates"])
    entries = {sessions[int(t["entry_date"])] for t in rotation["trades"]}
    month_ends = sessions[np.r_[sessions.to_period("M")[1:] != sessions.to_period("M")[:-1], False]]
    expected = {sessions[sessions.get_loc(d) + 1] for d in month_ends if sessions.get_loc(d) >= 252}
    assert pd.Timestamp("2010-06-01") in expected
    assert entries == expected


@needs_rust
def test_the_script_on_yahoos_prices_and_on_the_saved_ones_is_one_test(home, monkeypatch):
    """The user's copy reads Yahoo's prices, the command its own file: on the same prices every trade and every day are the same."""
    import photontest as pt
    import photontest.data
    from photontest.realtest_execution import run_rts

    panel = demo_data.made_up_panel()
    panel.to_parquet(path := home / "prices.parquet")
    asked = []
    monkeypatch.setattr(photontest.data, "load_saved_yahoo", lambda symbols, *args, **kwargs: asked.append(sorted(symbols)) or panel)
    text = demo.SCRIPT.read_text()
    runs = [run_rts(demo.SCRIPT, engine_options={"core": "rust_only"}),
            run_rts(demo.SCRIPT, source_text=demo.on_saved_prices(text), file_bindings={demo.DATA_FILE: str(path)}, engine_options={"core": "rust_only"})]
    assert asked and asked[0] == sorted(SYMBOLS) and "DataSource" not in demo.on_saved_prices(text)
    trades = [pt.trades_frame(run.results) for run in runs]
    assert len(trades[0]) > 100
    pd.testing.assert_frame_equal(*trades)
    first, second = (demo._account(run.results)["equity_curve"] for run in runs)
    assert first == second


@needs_rust
def test_the_user_copy_is_never_replaced(home):
    copy = demo.install_user_copy()
    copy.write_text("// mine\n")
    assert demo.install_user_copy().read_text() == "// mine\n"


def test_cli_lists_quickstart(capsys):
    from photontest import cli

    assert cli.main([]) == 0
    assert "quickstart" in capsys.readouterr().out
    for name in ("quickstart", "demo"):  # "demo": the older name still works
        with pytest.raises(SystemExit) as stop:
            cli.main([name, "--help"])
        assert stop.value.code == 0
        assert "Yahoo Finance" in capsys.readouterr().out


def test_no_prices_at_all_reads_as_a_connection_problem():
    sessions = pd.bdate_range("2020-01-01", periods=320)
    raw = _yahoo_frame(sessions) * np.nan  # what yfinance returns when it cannot reach Yahoo
    with pytest.raises(QuickstartDataError, match="no internet connection"):
        clean_download(raw, sessions)


@pytest.mark.parametrize("platform, env, expected", [
    ("linux", {}, False),
    ("linux", {"DISPLAY": ":0"}, True),
    ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, True),
    ("win32", {}, True),  # Windows and macOS have a desktop without DISPLAY
    ("darwin", {}, True),
    ("darwin", {"SSH_CONNECTION": "10.0.0.2 50000 10.0.0.1 22"}, False),
    ("win32", {"SSH_TTY": "/dev/pts/0"}, False),
])
def test_report_opens_where_there_is_a_screen(monkeypatch, platform, env, expected):
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(demo.sys, "platform", platform)
    assert demo._has_screen() is expected


def test_partial_year_labels_name_the_dates():
    # Runs on Windows in platforms.yml: a Unix-only date format ("%-d") once stopped the sample there.
    index = pd.bdate_range("2024-03-01", "2025-06-13")
    values = pd.Series(np.linspace(100.0, 120.0, len(index)), index=index)
    labels = [row["label"] for row in demo._years({"book": values})]
    assert labels == ["2024 (from Mar 4)", "2025 (to Jun 13)"]
