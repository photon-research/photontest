"""`-optimize`: which parameters vary, the line it prints first, its table and trials.csv; `-test` writes report.html."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from photontest.cli import main
from photontest.cli_results import optimize_lines
from photontest.realtest_execution import run_rts

pytest.importorskip("photon_rust_core")
RUST = {"core": "rust_only"}
SCRIPT = """Settings:
    AccountSize: 100000
Parameters:
    {parameters}
Data:
    Fast: MA(C, Len)
Strategy: Dip
    Side: Long
    EntrySetup: C < Fast * Level
    ExitRule: C > Fast
    Quantity: 30
    QtyType: Percent
    MaxPositions: 3
"""
LISTS = "Len: 5, 10, 15\n    Level: 0.99, 0.98, 0.97"


@pytest.fixture(scope="module")
def bars(tmp_path_factory):
    dates = pd.bdate_range("2018-01-02", "2019-12-31", name="date")
    rng = np.random.default_rng(3)
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC")):
        close = 50 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close * 1.01, "L": close * 0.99,
                                    "C": close, "V": 1e6}))
    path = tmp_path_factory.mktemp("bars") / "bars.parquet"
    pd.concat(frames).set_index(["date", "symbol"]).sort_index().to_parquet(path)
    return str(path)


def _script(tmp_path, parameters=LISTS, extra=""):
    path = tmp_path / "dip.rts"
    path.write_text(SCRIPT.format(parameters=parameters) + extra, encoding="utf-8")
    return path


def _run(path, bars):
    said = []
    return run_rts(path, mode="optimize", data=bars, engine_options=RUST, announce=said.append), said


# --- which parameters vary, and the line said before the first test ------------------------------------------------

@pytest.mark.parametrize("parameters,line", [
    (LISTS, "9 tests: Len 3 values x Level 3 values"),
    ("Len: 5, 10, 15 {x}\n    Level: 0.99, 0.98, 0.97", "3 tests: Len 3 values"),
    ("Len: from 5 to 7 step 1 def 6\n    Level: 0.99", "3 tests: Len 3 values"),
])
def test_marks_decide_and_without_any_mark_every_list_varies(tmp_path, bars, parameters, line):
    result, said = _run(_script(tmp_path, parameters), bars)
    assert said == [line] and result.optimize["plan"] == line
    assert result.optimization.n_trials == len(result.tables["trials"]) == int(line.split()[0])


def test_a_mark_that_a_later_section_replaces_still_decides(tmp_path, bars):
    # The native control 99679f53944046b8a285fda7501270ff: the later, unmarked list runs at its default only.
    path = _script(tmp_path, "Len: 5, 10 {x}\n    Level: 0.99", "Parameters:\n    Len: 15, 20\n")
    result, said = _run(path, bars)
    assert said == ["1 test: the script's own values"]
    assert [trial.config["Len"] for trial in result.optimization.trials] == [15]
    assert optimize_lines(result.optimize)[0] == "1 test ran, so there is nothing to compare:"


def test_a_comment_about_the_mark_is_not_a_mark(tmp_path, bars):
    _, said = _run(_script(tmp_path, "Len: 5, 10 // add {x} to choose\n    Level: 0.99"), bars)
    assert said == ["2 tests: Len 2 values"]


def test_nothing_to_vary_is_refused_with_the_way_to_write_a_list(tmp_path, bars, capsys):
    path = _script(tmp_path, "Len: 5\n    Level: 0.99")
    assert main(["-optimize", str(path), "--data", bars, "--core", "rust_only"]) == 2
    captured = capsys.readouterr()
    assert captured.err == ('error: Nothing to optimize: every parameter has one value. List the values to try in the '
                            'Parameters section, for example "Len: 5, 10, 20"\n')
    assert captured.out == ""


def test_defaults_mode_runs_the_scripts_own_values_once(tmp_path, bars):
    result, said = _run(_script(tmp_path, extra="OptimizeSettings:\n    OptimizeMode: Defaults\n"), bars)
    assert said == ["1 test: the script's own values"] and result.optimization.n_trials == 1


@pytest.mark.parametrize("settings,line,tests", [
    ("OptimizeMode: Random\n    OptIterations: 4", "4 tests: random picks from Len 3 values x Level 3 values", 4),
    ("OptimizeMode: Sequential", "5 tests: one parameter at a time, Len 3 values x Level 3 values", 5),
    ("SkipTestIf: Len = 5", "6 tests: Len 3 values x Level 3 values (3 tests left out by SkipTestIf)", 6),
    ("OptBySymbol: True", "27 tests: Len 3 values x Level 3 values, for each of 3 symbols", 27),
    ("OptTimeUnit: Days\n    OptTestLength: 300", "18 tests: Len 3 values x Level 3 values, for each of 2 date windows", 18),
])
def test_the_line_counts_the_tests_that_really_run(tmp_path, bars, settings, line, tests):
    result, said = _run(_script(tmp_path, extra=f"OptimizeSettings:\n    {settings}\n"), bars)
    assert said == [line]
    assert result.optimization.n_trials == len(result.tables["trials"]) == tests


def test_a_wrong_optimize_mode_lists_the_words_that_work(tmp_path, bars):
    path = _script(tmp_path, extra="OptimizeSettings:\n    OptimizeMode: Grid\n")
    with pytest.raises(ValueError, match="'Grid' is unsupported. Use Combinatorial .*Random .*Sequential .*Defaults"):
        _run(path, bars)


# --- the table ------------------------------------------------------------------------------------------------------

def test_the_table_ranks_every_test_and_its_rows_are_what_a_test_prints(tmp_path, bars, capsys):
    path, out = _script(tmp_path), tmp_path / "out"
    assert main(["-optimize", str(path), "--data", bars, "--core", "rust_only", "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("9 tests: Len 3 values x Level 3 values\n-optimize status: completed")
    assert "9 tests, best NetProfit first:" in text and "* the script's own values" in text
    trials = pd.read_csv(out / "trials.csv")
    assert list(trials) == ["rank", "Len", "Level", "score", "net_profit", "annual_return_pct", "max_drawdown_pct",
                            "mar", "sharpe", "trades", "defaults"]
    assert trials["score"].is_monotonic_decreasing and trials["rank"].tolist() == list(range(1, 10))
    own = trials[trials["defaults"]]
    assert own[["Len", "Level"]].values.tolist() == [[5, 0.99]]
    row = trials.iloc[0]
    single = _script(tmp_path, f"Len: {int(row.Len)}\n    Level: {row.Level}")
    assert main(["-test", str(single), "--data", bars, "--core", "rust_only", "--json"]) == 0
    book = json.loads(capsys.readouterr().out)["book"]
    for name in ("net_profit", "annual_return_pct", "max_drawdown_pct", "sharpe", "trades"):
        assert row[name] == pytest.approx(book[name])


def test_json_has_the_same_rows_and_the_best_is_rank_one(tmp_path, bars, capsys):
    assert main(["-optimize", str(_script(tmp_path)), "--data", bars, "--core", "rust_only", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)   # one JSON document: the plan is inside, not printed before it
    top = payload["optimize"]["top"]
    assert payload["optimize"]["plan"].startswith("9 tests") and payload["optimize"]["score_column"] == "NetProfit"
    assert len(top) == payload["trials"] == 9 and payload["result_files"] == {}
    assert {name: top[0][name] for name in ("Len", "Level")} == payload["best"]
    assert top[0]["score"] == payload["score"]


def test_the_scripts_own_values_are_shown_below_a_long_table(tmp_path, bars):
    lists = "Len: from 4 to 18 step 1 def {}\n    Level: 0.99"
    ranked = _run(_script(tmp_path, lists.format(4)), bars)[0].tables["trials"]
    last = int(ranked.iloc[-1]["Len"])
    report = _run(_script(tmp_path, lists.format(last)), bars)[0].optimize
    assert [row["rank"] for row in report["top"]] == [*range(1, 11), 15]
    assert report["top"][-1]["Len"] == last and report["top"][-1]["defaults"]
    lines = optimize_lines(report)
    assert lines[0] == "10 of 15 tests, best NetProfit first:" and lines[-2].split()[0] == "15*"


def test_the_scripts_own_sort_and_keep_settings_are_respected(tmp_path, bars):
    kept = _run(_script(tmp_path, extra="OptimizeSettings:\n    OptSortResults: True\n    OptKeepBest: 2\n"), bars)[0]
    assert len(kept.tables["trials"]) == 9 and kept.tables["trials"]["listed"].notna().sum() == 2
    assert [row["rank"] for row in kept.optimize["top"] if not row["defaults"]][:2] == [1, 2]
    unsorted = _run(_script(tmp_path, extra="OptimizeSettings:\n    OptSortResults: False\n"), bars)[0]
    assert optimize_lines(unsorted.optimize)[0] == "9 tests, in the script's own order:"
    assert ([row["Len"] for row in unsorted.optimize["top"]] == unsorted.tables["testlist"]["Len"].tolist())


def test_a_results_formula_as_score_has_its_own_column(tmp_path, bars):
    extra = "Results:\n    Quality: S.Exits * 2\nOptimizeSettings:\n    OptScoreCol: Quality\n"
    result = _run(_script(tmp_path, extra=extra), bars)[0]
    lines = optimize_lines(result.optimize)
    assert "best Quality first" in lines[0] and "Quality" in lines[1]
    assert list(result.tables["testlist"]) == ["Test", "Name", "Dates", "Quality", "Len", "Level"]
    assert result.tables["trials"]["net_profit"].notna().all()


def test_the_score_shows_when_the_script_defines_a_name_of_the_table_itself(tmp_path, bars):
    extra = "Results:\n    NetProfit: S.NetDlr - 100000 * Len\n"
    report = _run(_script(tmp_path, extra=extra), bars)[0].optimize
    heads, first = (line.split() for line in optimize_lines(report)[1:3])
    assert heads[:5] == ["rank", "Len", "Level", "NetProfit", "net"]
    assert float(first[3].replace(",", "")) == pytest.approx(report["top"][0]["score"]) != report["top"][0]["net_profit"]
    assert "NetProfit" not in optimize_lines(_run(_script(tmp_path), bars)[0].optimize)[1]


# --- result files never replace what the run read -------------------------------------------------------------------

def _csv_bars(path, bars):
    frame = pd.read_parquet(bars).reset_index()
    frame.assign(date=frame["date"].dt.strftime("%m/%d/%Y")).to_csv(path, index=False)
    return path


IMPORT = """Import:
    DataSource: CSV
    CSVFile: {name}
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full
"""


@pytest.mark.parametrize("mode,name,how", [
    ("-optimize", "trials.csv", "import"), ("-optimize", "trials.csv", "bind"),
    ("-test", "trades.csv", "import"), ("-test", "summary.csv", "bind"),
])
def test_a_price_file_in_the_output_folder_is_kept(tmp_path, bars, mode, name, how):
    prices, other = _csv_bars(tmp_path / name, bars), tmp_path / f"photontest_{name}"
    path, bind = _script(tmp_path), []
    if how == "bind":
        bind = ["--bind", f"gone.csv={prices}"]
        other.write_text("an input\n", encoding="utf-8")  # the script names the alternate name too
        path.write_text(f'{path.read_text()}// levels: "{other.name}"\n', encoding="utf-8")
    path.write_text(IMPORT.format(name=name if how == "import" else "gone.csv") + path.read_text(), encoding="utf-8")
    before = {file: file.read_bytes() for file in (path, prices, other) if file.exists()}
    for _ in range(2):  # a second run finds the first one's files
        assert main([mode, str(path), "--core", "rust_only", "--output", str(tmp_path), *bind]) == 0
    assert {file: file.read_bytes() for file in before} == before
    written = sorted(file.name for file in tmp_path.glob(f"photontest*{name}") if file not in before)
    assert written == [f"photontest_{name}" if how == "import" else f"photontest2_{name}"]


def test_files_named_inside_an_include_or_a_formula_are_inputs(tmp_path):
    from photontest.cli_results import input_files

    for file in ("trades.csv", "equity.csv", "summary.csv"):
        (tmp_path / file).write_text("x\n", encoding="utf-8")
    (tmp_path / "part.rts").write_text('Data:\n    W: Weights("trades.csv")\n    DataValueFile: equity.csv\n', "utf-8")
    script = tmp_path / "main.rts"
    script.write_text("Include: part.rts\nInclude: main.rts\nNotes: summary\n", encoding="utf-8")
    names = {file.name for file in input_files(script, "AAA,BBB", {})}
    assert names == {"main.rts", "part.rts", "trades.csv", "equity.csv"}
    assert (tmp_path / "summary.csv") in input_files(script, str(tmp_path), {})  # a folder of prices


# --- the report page ------------------------------------------------------------------------------------------------

def test_a_test_writes_one_self_contained_page_with_the_numbers_it_prints(tmp_path, bars, capsys):
    path, out = _script(tmp_path), tmp_path / "out"
    assert main(["-test", str(path), "--data", bars, "--core", "rust_only", "--output", str(out)]) == 0
    text, page = capsys.readouterr().out, (out / "report.html").read_text(encoding="utf-8")
    assert f"report: {out / 'report.html'}" in text and len(page) < 300_000
    assert "http" not in page and "<script" not in page and "prefers-color-scheme: light" in page
    for label in ("annual return: ", "max drawdown: "):
        assert f">{re.search(label + r'(\S+%)', text)[1]}<" in page
    for heading in ("Account value", "Drops from the last high", "Year by year", "10 best trades", "10 worst trades"):
        assert f"<h2>{heading}</h2>" in page
    assert "from the close of the first trade day" in page
    for year in ("2018", "2019"):
        shown = re.search(rf"^{year} +(\S+) +(\S+)$", text, re.M)
        assert f">{shown[1]}%<" in page and f">{shown[2]}%<" in page


def test_a_test_without_trades_still_gets_its_page(tmp_path, bars):
    path, out = _script(tmp_path, "Len: 5\n    Level: 0.1"), tmp_path / "out"
    assert main(["-test", str(path), "--data", bars, "--core", "rust_only", "--output", str(out)]) == 0
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "This run made no trade." in page and "<svg" not in page and "Annual return" not in page


def test_an_account_that_never_falls_draws_inside_its_chart():
    from photontest.quickstart.report import _line_chart

    chart = _line_chart([("Account", pd.Series(0.0, index=pd.bdate_range("2024-01-01", periods=9)), "red")], log=False, height=190, percent=True)
    assert "nan" not in chart and not re.search(r'y[12]="-', chart)


def test_the_years_multiply_to_the_whole_return(tmp_path, bars, capsys):
    assert main(["-test", str(_script(tmp_path)), "--data", bars, "--core", "rust_only", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    growth = 1 + report["book"]["net_profit"] / 100_000
    for rows in (report["years"], report["months"]):
        assert np.prod([1 + row["return_pct"] / 100 for row in rows]) == pytest.approx(growth)
    assert max(row["max_drawdown_pct"] for row in report["years"]) == pytest.approx(report["book"]["max_drawdown_pct"])


def test_the_output_says_when_percentages_are_of_an_allocation(tmp_path, bars, capsys):
    """Half the account makes half the dollars and the same percentages, so the reader must see what they are of."""
    note, shown = "of its allocation", {}
    for name, allocation in (("whole", ""), ("half", "    Allocation: S.Equity / 2\n")):
        out = tmp_path / name
        path = _script(tmp_path, "Len: 5, 10\n    Level: 0.99", allocation)
        assert main(["-optimize", str(path), "--data", bars, "--core", "rust_only", "--output", str(out)]) == 0
        table = capsys.readouterr().out
        assert main(["-test", str(path), "--data", bars, "--core", "rust_only", "--output", str(out)]) == 0
        test, page = capsys.readouterr().out, (out / "report.html").read_text(encoding="utf-8")
        shown[name] = float(re.search(r"annual return: (\S+)%", test)[1]), float(re.search(r"net profit: (\S+)", test)[1].replace(",", ""))
        lines = [line for line in test.splitlines() if note in line]
        if not allocation:
            assert not lines and note not in table + page
            continue
        assert [line.split()[0] for line in lines] == ["annual", "max", "year"]
        assert f"\npercentages are {note}\n" in table
        assert page.count(note) == 3  # the two tiles and the yearly table
        assert pd.read_csv(out / "summary.csv")["percentages"].tolist() == [note] and "percentages" not in pd.read_csv(out / "trials.csv")
    assert shown["half"][0] == pytest.approx(shown["whole"][0], rel=0.1)
    assert shown["half"][1] == pytest.approx(shown["whole"][1] / 2, rel=0.1)


def test_each_strategy_line_says_when_its_percentages_are_of_an_allocation(tmp_path, bars, capsys):
    path, out = _script(tmp_path, "Len: 5\n    Level: 0.99", "    Allocation: S.Equity / 2\n"), tmp_path / "out"
    text = path.read_text(encoding="utf-8")
    other = text[text.index("Strategy: Dip"):].replace("Dip", "Whole").replace("    Allocation: S.Equity / 2\n", "")
    path.write_text(text + other, encoding="utf-8")
    assert main(["-test", str(path), "--data", bars, "--core", "rust_only", "--output", str(out)]) == 0
    said = [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.endswith("of its allocation")]
    assert said == ["Dip"]
    assert (out / "report.html").read_text(encoding="utf-8").count("% of its allocation<") == 2


def test_agents_get_the_same_ranked_table(tmp_path, bars):
    from photontest_mcp.server import PhotonTestMCPServer

    folder = tmp_path / "scripts"
    folder.mkdir()
    server = PhotonTestMCPServer(permissions="write_safe", data_roots=[folder, bars.rsplit("/", 1)[0]])
    resp = server.handle_tool_call("run_rts_script", {
        "path": str(_script(folder)), "mode": "optimize", "data": bars, "engine_options": RUST})
    assert resp["success"], resp
    table = resp["result"]["optimize"]
    assert table["plan"] == "9 tests: Len 3 values x Level 3 values" and table["tests"] == resp["result"]["trials"] == 9
    assert [row["rank"] for row in table["top"]] == list(range(1, 10))


@pytest.mark.parametrize("mode", ["test", "optimize"])
def test_an_export_never_replaces_a_file_the_script_reads(tmp_path, bars, mode):
    """IncludeList and SaveTradesAs with one name: the list was overwritten. Another run may replace its own export."""
    (tmp_path / "universe.csv").write_text("Symbol\nAAA\nBBB\n", encoding="utf-8")
    _csv_bars(tmp_path / "bars.csv", bars)
    text = (IMPORT.format(name="bars.csv") + "    IncludeList: universe.csv\n"
            + SCRIPT.format(parameters="Len: 5, 10\n    Level: 0.99"))
    path = tmp_path / "dip.rts"
    path.write_text(text.replace("    AccountSize", "    SaveTradesAs: universe.csv\n    AccountSize"), encoding="utf-8")
    with pytest.raises(ValueError, match="universe.csv is there already"):
        run_rts(path, mode=mode, engine_options=RUST)
    (tmp_path / "more.rts").write_text("Library:\n    Unused: 1\n", encoding="utf-8")
    path.write_text(path.read_text().replace("SaveTradesAs: universe.csv", "SaveTradesAs: more.rts") + "\nInclude: more.rts\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="more.rts is there already"):
        run_rts(path, mode=mode, engine_options=RUST)
    assert (tmp_path / "universe.csv").read_text(encoding="utf-8") == "Symbol\nAAA\nBBB\n"
    if mode == "test":
        path.write_text(text.replace("    AccountSize", '    SaveTradesAs: "mine.csv"\n    AccountSize'), encoding="utf-8")
        for _ in range(2):
            assert run_rts(path, engine_options=RUST).artifact_paths["SaveTradesAs"].is_file()
    else:  # one file per test: the numbered names count, not the plain one
        path.write_text(text.replace("    AccountSize", "    OptMultiSaveAs: True\n    SaveTradesAs: universe.csv\n    AccountSize"),
                        encoding="utf-8")
        assert {file.name for file in run_rts(path, mode=mode, engine_options=RUST).artifact_paths.values()} == {
            "universe_0001.csv", "universe_0002.csv"}
        (tmp_path / "universe_0002.csv").write_text("Symbol\nAAA\nBBB\n", encoding="utf-8")
        path.write_text(path.read_text().replace("IncludeList: universe.csv", "IncludeList: universe_0002.csv"), encoding="utf-8")
        with pytest.raises(ValueError, match="universe_0002.csv is there already"):
            run_rts(path, mode=mode, engine_options=RUST)


def test_the_report_page_compares_with_spy_when_the_data_hold_it(tmp_path, bars):
    frame = pd.read_parquet(bars)
    frame.rename(index={"CCC": "SPY"}, level="symbol").to_parquet(tmp_path / "with_spy.parquet")
    for data, shown in ((bars, False), (str(tmp_path / "with_spy.parquet"), True)):
        out = tmp_path / f"out{shown}"
        assert main(["-test", str(_script(tmp_path)), "--data", data, "--core", "rust_only", "--output", str(out)]) == 0
        assert ("SPY, bought and held" in (out / "report.html").read_text(encoding="utf-8")) is shown


def test_the_command_says_its_version(capsys):
    import photontest

    assert main(["--version"]) == 0 and capsys.readouterr().out == f"photontest {photontest.__version__}\n"


def test_a_size_above_the_account_is_named_as_the_script_writes_it(tmp_path, bars):
    path = _script(tmp_path)
    path.write_text(path.read_text().replace("Quantity: 30", "Quantity: 150"), encoding="utf-8")
    with pytest.raises(ValueError, match=r"it is 1.5 \(Quantity: 150 in a script\)"):
        run_rts(path, data=bars, engine_options=RUST)
