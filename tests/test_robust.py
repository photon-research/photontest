"""photontest robust: questions about one result, on cases planted so that the answer is known."""
import html
import json

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.cli import main
from photontest.cli_results import build_report
from photontest.realtest_execution import run_rts
from photontest.research.trial_registry import default_registry_path

RUST = {"core": "rust_only"}
TREND = """Settings:
    StartDate: Earliest
    EndDate: Latest
Data:
    Slow: MA(C, 20)
Strategy: Trend
    Side: Long
    Quantity: 50
    QtyType: Percent
    Compounded: True
    EntrySetup: C > Slow and C > MA(C, 5)
    ExitRule: C < Slow
%s"""


def bars(path, closes, opens=None):
    """One file of daily bars: ``closes`` maps a symbol to its closes."""
    dates = pd.bdate_range("2020-01-01", periods=len(next(iter(closes.values()))))
    lines = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for symbol, series in closes.items():
        previous = np.r_[series[0], series[:-1]]
        for date, o, c in zip(dates, previous if opens is None else opens, series):
            lines.append(f"{date.date()},{symbol},{o:.4f},{max(o, c) * 1.002:.4f},{min(o, c) * 0.998:.4f},{c:.4f},1000000")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture
def case(tmp_path):
    rng = np.random.default_rng(3)
    spy = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, 500))
    aaa = 50 * np.cumprod(1 + np.r_[0, np.diff(spy) / spy[:-1]] * 0.5 + rng.normal(0.0006, 0.008, 500))
    script = tmp_path / "trend.rts"
    script.write_text(TREND % "    Slippage: 0.0005 * FillPrice\n    Commission: 1\n")
    return script, bars(tmp_path / "bars.csv", {"AAA": aaa, "SPY": spy})


def ask(script, data, **kwargs):
    return pt.robust(script, data=data, engine_options=RUST, workers=1, copies=kwargs.pop("copies", 4), **kwargs)


def answers(result):
    return {answer["id"]: answer for answer in result["answers"]}


def test_the_answers_read_the_run_test_shows(case):
    script, data = case
    plain = build_report(run_rts(script, data=data, engine_options=RUST).results)["book"]
    result = ask(script, data)
    assert [answer["id"] for answer in result["answers"]] == ["settings", "past", "best_trades", "resamples", "costs", "market", "money", "timing"]
    assert {key: result["book"][key] for key in plain} == plain  # 1x is the plain run, to the last digit
    assert answers(result)["costs"]["numbers"]["steps"][0]["net_profit"] == plain["net_profit"]
    text = json.dumps(result).casefold()
    for word in ("trust", '"yes', '"no"', "is robust", "grade"):
        assert word not in text


def test_every_execution_cost_rises_and_what_stays_is_named(case):
    steps = answers(ask(*case))["costs"]["numbers"]["steps"]
    assert [step["step"] for step in steps] == ["1x", "2x", "3x", "5x"]
    paid = [step["costs_paid"] for step in steps]
    assert paid[1] == pytest.approx(2 * paid[0], rel=0.1) and paid[3] == pytest.approx(5 * paid[0], rel=0.2)
    profits = [step["net_profit"] for step in steps]
    assert profits == sorted(profits, reverse=True)
    assert "dividends" in " ".join(answers(ask(*case))["costs"]["notes"])


@pytest.mark.parametrize("cost", ["OpenSlip: 0.001 * FillPrice", "Commission: 0.01 * Shares", "Commission: 5"])
def test_one_route_of_cost_alone_is_scaled_too(case, cost):
    script, data = case
    script.write_text(TREND % f"    {cost}\n")
    steps = answers(ask(script, data))["costs"]["numbers"]["steps"]
    assert steps[0]["costs_paid"] > 0 and steps[1]["costs_paid"] == pytest.approx(2 * steps[0]["costs_paid"], rel=0.1)


def test_a_template_in_an_include_is_scaled_and_varied(case):
    script, data = case
    script.with_name("parts.rts").write_text("Template: Base\n    Side: Long\n    QtyType: Percent\n    StopSlip: 0\n"
                                             "    Slippage: 0.001 * FillPrice\nData:\n    Slow: MA(C, 20)\n")
    script.write_text("Settings:\n    StartDate: Earliest\n    EndDate: Latest\nInclude: parts.rts\nStrategy: Trend\n    Using: Base\n"
                      "    Quantity: 50\n    EntrySetup: C > Slow\n    ExitRule: C < Slow\n")
    found = answers(ask(script, data))
    steps = found["costs"]["numbers"]["steps"]
    assert steps[1]["costs_paid"] == pytest.approx(2 * steps[0]["costs_paid"], rel=0.1)
    assert [row["value"] for row in found["settings"]["numbers"]["moved"]] == [20.0]


def test_a_script_without_costs_says_so_and_shows_basis_points(case):
    script, data = case
    script.write_text(TREND % "")
    costs = answers(ask(script, data))["costs"]
    assert "no execution costs" in costs["look_closer"]
    assert [step["step"] for step in costs["numbers"]["steps"]] == ["as written", "5 bp a side", "10 bp a side", "20 bp a side"]
    paid = [step["costs_paid"] for step in costs["numbers"]["steps"]]
    assert paid[0] == 0 and paid[3] == pytest.approx(4 * paid[1], rel=0.1) and paid[1] > 0


def test_neighbours_are_legal_distinct_and_chosen_before_a_result(case, monkeypatch):
    script, data = case
    script.write_text(TREND % "    ExitLimit: FillPrice + 2.5 * ATR(3)\n")
    first, second = (answers(ask(script, data, copies=30))["settings"]["numbers"] for _ in range(2))
    assert first == second
    assert [row["value"] for row in first["moved"]] == [20.0, 5.0, 2.5, 3.0]  # no size, no 0 or 1, no Settings
    values = {row["value"]: set() for row in first["moved"]}
    for tried in first["tried"]:
        for base, value in zip(values, tried):
            values[base].add(value)
    assert values[5.0] == {4.0, 5.0, 6.0} and values[3.0] == {2.0, 3.0, 4.0} and values[20.0] <= set(range(16, 25))
    assert len({tuple(tried) for tried in first["tried"]}) == first["run"] == 30
    assert [20.0, 5.0, 2.5, 3.0] not in first["tried"] and first["possible"] == 9 * 3 * 5 * 3 - 1


def test_a_small_neighbourhood_runs_whole_and_the_user_can_name_numbers(case):
    script, data = case
    script.write_text(TREND.replace("Settings:", "Parameters:\n    Len: 5, 10 def 5\n    Bet: 50\nSettings:")
                      .replace("MA(C, 5)", "MA(C, Len)").replace("Quantity: 50", "Quantity: Bet") % ""
                      + "Results:\n    Tested: Len\n")
    default = answers(ask(script, data))["settings"]["numbers"]
    assert [row["name"].split("@")[0] for row in default["moved"]] == ["len", "data.slow"]  # Bet is a size
    named = answers(ask(script, data, copies=50, vary=["Len"]))["settings"]["numbers"]
    assert named["possible"] == named["run"] == 2 and named["tried"] == [[4.0], [6.0]]
    with pytest.raises(ValueError, match="len@"):
        ask(script, data, vary=["Nope"])


def test_a_rule_fitted_to_one_spike_is_look_closer(tmp_path):
    """Every 20th day jumps, and only an offset of exactly 7 days after a marker catches it; all others lose."""
    n = 600
    moves = np.full(n, -0.0002)
    moves[np.arange(n) % 40 == 27] = 0.05
    moves[np.arange(n) % 40 != 27] -= 0.0006
    closes = 100 * np.cumprod(1 + moves)
    script = tmp_path / "spike.rts"
    script.write_text("""Settings:
    StartDate: Earliest
    EndDate: Latest
Strategy: Spike
    Side: Long
    Quantity: 100
    QtyType: Percent
    EntrySetup: BarNum % 40 = 27
    EntryTime: ThisClose
    ExitRule: BarsHeld >= 1
    ExitTime: ThisClose
""")
    from photontest.rts_variants import list_numbers
    data = bars(tmp_path / "bars.csv", {"AAA": closes})
    name = next(row["name"] for row in list_numbers(script) if row["value"] == 27.0)
    found = answers(ask(script, data, copies=50, vary=[name]))["settings"]
    assert found["numbers"]["rank"] == 1 and found["numbers"]["losing"] > 0
    assert "lose money" in found["look_closer"]
    assert found["look_closer"].count("the middle one") == 1  # its numbers once, though two limits are met
    # Both numbers of the rule moved together: the fitted pair is the best of the 49 that trade (one never does) and itself.
    both = answers(ask(script, data, copies=50, vary=[row["name"] for row in list_numbers(script) if row["value"] in (27.0, 40.0)]))
    assert both["settings"]["numbers"]["rank"] == 1 and "this is the best of 50 nearby settings: " in both["settings"]["look_closer"]


def test_a_neighbour_that_never_trades_does_not_lose(tmp_path):
    """Asked for more falling days than it counts, a rule is never true: that says nothing about money, and its fall of 0% is no fall."""
    rng = np.random.default_rng(5)
    closes = 100 * np.cumprod(1 + rng.normal(0.004, 0.01, 400))
    script = tmp_path / "falls.rts"
    script.write_text(TREND.replace("C > Slow and C > MA(C, 5)", "CountTrue(C < C[1], 3) = 3").replace("C < Slow", "C > C[1]") % "")
    from photontest.rts_variants import list_numbers
    names = [row["name"] for row in list_numbers(script) if row["value"] == 3.0]
    found = answers(ask(script, bars(tmp_path / "bars.csv", {"AAA": closes}), copies=50, vary=names))["settings"]
    numbers = found["numbers"]
    never = sum(count > length for length, count in numbers["tried"])
    assert never == numbers["never_traded"] == 3
    assert numbers["max_drawdown_pct"][0] > 0
    assert f"{numbers['losing']} lose money, 3 never trade." in " ".join(found["notes"])


@pytest.mark.parametrize("losing, said", [(4, False), (5, True)])
def test_losing_neighbours_are_look_closer_from_one_in_ten(losing, said):
    from photontest.research.robust import _settings
    days = pd.Series(0.0, index=pd.bdate_range("2024-01-01", periods=9))  # too short to cut in two
    row = lambda profit: {"status": "completed", "numbers": {"a": 1}, "facts": {"days": days, "base": days.index[0], "trades": [], "book": {
        "net_profit": profit, "trades": 9, "annual_return_pct": profit, "max_drawdown_pct": 5.0, "sharpe": profit}}}
    answer = _settings(row(1.0), [row(-1.0)] * losing + [row(2.0)] * (50 - losing), [{"name": "data.a@3:7", "value": 5.0, "line": 3, "_at": ("data", "a", "", 0, 0)}], 99, 0, set(),
                       (None, None), "")
    assert f"{losing} lose money" in " ".join(answer["notes"])
    assert (answer["look_closer"] is not None) is said


@pytest.mark.parametrize("never, losing, of_ten, said", [
    (45, 0, 5, ["45 of 50 nearby settings never trade"]),  # a rule that falls silent when a number moves is sensitive
    (45, 1, 5, ["45 of 50 nearby settings never trade", "1 of 5 nearby settings lose money"]),
    (4, 4, 46, []),
    (5, 0, 45, ["5 of 50 nearby settings never trade"]),
    (50, 0, 0, ["50 of 50 nearby settings never trade"]),
])
def test_neighbours_that_never_trade_are_look_closer_from_one_in_ten(never, losing, of_ten, said):
    from photontest.research.robust import _settings
    days = pd.Series(0.0, index=pd.bdate_range("2024-01-01", periods=9))
    row = lambda profit, trades=9: {"status": "completed", "numbers": {"a": 1}, "facts": {"days": days, "base": days.index[0], "trades": [], "book": {
        "net_profit": profit, "trades": trades, "annual_return_pct": profit if trades else None, "max_drawdown_pct": 5.0 if trades else 0.0, "sharpe": profit}}}
    rows = [row(0.0, 0)] * never + [row(-1.0)] * losing + [row(2.0)] * (of_ten - losing)
    moved = [{"name": "data.a@3:7", "value": 5.0, "line": 3, "_at": ("data", "a", "", 0, 0)}]
    answer = _settings(row(1.0), rows, moved, 99, 0, set(), (None, None), "")
    assert (answer["look_closer"] or "").split("; ") == (said or [""])
    assert answer["numbers"]["max_drawdown_pct"] == ([5.0, 5.0, 5.0] if of_ten else None)


@pytest.mark.parametrize("nearby, said", [(4.9, True), (5.0, False)])
def test_a_middle_neighbour_that_makes_less_than_half_is_look_closer(nearby, said):
    from photontest.research.robust import _settings
    days = pd.Series(0.0, index=pd.bdate_range("2024-01-01", periods=9))
    row = lambda annual: {"status": "completed", "numbers": {"a": 1}, "facts": {"days": days, "base": days.index[0], "book": {
        "net_profit": 1.0, "trades": 9, "annual_return_pct": annual, "max_drawdown_pct": 5.0, "sharpe": annual / 10}}}
    moved = [{"name": "data.a@3:7", "value": 5.0, "line": 3, "_at": ("data", "a", "", 0, 0)}]
    answer = _settings(row(10.0), [row(11.0)] * 4 + [row(nearby)] * 46, moved, 99, 0, set(), (None, None), "")
    assert (answer["look_closer"] is not None) is said
    assert answer["line"] == f"The middle one of 50 nearby settings makes {nearby}% a year (Sharpe {nearby / 10:.2f}), this one 10.0% (1.00)."


@pytest.mark.parametrize("best, said, line", [
    (10.6, None, "Without the best five, 49% of the profit is left."),  # rules that trade rarely hang on fewer trades
    (30.0, "nothing is left without the best five trades", "Nothing is left without the best five trades.")])
def test_the_line_shows_what_is_left_and_only_nothing_is_look_closer(best, said, line):
    from photontest.research.robust import _best_trades
    days = pd.Series(0.001, index=pd.bdate_range("2024-01-01", periods=60))
    trades = [(best, 0.01, "S", "AAA", "2024-01-02")] * 5 + [(10.0, 0.01, "S", "AAA", "2024-01-02")] * (10 if best < 30 else 0) + [
        (-5.0, 0.01, "S", "AAA", "2024-01-02")] * (10 if best < 30 else 2)
    answer = _best_trades({"trades": trades, "days": days, "compounded": True, "years": 0.25})
    assert (answer["look_closer"], answer["line"]) == (said, line)


def test_the_memory_of_the_past_is_said_for_many_symbols_only():
    from types import SimpleNamespace as Row
    from photontest.research.robust import _memory
    index = Row(entries=[Row(section="data", key="a"), Row(section="data", key="b"), Row(section="strategy", key="quantity")])
    frame = lambda symbols: pd.DataFrame({"C": 1.0}, index=pd.MultiIndex.from_product([range(1000), range(symbols)], names=["date", "symbol"]))
    assert _memory(frame(1000), index, 20.0) == "" == _memory(None, index, 20.0)
    assert " up to 3 GB of memory more" in _memory(frame(10000), index, 20.0)  # 10 million rows x 8 bytes x 2 items x 20 years


def test_best_trades_on_one_basis(case):
    script, data = case
    result = run_rts(script, data=data, engine_options=RUST)
    pnl = sorted((trade["pnl"] for trade in result.results[0]["trades"]), reverse=True)
    numbers = answers(ask(script, data))["best_trades"]["numbers"]
    assert numbers["closed_profit"] == pytest.approx(sum(pnl)) and numbers["left"] == pytest.approx(sum(pnl[5:]))
    assert numbers["share_of_winners"] == pytest.approx(sum(pnl[:5]) / sum(p for p in pnl if p > 0))
    assert len(numbers["best_days"]) == 5 and numbers["annual_without_best_days"] < numbers["annual"]


@pytest.mark.parametrize("compounded", ["True", "False"])
def test_the_daily_answers_use_the_yearly_return_the_report_shows(case, compounded):
    script, data = case
    script.write_text((TREND % "").replace("Compounded: True", f"Compounded: {compounded}"))
    result = ask(script, data)
    assert answers(result)["best_trades"]["numbers"]["annual"] == pytest.approx(result["book"]["annual_return_pct"], rel=1e-6)
    # Without compounding the report counts from the first trade day itself; the market needs the close before it.
    assert answers(result)["market"]["numbers"]["annual"] == pytest.approx(
        result["book"]["annual_return_pct"], rel=1e-6 if compounded == "True" else 1e-2)


def test_few_trades_a_losing_run_and_no_trade(case, tmp_path):
    script, data = case
    script.write_text(TREND.replace("C > Slow and C > MA(C, 5)", "BarNum = 30 or BarNum = 60").replace("C < Slow", "BarsHeld >= 5") % "")
    few = answers(ask(script, data))["best_trades"]["numbers"]
    assert few["trades"] < 5 and few["taken"] <= few["trades"]
    falling = bars(tmp_path / "fall.csv", {"AAA": 100 * np.cumprod(np.full(300, 0.998))})
    losing = answers(ask(script, falling))
    assert losing["best_trades"]["numbers"]["share_of_winners"] is None and "lost money" in losing["best_trades"]["look_closer"]
    assert losing["resamples"]["numbers"]["return"]["p50"] < 0
    script.write_text(TREND.replace("C > Slow and C > MA(C, 5)", "C > 100000") % "")
    with pytest.raises(ValueError, match="no trades"):
        ask(script, data)


def test_resamples_name_their_blocks_and_their_limit(case):
    answer = answers(ask(*case))["resamples"]
    numbers = answer["numbers"]
    assert numbers["days"] > 400 and numbers["block"] == round(numbers["days"] ** 0.5) and numbers["samples"] == 1000
    for key in ("return", "worst_fall", "sharpe"):
        assert numbers[key]["p5"] <= numbers[key]["p50"] <= numbers[key]["p95"]
    assert "nothing about new markets" in answer["how"] and "repeat or be left out" in answer["how"]


def test_market_exposure_finds_the_planted_beta_and_shows_its_dates(tmp_path):
    rng = np.random.default_rng(8)
    move = rng.normal(0.0004, 0.01, 700)
    data = bars(tmp_path / "b.csv", {"AAA": 100 * np.cumprod(1 + 0.6 * move + rng.normal(0, 0.001, 700)), "SPY": 400 * np.cumprod(1 + move)})
    script = tmp_path / "hold.rts"
    script.write_text("Settings:\n    StartDate: Earliest\n    EndDate: Latest\nStrategy: Hold\n    Side: Long\n    Quantity: 100\n"
                      "    QtyType: Percent\n    EntrySetup: Symbol = $AAA and BarNum = 1\n    ExitRule: 0\n")
    numbers = answers(ask(script, data))["market"]["numbers"]
    assert numbers["benchmark"] == "SPY" and numbers["beta"] == pytest.approx(0.6, abs=0.03) and numbers["correlation"] > 0.95
    assert numbers["start"] < numbers["end"] == "2022-09-06" and numbers["days"] > 690
    named = answers(ask(script, data, benchmark="AAA"))["market"]["numbers"]
    assert named["benchmark"] == "AAA" and named["beta"] == pytest.approx(1, abs=0.02)


def test_without_a_benchmark_one_line_says_how_to_name_one(case, tmp_path):
    script, _ = case
    alone = bars(tmp_path / "alone.csv", {"AAA": 100 + 10 * np.sin(np.arange(300) / 9)})
    answer = answers(ask(script, alone))["market"]
    assert answer["numbers"] is None and "as the benchmark" in answer["notes"][0]
    with pytest.raises(ValueError, match="QQQ"):
        ask(script, alone, benchmark="QQQ")
    script.write_text(TREND % "" + "Benchmark: Hold\n    Side: Long\n    Quantity: 100\n    QtyType: Percent\n    EntrySetup: 1\n    ExitRule: 0\n")
    assert answers(ask(script, alone))["market"]["numbers"]["benchmark"] == "Hold"


def test_the_closing_line_names_the_days_of_the_test_not_of_the_prices(case):
    from photontest.research.robust import book_text

    script, data = case
    script.write_text(script.read_text().replace("StartDate: Earliest", "StartDate: 2020-09-01"))
    result = ask(script, data, copies=6)
    assert result["data_used"]["first_bar"] < "2020-09" and result["period"]["start"] == "2020-09-01"
    assert book_text(result).startswith("2020-09-01 .. ")


def test_days_set_aside_are_left_out_and_neighbours_count_as_tries(case):
    script, data = case
    run_rts(script, data=data, engine_options=RUST, holdout_start="2021-06-01")
    result = ask(script, data, copies=6)
    assert result["period"]["end"] == "2021-05-31" and "set aside" in result["holdout_note"]
    assert answers(result)["market"]["numbers"]["end"] == "2021-05-31"
    assert "tries of this script, with these questions: 7" in result["tries"]
    assert "tries of this script, with these questions: 7" in ask(script, data, copies=6)["tries"]  # the same settings again
    assert default_registry_path().exists() and ask(script, data, trial_log=False)["tries"] is None


def test_ctrl_c_keeps_what_is_done(case):
    script, data = case
    seen = []

    def stop(answer):
        seen.append(answer["id"])
        if answer["id"] == "costs":
            raise KeyboardInterrupt

    result = ask(script, data, on_answer=stop)
    assert result["stopped"] is True and seen[:6] == ["best_trades", "resamples", "market", "timing", "money", "costs"]
    assert {"best_trades", "resamples", "market", "costs"} <= set(answers(result))


def test_command_line_and_python_give_the_same_numbers(case, tmp_path, capsys):
    script, data = case
    argv = ["robust", str(script), "--data", data, "--core", "rust_only", "--copies", "4", "--workers", "1"]
    assert main([*argv, "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["answers"] == json.loads(json.dumps(ask(script, data)["answers"]))
    assert main([*argv, "--output", str(tmp_path / "out")]) == 0
    short, page = capsys.readouterr().out, (tmp_path / "out" / "robust.html").read_text()
    lines = [f"{row['answer']}  {row['question']}  {row['line']}" for row in printed["conclusion"]]
    assert [" ".join(line.split()) for line in short.split("Does it hold up?\n")[1].split("\n", 1)[1].splitlines()[:len(lines)]] == [" ".join(line.split()) for line in lines]
    assert all(html.escape(row["line"]) in page for row in printed["conclusion"]) and "Higher costs" not in short
    assert main([*argv, "--tables"]) == 0
    text = capsys.readouterr().out
    assert "recommendation" not in (tmp_path / "out" / "robust.html").read_text()
    for title in ("Sensitivity to these settings", "Higher costs", "Without the best five trades",
                  "Resamples of this run", "Market exposure"):
        assert title in text and title in page
    assert text.index("more runs") < text.index("Sensitivity")
    assert main(["robust", str(script), "--data", data, "--vary", "Nope"]) == 2


# --- the run it asks about (Codex review of batch 3a) ------------------------------------------------------------------


def test_an_ensemble_keeps_its_list_and_the_answer_says_so(case):
    script, data = case
    script.write_text(TREND.replace("Settings:", "Parameters:\n    Len: 5, 10, 20\nSettings:").replace("MA(C, 20)", "MA(C, 40)")
                      .replace("Strategy: Trend", "Strategy: Trend\n    Ensemble: Len").replace("MA(C, 5)", "MA(C, Len)") % "")
    plain = build_report(run_rts(script, data=data, engine_options=RUST).results)["book"]
    result = ask(script, data)
    assert {key: result["book"][key] for key in plain} == plain
    settings = answers(result)["settings"]
    assert [row["value"] for row in settings["numbers"]["moved"]] == [40.0]
    assert "len" in " ".join(settings["notes"]) and "stay as written" in " ".join(settings["notes"])


def test_a_cost_rounded_away_is_a_result_not_a_script_without_costs(tmp_path):
    script = tmp_path / "cent.rts"
    script.write_text(TREND % "    OpenSlip: 0.0004 * FillPrice\n    PriceRound: 0.01\n")
    data = bars(tmp_path / "ten.csv", {"AAA": np.round(10 + 0.2 * np.sin(np.arange(320) / 9), 2)})
    costs = answers(ask(script, data))["costs"]
    assert [step["step"] for step in costs["numbers"]["steps"]] == ["1x", "2x", "3x", "5x"]
    assert "no execution costs" not in (costs["look_closer"] or "")
    paid = [step["costs_paid"] for step in costs["numbers"]["steps"]]
    assert abs(paid[0]) < 0.5 and "0 paid at 1x (rounded away)" in " ".join(costs["notes"]) and paid[3] > 10


def test_list_numbers_are_no_settings_and_the_shorthand_is_one(case):
    script, data = case
    script.write_text(TREND.replace("C > MA(C, 5)", "C > MA5") % "")
    settings = answers(ask(script, data, copies=30))["settings"]
    from photontest.research.robust import _kind
    for text, at, kind in (("InList(2)", 7, None), ("ListNum(3) and C > O", 8, None), ("MA(C, 7)", 6, 0), ("RSI(C, 2) < 9", 12, 0),
                           ("C[7]", 2, 1), ("Avg4(C) / 4", 10, None), ("If(C > O, 5, 9)", 10, None)):
        assert _kind(text, at, at + 1, False) == kind, text
    assert [row["value"] for row in settings["numbers"]["moved"]] == [20.0, 5.0]
    assert {tried[1] for tried in settings["numbers"]["tried"]} == {4.0, 5.0, 6.0}
    assert "within 20%, whole numbers by at least 1" in settings["how"] and "distinct" not in settings["numbers"]


def test_a_parameter_that_numbers_a_list_is_no_setting(case):
    from photontest.research.robust import _pick
    from photontest.rts_variants import _numbers, _snapshot

    script, _ = case
    script.write_text(TREND.replace("Settings:", "Parameters:\n    ListNumber: 2\n    Len: 5\nSettings:")
                      .replace("C > MA(C, 5)", "C > MA(C, Len) and InList(ListNumber)") % "")
    path, _, index, _ = _snapshot(script)
    assert [row["name"].split("@")[0] for row in _pick(index, _numbers(index, path), [], set())[0]] == ["len", "data.slow"]


def test_the_start_of_day_balance_includes_that_days_deposit():
    from photontest.research.robust import _entry_balance
    curve = pd.DataFrame({"equity": [100.0, 203.0, 206.0]}, index=pd.bdate_range("2024-01-01", periods=3))
    # 100 in the account, 100 paid in on the second day, which then earns 3.
    assert _entry_balance(curve["equity"], np.array([0.0, 3.0, 3.0]), pd.DatetimeIndex(["2024-01-02"]), 100.0).tolist() == [200.0]


def test_resamples_add_days_up_as_the_run_does():
    from photontest.research.robust import _resamples
    days = pd.Series([0.5, -0.4], index=pd.bdate_range("2024-01-01", periods=2))
    facts = {"entered": days, "total_return": 0.1, "fall_of_start": False, "years": 0.01, "book": {"max_drawdown_pct": 40.0, "sharpe": 0.7}}
    numbers = _resamples({**facts, "compounded": False})
    assert numbers["numbers"]["return"]["p95"] == pytest.approx(1.0)
    assert _resamples({**facts, "compounded": True})["numbers"]["return"]["p95"] == pytest.approx(1.25)
    assert numbers["numbers"]["own"] == {"return": 0.1, "worst_fall": 0.4, "sharpe": 0.7, "wait": 1}  # the run's own, not worked out again
    assert "days drawn in blocks from this run" in numbers["how"] and "another order" not in json.dumps(numbers)


def test_market_returns_share_their_start_and_their_end():
    from photontest.research.robust import _market
    dates = pd.bdate_range("2024-01-01", periods=200)
    rng = np.random.default_rng(1)
    move = pd.Series(rng.normal(0, 0.01, 200), index=dates)
    close = 100 * (1 + move).cumprod()
    quoted = close[np.arange(200) % 4 == 0]  # one quote in four days
    facts = {"days": move.iloc[1:], "base": dates[0], "compounded": True, "fall_of_start": False, "years": (dates[-1] - dates[0]).days / 365.25}
    numbers = _market(facts, "X", quoted)["numbers"]
    assert numbers["beta"] == pytest.approx(1) and numbers["annual"] == pytest.approx(numbers["benchmark_annual"])
    assert numbers["start"] == "2024-01-01" and numbers["end"] == str(quoted.index[-1].date())


SIZED = """Settings:
    StartDate: Earliest
    EndDate: Latest
    AccountSize: 100000
"""
WEEKLY = """Strategy: {name}
    Side: Long
    EntrySetup: Symbol = ${symbol} and BarNum % 5 = 1
    ExitRule: BarsHeld >= 2
    {size}
"""


@pytest.fixture
def flat(tmp_path):
    """Prices that stand at 100 (a cent more at the open, so the account moves): THIN trades $100,000 a day, WIDE $100 million. The day of an order never counts: it trades far more."""
    days = pd.bdate_range("2023-01-02", periods=200)
    rows = [(day.date(), symbol, 100.01, 100.01, 100, 100, volume * (1000 if k % 5 in (2, 4) else 1)) for k, day in enumerate(days)
            for symbol, volume in (("THIN", 1000), ("WIDE", 1_000_000))]
    data = tmp_path / "flat.csv"
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(data, index=False)

    def money(*strategies, data=str(data), **settings):
        script = tmp_path / "sized.rts"
        script.write_text(SIZED + "".join(WEEKLY.format(name=f"S{k}", symbol=symbol, size=size) for k, (symbol, size) in enumerate(strategies)))
        return answers(ask(script, data, copies=1, **settings))["money"]

    return money


near = lambda value: pytest.approx(value, rel=0.003)
PERCENT = "QtyType: Percent\n    Quantity: 10"


def test_how_much_money_fits_by_hand(flat):
    answer = flat(("THIN", PERCENT))  # $10,000 at $100,000: a tenth of the usual day, so 1% at a tenth of the account
    numbers = answer["numbers"]
    assert numbers["account"] == near(10_000) and numbers["first"] == {"THIN": near(10_000)}
    assert [row["one_in_twenty"] for row in numbers["by_account"][:2]] == [near(0.1), near(0.3)]
    assert answer["notes"][0] == "From $10,000 on, half of the THIN orders are more than 1% of what THIN usually trades in a day."
    assert answer["look_closer"] == "its orders get large from an account of $10,000 on, and this one reached $100,000"
    wide = flat(("WIDE", PERCENT))
    assert wide["numbers"]["account"] == near(10_000_000) and wide["look_closer"] is None
    both = flat(("THIN", PERCENT), ("WIDE", PERCENT))
    assert list(both["numbers"]["first"]) == ["THIN", "WIDE"] and both["numbers"]["account"] == near(10_000)
    assert both["notes"][0].endswith(" One in twenty of all the script's orders is that large from $10,000 on.")
    assert both["notes"][1] == "Next: WIDE from $10 million."
    # Four orders in THIN are too few to speak for it. They are 8 of 88 orders, so the script's own number still knows them.
    seldom = flat(("THIN and BarNum % 50 = 1", PERCENT), ("WIDE", PERCENT))
    assert seldom["numbers"]["account"] == near(10_000) and seldom["notes"][0] == (
        "From $10 million on, half of the WIDE orders are more than 1% of what WIDE usually trades in a day. "
        "One in twenty of all the script's orders is that large from $10,000 on.")
    twice = flat(("THIN", PERCENT), ("THIN", PERCENT))  # two strategies buy it on one day: one order for the market
    assert twice["numbers"]["account"] == near(5_000) and twice["numbers"]["orders"] == numbers["orders"]


@pytest.mark.parametrize("size, fixed", [
    ("Quantity: 20", True), ("QtyType: Value\n    Quantity: 2000", True), ("QtyType: Value\n    Quantity: 1000 + C * 10", True),
    ("QtyType: Percent\n    Quantity: 10\n    Allocation: 20000", True), ("Quantity: 0.02 * S.Alloc / C", False),
    ("QtyType: Value\n    Quantity: S.StartEquity / 50", False), ("QtyType: Percent\n    Quantity: 2\n    Compounded: False", False),
    ("QtyType: Percent\n    Quantity: 2\n    Allocation: Combined(S.Equity)", False)])
def test_a_fixed_size_does_not_grow_with_the_account(flat, size, fixed):
    answer = flat(("THIN", size))  # $2,000 beside $100,000 each time
    first, *more = answer["numbers"]["by_account"]
    assert first["one_in_twenty"] == pytest.approx(0.02, rel=0.02) and bool(more) is not fixed
    assert answer["numbers"]["fixed"] == (["S0"] if fixed else [])
    if fixed:
        assert answer["notes"][0].startswith("Every order has a fixed size, so a larger account does not make it larger: 100% of them")
    else:
        assert answer["numbers"]["account"] == pytest.approx(50_000, rel=0.02)


def test_fixed_and_growing_orders_side_by_side(flat):
    answer = flat(("THIN", "Quantity: 5"), ("WIDE", PERCENT))  # half a percent for ever, and 1% from 10 million on
    assert answer["numbers"]["account"] == near(10_000_000)
    assert "The orders of S0 have a fixed size and do not grow with the account." in answer["notes"]
    assert flat(("THIN", "Quantity: 20"), ("WIDE", PERCENT))["notes"][0] == (
        "At any account half of the THIN orders are more than 1% of what THIN usually trades in a day: their size is fixed, or it hardly "
        "trades. The same holds for all orders of the script together.")


def test_a_few_thin_weeks_do_not_speak_for_a_symbol(flat, tmp_path):
    prices = pd.read_csv(tmp_path / "flat.csv")
    prices.loc[(prices["Symbol"] == "THIN") & (np.arange(len(prices)) // 2 // 30 == 3), "Volume"] = 10  # a hundredth, bars 90 to 119
    prices.to_csv(tmp_path / "dip.csv", index=False)
    answer = flat(("THIN", PERCENT), ("WIDE", PERCENT), data=str(tmp_path / "dip.csv"))
    assert answer["numbers"]["first"]["THIN"] == near(10_000) and answer["numbers"]["account"] == near(100)
    assert answer["notes"][0].startswith("From $10,000 on, half of the THIN orders") and answer["notes"][0].endswith("is that large from $100 on.")


def test_a_symbol_that_trades_on_one_day_in_five_takes_no_money(flat, tmp_path):
    prices = pd.read_csv(tmp_path / "flat.csv")
    prices.loc[(prices["Symbol"] == "THIN") & (np.arange(len(prices)) // 2 % 5 > 0), "Volume"] = 0
    prices.to_csv(tmp_path / "rare.csv", index=False)
    answer = flat(("THIN", PERCENT), data=str(tmp_path / "rare.csv"))
    assert answer["numbers"]["account"] == 0 and answer["numbers"]["by_account"][0]["one_in_twenty"] is None
    assert "or it hardly trades" in answer["notes"][0] and "large at any account" in answer["look_closer"]
    json.dumps(answer, allow_nan=False)


def test_money_without_volume_is_not_answered(flat, tmp_path):
    prices = pd.read_csv(tmp_path / "flat.csv")
    prices.assign(Volume=0).to_csv(tmp_path / "none.csv", index=False)
    answer = flat(("THIN", PERCENT), data=str(tmp_path / "none.csv"))
    assert answer["numbers"] is None and answer["notes"] == ["The prices have no volume, so this cannot be told."]


def test_a_contracts_point_value_and_the_account_of_the_day_count_once():
    from photontest.research.capacity import of_usual_day, order_fills

    days = pd.bdate_range("2024-01-01", periods=30)
    data = pd.DataFrame({"C": 4000.0, "V": 1000.0}, index=pd.MultiIndex.from_product([days, ["ES"]], names=["date", "symbol"]))
    trade = {"strategy": "A", "symbol": "ES", "side": "long", "shares": 20, "entry_date": 25, "exit_date": 27, "entry_price": 4000.0,
             "exit_price": 4000.0, "point_value": 50.0}
    early = {**trade, "entry_date": 3, "exit_date": 29, "exit_kind": "end_of_data"}
    fills = order_fills([trade, early], days)
    assert fills["side"].tolist() == [1, -1, 1]  # the engine's own sale on the last bar is no order
    parts = of_usual_day(fills, data)
    # Trading grows a hundredfold from bar 10 on: on bar 19 half of the bars, itself included, are busy ones; before it fewer.
    step = data.assign(V=np.where(np.arange(30) < 10, 1000.0, 100_000.0))
    assert of_usual_day(order_fills([{**trade, "entry_date": 19}], days), step)[0] == pytest.approx(0.02)
    assert parts[:2].tolist() == [pytest.approx(0.02)] * 2 and np.isnan(parts[2])  # 20 of 1,000 contracts; day 3 has no usual day yet
