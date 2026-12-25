"""photontest robust: the one line per question, and the numbers chosen by the past, on cases planted so that the answer is known."""
import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.research.robust import QUESTIONS, _market, conclusion
from photontest.research.rts_walk_forward import named_numbers, switched_source, walk_forward_script
from photontest.rts_variants import _numbers, _snapshot
from tests.test_robust import RUST, answers, ask, bars

HEAD = "Settings:\n    StartDate: Earliest\n    EndDate: Latest\n"
CROSS = HEAD + """Parameters:
    Len: from 5 to 15 step 5 def 10
Data:
    Mav: MA(C, Len)
Strategy: Cross
    Side: Long
    QtyType: Percent
    Quantity: 90
    Compounded: %s
    EntrySetup: C > Mav
    ExitRule: C < Mav
"""


@pytest.fixture
def seven_years(tmp_path):
    rng = np.random.default_rng(4)
    return bars(tmp_path / "b.csv", {name: 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, 1830)) for name in ("AAA", "SPY")})


@pytest.mark.parametrize("compounded", ["True", "False"])
def test_the_past_chooses_as_the_walk_forward_does(tmp_path, seven_years, compounded):
    script = tmp_path / "cross.rts"
    script.write_text(CROSS % compounded)
    found = answers(ask(script, seven_years, copies=50))
    tried = [numbers[0] for numbers in found["settings"]["numbers"]["tried"]]
    assert sorted([10, *tried]) == [8, 9, 10, 11, 12]
    assert "timing" in found and "timing" not in QUESTIONS  # its table is there for whoever asks, without a line
    past = found["past"]["numbers"]
    made = walk_forward_script(script, {"Len": [10, *tried]}, first_oos="2024-01-01", min_is_years=3, data=seven_years, engine_options=RUST,
                               trial_log=False)
    assert past["since"] == "2024-01-01" and [row["numbers"] for row in past["years"]] == [[value] for value in made.windows["Len"]]
    assert past["chosen"]["annual"] != past["as_written"]["annual"]


def test_with_its_own_numbers_in_every_year_it_is_the_script_as_written(tmp_path, seven_years):
    """Every kind of number the questions move: a Parameter, the length of a short name, a lag, a multiple, a limit below zero."""
    script = tmp_path / "all.rts"
    script.write_text(HEAD + "Parameters:\n    Len: 30\nData:\n    Slow: MA20\n    Quick: EMA10 + ATR14 * 0.1\nStrategy: S\n    Side: Long\n"
                      "    QtyType: Percent\n    Quantity: 40\n    EntrySetup: C > Slow and Quick > MA(C, 20) and ROC(C, 3) > -2 and RSI14 > 20 and CCI20 > -300 and ADX14 > 3\n"
                      "    EntryLimit: C[2] * 1.5\n    ExitRule: C < MA(C, Len)\nScan:\n    Filter: C > Slow\n    Far: ROC(C, Len)\n")
    path, _, index, _ = _snapshot(script)
    rows = [row for row in _numbers(index, path) if row["_at"][0] in {"parameters", "data"} or row["_at"][1] in {"entrysetup", "exitrule", "entrylimit"}]
    text, names = named_numbers(path, rows)
    assert len(rows) == 16 and names["len@5:10"] == "len" and "MA(C, Nearby" in text and "ATR(Nearby" in text
    own = {names[row["name"]]: row["value"] for row in rows}
    other = {**own, "len": 31}
    run = lambda source=None: [(trade["entry_date"], trade["shares"], trade["pnl"]) for trade in
                               run_rts(script, source_text=source, data=seven_years, engine_options=RUST, trial_log=False).results[0]["trades"]]
    assert len(run()) > 20 and run(text) == run()
    assert run(switched_source(path, [("2020-01-01", own), ("2090-01-01", other)], source_text=text)) == run()


def test_less_than_six_years_or_no_number_to_move_leaves_the_past_out(tmp_path):
    data = bars(tmp_path / "b.csv", {"SPY": 100 + 10 * np.sin(np.arange(900) / 9)})
    script = tmp_path / "s.rts"
    script.write_text(CROSS % "True")
    said = {row["id"]: row for row in ask(script, data)["conclusion"]}
    assert (said["past"]["answer"], said["past"]["line"]) == ("no answer", "It takes about 6 years of trades.")
    script.write_text(HEAD + "Strategy: S\n    Side: Long\n    QtyType: Percent\n    Quantity: 50\n    EntrySetup: EndOfMonth\n    ExitRule: EndOfMonth\n")
    rows = ask(script, data)["conclusion"]
    assert "past" not in {row["id"] for row in rows} and [row["answer"] for row in rows if row["id"] == "settings"] == ["no answer"]


def test_days_set_aside_stay_out_of_the_run_the_past_chose(tmp_path, seven_years, monkeypatch):
    from photontest import rts_variants
    script, run, last = tmp_path / "cross.rts", rts_variants.run_variant, []
    script.write_text(CROSS % "True")
    monkeypatch.setattr(rts_variants, "run_variant", lambda job, **more: (row := run(job, **more), last.append(str(row["data_used"]["last_bar"])[:10]))[0])
    run_rts(script, data=seven_years, engine_options=RUST, holdout_start="2026-06-01")
    result = ask(script, seven_years)
    assert answers(result)["past"]["numbers"]["years"][-1]["year"] == 2026 and last == ["2026-05-29"] * 9  # itself, 4 settings, 3 costs, the past


def test_the_market_itself_is_not_more_than_the_market(tmp_path, seven_years):
    script = tmp_path / "s.rts"
    script.write_text(HEAD + "Strategy: S\n    Side: Long\n    Symbols: SPY\n    QtyType: Percent\n    Quantity: 100\n    EntrySetup: 1\n    ExitRule: 0\n")
    said = {row["id"]: (row["answer"], row["line"]) for row in ask(script, seven_years)["conclusion"]}
    assert said["market"][0] == "look closer" and said["best_trades"][1] == "The run has only 1 closed trade."
    assert said["settings"] == ("no answer", "It has no length or limit to move.")


def test_a_line_has_the_same_place_and_a_reason_or_a_number():
    answer = lambda key, **more: {"id": key, "numbers": {"a": 1}, "notes": ["Why not."], "look_closer": None, "line": f"{key}.", **more}
    found = conclusion([answer("money"), answer("past", numbers=None, line=None), answer("settings", look_closer="settings; more")])
    assert [(row["id"], row["answer"], row["line"]) for row in found] == [
        ("settings", "look closer", "settings."), ("past", "no answer", "Why not."), ("money", "fine", "money.")]
    assert {row["question"] for row in found} < set(QUESTIONS.values())


@pytest.mark.parametrize("times, plus, worse", [(1, -0.0001, True), (0.5, 0.0001, False), (2, -0.0001, False), (1, 0.0001, False), (1, 0, True)])
def test_the_market_is_look_closer_when_neither_return_nor_sharpe_is_better(times, plus, worse):
    move = np.tile([0.012, -0.010, 0.008, -0.008], 200)
    days = pd.bdate_range("2020-01-01", periods=801)
    own = pd.Series(times * move + plus, index=days[1:])
    close = pd.Series(100 * np.cumprod(np.r_[1.0, 1 + move]), index=days)
    answer = _market({"days": own, "base": days[0], "compounded": True, "fall_of_start": False, "net_exposure": 1.0}, "SPY", close)
    numbers = answer["numbers"]
    assert (numbers["annual"] < numbers["held_as_much_annual"], numbers["sharpe"] < numbers["held_as_much_sharpe"]) == (
        plus < 0 and times == 1 or times < 1, plus < 0)
    assert (answer["look_closer"] is not None) is worse and "SPY held as much (100%)" in answer["line"]


def test_the_scripts_own_benchmark_comes_before_spy(tmp_path, seven_years):
    script = tmp_path / "s.rts"
    script.write_text(CROSS % "True" + "Benchmark: Hold\n    Side: Long\n    Quantity: 100\n    QtyType: Percent\n    EntrySetup: Symbol = $AAA\n    ExitRule: 0\n")
    assert answers(ask(script, seven_years))["market"]["numbers"]["benchmark"] == "Hold"
    assert answers(ask(script, seven_years, benchmark="SPY"))["market"]["numbers"]["benchmark"] == "SPY"
