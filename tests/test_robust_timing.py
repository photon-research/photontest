"""photontest robust: later years, later holdings, other days and the market held as much, on cases planted so that the answer is known."""
import numpy as np
import pandas as pd
import pytest

from photontest.research.robust import _falls, _halves, _market, _timing
from photontest.research.script_robustness import bootstrap_ranges, longest_wait
from tests.test_robust import RUST, answers, ask, bars

HEAD = "Settings:\n    StartDate: Earliest\n    EndDate: Latest\n"
HOLD = HEAD + "Strategy: S\n    Side: %s\n    Quantity: %s\n    QtyType: Percent\n    EntrySetup: %s\n    ExitRule: %s\n"
DAYS = pd.bdate_range("2015-01-01", periods=1500)


def planted(weights, moves, money=100.0):
    """The facts of a run that held ``weights`` (days x symbols, part of a constant account) at each close."""
    names = [f"S{i}" for i in range(moves.shape[1])]
    close = pd.DataFrame(100 * np.cumprod(1 + moves, axis=0), index=DAYS[:len(moves)], columns=names)
    value = weights * money
    made = np.r_[0.0, (weights[:-1] * moves[1:]).sum(axis=1)]
    held = {"units": pd.DataFrame(value / close.to_numpy(), index=close.index, columns=names), "money": np.full(len(moves), money),
            "long": np.where(value > 0, value, 0).sum(axis=1), "short": np.where(value < 0, -value, 0).sum(axis=1)}
    frame = close.rename_axis(index="date", columns="symbol").stack().to_frame("C")
    return {"held": held, "returns": pd.Series(made, index=close.index)}, frame


def later(answer):
    return {row["days"]: row["annual"] for row in answer["numbers"]["later"]}


def test_holdings_that_know_the_next_day_lose_it_a_day_later():
    moves = np.random.default_rng(1).normal(0, 0.01, (1500, 1))
    answer = _timing(*planted(np.sign(np.r_[moves[1:], [[0.0]]]), moves))
    found = later(answer)
    assert found[0] > 100 and abs(found[1]) < 25 and found[0] > answer["numbers"]["far_annual"][2]
    assert answer["look_closer"] == "one day later earns less than half"


def test_chance_holdings_do_as_well_on_other_days():
    """Without any skill the holdings beat the middle of the later days in about half of 60 draws."""
    rng, good = np.random.default_rng(2), []
    for _ in range(60):
        side = np.repeat(rng.choice([-1.0, 1.0], (75, 2)), 20, axis=0) / 2
        answer = _timing(*planted(side, rng.normal(0, 0.01, (1500, 2))))
        good.append(later(answer)[0] > answer["numbers"]["far_annual"][1])
    assert 0.35 < np.mean(good) < 0.65


def test_always_the_same_holding_is_the_same_on_every_day():
    moves = np.random.default_rng(3).normal(0.0005, 0.01, (900, 1))
    answer = _timing(*planted(np.ones((900, 1)), moves))
    found = later(answer)
    assert set(found) == {0, 1, 5, 21, 63}
    assert all(value == pytest.approx(found[0]) for value in (*found.values(), *answer["numbers"]["far_annual"]))


def test_holdings_that_do_not_add_up_or_have_no_price_are_not_answered():
    moves = np.random.default_rng(4).normal(0, 0.01, (900, 2))
    facts, frame = planted(np.ones((900, 2)) / 2, moves)
    facts["held"]["long"][500:] *= 2  # the engine held twice as much from there on: a position the trades do not show
    answer = _timing(facts, frame)
    assert answer["numbers"]["days"] == 500 - 126 and f"It stops at {DAYS[500].date()}" in answer["notes"][1]
    facts["held"]["long"][200:] *= 2
    assert _timing(facts, frame)["numbers"] is None
    facts, frame = planted(np.c_[np.r_[np.ones(500), np.zeros(400)], np.ones(900)] / 2, moves)
    ended = frame[~((frame.index.get_level_values("symbol") == "S0") & (frame.index.get_level_values("date") >= DAYS[500]))]
    answer = _timing(facts, ended)  # S0 ends on the day it is sold: moved far, its holding has no price
    assert [row["days"] for row in answer["numbers"]["later"]][-1] < 63 and "had no price" in answer["notes"][-1]
    facts, frame = planted(np.ones((900, 1)), moves[:, :1])
    for nothing in (0.0, np.nan):  # a run whose own returns there never move, or are not known, has nothing to follow
        assert _timing({**facts, "returns": facts["returns"] * nothing}, frame)["numbers"] is None


@pytest.mark.parametrize("compounded", ["True", "False"])
@pytest.mark.parametrize("side", ["Long", "Short"])
def test_the_holdings_of_a_real_run_follow_its_returns(tmp_path, side, compounded):
    rng = np.random.default_rng(5)
    data = bars(tmp_path / "b.csv", {name: 100 * np.cumprod(1 + rng.normal(0.0002, 0.01, 700)) for name in ("AAA", "BBB", "SPY")})
    script = tmp_path / "s.rts"
    script.write_text(HOLD % (side, 30, "C > MA(C, 10)", "C < MA(C, 10)") + f"    Compounded: {compounded}\n")
    answer = answers(ask(script, data))["timing"]
    assert answer["numbers"]["days"] > 450
    assert later(answer)[0] == pytest.approx(answer["numbers"]["run_annual"], abs=1.0)  # no costs; opens equal the close before


def test_the_market_held_as_much_has_the_scripts_average_exposure(tmp_path):
    moves = np.random.default_rng(6).normal(0.0003, 0.01, 700)
    data = bars(tmp_path / "b.csv", {"SPY": 100 * np.cumprod(1 + moves)})
    script = tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 50, "BarNum = 1", "0"))  # half of the account once, then held
    numbers = answers(ask(script, data))["market"]["numbers"]
    assert 40 < numbers["average_net_exposure_pct"] < 60
    assert numbers["held_as_much_annual"] == pytest.approx(numbers["annual"], abs=0.5)
    assert numbers["held_as_much_worst_fall"] == pytest.approx(numbers["worst_fall"], rel=0.15)


@pytest.mark.parametrize("compounded", ["True", "False"])
def test_all_the_money_in_the_market_is_all_of_it_whether_or_not_it_compounds(tmp_path, compounded):
    data = bars(tmp_path / "b.csv", {"SPY": 100 * np.cumprod(1 + np.random.default_rng(6).normal(0.002, 0.01, 700))})  # it grows fourfold
    script = tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 100, "BarNum = 1", "0") + f"    Compounded: {compounded}\n")
    numbers = answers(ask(script, data))["market"]["numbers"]
    if compounded == "True":
        assert numbers["average_net_exposure_pct"] == pytest.approx(100, abs=1)
        assert numbers["held_as_much_annual"] == pytest.approx(numbers["annual"], abs=0.5)
    else:  # the position grows, the money its returns are of does not
        assert numbers["average_net_exposure_pct"] > 150


def test_an_allocation_is_the_money_its_shares_are_of(tmp_path):
    data, script = bars(tmp_path / "b.csv", {"SPY": np.linspace(100, 199, 600)}), tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 50, "BarNum = 1", "BarNum = 590") + "    Allocation: 20000\n    Compounded: False\n")
    found = answers(ask(script, data))
    assert 50 < found["market"]["numbers"]["average_net_exposure_pct"] < 100  # half of it at first, twice that at the end
    assert later(found["timing"])[0] == pytest.approx(found["timing"]["numbers"]["run_annual"], abs=0.5)


def test_an_allocation_that_follows_the_equity_counts_on_the_starting_money(tmp_path):
    data, script = bars(tmp_path / "b.csv", {"SPY": np.linspace(100, 300, 600)}), tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 50, "BarNum = 1", "BarNum = 590") + "    Allocation: S.Equity * 0.5\n    Compounded: False\n")
    numbers = answers(ask(script, data))["market"]["numbers"]
    # Half of the allocation in shares, worth three times that at the end: twice it on average, whatever the allocation does.
    assert numbers["average_net_exposure_pct"] == pytest.approx(100, abs=5)


def test_a_strategy_that_starts_with_half_of_the_account_is_moved_too(tmp_path):
    data, script = bars(tmp_path / "b.csv", {"SPY": np.linspace(100, 199, 600)}), tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 50, "BarNum = 1", "BarNum = 590") + "    StartPercent: 50\n")
    timing = answers(ask(script, data))["timing"]
    assert timing["numbers"]["days"] > 450
    assert later(timing)[0] == pytest.approx(timing["numbers"]["run_annual"], abs=0.5)


def test_a_short_wiped_out_on_its_first_day_is_told_so(tmp_path):
    closes = np.r_[np.full(40, 100.0), np.full(300, 250.0)]
    data, script = bars(tmp_path / "b.csv", {"SPY": closes}), tmp_path / "s.rts"
    script.write_text(HOLD % ("Short", 100, "BarNum = 40", "BarNum = 200"))
    with pytest.raises(ValueError, match="fell to zero or below"):
        ask(script, data)
    data = bars(tmp_path / "b.csv", {"SPY": np.where(closes > 100, 650.0, 100.0)})  # a part of the account loses more than all of it
    script.write_text(HOLD % ("Short", 100, "BarNum = 40", "BarNum = 200") + "    Allocation: 20000\n    Compounded: True\n")
    with pytest.raises(ValueError, match="nothing after the first trade day"):
        ask(script, data)


def test_an_account_that_touches_zero(tmp_path):
    closes = np.r_[np.full(40, 100.0), np.linspace(100, 200, 40), np.linspace(200, 90, 200), np.tile([90, 91], 100)]
    data, script = bars(tmp_path / "b.csv", {"SPY": closes}, closes), tmp_path / "s.rts"
    text = HOLD % ("Short", 100, "BarNum = 10", "BarNum = 400") + "    EntryTime: ThisClose\n"
    script.write_text(text)
    with pytest.raises(ValueError, match="fell to zero or below"):
        ask(script, data)
    script.write_text(text + "    Compounded: False\n")  # counted on the starting money, all but the exposure goes on
    assert "held_as_much_annual" not in answers(ask(script, data))["market"]["numbers"]


def test_a_short_script_holds_less_than_none_of_the_market():
    moves = pd.Series(np.r_[0.0, np.tile([0.01, -0.02], 100)], index=DAYS[:201])
    facts = {"days": -1.5 * moves.iloc[1:], "base": DAYS[0], "compounded": True, "fall_of_start": False, "net_exposure": -1.5}
    numbers = _market(facts, "SPY", 100 * (1 + moves).cumprod())["numbers"]
    assert numbers["held_as_much_annual"] == pytest.approx(numbers["annual"]) and numbers["average_net_exposure_pct"] == pytest.approx(-150)


def test_a_book_on_fixed_capital_falls_in_parts_of_its_start():
    curve = np.r_[np.linspace(1, 2, 51), np.linspace(2, 1.5, 51)[1:]]
    days = pd.Series(np.diff(curve), index=DAYS[1:len(curve)])
    close = pd.Series(100 + np.arange(len(curve)) % 7, index=DAYS[:len(curve)])
    falls = [_market({"days": days, "base": DAYS[0], "compounded": False, "fall_of_start": start}, "start", close)["numbers"]
             for start in (True, False)]  # a benchmark of that name leaves the dates of its falls alone
    assert [numbers["worst_fall"] for numbers in falls] == [pytest.approx(50), pytest.approx(25)]
    assert falls[0]["benchmark_worst_fall"] == falls[1]["benchmark_worst_fall"] == pytest.approx(100 * 6 / 106)
    spread = [bootstrap_ranges(days, compounded=False, fall_of_start=start)["max_dd"]["p50"] for start in (True, False)]
    assert spread[0] > spread[1] + 0.02
    assert falls[0]["falls"][0]["start"] == DAYS[6].date().isoformat() and set(falls[0]["falls"][0]["returns"]) == {"this script", "start"}


@pytest.mark.parametrize("compounded", ["True", "False"])
def test_every_answer_shows_the_worst_fall_the_report_shows(tmp_path, compounded):
    closes = 100 * np.r_[np.linspace(1, 3, 200), np.linspace(3, 1.8, 100)] * np.tile([1, 1.001], 150)
    data, script = bars(tmp_path / "b.csv", {"SPY": closes}), tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 100, "BarNum = 1", "0") + f"    Compounded: {compounded}\n")
    result = ask(script, data, copies=2)
    fall = result["book"]["max_drawdown_pct"]
    assert answers(result)["market"]["numbers"]["worst_fall"] == pytest.approx(fall, rel=0.01)
    assert answers(result)["resamples"]["numbers"]["own"]["worst_fall"] * 100 == pytest.approx(fall)


def test_the_deepest_falls_run_from_a_high_to_a_low():
    curve = np.array([1, 0.9, 0.95, 0.7, 1.1, 1.08, 1.2, 0.6, 0.8])  # 30%, 2% (left out), 50% not over yet
    assert _falls(curve) == [(0, 3), (6, 7)] and _falls(np.ones(5)) == []
    assert longest_wait(curve) == 3 and longest_wait(np.arange(1, 5)) == 0 and longest_wait(np.array([2, 1, 1])) == 2


def setting(early, late, seed):
    noise = np.random.default_rng(seed).normal(0, 1e-5, 1000)
    returns = pd.Series(np.r_[np.full(500, early), np.full(500, late)] + noise, index=DAYS[:1000])
    return {"days": returns, "returns": returns, "compounded": True, "base": DAYS[0] - pd.offsets.BDay()}


def test_settings_that_led_early_and_lost_later_are_named():
    entries = [day.date().isoformat() for day in DAYS[:1000:40]]
    fitted = [setting(0.002, -0.0005, i) for i in range(6)] + [setting(0.0001, 0.0004, i) for i in range(6, 30)]
    halves = _halves([setting(0.002, -0.0005, 99), *fitted], entries)
    assert halves["leaders"] == 6 and halves["leaders_late"] < -10 and halves["middle_late"] > 5
    same = _halves([setting(0.001, 0.001, 99), *(setting(0.0001 * i, 0.0001 * i, i) for i in range(23))], entries)
    assert same["leaders_late"] > same["middle_late"] + 10
    first = setting(0.001, 0.001, 99)
    flat, middle = _halves([first, *fitted], entries), DAYS[499]  # each half grows from the close before it
    for side, returns, start in (("early", first["days"][:500], first["base"]), ("late", first["days"][500:], middle)):
        assert flat[side][0] == pytest.approx(100 * ((1 + returns).prod() ** (365.25 / (returns.index[-1] - start).days) - 1))
    assert _halves([setting(0.002, 0, 99), *fitted], entries[:5]) is None  # too few trades
    assert _halves([setting(0.002, 0, 1)] * 31, entries) is None  # every copy made the same trades


def test_a_month_end_effect_shows_on_the_other_days(tmp_path):
    days = pd.bdate_range("2020-01-01", periods=700)
    last = np.r_[days.month[1:] != days.month[:-1], False]
    closes = 100 * np.cumprod(1 + np.where(np.r_[False, last[:-1]], 0.02, -0.0005))  # up on the first day of a month
    data = bars(tmp_path / "b.csv", {"AAA": closes})
    script = tmp_path / "s.rts"
    script.write_text(HEAD + "Data:\n    Turn: EndOfMonth\nStrategy: S\n    Side: Long\n    Quantity: 100\n    QtyType: Percent\n    EntrySetup: Turn\n"
                      "    EntryTime: ThisClose\n    ExitRule: BarsHeld >= 1\n    ExitTime: ThisClose\n")
    result = ask(script, data, copies=2)
    days = answers(result)["day"]["numbers"]["days"]
    assert [row["day"].split()[0] for row in days] == ["as", "5", "10", "15"]
    assert days[0]["annual_return_pct"] > 20 and all(row["annual_return_pct"] < 0 and row["trades"] > 28 for row in days[1:])
    assert "tries of this script: 4" in result["tries"]  # the script and its three other days (it has no number to move)
    assert "tries of this script: 4" in ask(script, data, copies=2)["tries"]


def test_the_word_moves_in_rules_only_and_an_own_item_of_that_name_stops_it(tmp_path):
    from photontest.research.robust import _other_days
    from photontest.rts_variants import _snapshot

    script = tmp_path / "s.rts"
    text = (HOLD % ("Long", 10, "EndOfWeek and C > O", "endofweek[1]")) + "    CashInOut: IF(EndOfWeek, 10, 0)\n"
    jobs = _other_days(_snapshot(script, text)[2], {})
    assert [job["variant_id"] for job in jobs] == ["Monday", "Tuesday", "Wednesday", "Thursday"]
    monday = "(EndOfDay and DayOfWeek = 1)"
    assert f"EntrySetup: {monday} and C > O" in jobs[0]["execution_text"] and f"ExitRule: {monday}[1]" in jobs[0]["execution_text"]
    assert "CashInOut: IF(EndOfWeek, 10, 0)" in jobs[0]["execution_text"]
    assert _other_days(_snapshot(script, HOLD % ("Long", 10, "C > O", "0"))[2], {}) == []
    assert _other_days(_snapshot(script, HOLD % ("Long", 10, 'Symbol <> "EndOfWeek"', "0"))[2], {}) == []  # a text
    month = _other_days(_snapshot(script, HOLD % ("Long", 10, "EndOfMonth", "1"))[2], {})
    assert "EntrySetup: (EndOfDay and TradingDaysLeftInMonth = 5)\n" in month[0]["execution_text"] and len(month) == 3
    item = _other_days(_snapshot(script, "Data:\n    File: EndOfWeek\n" + HOLD % ("Long", 10, "File", "0") + "    Notes: EndOfWeek\n")[2], {})
    assert f"File: {monday}\n" in item[0]["execution_text"] and "Notes: EndOfWeek" in item[0]["execution_text"]
    count = _other_days(_snapshot(script, HOLD % ("Long", 10, "EndOfWeek", "0") + "    MaxSetups: IF(EndOfWeek, 2, 1)\n")[2], {})
    assert f"MaxSetups: IF({monday}, 2, 1)" in count[0]["execution_text"]
    assert _other_days(_snapshot(script, HOLD % ("Long", 10, "C > O", "0") + "    FeesList: EndOfWeek/fees.csv\n")[2], {}) == []
    template = "Template: EndOfWeek\n    ExitRule: 1\n"
    assert _other_days(_snapshot(script, (HOLD % ("Long", 10, "C > O", "0")).replace("Strategy:", template + "Strategy:")
                                 + "    Using: EndOfWeek\n")[2], {}) == []  # a name
    target = (HOLD % ("Long", 10, "C > O", "0")) + "    TargetNextOpen: EndOfWeek\n"
    assert len(_other_days(_snapshot(script, target)[2], {})) == 4
    node = 'Node: EndOfWeek\n    Slot: CloseToClose\n    Parts: Leaf("m:leaf")\n'  # its weights, not the day
    assert _other_days(_snapshot(script, target.replace("Strategy:", node + "Strategy:"))[2], {}) == []
    symbols = (HOLD % ("Long", 10, "EndOfWeek", "0")) + "    Symbols: EndOfWeek, SPY\n"
    assert "Symbols: EndOfWeek, SPY\n" in _other_days(_snapshot(script, symbols)[2], {})[0]["execution_text"]
    for own in ("EndOfWeek", "DayOfWeek", "TradingDaysLeftInMonth", "EndOfDay"):
        assert _other_days(_snapshot(script, text.replace("Strategy:", f"Data:\n    {own}: 5\nStrategy:"))[2], {}) == []
    assert _other_days(_snapshot(script, text)[2], {}, ("C", "DayOfWeek")) == []  # a column of the data


def test_hourly_bars_act_once_on_another_day_and_hold_what_they_hold_at_the_close(tmp_path):
    hours = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in pd.bdate_range("2024-01-01", periods=80) for hour in range(10, 17)])
    closes = 100 * np.cumprod(1 + np.random.default_rng(7).normal(0, 0.002, len(hours)))
    data, script = tmp_path / "h.csv", tmp_path / "s.rts"
    pd.DataFrame({"Date": hours.date, "Time": hours.strftime("%H:%M"), "Symbol": "SPY", "Open": closes, "High": closes * 1.001,
                  "Low": closes * 0.999, "Close": closes, "Volume": 1000}).to_csv(data, index=False)

    def run(entry, leave, more="    EntryTime: ThisClose\n    ExitTime: ThisClose\n"):
        script.write_text(f"Import:\n    DataSource: CSV\n    CSVFile: {data}\n    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume\n"
                          "    BarSize: Hourly\n    BarTimes: Start\n    ImportMode: Full\n" + HEAD + "    BarSize: Hourly\n"
                          + (HOLD % ("Long", 100, entry, leave)).removeprefix(HEAD)
                          + more)
        return answers(ask(script, None, copies=2))

    days = run("EndOfWeek", "BarsHeld >= 1")["day"]["numbers"]["days"]
    assert len(days) == 5 and all(abs(row["trades"] - 16) <= 1 for row in days)  # one a week
    assert run("SessionBarNum = 2", "SessionBarNum = 4")["market"]["numbers"].get("held_as_much_annual") is None  # flat at every close
    # In from the first day to the 72nd of 80: 71 closes, of all its money, or of its shares' worth on the starting money.
    held = {"": 100 * 71 / 80, "    Compounded: False\n": 100 * closes[6::7][:71].sum() / closes[1] / 80}
    for more, percent in held.items():
        for start in ("", "    StartPercent: 50\n"):
            numbers = run("BarNum = 1", "BarNum = 500", more + start)["market"]["numbers"]
            assert numbers["average_net_exposure_pct"] == pytest.approx(percent, abs=0.5)


def test_without_the_best_symbol(tmp_path):
    ramp = lambda up: 100 * np.cumprod(1 + np.tile([up, up, -0.004], 200))
    data = bars(tmp_path / "b.csv", {"UP": ramp(0.01), "FLAT": ramp(0.003)})
    script = tmp_path / "s.rts"
    script.write_text(HOLD % ("Long", 10, "BarNum % 9 = 3", "BarsHeld >= 3"))
    numbers = answers(ask(script, data))["best_trades"]["numbers"]
    assert numbers["best_symbol"] == "UP" and 0 < numbers["left_without_symbol"] < numbers["closed_profit"] / 2
