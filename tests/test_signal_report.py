"""photontest signal: honest errors first (pure noise), then planted effects, look-ahead, delistings, few symbols."""
import json
import os
import re

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from scipy.signal import lfilter

import photontest as pt
from photontest.cli import main
from photontest.learn.fit import _rank_ic
from photontest.realtest_execution import run_rts
from photontest.research.signal_report import (
    _date_mean, _event, _groups, _measured, _near, _outcomes, _own_other_days, _settlements, long_run_error)

RUST = {"core": "rust_only"}
DRAWS = int(os.environ.get("PHOTONTEST_SIGNAL_DRAWS", 100))  # run once with 1,000
AHEAD = 20


def lasting(rng, days, symbols, memory):
    """Values that keep ``memory`` of the day before."""
    return lfilter([1], [1, -memory], rng.normal(size=(days + 300, symbols)), axis=0)[300:]


def noise(rng, days, symbols, memory=0.2):
    """Daily moves without any edge: a shared market, calm and wild months, a fifth of a move carried into the next day."""
    size = 0.01 * np.exp(lasting(rng, days, 1, 0.97) * 0.15)
    moves = rng.normal(size=(days, symbols)) * size * 0.8 + rng.normal(size=(days, 1)) * size
    return lfilter([1], [1, -memory], moves, axis=0)


def ahead(returns, bars=AHEAD):
    """The return of the ``bars`` bars after each bar."""
    total = np.vstack([np.zeros(returns.shape[1]), np.cumsum(np.log1p(returns), axis=0)])
    out = np.full(returns.shape, np.nan)
    out[:len(returns) - bars] = np.expm1(total[bars + 1:] - total[1:len(returns) - bars + 1])
    return out


def spread(x, y):
    cells, groups = _groups(x, np.isfinite(x))
    return _date_mean(y, cells == groups - 1) - _date_mean(y, cells == 0)


def ranked(days, symbols, memory, spoiled=False, correlation=False):
    def draw(rng, bars=AHEAD, carried=0.2):
        x, y = lasting(rng, days, symbols, memory), ahead(noise(rng, days, symbols, carried), bars)
        if memory == 1:  # one order for good: a fixed pair, or a value such as size
            x = np.tile(rng.permutation(symbols).astype(float), (days, 1))
        if spoiled:  # ties, single gaps and whole gaps
            x = np.round(x)
            x[rng.random(x.shape) < 0.1] = np.nan
            for _ in range(5):
                start = rng.integers(0, days - 60)
                x[start:start + rng.integers(5, 60)] = np.nan
        return _measured(_rank_ic(x, y, np.isfinite(x) & np.isfinite(y)) if correlation else spread(x, y), bars)
    return draw


def weeks(days, symbols, count, each):
    def draw(rng, bars=AHEAD, carried=0.2):
        y, event = ahead(noise(rng, days, symbols, carried), bars), np.zeros((days, symbols), dtype=bool)
        for week in rng.integers(0, (days - AHEAD) // 5 - 1, count):
            event[week * 5 + rng.integers(0, 5, each), rng.integers(0, symbols, each)] = True
        if symbols == 1:
            series, at = _own_other_days(y[:, 0], event[:, 0], np.ones(days, dtype=bool))
            return _measured(series, bars, at)
        return _measured(_date_mean(y, event) - _date_mean(y, ~event), bars)
    return draw


def seasons(rng, days, symbols, length=12, every=61):
    """One dated event for every symbol in the first ``length`` days of every season, as earnings come."""
    event = np.zeros((days, symbols), dtype=bool)
    for start in range(20, days - length, every):
        event[start + rng.integers(0, length, symbols), np.arange(symbols)] = True
    return event


def reported(rng, bars=AHEAD, carried=0.2):
    y, event = ahead(noise(rng, 2500, 60, carried), bars), seasons(rng, 2500, 60, 25)
    return _measured(_date_mean(y, event) - _date_mean(y, ~event & ~_near(event, 0, bars)), bars)


CASES = {
    "20 symbols, new ranks each day": ranked(1500, 20, 0.0),
    "20 symbols, lasting ranks": ranked(1500, 20, 0.99),
    "20 symbols, lasting ranks, 2 years": ranked(500, 20, 0.99),
    "20 symbols, ties and gaps": ranked(1500, 20, 0.98, spoiled=True),
    "20 symbols, rank correlation": ranked(1500, 20, 0.99, correlation=True),
    "fixed pair": ranked(1500, 2, 1),
    "fixed pair, 2 years": ranked(500, 2, 1),
    "events in 8 weeks": weeks(2000, 20, 8, 10),
    "events in 20 weeks": weeks(2000, 20, 20, 5),
    "one symbol, events in 15 weeks": weeks(2000, 1, 15, 3),
    "one symbol, events in 30 weeks": weeks(2000, 1, 30, 3),
    "events in seasons, against symbols without one": reported,
}


@pytest.mark.parametrize("case", CASES)
def test_pure_noise_is_rarely_two_errors_from_zero(case):
    """Outcomes of 1 and 20 bars that overlap: |t| above 2 in at most 8% of the draws."""
    shares = []
    for bars, carried in ((1, 0.2), (20, 0.1), (20, 0.2)) if DRAWS > 100 else ((20, 0.2),):
        rng = np.random.default_rng(list(CASES).index(case) + 11)
        drawn = [CASES[case](rng, bars, carried) for _ in range(DRAWS)]
        far = [abs(m["errors_from_zero"]) > 2 for m in drawn if m["error"] is not None]
        assert len(far) > 0.5 * DRAWS and np.mean(far) <= 0.08, (bars, carried, np.mean(far))
        shares.append(f"{100 * np.mean(far):4.1f}%")
    if DRAWS > 100:
        print(f"\n{case:40} " + "  ".join(shares))


def test_events_at_regular_intervals_of_one_symbol_are_read_strictly_and_the_page_says_so(tmp_path):
    rng, far, days = np.random.default_rng(6), 0, np.arange(2000)
    for _ in range(100):
        series, at = _own_other_days(ahead(noise(rng, 2000, 1))[:, 0], days % 21 == 0, np.ones(2000, dtype=bool))
        far += abs(_measured(series, AHEAD, at)["errors_from_zero"]) > 2
    assert far <= 2
    script = tmp_path / "one.rts"
    script.write_text(SCRIPT.replace("    SetupScore: Mom\n", ""))
    assert "strict side" in " ".join(answers(ask(script, panel(tmp_path / "one.csv", symbols=1), bars=(5,)))["events"]["notes"])


def test_learns_own_window_would_be_too_narrow():
    """Why the report does not use Learn's error on the same noise."""
    from photontest.learn.report import _newey_west

    rng, far = np.random.default_rng(5), 0
    for _ in range(200):
        per_date = spread(lasting(rng, 500, 20, 0.99), ahead(noise(rng, 500, 20)))
        far += abs(np.nanmean(per_date) / _newey_west(per_date, AHEAD + 1)) > 2
    assert far / 200 > 0.08


def test_a_planted_effect_comes_back_within_its_error():
    rng, inside, seen = np.random.default_rng(3), 0, 0
    drift = np.linspace(-0.0006, 0.0006, 20)
    true = np.expm1(20 * drift[16:]).mean() - np.expm1(20 * drift[:4]).mean()
    for _ in range(100):
        order = rng.permutation(20)
        x, y = np.tile(order.astype(float), (1000, 1)), ahead(noise(rng, 1000, 20) + drift[order])
        m = _measured(spread(x, y), AHEAD)
        inside += abs(m["value"] - true) <= 2 * m["error"]
        seen += m["errors_from_zero"] > 2
    assert inside >= 90 and seen >= 50


def test_few_or_bunched_dates_get_no_error():
    series = np.full(1000, np.nan)
    series[::60] = 1.0  # 17 dates, far apart
    assert long_run_error(series, 5)[0] is None
    series[:] = np.nan
    series[100:160] = np.random.default_rng(1).normal(size=60)  # 60 dates in 3 stretches of 20 bars
    error, stretches = long_run_error(series, 20)
    assert error is None and stretches == 3
    assert long_run_error(series, 5)[0] is not None  # 12 stretches of 5 bars


@pytest.mark.parametrize("symbols, groups", [(2, 2), (8, 2), (9, 3), (20, 5), (50, 10)])
def test_groups_by_size_and_ties_share_a_group(symbols, groups):
    x = np.tile(np.arange(symbols, dtype=float), (3, 1))
    x[2] = 7.0  # all tied: no top and no bottom
    cells, made = _groups(x, np.isfinite(x))
    assert made == groups and cells[0, 0] == 0 and cells[0, -1] == groups - 1
    assert not {0, groups - 1} & set(cells[2])


# --- whole scripts ---------------------------------------------------------------------------------------------------

SCRIPT = """Settings:
    StartDate: Earliest
    EndDate: Latest
Data:
    Mom: ROC(C, 10)
    Up: C > MA(C, 5)
Strategy: Rank
    Side: Long
    Quantity: 20
    QtyType: Percent
    EntrySetup: Up
    SetupScore: Mom
    ExitRule: BarsHeld >= 3
    Slippage: 0.0005 * FillPrice
"""


def panel(path, symbols=6, days=300, seed=2, closes=None):
    if closes is not None:
        days, symbols = closes.shape
    rng, dates = np.random.default_rng(seed), pd.bdate_range("2022-01-03", periods=days)
    lines = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for j in range(symbols):
        close = 50 * np.cumprod(1 + rng.normal(0.0003, 0.015, days)) if closes is None else closes[:, j]
        for t, date in enumerate(dates):
            if np.isfinite(close[t]):
                o = close[t - 1] if t and np.isfinite(close[t - 1]) else close[t]
                lines.append(f"{date.date()},S{j},{o:.6f},{max(o, close[t]) * 1.001:.6f},{min(o, close[t]) * 0.999:.6f},"
                             f"{close[t]:.6f},1000000")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture
def case(tmp_path):
    script = tmp_path / "rank.rts"
    script.write_text(SCRIPT)
    return script, panel(tmp_path / "bars.csv")


def ask(script, data, *args, **kwargs):
    return pt.signal(script, *args, data=data, engine_options=RUST, **kwargs)


def answers(result):
    return {answer["id"]: answer for answer in result["answers"]}


def prices(data, column="Close"):
    return pd.read_csv(data, parse_dates=["Date"]).pivot(index="Date", columns="Symbol", values=column)


def test_a_number_gives_groups_from_the_next_open(case):
    script, data = case
    result = ask(script, data, bars=(1, 5))
    assert (result["item"], result["formula"], result["kind"]) == ("Rank.SetupScore", "Mom", "number")
    score, opens = prices(data) / prices(data).shift(10) - 1, prices(data, "Open")
    after = opens.shift(-6) / opens.shift(-1) - 1
    keep = score.notna().all(axis=1) & after.notna().all(axis=1)
    top, bottom = (after[keep].to_numpy()[np.arange(keep.sum()), pick(score[keep].to_numpy(), axis=1)] for pick in (np.argmax, np.argmin))
    five = answers(result)["groups"]["numbers"]["bars"]["5"]
    assert five["average"] == pytest.approx([bottom.mean(), top.mean()], abs=1e-7)
    assert five["top_minus_bottom"]["value"] == pytest.approx((top - bottom).mean(), abs=1e-7)
    assert five["after_twice_the_cost"] == pytest.approx(
        five["top_minus_bottom"]["value"] - 2 * (five["highest_replaced"] + five["lowest_replaced"]) * result["cost_per_fill_at_2x"])
    assert result["cost_per_fill_at_2x"] == pytest.approx(2 * result["cost_per_fill"], rel=0.05)
    assert result["cost_per_fill"] == pytest.approx(0.0005, rel=0.2)
    text = json.dumps(result).casefold()
    for word in ("predict", "significant", "works", "trust"):
        assert word not in text


def test_the_condition_is_the_one_the_test_enters_on(case):
    script, data = case
    result = ask(script, data, "Rank.EntrySetup", bars=(1, 5))
    events = answers(result)["events"]
    assert events["title"] == "Event return comparison" and result["kind"] == "condition"
    up = prices(data) > prices(data).rolling(5).mean()
    assert events["numbers"]["events"] == int(up.to_numpy().sum())
    trades = run_rts(script, data=data, engine_options=RUST).results[0]["trades"]
    assert trades and all(up.iloc[trade["entry_date"] - 1][trade["symbol"]] for trade in trades)
    assert set(answers(result)["path"]["numbers"]) >= {"-5", "-1", "1", "20"}
    assert ask(script, data, "up", bars=(5,))["kind"] == "condition" and ask(script, data, "Mom", bars=(5,))["kind"] == "number"


def test_the_close_for_a_script_that_trades_there(case):
    script, data = case
    script.write_text(SCRIPT.replace("    ExitRule", "    EntryTime: ThisClose\n    ExitRule"))
    result = ask(script, data, bars=(1,))
    close = prices(data)
    score, after = close / close.shift(10) - 1, close.shift(-1) / close - 1
    keep = score.notna().all(axis=1) & after.notna().all(axis=1)
    top = after[keep].to_numpy()[np.arange(keep.sum()), score[keep].to_numpy().argmax(axis=1)]
    assert answers(result)["groups"]["numbers"]["bars"]["1"]["average"][1] == pytest.approx(top.mean(), rel=1e-5)
    assert "the close of the signal bar" in result["outcome"]


def test_a_formula_that_reads_tomorrow_is_refused(case):
    script, data = case
    for formula, words in (("C[-1] / C - 1", "has not come yet"), ("FwdRet(1)", "FwdRet")):
        script.write_text(SCRIPT.replace("ROC(C, 10)", formula))
        with pytest.raises(Exception, match=words):
            ask(script, data)


def test_values_that_change_when_later_bars_go_are_refused(case, monkeypatch):
    """A column from outside can hold tomorrow's value: no word in the formula shows it, the cut copy does."""
    from photontest.research import signal_report

    original = signal_report._prepared

    def peeking(*args):
        made = original(*args)
        return {**made, "x": np.vstack([made["x"][1:], made["x"][-1:]])}

    monkeypatch.setattr(signal_report, "_prepared", peeking)
    with pytest.raises(ValueError, match="reads later bars: its value on 2022-06-20 changes"):
        ask(*case)


def test_the_values_are_the_same_on_a_cut_copy(case, monkeypatch):
    from photontest.research import signal_report

    seen, original = [], signal_report._prepared
    monkeypatch.setattr(signal_report, "_prepared", lambda *args: seen.append(original(*args)) or seen[-1])
    ask(*case)
    full, *cut = seen
    assert [len(made["x"]) for made in cut] == [121, 211, 298]
    assert all(np.allclose(full["x"][:len(made["x"])], made["x"], equal_nan=True) for made in cut)


def test_extern_reads_another_symbol_as_in_a_test(case):
    script, data = case
    script.write_text(SCRIPT.replace("C > MA(C, 5)", "Extern($S0, C > MA(C, 5)) and Symbol != $S0"))
    events = answers(ask(script, data, "Rank.EntrySetup", bars=(1,)))["events"]["numbers"]
    close = prices(data)["S0"]
    assert events["events"] == 5 * int((close > close.rolling(5).mean()).sum())


def test_one_symbol_is_compared_with_its_own_other_days(tmp_path):
    script = tmp_path / "one.rts"
    script.write_text(SCRIPT.replace("    SetupScore: Mom\n", ""))
    numbers = answers(ask(script, panel(tmp_path / "one.csv", symbols=1), bars=(1, 5)))["events"]["numbers"]
    assert numbers["against"] == "its own other days" and numbers["bars"]["5"]["difference"]["error"] > 0
    frame = pd.read_csv(tmp_path / "one.csv")
    up, after = frame["Close"] > frame["Close"].rolling(5).mean(), frame["Open"].shift(-2) / frame["Open"].shift(-1) - 1
    assert numbers["bars"]["1"]["difference"]["value"] == pytest.approx(after[up].mean() - after[~up & (frame.index >= 4)].mean(), abs=2e-4)


def test_two_symbols_are_a_pair_without_a_rank_correlation(tmp_path):
    script = tmp_path / "two.rts"
    script.write_text(SCRIPT)
    numbers = answers(ask(script, panel(tmp_path / "two.csv", symbols=2), bars=(5,)))["groups"]["numbers"]
    assert numbers["groups"] == ["lowest", "highest"]
    assert numbers["bars"]["5"]["rank_correlation"]["value"] is None and numbers["bars"]["5"]["top_minus_bottom"]["error"] > 0


def outcome(prices, wait, bars, settled=()):
    prices = np.asarray(prices, dtype=float).reshape(-1, 1)
    return _outcomes(prices, np.isfinite(prices), wait, bars, list(settled))


def test_a_payout_belongs_to_a_position_that_reached_the_settlement():
    """Codex: bought at 10 on Tuesday, no quote on Wednesday, 0 paid on Thursday."""
    opens = [9.0, 10.0, np.nan, np.nan, np.nan]
    dates = pd.bdate_range("2024-01-01", periods=5)
    facts = {"A": {"delist_date": "2024-01-04", "delist_price": 0.0}}
    settled, unknown = _settlements(np.array(opens).reshape(-1, 1), dates, ["A"], facts)
    assert settled == [(0, 1, 3, 0.0)] and unknown == []
    one, counts = outcome(opens, 1, 1, settled)
    assert np.isnan(one[0, 0]) and counts["missing"] >= 1 and counts["settled"] == 0  # Wednesday has no price
    two, counts = outcome(opens, 1, 2, settled)
    assert two[0, 0] == -1 and counts["settled"] == 1
    # A delisting without a price settles at the last close, an ending without a date at nothing.
    assert _settlements(np.array(opens).reshape(-1, 1), dates, ["A"], {"A": {"delist_date": "2024-01-02"}})[0] == [(0, 1, 2, 10.0)]
    assert _settlements(np.array(opens).reshape(-1, 1), dates, ["A"], {}) == ([], [(0, 1)])
    # A hole in the middle stays a hole.
    assert np.isnan(outcome([10.0, 11.0, np.nan, 12.0], 0, 1)[0][1, 0])


def test_missing_outcomes_are_counted(case, tmp_path):
    closes = 50 * np.cumprod(1 + np.random.default_rng(4).normal(0, 0.01, (300, 6)), axis=0)
    closes[200:, 1] = np.nan
    counted = answers(ask(case[0], panel(tmp_path / "gone.csv", closes=closes), bars=(5,)))["data"]
    assert counted["numbers"]["bars"]["5"]["unknown_ending"] == 6 and "without a delisting date" in " ".join(counted["notes"])


def test_next_close_is_bought_and_sold_at_the_close(case):
    """Codex: Tuesday opens at 100 and closes at 120, Wednesday opens at 110 and closes at 120: 0%, not +10%."""
    assert outcome([90.0, 120.0, 120.0, 130.0], 1, 1)[0][0, 0] == 0
    script, data = case
    script.write_text(SCRIPT.replace("    ExitRule", "    EntryTime: NextClose\n    ExitRule"))
    result = ask(script, data, bars=(1,))
    close = prices(data)
    score, after = close / close.shift(10) - 1, close.shift(-2) / close.shift(-1) - 1
    keep = score.notna().all(axis=1) & after.notna().all(axis=1)
    top = after[keep].to_numpy()[np.arange(keep.sum()), score[keep].to_numpy().argmax(axis=1)]
    assert answers(result)["groups"]["numbers"]["bars"]["1"]["average"][1] == pytest.approx(top.mean(), abs=1e-7)
    assert "the next bar's close" in result["outcome"]


def test_an_entry_the_report_cannot_price_is_refused_by_name(case):
    script, data = case
    script.write_text(SCRIPT.replace("    ExitRule", "    EntryLimit: C * 0.98\n    ExitRule"))
    with pytest.raises(ValueError, match="Rank enters with EntryLimit.*Pick a Data or Library item"):
        ask(script, data)
    assert ask(script, data, "Mom", bars=(1,))["kind"] == "number"


def test_outside_values_are_called_unverified(case, tmp_path):
    script, data = case
    (tmp_path / "news.csv").write_text("Date,Symbol,Type,Value\n" + "".join(
        f"{day.date()},S{i % 6},1,1\n" for i, day in enumerate(pd.bdate_range("2022-02-01", periods=50, freq="4B"))))
    script.write_text(SCRIPT.replace("Settings:", "Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n    CSVFields: Date, Symbol, Open, "
                                     "High, Low, Close, Volume\n    EventListFile: news.csv\nSettings:", 1)
                      .replace("    Up: C > MA(C, 5)", "    News: Event(1)\n    Up: News > 0 and C > MA(C, 5)"))
    said = answers(ask(script, None, "Rank.EntrySetup", bars=(5,)))["events"]
    assert "timing not verified" in said["look_closer"] and "Event(1)" in said["look_closer"]
    assert "timing" not in (answers(ask(script, None, "Mom", bars=(5,)))["groups"]["look_closer"] or "")
    pd.read_csv(data)[["Date", "Symbol"]].assign(Short=1.5).to_csv(tmp_path / "short.csv", index=False)
    kept = script.read_text()
    script.write_text(SCRIPT.replace("    Mom: ROC(C, 10)", "    DataValueFile: short.csv\n    Short: #DataValueFile\n    Mom: ROC(C, 10) * Short"))
    assert "timing not verified: Short" in answers(ask(script, data, bars=(5,)))["groups"]["look_closer"]
    script.write_text(kept)
    # With a release time on every event the loader puts it on the first bar that could know it.
    lines = (tmp_path / "news.csv").read_text().splitlines()
    (tmp_path / "news.csv").write_text("\n".join([lines[0] + ",Time", *(line + ",after_close" for line in lines[1:])]) + "\n")
    assert "timing" not in (answers(ask(script, None, "Rank.EntrySetup", bars=(5,)))["events"]["look_closer"] or "")


def test_the_costs_count_both_groups_the_side_and_the_rounding(case):
    from photontest.research.signal_report import _ranked

    # The highest stays, the lowest changes every bar: half of the trading is still paid.
    x = np.tile(np.arange(9.0), (100, 1))
    x[::2, 0], x[::2, 3] = 3, 0
    y = np.random.default_rng(1).normal(0.001, 0.01, x.shape)
    numbers = _ranked(x, np.ones(x.shape, dtype=bool), {1: (y, 1)}, pd.bdate_range("2022-01-03", periods=100), 0.002)[0]["numbers"]["bars"]["1"]
    assert numbers["highest_replaced"] == 0 and numbers["lowest_replaced"] == pytest.approx(1 / 3)
    assert numbers["after_twice_the_cost"] == pytest.approx(numbers["top_minus_bottom"]["value"] - 2 * 0.002 / 3)
    script, data = case
    long = answers(ask(script, data, "Rank.EntrySetup", bars=(5,)))["events"]
    script.write_text(SCRIPT.replace("Side: Long", "Side: Short"))
    short = answers(ask(script, data, "Rank.EntrySetup", bars=(5,)))["events"]
    cost = lambda a: a["numbers"]["bars"]["5"]
    assert cost(short)["difference"]["value"] == cost(long)["difference"]["value"]
    assert cost(short)["after_twice_the_cost"] == pytest.approx(-cost(long)["after_twice_the_cost"] - 4 * 0.001, rel=0.05)
    assert any("a short trade" in row[0] for row in short["table"][1])
    assert cost(answers(ask(script, data, "up", bars=(5,)))["events"])["after_twice_the_cost"] is None  # an item has no side
    # A fixed amount per order is no rate per fill, and four basis points of a 10 dollar price round to nothing at 1x.
    script.write_text(SCRIPT.replace("Slippage: 0.0005 * FillPrice", "Commission: If(Symbol = $S0, 200, 0.01)"))
    result = ask(script, data, bars=(5,))
    assert result["cost_per_fill_at_2x"] is None and "no line after costs" in " ".join(answers(result)["data"]["notes"])


NEWS = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    EventListFile: news.csv
Data:
    News: Event(7) > 0
    Known: Event(7)
Strategy: After
    Side: Long
    Quantity: 2
    QtyType: Percent
    EntrySetup: News
    ExitRule: BarsHeld >= 5
"""


def season_book(folder, symbols=30, days=700):
    """Events in seasons: +3% at the open of the day, +0.1% on each of the next five days, half of them told after the close before.
    Everybody else moves with the market."""
    import pandas_market_calendars as mcal

    rng = np.random.default_rng(8)
    dates = mcal.get_calendar("NYSE").valid_days("2021-01-04", "2024-12-31")[:days].tz_localize(None)
    event = seasons(rng, days, symbols)
    within = rng.normal(0, 0.003, (days, symbols)) + rng.normal(0, 0.008, (days, 1))
    for later in range(1, 6):
        within[later:] += 0.001 * event[:-later]
    close = 50 * np.cumprod((1 + within) * (1 + 0.03 * event), axis=0)
    opens = np.vstack([np.full(symbols, 50.0), close[:-1]]) * (1 + 0.03 * event)
    lines = [f"{date.date()},S{j},{o:.6f},{max(o, c):.6f},{min(o, c):.6f},{c:.6f},1000000"
             for t, date in enumerate(dates) for j, (o, c) in enumerate(zip(opens[t], close[t]))]
    (folder / "bars.csv").write_text("\n".join(["Date,Symbol,Open,High,Low,Close,Volume", *lines]) + "\n")
    told = [(f"{dates[t - 1].date()}", j, "after_close") if (t + j) % 2 else (f"{dates[t].date()}", j, "before_open") for t, j in np.argwhere(event)]
    (folder / "news.csv").write_text("\n".join(["Date,Symbol,Type,Value,Time", *(f"{day},S{j},7,1,{time}" for day, j, time in told)]) + "\n")
    return event


@pytest.mark.parametrize("timing, true", [("NextOpen", 0.005), ("NextClose", 0.004), ("ThisClose", 0.005)])
def test_a_dated_event_is_compared_with_symbols_that_have_none_nearby(tmp_path, timing, true):
    """All report in the same twelve days, so the other symbols are full of events of their own: against them the rise is a fall."""
    event = season_book(tmp_path)
    script = tmp_path / "news.rts"
    script.write_text(NEWS + f"    EntryTime: {timing}\n")
    found = answers(ask(script, None, "After.EntrySetup", bars=(1, 5)))
    numbers, path = found["events"]["numbers"], found["path"]["numbers"]
    five = numbers["bars"]["5"]["difference"]
    assert five["value"] == pytest.approx(true, abs=0.0012) and five["errors_from_zero"] > 2
    assert path["0"] == pytest.approx(0.03, abs=0.001) and path["-5"] == pytest.approx(0, abs=0.002)
    assert path["5"] == pytest.approx(0.005, abs=0.0012)
    assert numbers["events"] == event.sum() and numbers["event_dates"] == event.any(axis=1).sum()
    # A longer column has fewer days with such a symbol, and says how many.
    assert numbers["bars"]["1"]["difference"]["dates"] > five["dates"] > 20 and numbers["path_dates"]["0"] > numbers["path_dates"]["10"]
    assert found["path"]["table"][0][4] == "day 0" and found["events"]["table"][1][4][0].strip() == "days compared"
    # The same events in a condition that is never true without one, and in one that is: there everybody stays in the comparison.
    script.write_text(script.read_text().replace("EntrySetup: News", "EntrySetup: News or C < 0"))
    assert answers(ask(script, None, "After.EntrySetup", bars=(5,)))["events"]["numbers"]["bars"]["5"] == numbers["bars"]["5"]
    script.write_text(script.read_text().replace("News or C < 0", "News or C < 0.9 * C[10]"))
    mixed = answers(ask(script, None, "After.EntrySetup", bars=(5,)))["events"]
    assert "also true on bars without an Event" in " ".join(mixed["notes"]) and mixed["numbers"]["bars"]["5"]["difference"]["value"] < -0.003


def test_the_guides_earnings_example_runs_and_prints_what_the_guide_shows(tmp_path, monkeypatch, capsys):
    guide = (Path(__file__).parents[1] / "docs/guides/IMPORT_REALTEST_SCRIPT.md").read_text(encoding="utf-8")
    part = guide[guide.index("### The days around earnings"):]
    python, script, command, shown = re.findall(r"^```\w+\n(.*?)^```", part, re.S | re.M)[:4]
    monkeypatch.chdir(tmp_path)
    exec(python, {})
    Path("earnings.rts").write_text(script)
    assert main(command.split()[1:]) == 0 and Path("earnings_report/signal.html").exists()
    printed = [line.rstrip() for line in capsys.readouterr().out.splitlines()]
    assert all(line.rstrip() in printed for line in shown.splitlines())


def test_one_symbol_with_dated_events_is_compared_with_its_days_far_from_them(tmp_path):
    season_book(tmp_path, symbols=1)
    (tmp_path / "news.rts").write_text(NEWS)
    found = answers(ask(tmp_path / "news.rts", None, "News", bars=(5,)))
    assert found["events"]["numbers"]["against"] == "its own other days without an event nearby"
    assert found["path"]["numbers"]["0"] == pytest.approx(0.03, abs=0.007)


def test_a_price_rule_keeps_every_other_symbol(tmp_path):
    """Who meets a price rule soon is known by what the price does meanwhile. On pure chance, leaving those out makes a fall of half a
    percent out of nothing; an event list beside a price rule does not."""
    def difference(event, close, dated):
        usable = np.ones(close.shape, dtype=bool)
        found = _event(event, usable, {5: (_outcomes(close, usable, 1, 5)[0], 5)}, dates, close, ((), ()), None, None, 1, dated)
        return 100 * found[0]["numbers"]["bars"]["5"]["difference"]["value"], found[0]["numbers"]["against"]

    dates, drawn = pd.bdate_range("2019-01-01", periods=1260), {"alone": [], "with an event": [], "peeking": []}
    for seed in range(12):
        rng = np.random.default_rng(seed)
        close = 100 * np.cumprod(1 + rng.normal(0, 0.015, (1260, 40)) + rng.normal(0, 0.008, (1260, 1)), axis=0)
        fell, dated = np.zeros(close.shape, dtype=bool), seasons(rng, 1260, 40)
        fell[10:] = close[10:] / close[:-10] - 1 < -0.06
        for name, event, days in (("alone", fell, None), ("with an event", fell & dated, dated), ("peeking", fell, fell)):
            drawn[name].append(difference(event, close, days)[0])
        assert difference(fell, close, dated) == difference(fell, close, None)  # reads an event too, but is true without one
        assert difference(fell & dated, close, dated)[1] == "other symbols on the day without an event nearby"
    error = {name: np.std(values, ddof=1) / 12 ** 0.5 for name, values in drawn.items()}
    assert abs(np.mean(drawn["alone"])) < 2.5 * error["alone"] and abs(np.mean(drawn["with an event"])) < 2.5 * error["with an event"]
    assert np.mean(drawn["peeking"]) < -0.4


def test_symbols_that_never_meet_are_no_comparison_and_the_page_counts_the_dates(tmp_path):
    """Codex: 80 dates of A, then 20 of B."""
    closes = np.full((200, 2), np.nan)
    closes[:120, 0], closes[120:, 1] = np.linspace(50, 60, 120), np.linspace(40, 50, 80)
    script = tmp_path / "never.rts"
    script.write_text(SCRIPT.replace("    SetupScore: Mom\n", ""))
    events = answers(ask(script, panel(tmp_path / "never.csv", closes=closes), bars=(5,)))["events"]
    assert events["numbers"]["against"] == "the other symbols on the same bars" and events["numbers"]["compared_dates"] == 0
    assert events["numbers"]["bars"]["5"]["difference"]["value"] is None
    assert "0 of them have another symbol to compare with" in " ".join(events["notes"])


def test_the_path_before_the_event_is_a_return_on_the_earlier_price(tmp_path):
    closes = np.column_stack([np.r_[np.full(30, 100.0), np.full(30, 200.0)], np.full(60, 50.0)])
    script = tmp_path / "jump.rts"
    script.write_text(SCRIPT.replace("    SetupScore: Mom\n", "").replace("C > MA(C, 5)", "C > 1.5 * C[1]"))
    path = answers(ask(script, panel(tmp_path / "jump.csv", closes=closes), bars=(1,)))["path"]["numbers"]
    assert path["-1"] == pytest.approx(1.0) and path["1"] == pytest.approx(0)


def test_the_field_decides_between_ranks_and_events_not_the_values(case):
    script, data = case
    script.write_text(SCRIPT.replace("SetupScore: Mom", "SetupScore: IF(C > MA(C, 5), 1, 0)").replace(
        "    Up: C", "    Flag: IF(C > O, 1, 0)\n    Same: Up\n    Up: C"))
    assert ask(script, data, bars=(5,))["kind"] == "number"
    assert ask(script, data, "Flag", bars=(5,))["kind"] == "number"
    assert ask(script, data, "Same", bars=(5,))["kind"] == "condition"


def test_a_learn_cannot_take_the_reports_permission():
    from photontest.learn.prepass import check_run
    spec = lambda alias: [{"alias": alias, "target": "FwdRet(1)", "features": ["Extern(SPY, C)"]}]
    for alias in ("SignalReportFormula", "Odds"):
        with pytest.raises(ValueError, match="Extern"):
            check_run(spec(alias), {})


def test_a_date_that_could_not_be_checked_is_said(case, monkeypatch):
    import sqlite3
    from photontest.research import trial_registry

    script, data = case
    run_rts(script, data=data, engine_options=RUST, holdout_start="2022-10-03")
    monkeypatch.setattr(trial_registry, "PATIENCE", 0.05)
    holder = sqlite3.connect(trial_registry.default_registry_path())
    holder.execute("BEGIN EXCLUSIVE")
    result = ask(script, data, bars=(5,))
    holder.close()
    assert "could not be checked" in result["holdout_note"] and "whole period" in result["holdout_note"]


def test_days_set_aside_stay_out(case):
    script, data = case
    run_rts(script, data=data, engine_options=RUST, holdout_start="2022-10-03")
    result = ask(script, data, bars=(5,))
    assert "2022-10-03" in result["holdout_note"] and "to 2022-09-30" in answers(result)["data"]["how"]


def test_look_closer_names_what_is_wrong():
    from photontest.research.signal_report import _ranked, _year_answer

    measured = {20: {"errors_from_zero": 2.5}}
    one = _year_answer({20: {2020: {"value": 0.09, "dates": 10}, 2021: {"value": 0.01, "dates": 10}, 2022: {"value": 0.02, "dates": 10}}}, measured, "x")
    assert one["look_closer"] == "2020 alone makes more than half of it at 20 bars"
    near = _year_answer({20: {2020: {"value": 0.09, "dates": 10}, 2021: {"value": -0.08, "dates": 10}, 2022: {"value": 0.0, "dates": 10}}},
                        {20: {"errors_from_zero": 0.1}}, "x")
    assert near["look_closer"] is None
    # Ranks that hold, while one symbol's crashes turn the money around: the two disagree; a fill of 50% eats the rest.
    rng = np.random.default_rng(1)
    x = np.tile(np.arange(10.0), (400, 1))
    y = x * 0.001 + rng.normal(0, 0.001, x.shape)
    y[::7, 9] = -0.5
    said = _ranked(x, np.ones(x.shape, dtype=bool), {1: (y, 1)}, pd.bdate_range("2022-01-03", periods=400), 0.5)[0]["look_closer"]
    assert "money and rank correlation disagree at 1 bar" in said


def test_unknown_items_and_bars_are_refused(case):
    script, data = case
    with pytest.raises(ValueError, match="mom, up, Rank.SetupScore"):
        ask(script, data, "Nope")
    with pytest.raises(ValueError, match="whole numbers"):
        ask(script, data, bars=(0,))


def test_the_command_prints_and_writes_the_same_numbers(case, tmp_path, capsys):
    script, data = case
    argv = ["signal", str(script), "--data", data, "--core", "rust_only", "--bars", "1,5"]
    assert main([*argv, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["answers"] == json.loads(json.dumps(ask(script, data, bars=(1, 5))["answers"]))
    assert main([*argv, "--output", str(tmp_path / "out")]) == 0
    text, page = capsys.readouterr().out, (tmp_path / "out" / "signal.html").read_text()
    for title in ("Average return after the signal", "Year by year", "What was counted"):
        assert title in text and title in page
    assert main([*argv, "--item", "Nope"]) == 2


def test_the_t_value_needs_no_scipy():
    from scipy.stats import t as student

    from photontest.research import signal_report

    assert "scipy" not in Path(signal_report.__file__).read_text(encoding="utf-8")
    for df in (4, 4.5, 6, 10, 40, 500):
        assert signal_report._t975(df) == pytest.approx(student.ppf(0.975, df), rel=4e-4)
