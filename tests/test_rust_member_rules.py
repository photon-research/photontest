"""A membership column (``is_in_universe``) beside rule strategies on the Rust core.

A rule strategy enters only a symbol that is a member on its decision row, and a cross-sectional function without a filter
of its own counts members only. So a run on the column equals the run of a script that says both itself, on a plain
column. The Python engine agrees on that script. On the column itself it also enters a symbol that is a member on the
fill row alone, which the decision cannot know, and gives a symbol outside no indicator, so an exit that reads one waits.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy, run_backtest

ROWS, SYMBOLS = 90, 6
MEMBERS = {"#Rank(C)": "#Rank(C, Listed > 0)", "#Avg(C)": "#Avg(C, Listed > 0)"}


def _frame(freq="B", rows=ROWS, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=rows, freq=freq)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (rows, SYMBOLS)), 0))
    first = close * np.exp(rng.normal(0, 0.006, close.shape))
    frame = pd.DataFrame({"O": first.ravel(), "H": np.maximum(first, close).ravel() * 1.008, "L": np.minimum(first, close).ravel() * 0.992,
                          "C": close.ravel(), "V": 1e6}, index=pd.MultiIndex.from_product(
                              [dates, [f"S{i}" for i in range(SYMBOLS)]], names=["date", "symbol"]))
    member = np.ones((rows, SYMBOLS), bool)
    for column in range(SYMBOLS):
        row = int(rng.integers(4, 20))
        while row < rows:
            out = int(rng.integers(3, 15))
            member[row:row + out, column] = False
            row += out + int(rng.integers(3, 20))
    return frame.assign(is_in_universe=member.ravel())


def _rule(**fields):
    return AdvancedStrategy(**{**dict(name="A", side="long", entry_time="next_open", exit_time="next_open", qty_type="percent", quantity=0.1,
                                      entry_setup="C < C[1]", exit_rule="BarsHeld >= 5"), **fields})


def _by_hand(strategy, frame):
    """The same rules for a script that names the members itself, on a plain column."""
    def written(text):
        for plain, members in MEMBERS.items():
            text = text.replace(plain, members)
        return text
    fields = {name: written(value) for name in ("entry_setup", "exit_rule", "quantity_expr", "setup_score")
              if isinstance(value := getattr(strategy, name, None), str)}
    if strategy.position_mode != "target":
        fields["entry_setup"] = f"({fields['entry_setup']}) and Listed > 0"
    return replace(strategy, **fields), frame.assign(Listed=frame["is_in_universe"].astype(float)).drop(columns="is_in_universe")


def _run(strategies, frame, core="rust_only", **options):
    result = run_backtest(strategies, frame, 100_000.0, {"core": core, "selector_mode": "realtest", **options})
    return np.asarray(result["equity_curve"], float), result["trades"]


def _same(left, right, rtol=0.0):
    np.testing.assert_allclose(left[0], right[0], rtol=rtol, atol=0)
    assert len(left[1]) == len(right[1]) > 0


KINDS = {
    "market": {}, "limit": dict(entry_limit="C * 0.99"), "stop": dict(entry_stop="C * 1.01"), "short": dict(side="short", entry_setup="C > C[1]"),
    "this close": dict(entry_time="this_close", exit_time="this_close"), "next close": dict(entry_time="next_close"),
    "slots": dict(max_positions=2, setup_score="ROC(C, 5)"), "adds": dict(allow_pyramid=True, max_pyramid=2),
    "indicator exit": dict(exit_rule="C > MA(C, 5)"), "rank": dict(entry_setup="#Rank(C) <= 2"), "average": dict(entry_setup="C > #Avg(C)"),
    "rank in the exit": dict(exit_rule="#Rank(C) > 3"), "a filter of its own": dict(entry_setup="#Rank(C, C > C[1]) <= 2"),
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_rule_strategy_enters_members_of_its_decision_row(kind):
    frame, strategy = _frame(), _rule(**KINDS[kind])
    on_column = _run([strategy], frame)
    by_hand, plain = _by_hand(strategy, frame)
    _same(on_column, _run([by_hand], plain))
    if kind in ("market", "slots", "rank", "indicator exit"):
        _same(on_column, _run([by_hand], plain, core="python"), rtol=1e-9)
    everyone = _run([strategy], frame.drop(columns="is_in_universe"))
    assert not np.array_equal(on_column[0], everyone[0]), "the column changes nothing here: the case proves nothing"


def test_a_daily_strategy_on_hourly_bars_reads_the_last_hour_of_its_day():
    frame = _frame("h", rows=24 * 25)
    frame.attrs.update(timeframe="1h", bar_label="start")
    strategy = _rule(bar_size="1d", exit_rule="BarsHeld >= 2")
    by_hand, plain = _by_hand(strategy, frame)
    plain.attrs.update(frame.attrs)
    _same(_run([strategy], frame, timeframe="1h"), _run([by_hand], plain, timeframe="1h"))


@pytest.mark.parametrize("formula", ["If(#Rank(C) <= 2, 0.2, 0)", "If(C > #Avg(C), 0.1, 0)"])
def test_a_targets_rank_counts_members_only_as_in_python(formula):
    """Until 0.11.1 the Rust core ranked the symbols outside too, without a word."""
    target = AdvancedStrategy(name="T", side="long", position_mode="target", qty_type="weight", entry_setup="", exit_rule="", quantity_expr=formula,
                              entry_time="next_open", exit_time="next_open")
    results = [run_backtest([target], _frame(), 100_000.0, {"core": core})["equity_curve"] for core in ("rust_only", "python")]
    np.testing.assert_allclose(*results, rtol=1e-9)


def test_a_target_and_a_rule_strategy_in_one_book():
    target = AdvancedStrategy(name="T", side="long", position_mode="target", qty_type="weight", entry_setup="", exit_rule="", quantity_expr="0.05",
                              entry_time="next_open", exit_time="next_open")
    frame = _frame()
    rows = run_backtest([_rule(), target], frame, 100_000.0, {"core": "rust_only"})
    result = next(row for row in rows if row.get("target"))
    member = frame["is_in_universe"].unstack().to_numpy()
    symbols = list(frame.index.levels[1])
    buys = [fill for fill in result["target"]["external_fills"] if fill["signed_quantity"] > 0]
    assert buys and all(member[fill["bar_index"] - 1, symbols.index(fill["symbol"])] for fill in buys)


@pytest.mark.parametrize("item", [{"library": {"is_in_universe": "1"}}, {"data_definitions": {"is_in_universe": {"bar_size": "1d", "expression": "1"}}}],
                         ids=["Library", "Data"])
def test_an_item_with_the_columns_name_goes_to_python(item):
    """The item would answer in the column's place: in a book with a target the Rust core entered symbols outside, without a word."""
    target = AdvancedStrategy(name="T", side="long", position_mode="target", qty_type="weight", entry_setup="", exit_rule="", quantity_expr="0.02",
                              entry_time="next_open", exit_time="next_open")
    frame, book = _frame(), [_rule(entry_setup="#Rank(C) <= 2"), target]
    with pytest.raises(Exception, match="a Library or Data item named is_in_universe"):
        run_backtest(book, frame, 100_000.0, {"core": "rust_only", **item})
    results = [run_backtest(book, frame, 100_000.0, {**core, **item}) for core in ({"core": "rust"}, {"core": "python"})]
    assert results[0][0]["core_path"] == "python"
    np.testing.assert_array_equal(*(rows[-1]["equity_curve"] for rows in results))
    member, symbols = frame["is_in_universe"].unstack().to_numpy(), list(frame.index.levels[1])
    trades = next(row["trades"] for row in results[0] if row["strategy_name"] == "A")
    assert trades and all(member[trade["entry_date"] - 1, symbols.index(trade["symbol"])] for trade in trades)


def test_a_column_of_members_everywhere_changes_no_bit():
    frame = _frame()
    for kind in ("market", "slots", "rank", "limit"):
        strategy = _rule(**KINDS[kind])
        left, right = _run([strategy], frame.assign(is_in_universe=True)), _run([strategy], frame.drop(columns="is_in_universe"))
        np.testing.assert_array_equal(left[0], right[0])
        assert left[1] == right[1]


def test_a_script_reads_the_column_itself():
    frame = _frame()
    strategy = _rule(exit_rule="is_in_universe < 1")
    by_hand, plain = _by_hand(strategy, frame)
    _same(_run([strategy], frame), _run([replace(by_hand, exit_rule="Listed < 1")], plain))


def test_a_volume_spill_goes_on_after_the_symbol_left():
    """The decision row is the rule: an entry spread over several bars goes on (docs/LIMITATIONS.md)."""
    frame = _frame(rows=40).xs("S0", level=1, drop_level=False).assign(V=1000.0, Go=0.0)
    frame.iloc[5, frame.columns.get_loc("Go")] = 1.0
    frame["is_in_universe"] = np.arange(len(frame)) < 7
    _, trades = _run([_rule(entry_setup="Go > 0", exit_rule="Go < 0", qty_type="shares", quantity=100)], frame, volume_overflow="spill",
                     max_volume_participation=0.02, liquidate_on_end=True)
    assert [trade["shares"] for trade in trades] == [100.0]


@pytest.mark.parametrize("clock", ["1w", "1mo"])
def test_a_weekly_or_monthly_strategy_reads_its_last_day(clock):
    frame, strategy = _frame(rows=200), _rule(bar_size=clock, exit_rule="BarsHeld >= 1")
    by_hand, plain = _by_hand(strategy, frame)
    _same(_run([strategy], frame), _run([by_hand], plain))


def _hourly():
    frame = _frame("h", rows=24 * 25)
    frame.attrs.update(timeframe="1h", bar_label="start")
    plain = frame.assign(Listed=frame["is_in_universe"].astype(float)).drop(columns="is_in_universe")
    plain.attrs.update(frame.attrs)
    return frame, plain


def test_an_hourly_book_with_daily_ranks_as_data_items():
    """Daily Data items that rank, average and count, read by a daily strategy, by ``daily_setup`` and through ``Extern(~Daily, ...)``."""
    def book(members, gate):
        items = {"Place": f"#Rank(C{members})", "Mean": f"#Avg(ROC(C, 2){members})", "Rising": f"#Sum(C > C[1]{members})"}
        return ([_rule(name="Swing", side="short", decision_timeframe="1d", entry_setup=f"Place >= 4 and Rising >= 1{gate}", exit_rule="BarsHeld >= 2", session="utc"),
                 _rule(name="Quick", daily_setup="Place <= 3", entry_setup=f"C < C[1] and ROC(C, 3) < Extern(~Daily, Mean){gate}", setup_score="-Extern(~Daily, Place)",
                       max_positions=2, session="utc")],
                {"data_definitions": {name: {"bar_size": "1d", "expression": text} for name, text in items.items()}, "timeframe": "1h",
                 "sessions": {"utc": "0:00 - 24:00"}, "bars_per_session": 24, "bar_label": "start"})

    def run(frame, members="", gate="", core="rust_only"):
        strategies, options = book(members, gate)
        rows = run_backtest(strategies, frame, 100_000.0, {"core": core, "selector_mode": "realtest", **options})
        return [sorted((trade["symbol"], trade["entry_date"], trade["exit_date"], round(trade["shares"], 6)) for trade in row["trades"])
                for row in rows if row["strategy_name"] in ("Swing", "Quick")]
    frame, plain = _hourly()
    on_column = run(frame)
    assert len(on_column) == 2 and all(on_column) and on_column != run(plain)
    # by hand on Python: the Rust core reads no plain column in daily_setup
    assert on_column == run(plain, ", Listed > 0", " and Listed > 0", core="python")


def test_an_average_inside_daily_counts_the_members_of_the_days_last_bar():
    """Until 0.11.1 both engines counted every symbol inside ``Daily(...)`` and knew no filter on the column there."""
    frame, plain = _hourly()

    def curve(formula, core, data=frame):
        target = AdvancedStrategy(name="T", side="long", position_mode="target", qty_type="weight", entry_setup="", exit_rule="", entry_time="next_open",
                                  exit_time="next_open", quantity_expr=f"If(C > {formula}, 0.1, 0)")
        return np.asarray(run_backtest([target], data, 100_000.0, {"core": core, "timeframe": "1h"})["equity_curve"], float)
    members = curve("Daily(#Avg(C))", "rust_only")
    for formula, core in (("Daily(#Avg(C))", "python"), ("Daily(#Avg(C, is_in_universe > 0))", "rust_only"), ("Daily(#Avg(C, is_in_universe > 0))", "python")):
        np.testing.assert_allclose(curve(formula, core), members, rtol=1e-9, err_msg=f"{formula} {core}")
    everyone = frame.assign(is_in_universe=1.0)
    everyone.attrs.update(frame.attrs)
    assert not np.allclose(curve("Daily(#Avg(C))", "rust_only", everyone), members)


@pytest.mark.parametrize("dtype", ["float64", "Int64", "boolean"])
def test_a_blank_counts_as_outside(dtype):
    frame = _frame()
    member = frame["is_in_universe"].astype("float64")
    blank = member.where(~((member == 0) & (np.arange(len(member)) % 2 == 0))).astype(dtype)
    assert blank.isna().any() and (blank == 0).any()
    left, right = _run([_rule(**KINDS["rank"])], frame.assign(is_in_universe=blank)), _run([_rule(**KINDS["rank"])], frame)
    np.testing.assert_array_equal(left[0], right[0])


def _daily(frame, symbols):
    daily = frame.groupby([frame.index.get_level_values(0).normalize(), frame.index.get_level_values(1)]).last()[["O", "H", "L", "C", "V"]]
    daily = daily.loc[(slice(None), list(symbols)), :].rename(index=symbols, level=1)
    daily.index.names = frame.index.names
    daily.attrs.update(timeframe="1d")
    return daily


def test_a_supplied_daily_file_beside_the_column():
    frame, plain = _hourly()
    options = {"timeframe": "1h", "tf_data": {"1d": _daily(frame, {f"S{i}": f"S{i}" for i in range(SYMBOLS)})}}
    strategy = _rule(entry_setup="C < Daily(C, 1)")
    on_column = _run([strategy], frame, **options)
    by_hand = replace(strategy, entry_setup="C < Daily(C, 1) and Listed > 0")
    _same(on_column, _run([by_hand], plain, **options))
    _same(on_column, _run([by_hand], plain, core="python", **options), rtol=1e-9)


def test_daily_bars_of_other_symbols_beside_the_column_are_refused_by_name():
    """Joining them would lose the column, and every symbol would count as a member."""
    frame, _ = _hourly()
    book = [_rule(session="day"), _rule(name="Z", symbols=["Z"], session="day", decision_timeframe="1d")]
    with pytest.raises(Exception, match="symbols that have daily bars only cannot be joined to data with a membership column"):
        _run(book, frame, timeframe="1h", timezone="UTC", sessions={"day": "8:00 - 20:00"}, tf_data={"1d": _daily(frame, {"S0": "Z"})})
