"""A Data item on its own clock must not change a daily strategy's trades, also on data with missing bars.

RealTest evaluates a symbol only on its bars, so a setup or a NextOpen exit rule on a row where the symbol has no bar
decides nothing (docs/PHOTONTEST_AND_REALTEST.md, P7-L M2). [PY] applied that rule only to a strategy without a clock
plan (compiler.py for setups; driver.py and core/kernel.py for open exits). Any clock binding (a Data item with its own
bar size, an Extern(~...) Library item) gives every strategy of a daily run the daily grid's own plan, so a setup true
without a bar (a constant) ordered at the next bar (a late lister one bar early, a symbol after each missing bar), and an
exit rule reading a runtime value (RTNumber) exited after a missing bar. The Rust core keeps the rule, so the cores
traded differently (found 2026-12-14: Rust 58 trades, Python 65), even when no rule read the Data item. The BarNum
and calendar setups were never affected (their reads are already false without a bar); they guard the fix.
"""
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.rust_core_codex_g7_cases import final_equity, key
from tests.test_rust_core_clock_gaps import OPTIONS, _frame

pytest.importorskip("photon_rust_core")

BINDINGS = {"data": {"data_definitions": {"DayClose": {"expression": "C", "bar_size": "1d"}}},
            "extern": {"library": {"DayC": "Extern(~Daily, C)"}}}
AVAILABILITY = {"available": {"use_available_bars": True},
                "strict": {"use_available_bars": False, "rt_execution_warmup": False}}


@pytest.fixture
def core_paths(monkeypatch):
    """The Python core's path of each run: "core" where the compiled core ran (bar_core="auto" may fall back)."""
    from photontest.engine.core import bridge

    paths, run_core = [], bridge.run_core

    def record(*args, **kwargs):
        result = run_core(*args, **kwargs)
        paths.append(result[1])
        return result

    monkeypatch.setattr(bridge, "run_core", record)
    return paths


def _trades(core, setup, exit_rule, options):
    strategy = AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule=exit_rule, qty_type="percent",
                                quantity=.1, max_positions=3)
    row = run_backtest([strategy], _frame(), 1e5, {**OPTIONS, **options, "core": core})
    return row.get("core_path"), sorted(map(key, row["trades"])), final_equity(row)


@pytest.mark.parametrize("availability", list(AVAILABILITY))
@pytest.mark.parametrize("binding", ["data", "extern"])
@pytest.mark.parametrize("setup,exit_rule", [("1", "BarsHeld >= 1"), ("1", "C / O > 1.0055"),
                                             ("BarNum % 3 == 0", "BarsHeld >= 2"),
                                             ("DayOfWeek != 3", "C / O > 1.0055")])
def test_a_setup_without_a_bar_orders_nothing_beside_a_clock_binding(availability, binding, setup, exit_rule):
    options = {**AVAILABILITY[availability], **BINDINGS[binding]}
    python = _trades("python", setup, exit_rule, options)
    # the binding is never read: the trades are those of the same book without it, on both cores
    assert python[1:] == _trades("python", setup, exit_rule, AVAILABILITY[availability])[1:]
    assert _trades("rust_only", setup, exit_rule, options) == ("rust",) + python[1:]


@pytest.mark.parametrize("bar_core", ["auto", "off"])
@pytest.mark.parametrize("availability", list(AVAILABILITY))
@pytest.mark.parametrize("binding", ["data", "extern"])
def test_an_exit_rule_without_a_bar_decides_nothing_beside_a_clock_binding(bar_core, availability, binding, core_paths):
    # The exit twin (driver.py open exits, core/kernel.py): a NextOpen exit rule that reads a runtime value is true
    # on rows where the held symbol has no bar; there it is no exit decision (Python 176 trades with the binding,
    # 166 without it and on Rust). Static exit rules are already false without a bar.
    options = {**AVAILABILITY[availability], "bar_core": bar_core}
    python = _trades("python", "C > 0", "RTNumber % 5 == 3", {**options, **BINDINGS[binding]})
    assert python[1:] == _trades("python", "C > 0", "RTNumber % 5 == 3", options)[1:]
    assert _trades("rust_only", "C > 0", "RTNumber % 5 == 3", {**options, **BINDINGS[binding]}) == ("rust",) + python[1:]
    assert set(core_paths) == ({"core"} if bar_core == "auto" else set())


# ---- the daily grid's own plan beside a Weekly strategy, and entry budgets on two rows of one date ----

def _weekly(form):
    clock = {"decision_timeframe": "1w"} if form == "1w" else {"bar_size": "weekly"}
    return AdvancedStrategy(name="W", side="long", entry_setup="C > 1e9", exit_rule="BarsHeld >= 1",
                            qty_type="shares", quantity=1, max_positions=1, **clock)


def _rows(core, strategies, frame, options):
    result = run_backtest(strategies, frame, 1e7, {**options, "core": core})
    rows = result if isinstance(result, list) else [result]
    return rows[0].get("core_path"), [(sorted(map(key, row["trades"])), final_equity(row)) for row in rows]


@pytest.mark.parametrize("bar_core", ["auto", "off"])
@pytest.mark.parametrize("availability", list(AVAILABILITY))
@pytest.mark.parametrize("form", ["1w", "weekly"])
def test_an_exit_rule_without_a_bar_decides_nothing_beside_a_weekly_strategy(bar_core, availability, form, core_paths):
    # A Weekly strategy gives every strategy of a daily run a plan: the daily one gets the daily grid's own, which is no
    # clock of its own, so its NextOpen exit rule needs a bar on the formula row as alone (Rust keeps it: Python 176
    # trades beside the Weekly strategy, 166 alone and on Rust). The Weekly strategy never trades here.
    daily = AdvancedStrategy(name="T", side="long", entry_setup="C > 0", exit_rule="RTNumber % 5 == 3",
                             qty_type="shares", quantity=1, max_positions=3)
    options = {**OPTIONS, **AVAILABILITY[availability], "bar_core": bar_core}
    python = _rows("python", [daily, _weekly(form)], _frame(), options)
    assert python[1][0][0] == _rows("python", [daily], _frame(), options)[1][0][0]
    assert _rows("rust_only", [daily, _weekly(form)], _frame(), options) == ("rust", python[1])
    assert set(core_paths) == ({"core"} if bar_core == "auto" else set())


def _two_rows_on_one_date():
    """Daily bars where 2022-01-07 has two rows (10:00 and 16:00), which the time-index guard accepts."""
    stamps = pd.to_datetime(["2022-01-04 00:00", "2022-01-05 00:00", "2022-01-06 00:00", "2022-01-07 10:00",
                             "2022-01-07 16:00", "2022-01-10 00:00", "2022-01-11 00:00", "2022-01-12 00:00"])
    frame = pd.DataFrame([{"date": stamp, "symbol": symbol, "O": 29.8 + i + k, "H": 30.5 + i + k, "L": 29.5 + i + k,
                           "C": 30. + i + k, "V": 1000.}
                          for k, symbol in enumerate(["AAA", "BBB"]) for i, stamp in enumerate(stamps)])
    return frame.set_index(["date", "symbol"]).sort_index()


LIMITS = {"group": {"allocator_mode": "realtest", "liquidate_on_end": True,
                    "stats_groups": {"g": {"strategies": ["T"], "max_entries": "1"}}},
          "strategy": {"max_new_entries_per_strategy": 1}}  # the default allocator applies it


@pytest.mark.parametrize("bar_core", ["auto", "off"])
@pytest.mark.parametrize("limit", list(LIMITS))
@pytest.mark.parametrize("beside", ["data", "1w", "weekly"])
def test_entry_budgets_stay_per_row_on_the_daily_grid(bar_core, limit, beside, core_paths):
    # The daily grid's own plan (beside an unread Data item or an idle Weekly strategy) has dates as its periods: a
    # StatsGroup MaxEntries or max_new_entries 1 then counted both rows of 2022-01-07 as one period (the group: Python 6
    # trades with the Data item, 7 alone and on Rust; max_new_entries: 4, 5 alone). The daily grid is no clock, so
    # budgets reset each row as alone.
    # Rust runs only the group beside a Data item (it refuses max_new_entries and Weekly clocks with groups).
    strategy = AdvancedStrategy(name="T", side="long", entry_setup="1", exit_rule="BarsHeld >= 2", qty_type="percent",
                                quantity=.1, max_positions=2)
    options = {"timeframe": "1d", "bar_core": bar_core, **LIMITS[limit]}
    book = ([strategy], {**options, **BINDINGS["data"]}) if beside == "data" else ([strategy, _weekly(beside)], options)
    python = _rows("python", book[0], _two_rows_on_one_date(), book[1])
    assert python[1][0][0] == _rows("python", [strategy], _two_rows_on_one_date(), options)[1][0][0]  # T's trades
    assert set(core_paths) == ({"core"} if bar_core == "auto" else set())
    if beside == "data" and limit == "group":
        assert _rows("rust_only", book[0], _two_rows_on_one_date(), book[1]) == ("rust", python[1])


@pytest.mark.parametrize("bar_core", ["auto", "off"])
@pytest.mark.parametrize("order", ["TW", "WT"])
def test_a_daily_and_a_weekly_strategy_share_no_entry_budget(bar_core, order):
    # Codex fix check 74: a StatsGroup MaxEntries needs its members on one clock, judged by budget periods. On weekly
    # spaced data with two rows on 2022-01-24 the daily strategy's periods are rows and the Weekly one's are weeks, so
    # the group is refused in either order (it took the first member's reset rule, so the order changed the trades).
    stamps = pd.to_datetime(["2022-01-03 00:00", "2022-01-10 00:00", "2022-01-17 00:00", "2022-01-24 10:00",
                             "2022-01-24 16:00", "2022-01-31 00:00", "2022-02-07 00:00", "2022-02-14 00:00"])
    frame = pd.DataFrame([{"date": stamp, "symbol": symbol, "O": 29.8 + i + k, "H": 30.5 + i + k, "L": 29.5 + i + k,
                           "C": 30. + i + k, "V": 1000.}
                          for k, symbol in enumerate(["AAA", "BBB"]) for i, stamp in enumerate(stamps)])
    daily = AdvancedStrategy(name="T", side="long", entry_setup="1", exit_rule="BarsHeld >= 2", qty_type="percent",
                             quantity=.1, max_positions=2)
    strategies = [daily, _weekly("weekly")] if order == "TW" else [_weekly("weekly"), daily]
    options = {**LIMITS["group"], "timeframe": "1d", "bar_core": bar_core, "core": "python",
               "stats_groups": {"g": {"strategies": ["T", "W"], "max_entries": "1"}}}
    with pytest.raises(ValueError, match="requires members on the same clock"):
        run_backtest(strategies, frame.set_index(["date", "symbol"]).sort_index(), 1e7, options)
