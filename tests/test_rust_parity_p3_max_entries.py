"""P3-b1 (row 7): a StatsGroup MaxEntries formula reading a Library / book value, Rust == Python loop.

RealTest: MaxEntries "caps the number of actual position entries per day", input "any formula that returns a count"
(realtest_guide 16709-16720, 5721, 8587). A hedge book's form is ``MaxEntries: Max(0, HedgeShorts - S.Positions)``
with ``HedgeShorts`` a Library item over ``Combined(PositionSum(IIF(StratNum = @Hedge, 0, Side * FillFraction)))``.
Both cores read the whole formula once per period at the existing allowance moment (the period's first fill attempt,
after its exits, before its first entry) on the live book, S.Positions being the members' position count
([PY] driver.py _group_entry_limit_reason; engine.rs max_entries_allowance). The Numba bar core refuses the form.
Native probes 07a/07b (rust_stats_parity_NATIVE_PROBES) will confirm the moment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import daily_last_row_bars_held
from tests.test_rust_core_slice import OPTIONS as HOURLY, _frame as _hourly_frame, _strategy as _hourly_strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
          working_orders_mode="creation_time", qty_round_step=0)
CAPITAL = 1_000_000.0
HEDGE_RULE = "Max(0, HedgeN - S.Positions)"
# the non-hedge book read through the book, as a hedge book's short count: a count, and the fraction form
# (`//` rounds down: the expression language has no Floor function)
LIBRARY = {
    "count": "Combined(PositionSum(IIF(StratNum == @Hedge, 0, 1))) // 3",
    "fraction": "(10 * Combined(PositionSum(IIF(StratNum == @Hedge, 0, Side * FillFraction)))) // 1",
}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _entries(result, names):
    """Entry dates (with symbol) of the named strategies' trades."""
    return sorted((str(t["entry_date"]), row["strategy_name"], t["symbol"]) for row in _rows(result)
                  if row["strategy_name"] in names for t in row.get("trades") or [])


def _parity(build, frame, options, expected=None):
    """Rust == Python loop (bar_core off), exact; returns the loop's result."""
    loop = run_module.run_backtest(build(), frame, CAPITAL, {**options, "core": "python", "bar_core": "off"})
    rust = run_module.run_backtest(build(), frame, CAPITAL, {**options, "core": "rust_only"})
    assert all(row["core_path"] == "rust" for row in _rows(rust)), _rows(rust)[-1].get("core_fallback")
    report = compare_results(loop, rust, kind="case", exact=True,
                             **({"expected": expected(loop, rust)} if expected else {}))
    assert report.passed, f"rust != Python loop:\n{report.text()}"
    assert [row.get("build_warning_details", []) for row in _rows(rust)] == [
        row.get("build_warning_details", []) for row in _rows(loop)]
    assert [row.get("engine_warnings", []) for row in _rows(rust)] == [
        row.get("engine_warnings", []) for row in _rows(loop)]
    return loop


# ---- (1) 3 members x 5 symbols, daily; a one-member Hedge group ----------------------------------------------------

def _daily_frame(n=60, symbols=("A", "B", "C", "D", "E"), seed=3, vol=0.02):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    frames = []
    for symbol in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
        o = c * np.exp(rng.normal(0, vol / 2, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
        frames.append(pd.DataFrame(dict(O=o, H=h, L=lo, C=c, V=1e6),
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _book():
    common = dict(qty_type="percent", quantity=0.05, max_positions=5, max_per_turn=5)
    return [AdvancedStrategy(name="M1", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3", **common),
            AdvancedStrategy(name="M2", side="long", entry_setup="C > C[2]", exit_rule="BarsHeld >= 4", **common),
            AdvancedStrategy(name="M3", side="long", entry_setup="C < C[3] * 1.01", exit_rule="BarsHeld >= 2",
                             **common),
            AdvancedStrategy(name="Hedge", side="short", entry_setup="C > 0", exit_rule="BarsHeld >= 2", **common)]


def _hedge_options(library="count", rule=HEDGE_RULE, **extra):
    return {**RT, **extra, "library": {"HedgeN": LIBRARY[library]},
            "stats_groups": {"HedgeCap": {"strategies": ["Hedge"], "max_entries": rule}}}


@pytest.mark.parametrize("library", sorted(LIBRARY))
def test_daily_hedge_allowance_reads_the_book(library):
    frame = _daily_frame()
    loop = _parity(_book, frame, _hedge_options(library))
    # the formula binds: the hedge enters less than without the cap (the members may then enter more: they share
    # the account's cash with the hedge)
    free = run_module.run_backtest(_book(), frame, CAPITAL, {**RT, "core": "python", "bar_core": "off"})
    capped, uncapped = _entries(loop, {"Hedge"}), _entries(free, {"Hedge"})
    assert capped and len(capped) < len(uncapped)


def test_bar_core_refuses_the_book_rule():
    """ORDER 551: no bar-core port; the Numba bar core refuses the form (the loop runs it). The module's carry
    fixture keeps every run on the loop, so this reads the bar core's census of the locals run_core would get."""
    from photontest.engine.core import program as prog

    def reasons(options):
        loc = {}
        run_module.run_backtest(_book(), _daily_frame(), CAPITAL, {
            **options, "core": "python", "bar_core": "auto", "_setup_locals_sink": loc.update})
        return [reason for reason in prog.census(loc) if "MaxEntries" in reason]

    book = reasons(_hedge_options())
    assert book and all(reason.startswith("StatsGroup 0 MaxEntries") for reason in book), book
    # the scalar control compiles in the bar core
    assert reasons({**RT, "stats_groups": {"HedgeCap": {"strategies": ["Hedge"],
                                                        "max_entries": "Max(0, 2 - S.Positions)"}}}) == []


# ---- (2) hourly bars, Daily member clocks (the budget owner's period reset) ----------------------------------------

def _hourly_daily():
    return [_hourly_strategy("D", "long", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 0.985",
                             exit_rule="BarsHeld >= 2", max_per_turn=99),
            _hourly_strategy("E", "long", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 0.99",
                             exit_rule="BarsHeld >= 3", max_per_turn=99),
            _hourly_strategy("Hedge", "short", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 1.01",
                             exit_rule="BarsHeld >= 2", max_per_turn=99, max_positions=6)]


@pytest.mark.parametrize("seed", [0, 1])
def test_hourly_daily_clock_hedge_allowance(seed):
    frame = _hourly_frame(seed, day_edges=True)
    options = {**HOURLY, "library": {"HedgeN": "Combined(PositionSum(IIF(StratNum == @Hedge, 0, 1)))"},
               "stats_groups": {"HedgeCap": {"strategies": ["Hedge"], "max_entries": HEDGE_RULE}}}
    loop = _parity(_hourly_daily, frame, options,
                   expected=lambda loop, rust: daily_last_row_bars_held(loop, rust, frame, options))
    free = run_module.run_backtest(_hourly_daily(), frame, CAPITAL, {**HOURLY, "core": "python", "bar_core": "off"})
    assert _entries(loop, {"Hedge"}) != _entries(free, {"Hedge"})


# ---- (3) a scalar rule keeps the table path ------------------------------------------------------------------------

def test_scalar_rule_keeps_the_table():
    from photontest.engine.rust.spec import _group_entry_rule

    assert _group_entry_rule("Max(0, slots - S.Positions)", {"slots": 2}, "g")[1] is False
    assert _group_entry_rule("Max(0, Combined(PositionSum(1)) - S.Positions)", {}, "g")[1] is True
    loop = _parity(_book, _daily_frame(), {**RT, "parameters": {"slots": 2},
                                           "stats_groups": {"HedgeCap": {"strategies": ["Hedge"],
                                                                         "max_entries": "Max(0, slots - S.Positions)"}}})
    assert _entries(loop, {"Hedge"})


# ---- (4) hand case: two symbols, allowance 2 then 1 after one fill -------------------------------------------------

def _flat_frame(n=12):
    dates = pd.bdate_range("2024-03-04", periods=n)
    parts = [pd.DataFrame(dict(O=price, H=price, L=price, C=price, V=1e6),
                          index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
             for symbol, price in (("X", 100.0), ("Y", 200.0))]
    return pd.concat(parts).sort_index(), dates


def _hand():
    common = dict(qty_type="shares", quantity=1.0, max_positions=2, max_per_turn=2, exit_rule="False")
    return [AdvancedStrategy(name="Book", side="long", entry_setup="BarNum == 1", **common),
            # HA (the group's first member) never enters before the second period: S.Positions must be the group's.
            # Long like Book: a short on a symbol another strategy holds long is refused before any allowance.
            AdvancedStrategy(name="HA", side="long", entry_setup="BarNum == 5 and C > 150", **common),
            AdvancedStrategy(name="HB", side="long", entry_setup="BarNum == 3 and C < 150 or BarNum == 5", **common)]


HAND_OPTIONS = {**RT, "library": {"BookN": "Combined(PositionSum(IIF(StratNum == @Book, 1, 0)))"},
                "stats_groups": {"Hedges": {"strategies": ["HA", "HB"], "max_entries": "Max(0, BookN - S.Positions)"}}}


def test_hand_case_allowance_two_then_one():
    frame, dates = _flat_frame()
    loop = _parity(_hand, frame, HAND_OPTIONS)
    book = _entries(loop, {"Book"})
    hedges = _entries(loop, {"HA", "HB"})
    free = _entries(run_module.run_backtest(_hand(), frame, CAPITAL, {**RT, "core": "python", "bar_core": "off"}),
                    {"HA", "HB"})
    # Book holds X and Y (BookN = 2). First hedge period: HB's one setup on X, allowance 2 - 0 = 2, one fill.
    # Second period: HB holds X (S.Positions = 1; HA, the first member, holds nothing), allowance 2 - 1 = 1 of the
    # two setups (HA Y, HB Y; HB's X is held): one fill. Without the cap both fill.
    assert len(book) == 2
    first, second = sorted({date for date, _, _ in free})
    assert [h for h in free if h[0] == first] == [(first, "HB", "X")]
    assert len([h for h in free if h[0] == second]) == 2
    assert [h for h in hedges if h[0] == first] == [(first, "HB", "X")]
    assert len([h for h in hedges if h[0] == second]) == 1


# ---- (5) a zero-sized member attempt leaves the allowance open ------------------------------------------------------

def _zero_sized_frame(days=4):
    """Hourly bars, four whole days. X 100 and Y 200 flat but for the third day's dips (Y 185 at hour 3, X 85 and Y
    170 at hour 4); Z 500 until the third day's hour 1, then 5,000,000 (a gap over a 505 buy stop: one share then
    costs more than the 1,000,000 account)."""
    idx = pd.date_range("2024-01-01", periods=24 * days, freq="h")
    day3 = idx[48:72]
    prices = {"X": pd.Series(100.0, idx), "Y": pd.Series(200.0, idx), "Z": pd.Series(500.0, idx)}
    prices["Y"][day3[3]] = 185.0
    prices["X"][day3[4]], prices["Y"][day3[4]] = 85.0, 170.0
    prices["Z"][idx >= day3[1]] = 5e6
    frame = pd.concat([pd.DataFrame({"date": idx, "symbol": symbol, "O": p.values, "H": p.values, "L": p.values,
                                     "C": p.values, "V": 1e6}) for symbol, p in prices.items()])
    frame = frame.set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"], frame.attrs["bar_label"] = "1h", "start"
    return frame


def _zero_sized():
    common = dict(qty_type="shares", quantity=1.0, max_positions=2, max_per_turn=2, exit_rule="False",
                  decision_timeframe="1d")
    return [AdvancedStrategy(name="Book", side="long", entry_setup="BarNum == 1 and C < 150", **common),
            AdvancedStrategy(name="BookY", side="long", entry_setup="BarNum == 2 and C > 150 and C < 300",
                             entry_limit="C * 0.95", **common),
            # HB (the group's first member): its Z stop decided at 500 fills at the 5,000,000 gap, sized to zero
            AdvancedStrategy(name="HB", side="long", entry_setup="BarNum == 2 and C > 300 and C < 1000",
                             entry_stop="C * 1.01", **common),
            AdvancedStrategy(name="HA", side="long", entry_setup="BarNum == 2 and C < 300", entry_limit="C * 0.9",
                             **common)]


def test_zero_sized_attempt_does_not_freeze_the_allowance():
    """[PY] sizes before _check_and_commit_fill: an attempt sized to zero never reaches _group_entry_limit_reason,
    so the period's allowance is read at its next attempt, on the book as it is then."""
    frame = _zero_sized_frame()
    options = {**RT, "timeframe": "1h", "qty_round_step": 1.0,
               "library": {"BookN": "Combined(PositionSum(IIF(StratNum == @HB or StratNum == @HA, 0, 1)))"},
               "stats_groups": {"Hedges": {"strategies": ["HB", "HA"], "max_entries": "Max(0, BookN - S.Positions)"}}}
    loop = _parity(_zero_sized, frame, options,
                   expected=lambda loop, rust: daily_last_row_bars_held(loop, rust, frame, options))
    # third day: hour 1 HB's Z attempt sizes to zero (BookN 1: Book's X); hour 3 BookY fills Y (BookN 2); hour 4
    # HA's first attempt reads 2 - 0 = 2: X and Y fill (frozen at HB's zero attempt it would be 1 - 0 = 1)
    assert _entries(loop, {"HB"}) == []
    assert [e[2] for e in _entries(loop, {"Book", "BookY"})] == ["X", "Y"]
    assert sorted(e[2] for e in _entries(loop, {"HA"})) == ["X", "Y"]


# ---- errors and refusals -------------------------------------------------------------------------------------------

def test_non_integer_allowance_raises_python_error_on_either_path():
    frame = _daily_frame(n=20)
    options = {**RT, "library": {"HedgeN": "Combined(PositionSum(IIF(StratNum == @Hedge, 0, 0.5)))"},
               "stats_groups": {"HedgeCap": {"strategies": ["Hedge"], "max_entries": "HedgeN + 0.25"}}}
    with pytest.raises(ValueError, match="MaxEntries must be a finite nonnegative integer"):
        run_module.run_backtest(_book(), frame, CAPITAL, {**options, "core": "python", "bar_core": "off"})
    # rust_only: the core itself raises it (a fallback to Python cannot pass this)
    with pytest.raises(RustFallbackRefused, match="MaxEntries must be a finite nonnegative integer"):
        run_module.run_backtest(_book(), frame, CAPITAL, {**options, "core": "rust_only"})


@pytest.mark.parametrize("rule", ["Max(0, Combined(PositionSum(C)) - S.Positions)",
                                  "Max(0, Combined(PositionSum(1)) - C)",
                                  "Max(0, Combined(PositionSum(1))[1] - S.Positions)"])
def test_symbol_and_offset_reads_stay_refused(rule):
    # no symbol and no bar at a group allowance: both cores refuse (Python raises)
    with pytest.raises(ValueError, match="scalar formulas and S.Positions only"):
        run_module.run_backtest(_book(), _daily_frame(n=20), CAPITAL,
                                {**_hedge_options(rule=rule), "core": "python", "bar_core": "off"})


def test_order_sum_rule_is_refused_on_rust():
    # [PY] reads the working orders at the fill; the core's fill view holds positions only: a named refusal, the
    # fallback runs Python
    frame, options = _daily_frame(n=20), _hedge_options(rule="Max(0, Combined(OrderSum(1)) - S.Positions)")
    candidate = run_module.run_backtest(_book(), frame, CAPITAL, {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is not None and "group_max_entries reads ['agg:ordersum']" in fallback["reason"], fallback
    assert all(row.get("core_path") == "python" for row in _rows(candidate))
    reference = run_module.run_backtest(_book(), frame, CAPITAL, {**options, "core": "python"})
    assert compare_results(reference, candidate, kind="case", exact=True).passed
    with pytest.raises(RustFallbackRefused):
        run_module.run_backtest(_book(), frame, CAPITAL, {**options, "core": "rust_only"})



