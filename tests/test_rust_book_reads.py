"""Gap follow-up batch C: book and brake reads on the Rust core (docs/plans/GAP_FOLLOWUP_PLAN_2026-11-17.md, C).

Each field x read pair ran on the Python loop and made the Rust core refuse; the Rust core must now run it and equal
Python. The timing table is in docs/specs/RUST_CORE_SEMANTICS.md (gap batch C). The book mixes a held long, a held
short, a market buyer and a limit buyer whose orders rest for three bars and that stops out intrabar, so one bar
holds a fill, an exit and a working order, and the re-entry pass runs.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")


def _frame(hourly=False, bars=110, seed=5):
    rng = np.random.default_rng(seed)
    dates = (pd.date_range("2025-01-01", periods=bars, freq="h") if hourly
             else pd.bdate_range("2024-01-02", periods=bars))
    frames = []
    for k, symbol in enumerate(SYMBOLS):
        close = 50.0 * (1 + k) * np.exp(np.cumsum(rng.normal(0, 0.015, bars)))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, bars))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.012, bars))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.012, bars))
        frames.append(pd.DataFrame({"O": open_, "H": high, "L": low, "C": close, "V": 1e6,
                                    "date": dates, "symbol": symbol}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    if hourly:
        frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


DAILY = {"timeframe": "1d", "selector_mode": "realtest", "allocator_mode": "realtest", "qty_round_step": 0,
         "liquidate_on_end": True, "entry_order_days": 3}
HOURLY = {**DAILY, "timeframe": "1h", "bar_label": "end", "time_index_guard": "off"}


def _book(field, formula, book="both", each_bar=False, holds=()):
    """Two held positions (long AAA, short FFF) and the buyers under the read: market entries ("market"), resting limit
    orders that stop out intrabar ("resting"), or both."""
    def buyer(name, **extra):
        fields = dict(name=name, side="long", qty_type="percent", quantity=0.1, max_positions=3,
                      exit_rule="BarsHeld >= 3", symbols=list(SYMBOLS[1:5]), **extra)
        if field in ("entry_skip", "quantity_expr", "setup_skip", "max_setups"):
            fields[field] = formula
        fields["entry_skip_each_bar"] = each_bar and field == "entry_skip"
        return AdvancedStrategy(**fields)
    buyers = {"market": ("Mkt",), "resting": ("Lim",), "both": ("Mkt", "Lim")}[book]
    return [
        AdvancedStrategy(name="Hold", side="long", entry_setup="BarNum == 3", exit_rule="False", qty_type="percent",
                         quantity=0.3, symbols=["AAA"]),
        AdvancedStrategy(name="Short", side="short", entry_setup="BarNum == 4", exit_rule="False",
                         qty_type="percent", quantity=0.15, symbols=["FFF"]),
        *([buyer("Mkt", entry_setup="BarNum > 8 and C > MA(C, 4)")] if "Mkt" in buyers else []),
        *([buyer("Lim", entry_setup="BarNum > 8 and C < MA(C, 3)", entry_limit="C * 0.99",
                 exit_stop="FillPrice * 0.98")] if "Lim" in buyers else []),
        *holds,
    ]


def _options(field, formula, options, book="both"):
    """A MaxNewPos formula is a one-member StatsGroup per buyer (as RTS import writes it)."""
    if field != "max_new_positions":
        return options
    names = {"market": ("Mkt",), "resting": ("Lim",), "both": ("Mkt", "Lim")}[book]
    groups = {f"__strategy_caps_{k}_{name}": {"strategies": [name], "max_new_positions": formula}
              for k, name in enumerate(names, start=2)}
    return {**options, "stats_groups": groups}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _trades(result, names=("Mkt", "Lim")):
    return sorted((r["strategy_name"], t["symbol"], t["entry_date"], t["exit_date"], round(t["shares"], 9))
                  for r in _rows(result) if r.get("strategy_name") in names for t in r.get("trades") or [])


def _equal(field, formula, ungated, hourly=False, book="both", extra=None, each_bar=False, holds=()):
    frame = _frame(hourly)
    options = {**(HOURLY if hourly else DAILY), **(extra or {})}
    run = lambda text, core: run_backtest(_book(field, text, book, each_bar, holds), frame, 100000.0,
                                          {**_options(field, text, options, book), "core": core, "bar_core": "off"})
    reference, result = run(formula, "python"), run(formula, "rust")
    port = _rows(result)[-1]
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    trades = [t for r in _rows(reference) if r.get("strategy_name") in ("Mkt", "Lim") for t in r["trades"]]
    assert trades, "the buyers must trade"
    # the read changes the run (it is not a constant)
    free = run(ungated, "python")
    assert _trades(free) != _trades(reference), "the read does not bite"
    if book != "both":
        # market: several fills on one bar (a later fill's EntrySkip sees the earlier ones, a candidate's Quantity
        # does not see itself); resting: orders that rest and stop out intrabar (the re-entry pass)
        dates = [t["entry_date"] for t in trades]
        assert (len(set(dates)) < len(dates) if book == "market"
                else any(t["exit_kind"] not in ("rule", "eod") for t in trades)), book
        return reference
    # the book exercises the coexisting events
    entries, exits = {t["entry_date"] for t in trades}, {t["exit_date"] for t in trades}
    assert entries & exits, "no bar with both a fill and an exit"
    assert any(t["exit_kind"] not in ("rule", "eod") for t in trades), "no intrabar exit (re-entry pass)"
    return reference


BOOKS = ("both", "market", "resting")


@pytest.mark.parametrize("formula", [
    "NetExp > 0.3", "S.NetExp > 0.3", "LongExp > 0.45", "LongExp + 3 * ShortExp > 0", "GrossExp > 0.6",
    "PosCount >= 2", "S.Positions >= 2", "PositionSum(1) >= 2", "PositionSum(Side * FillFraction) > 0.15",
])
@pytest.mark.parametrize("book", BOOKS)
def test_entry_skip_book_reads_run_on_rust(formula, book):
    _equal("entry_skip", formula, "0", book=book)


@pytest.mark.parametrize("formula", [
    "IIF(NetExp > 0.3, 0.05, 0.1)", "IIF(LongExp > 0.5, 0.05, 0.1)", "IIF(LongExp + 3 * ShortExp > 0, 0.05, 0.1)",
    "IIF(GrossExp > 0.6, 0.05, 0.1)", "0.04 + 0.02 * PosCount", "IIF(PositionSum(1) >= 2, 0.05, 0.1)",
])
@pytest.mark.parametrize("book", BOOKS)
def test_quantity_book_reads_run_on_rust(formula, book):
    _equal("quantity_expr", formula, "0.1", book=book)


@pytest.mark.parametrize("formula", ["NetExp > 0.3", "PosCount >= 2", "PositionSum(1) >= 2"])
def test_entry_skip_each_bar_rechecks_resting_orders_with_the_same_reads(formula):
    """EntrySkipEachBar: a resting order re-checks EntrySkip on the previous bar's close before it may fill; the book
    values are the ones the fill-time check reads ([PY] _entry_skip_blocks with the formula-bar override)."""
    _equal("entry_skip", formula, "0", book="resting", each_bar=True)


CASH_RULE = "IIF(Cash > 70000, 2, IIF(S.Positions < 1, 1, 0))"


# the fees are charged only under fee_model="commission" (L2: under price_impact they are refused; they were ignored)
# separate strategy cash: [PY] still reads the account's cash (state.cash[0])
@pytest.mark.parametrize("extra", [{}, {"fee_model": "commission", "entry_fee_rate": 20.0, "exit_fee_rate": 20.0},
                                   {"shared_cash": False}])
@pytest.mark.parametrize("book", BOOKS)
def test_max_new_positions_reading_cash_runs_on_rust(book, extra):
    """8a finding 2: the account's cash at the decision close (before this bar's next-open exits and their fees),
    from the same book as S.Positions."""
    _equal("max_new_positions", CASH_RULE, "2", book=book, extra=extra)


@pytest.mark.parametrize("field,formula,ungated", [
    ("entry_skip", "NetExp > 0.3", "0"), ("entry_skip", "PosCount >= 2", "0"),
    ("quantity_expr", "IIF(GrossExp > 0.6, 0.05, 0.1)", "0.1"), ("max_new_positions", CASH_RULE, "2"),
])
def test_book_reads_on_hourly_bars_run_on_rust(field, formula, ungated):
    _equal(field, formula, ungated, hourly=True)


# Two more members hold BBB (100 and 60 shares; the second exits and re-enters), beside the buyers' own BBB shares.
HOLDS_BBB = (
    AdvancedStrategy(name="HoldB", side="long", entry_setup="BarNum == 3", exit_rule="False", qty_type="shares",
                     quantity=100, symbols=["BBB"]),
    AdvancedStrategy(name="CycleB", side="long", entry_setup="BarNum >= 6", exit_rule="BarsHeld >= 9",
                     qty_type="shares", quantity=60, symbols=["BBB"]),
)


@pytest.mark.parametrize("field,formula,ungated", [
    ("entry_skip", "Extern(@combined, Shares) > 150", "0"),
    ("quantity_expr", "IIF(Extern(@combined, Shares) > 120, 0.05, 0.1)", "0.1"),
])
@pytest.mark.parametrize("book", BOOKS)
def test_combined_shares_sums_every_member_holding_the_symbol(field, formula, ungated, book):
    """R9: Extern(@combined, Shares) is the members' shares on the symbol, several strategies holding it at once."""
    reference = _equal(field, formula, ungated, book=book, holds=HOLDS_BBB)
    held = {r["strategy_name"]: {t["entry_date"] for t in r["trades"] if t["symbol"] == "BBB"} for r in _rows(reference)
            if r.get("strategy_name") in ("HoldB", "CycleB")}
    assert held["HoldB"] and held["CycleB"], "both members must hold BBB"


def test_entry_skip_net_exp_reads_the_opening_book_not_the_live_one():
    """With only Hold (25 %) held at the open, three 10 % buys on one bar all pass `NetExp > 0.31`: the second and
    third would be skipped if NetExp read the book after the first fill (35 %)."""
    hold = AdvancedStrategy(name="Hold", side="long", entry_setup="BarNum == 3", exit_rule="False", qty_type="percent",
                            quantity=0.25, symbols=["AAA"])
    mkt = AdvancedStrategy(name="Mkt", side="long", qty_type="percent", quantity=0.1, max_positions=4,
                           exit_rule="BarsHeld >= 3", symbols=list(SYMBOLS[1:]), entry_setup="BarNum > 8 and C > MA(C, 4)",
                           entry_skip="NetExp > 0.31")
    frame = _frame()
    reference = run_backtest([hold, mkt], frame, 100000.0, {**DAILY, "core": "python", "bar_core": "off"})
    result = run_backtest([hold, mkt], frame, 100000.0, {**DAILY, "core": "rust"})
    assert _rows(result)[-1]["core_path"] == "rust" and not _rows(result)[-1].get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    trades = [t for r in _rows(reference) if r.get("strategy_name") == "Mkt" for t in r["trades"]]
    held = lambda bar: sum(t["entry_date"] < bar <= t["exit_date"] for t in trades)  # Mkt positions at bar's open
    entries = [t["entry_date"] for t in trades]
    assert any(entries.count(bar) >= 2 and held(bar) == 0 for bar in set(entries)), "no bar with several fills"


def test_entry_skip_each_bar_is_not_rechecked_in_the_re_entry_pass():
    """A resting EntrySkipEachBar order is re-checked once per bar, in the main pass ([PY] reentry_guard is None):
    a main-pass fill that lifts PosCount and an intrabar exit that triggers the re-entry pass do not cancel it."""
    lim = AdvancedStrategy(name="Lim", side="long", qty_type="percent", quantity=0.1, max_positions=4,
                           exit_rule="BarsHeld >= 4", symbols=list(SYMBOLS[1:5]),
                           entry_setup="BarNum > 8 and C < MA(C, 3)", entry_limit="C * 0.985", entry_skip="PosCount >= 2")
    lim.entry_skip_each_bar = True
    stopper = AdvancedStrategy(name="Stopper", side="long", qty_type="percent", quantity=0.05, max_positions=2,
                               exit_rule="BarsHeld >= 2", symbols=["AAA", "FFF"], entry_setup="BarNum > 5",
                               exit_stop="FillPrice * 0.997")
    frame = _frame(seed=3)
    reference = run_backtest([lim, stopper], frame, 100000.0, {**DAILY, "core": "python", "bar_core": "off"})
    result = run_backtest([lim, stopper], frame, 100000.0, {**DAILY, "core": "rust"})
    assert _rows(result)[-1]["core_path"] == "rust" and not _rows(result)[-1].get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()


@pytest.mark.parametrize("field,formula,reason", [
    ("entry_skip", "OrderSum(1) >= 1", "agg:ordersum"),
    ("quantity_expr", "IIF(OrderSum(1) >= 1, 0.05, 0.1)", "agg:ordersum"),
    ("entry_skip", "PendingCount >= 1", "pendingcount"),
    ("entry_skip", "Extern(@combined, NetExp) > 0.3", "through Extern"),
    ("quantity_expr", "IIF(Extern(@Hold, PosCount) > 0, 0.05, 0.1)", "through Extern"),
    ("max_new_positions", "IIF(NetExp > 0.3, 0, 2)", "netexp"),
    # scoped account values: [PY] gives the scope its own book and equity (review items 2 and 3, also MaxNewPos)
    ("setup_skip", "Extern(@Hold, NetExp) > 0.2", "through Extern(@hold"),
    ("setup_skip", "Extern(@combined, NetExp) > 0.2", "through Extern(@combined"),
    ("setup_skip", "Extern(@Hold, Cash) < 50000", "through Extern(@hold"),
    ("entry_skip", "Extern(@Hold, Cash) < 50000", "through Extern(@hold"),
    ("quantity_expr", "IIF(Extern(@Hold, Cash) < 50000, 0.05, 0.1)", "through Extern(@hold"),
    ("quantity_expr", "IIF(Extern(@Hold, Equity) < 50000, 0.05, 0.1)", "through Extern(@hold"),
    ("max_setups", "IIF(Extern(@Hold, Cash) < 50000, 1, 2)", "through Extern(@hold"),
    ("max_new_positions", "IIF(Extern(@Hold, PosCount) > 0, 0, 2)", "through Extern(@hold"),
    ("max_new_positions", "IIF(Extern(@combined, PosCount) > 1, 0, 2)", "through Extern(@combined"),
])
def test_unported_book_reads_stay_refused_before_the_run(field, formula, reason):
    result = run_backtest(_book(field, formula), _frame(bars=30), 100000.0,
                          {**_options(field, formula, DAILY), "core": "rust"})
    fallback = _rows(result)[-1].get("core_fallback") or {}
    assert fallback.get("requested") == "rust" and reason in str(fallback.get("reason")), fallback


def test_entry_skip_each_bar_with_close_entries_stays_refused():
    lim = AdvancedStrategy(name="Close", side="long", qty_type="percent", quantity=0.1, max_positions=2,
                           exit_rule="BarsHeld >= 3", entry_setup="BarNum > 8", entry_time="this_close",
                           entry_skip="C > 0")
    lim.entry_skip_each_bar = True
    result = run_backtest([lim], _frame(bars=30), 100000.0, {**DAILY, "core": "rust"})
    assert "EntrySkipEachBar with close entries" in str((_rows(result)[-1].get("core_fallback") or {}).get("reason"))
