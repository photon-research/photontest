"""Row 25: Reduce with StatsGroup exposure, invested and formula caps and MinFreeCash floors on the Rust core, strictly
against the Python loop ([PY] allocator.allocate_entries_realtest: _compute_reduce_shares over the account and
StatsGroup caps on the entering strategy's allocation (CASH-8), the bounded caps' headroom (bounded_group_cap_headroom),
the Reduce dollar floor before a deferred QtyRound, then the rechecks at the commission quoted again)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.test_rust_core_e2b import WEIGHT, _exact, _trade_keys
from tests.test_rust_core_slice import _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = {**WEIGHT, "bar_core": "off"}


def _run(strategies, frame, options, engine, capital=100_000.):
    return result_items(run_backtest(strategies, frame, capital, {**options, "core": engine}))


def _refused(rows):
    return rows[-1].get("refused_entries") or []


def _parity(build, frame, options, capital=100_000.):
    """Rust == the Python loop: results, warnings, trades to the bit and every refused entry (reason, owner, order)."""
    reference = _run(build(), frame, options, "python", capital)
    candidate = _run(build(), frame, options, "rust", capital)
    assert all(row["core_path"] == "rust" and not row.get("core_fallback") for row in candidate), \
        candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for key in ("build_warning_details", "engine_warnings"):
        assert [row.get(key, []) for row in candidate] == [row.get(key, []) for row in reference]
    assert _trade_keys(candidate) == _trade_keys(reference)
    assert _exact(candidate) == _exact(reference)
    assert _refused(candidate) == _refused(reference)
    return reference


def _builds(reduce, futures=False, alloc=False):
    common = dict(entry_setup="C > 0", qty_round=None, reduce=reduce)
    if futures:
        common["futures_margin"] = "0.5 * C * 50"
    if alloc:
        # S.Alloc = 0.6 x the account: the percent group caps divide by it (CASH-8)
        common.update(allocation_basis="combined", allocation_scale=0.6, qty_price=None)
    return {
        "limit": lambda: [_strategy("A", "long", max_per_turn=2, quantity=0.08, **common),
                          _strategy("B", "long", max_per_turn=2, quantity=0.06, **common),
                          _strategy("C", "short", max_per_turn=2, quantity=0.07, **common)],
        "market": lambda: [_strategy(name, side, entry_limit=None, entry_time="next_open", max_per_turn=3, quantity=q,
                                     **common)
                           for name, side, q in (("A", "long", 0.08), ("B", "long", 0.05), ("C", "short", 0.07))],
    }


GROUPS = {
    # (1) group MaxExposure
    "exposure": ({"Book": {"strategies": "ALL", "max_gross_exposure": 0.3}}, {"max_gross_exposure"}),
    "side_exposure": ({"Book": {"strategies": "ALL", "max_long_exposure": 0.15, "max_short_exposure": 0.08}},
                      {"max_long_exposure", "max_short_exposure"}),
    # (2) group MaxInvested
    "invested": ({"Book": {"strategies": "ALL", "max_invested": 30_000.0}}, {"max_invested"}),
    "side_invested": ({"Book": {"strategies": "ALL", "max_long_invested": 16_000.0, "max_short_invested": 8_000.0}},
                      {"max_long_invested", "max_invested"}),
    # (3) formula group caps
    "formula": ({"Book": {"strategies": "ALL", "max_gross_exposure": "0.1 + 0.2", "max_net_exposure": "0.05 + 0.07"}},
                {"max_gross_exposure", "max_net_exposure"}),
    # (4) two MinFreeCash groups (B in both); an equity short frees cash, a futures short holds collateral
    "floors": ({"Left": {"strategies": ["A", "B"], "min_free_cash": 90_000.0},
                "Right": {"strategies": ["B", "C"], "min_free_cash": 86_000.0}}, {"min_free_cash"}),
    # a floor beside the group's symbol cap (both bounded caps; the first smallest headroom reduces)
    "floor_symbol": ({"Book": {"strategies": "ALL", "min_free_cash": 88_000.0, "max_symbol_exposure": 0.075}},
                     {"min_free_cash", "max_symbol_exposure"}),
    # the rejecting group's precedence: B in both groups, the groups in name order
    "overlap": ({"Left": {"strategies": ["A", "B"], "max_long_invested": 12_000.0},
                 "Right": {"strategies": ["B", "C"], "max_invested": 14_000.0, "max_short_exposure": 0.06}},
                {"max_long_invested", "max_invested", "max_short_exposure"}),
}


def _binds(build, frame, options, labels):
    # the cap binds: without Reduce it refuses entries by its own label, and Reduce changes the trades
    plain = _run(build(False), frame, options, "python")
    seen = {row.get("cap_name") for row in _refused(plain)}
    assert seen & labels, (sorted(seen - {None}), labels)
    return _trade_keys(plain)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("build", ["limit", "market", "futures"])
@pytest.mark.parametrize("reduce", [True, 500.0])
@pytest.mark.parametrize("groups", sorted(GROUPS))
def test_reduce_with_group_caps_matches_python(groups, reduce, build, seed):
    futures = build == "futures"
    make = lambda r: _builds(r, futures=futures)["limit" if futures else build]()  # noqa: E731
    options = {**RT, "stats_groups": GROUPS[groups][0], **({"point_value": 50} if futures else {})}
    frame = _frame(seed)
    reference = _parity(lambda: make(reduce), frame, options)
    plain = _binds(make, frame, options, GROUPS[groups][1])
    assert _trade_keys(reference) != plain


@pytest.mark.parametrize("build", ["limit", "futures"])
@pytest.mark.parametrize("reduce", [True, 500.0])
@pytest.mark.parametrize("groups", ["exposure", "formula", "floor_symbol", "side_invested"])
def test_reduce_on_the_strategy_allocation_matches_python(groups, reduce, build):
    # strategy allocation != account equity: the percent group caps (and the group symbol cap) read S.Alloc
    futures = build == "futures"
    make = lambda r: _builds(r, futures=futures, alloc=True)["limit"]()  # noqa: E731
    options = {**RT, "stats_groups": GROUPS[groups][0], **({"point_value": 50} if futures else {})}
    frame = _frame(0)
    reference = _parity(lambda: make(reduce), frame, options)
    plain = _binds(make, frame, options, GROUPS[groups][1])
    assert _trade_keys(reference) != plain


# own-sized strategies: use_combined_equity False, the own and start bases (S.Alloc != the account, CASH-8)
SLEEVES = {"A": 0.5, "B": 0.3, "C": 0.2}
BASES = {"separate": (None, False), "own": ("own", True), "own_separate": ("own", False),
         "start": ("start", True), "start_separate": ("start", False)}


@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize("groups", ["exposure", "side_exposure", "floor_symbol"])
@pytest.mark.parametrize("basis", sorted(BASES))
def test_group_caps_on_own_sized_strategies_match_python(basis, groups, reduce):
    code, combined = BASES[basis]

    def make(r):
        strategies = _builds(r)["limit"]()
        for st in strategies:
            st.allocation, st.qty_price = SLEEVES[st.name], None
            if code:
                st.allocation_basis = code
        return strategies

    options = {**RT, "use_combined_equity": combined, "stats_groups": GROUPS[groups][0]}
    frame = _frame(0)
    reference = _parity(lambda: make(reduce), frame, options)
    plain = _binds(make, frame, options, GROUPS[groups][1])
    if reduce:
        assert _trade_keys(reference) != plain


def _most_held(rows, name):
    # the most positions the strategy holds at once (at an entry date)
    spans = [(pd.Timestamp(t["entry_date"]), pd.Timestamp(t["exit_date"])) for row in rows
             if row["strategy_name"] == name for t in row["trades"]]
    return max(sum(entry <= day < exit_ for entry, exit_ in spans) for day, _ in spans)


@pytest.mark.parametrize("groups", [{"max_invested": 58_000.0}, {"max_gross_exposure": 0.58}])
def test_reduce_against_a_group_book_of_many_held_symbols_and_resting_orders(groups):
    # A holds up to 10 symbols (8 or more: NumPy's pairwise lanes) and B's limit entries rest for 3 bars: the group
    # book is A's positions' sum, then B's, then B's orders' sum; B's entries reduce against the group cap
    def make(reduce):
        common = dict(entry_setup="C > 0", qty_round=None, reduce=reduce)
        return [_strategy("A", "long", entry_limit=None, entry_time="next_open", exit_rule="bars_held >= 40",
                          max_positions=10, max_per_turn=10, quantity=0.05, **common),
                _strategy("B", "long", max_positions=3, max_per_turn=3, quantity=0.06, **common)]

    options = {**RT, "entry_order_days": 3, "stats_groups": {"Book": {"strategies": "ALL", **groups}}}
    frame = _frame(0, n_sym=10)
    reference = _parity(lambda: make(True), frame, options)
    assert _most_held(reference, "A") >= 8
    plain = _binds(make, frame, options, set(groups))
    assert _trade_keys(reference) != plain


# ---------------------------------------------------------------------------------------- hand-checked daily cases

DAILY = {"timeframe": "1d", "selector_mode": "realtest", "allocator_mode": "realtest",
         "use_prev_bar_for_entries": False, "liquidate_on_end": True, "bar_core": "off",
         "include_refused_entries": True}


def _flat(symbols, bars=8, price=100.):
    dates = pd.bdate_range("2025-01-06", periods=bars)
    frame = pd.DataFrame({**{key: price for key in "OHLC"}, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1d", bar_label="start")
    return frame


def _daily(name, symbols, **fields):
    return AdvancedStrategy(**dict(name=name, side="long", entry_setup="BarNum == 2", entry_time="next_open",
                                   exit_rule="BarsHeld >= 3", exit_time="next_open", qty_type="shares", quantity=100,
                                   max_positions=2, max_per_turn=2, symbols=symbols) | fields)


@pytest.mark.parametrize("reduce", [True, 500.0])
def test_two_setups_hitting_one_cap_in_one_pass(reduce):
    # 4 x 100 shares at 100 against a group MaxInvested of 25,000: two fill, the third reduces to the 5,000 left,
    # the fourth finds none and reports the group's cap
    build = lambda: [_daily("A", ["S0", "S1"], reduce=reduce), _daily("B", ["S2", "S3"], reduce=reduce)]  # noqa: E731
    options = {**DAILY, "stats_groups": {"Book": {"strategies": "ALL", "max_invested": 25_000.0}}}
    reference = _parity(build, _flat(["S0", "S1", "S2", "S3"]), options)
    assert sorted(t["shares"] for row in reference for t in row.get("trades", [])
                  if row["strategy_name"] != "PORTFOLIO") == [50.0, 100.0, 100.0]
    assert [row.get("cap_name") for row in _refused(reference)] == ["max_invested"]


def test_percent_group_cap_reduces_on_the_strategy_allocation():
    # S.Alloc = 0.5 x 100,000: a group MaxExposure of 0.25 holds 12,500 (not 25,000 of the account)
    build = lambda: [_daily("A", ["S0", "S1"], reduce=True, allocation_basis="combined",  # noqa: E731
                            allocation_scale=0.5)]
    options = {**DAILY, "stats_groups": {"Book": {"strategies": "ALL", "max_gross_exposure": 0.25}}}
    reference = _parity(build, _flat(["S0", "S1"]), options)
    assert sorted(t["shares"] for row in reference for t in row.get("trades", [])
                  if row["strategy_name"] != "PORTFOLIO") == [25.0, 100.0]


@pytest.mark.parametrize("reduce", [True, 500.0])
def test_floor_reduce_with_quantity_commission_and_qty_round(reduce):
    # floor 95,000: A reduces to (100,000 - 95,000 - 6) / 100 = 49.94 unrounded (its commission quoted at 100
    # shares), the floor book keeps that reservation less the commission at 49.94 shares; QtyRound 10 then gives 40.
    # B finds 3.497 left: Reduce True admits 0.035 shares, which QtyRound drops; Reduce 500 refuses it.
    build = lambda: [_daily(name, [symbol], reduce=reduce, qty_round=10, commission="1 + 0.05 * Shares",  # noqa: E731
                            max_positions=1, max_per_turn=1)
                     for name, symbol in (("A", "S0"), ("B", "S1"))]
    options = {**DAILY, "fee_model": "commission",
               "stats_groups": {"Book": {"strategies": "ALL", "min_free_cash": 95_000.0}}}
    reference = _parity(build, _flat(["S0", "S1"]), options)
    trades = {row["strategy_name"]: [t["shares"] for t in row.get("trades", [])] for row in reference}
    assert trades["A"] == [40.0] and trades["B"] == []


@pytest.mark.parametrize("side", ["long", "short"])
def test_equity_short_and_futures_collateral_floors(side):
    # an equity short adds cash: the floor never reduces it; a futures order holds its collateral on either side
    for futures in (False, True):
        # collateral 60 a contract: 100 contracts hold 6,000 of the 5,000 free above the floor
        fields = {"futures_margin": "60"} if futures else {}
        build = lambda: [_daily("A", ["S0"], side=side, reduce=True, quantity=100, max_positions=1,  # noqa: E731
                                **fields)]
        options = {**DAILY, "stats_groups": {"Book": {"strategies": "ALL", "min_free_cash": 95_000.0}}}
        reference = _parity(build, _flat(["S0"]), options)
        shares = [t["shares"] for row in reference if row["strategy_name"] == "A" for t in row["trades"]]
        assert len(shares) == 1
        assert (shares[0] < 100.0) == (futures or side == "long")


def test_reduce_against_the_group_symbol_book_of_orders_and_positions():
    # S's group symbol book: A's resting limit order, then B's and C's positions, in strategy order (10.1 x 91.37 +
    # 10.8 x 101.37 + 22.7 x 101.37, in that order; the other order differs in the last bit); D's entry on S reduces
    # to the group's MaxSymbolExposure (10,000)
    def build():
        held = dict(max_positions=1, max_per_turn=1, exit_rule="BarsHeld >= 5")
        return [_daily("A", ["S"], entry_time="intraday", entry_limit="C - 10", quantity=10.1, **held),
                _daily("B", ["S"], quantity=10.8, **held), _daily("C", ["S"], quantity=22.7, **held),
                _daily("D", ["S"], entry_setup="BarNum == 3", quantity=100, reduce=True, **held)]

    options = {**DAILY, "entry_order_days": 5, "allow_multi_strategy_same_symbol": True,
               "stats_groups": {"Book": {"strategies": "ALL", "max_symbol_exposure": 0.1}}}
    reference = _parity(build, _flat(["S"], bars=10, price=101.37), options)
    shares = {row["strategy_name"]: [t["shares"] for t in row.get("trades", [])] for row in reference}
    assert shares["A"] == [] and shares["B"] == [10.8] and shares["C"] == [22.7]
    assert len(shares["D"]) == 1 and 0.0 < shares["D"][0] < 100.0 and shares["D"][0] != int(shares["D"][0])


def test_reduce_past_a_group_count_cap_and_a_futures_floor_falls_back():
    # NOTE (Python): a futures floor's label replaces the group count cap's, so the Python loop reduces an entry past
    # MaxPositions. Rust does not mirror it: the run falls back by name and equals Python.
    build = lambda: [_daily("A", ["S0"], reduce=True, futures_margin="60", max_positions=1),  # noqa: E731
                     _daily("B", ["S1"], reduce=True, futures_margin="60", max_positions=1,
                            entry_setup="BarNum == 3")]
    options = {**DAILY, "stats_groups": {"Book": {"strategies": "ALL", "max_positions": 1,
                                                  "min_free_cash": 5_000.0}}}
    frame = _flat(["S0", "S1"])
    reference = _run(build(), frame, options, "python", 10_000.)
    candidate = _run(build(), frame, options, "rust", 10_000.)
    assert all(row["core_path"] == "python" and "past a StatsGroup count cap" in row["core_fallback"]["reason"]
               for row in candidate), [row.get("core_fallback") for row in candidate]
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


# ---------------------------------------------------------------------------------------------- kept refusals

SEQUENTIAL = {**{k: v for k, v in WEIGHT.items() if k != "rt_selection_mode"}, "selector_mode": "sequential",
              "allocator_mode": "sequential"}

def test_reduce_keeps_its_python_refusals():
    # Reduce needs the RealTest selector (the Python engine raises too); a non-number Reduce is refused by both
    build = lambda: [_strategy("A", "long", entry_setup="C > 0", qty_round=None, reduce=True)]  # noqa: E731
    with pytest.raises(RustFallbackRefused, match="Reduce requires the RealTest selector"):
        run_backtest(build(), _frame(0), 100_000., {**SEQUENTIAL, "core": "rust_only"})
    strategies = build()
    strategies[0].reduce = np.inf
    with pytest.raises((RustFallbackRefused, ValueError), match="(?i)reduce must be a bool or a finite non-?negative"):
        run_backtest(strategies, _frame(0), 100_000., {**RT, "core": "rust_only"})


def test_a_group_cap_on_a_strategy_allocation_holds_with_the_default_selector():
    """The group may hold 0.2 of the 60,000 allocated. Which orders fill differs from the RealTest selector, with a cap or without."""
    build = [_strategy("A", "long", entry_setup="C > 0", allocation_basis="combined", allocation_scale=0.6,
                       qty_price=None)]
    held = []
    for groups in ({"Book": {"strategies": "ALL", "max_gross_exposure": 0.2}}, {}):
        trades = run_backtest(build, _frame(0), 100_000., {**SEQUENTIAL, "stats_groups": groups, "core": "rust_only"})["trades"]
        held.append(max(sum(t["shares"] * t["entry_price"] for t in trades if t["entry_date"] <= day <= t["exit_date"] - 1)
                        for day in {t["entry_date"] for t in trades}))
    assert 0 < held[0] <= 0.2 * 60_000 < held[1]
