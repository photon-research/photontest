"""Row 17: sequential selector forms on the Rust core, exact against the Python loop (bar_core="off").

Each lifted form has its own case on daily data with 5 symbols (and hourly data with a Daily strategy clock where the
form runs there); the cap of each case binds (Python reports it among the refused entries). The forms left out keep a
named refusal, asserted here.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust import dispatch
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")

from tests.test_rust_core_refused_entries import _frame, _options, _rows  # noqa: E402

CAPITAL = 100_000.0


def _pair(a=None, b=None, clock=None):
    """Two long strategies on the same symbols, different scores and exits."""
    def build():
        first = dict(name="a", side="long", entry_setup="C > C[1] or C < C[2]", setup_score="ROC(C, 2)",
                     exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.1, max_positions=4)
        second = dict(name="b", side="long", entry_setup="ROC(C, 1) > 0", setup_score="-C", exit_rule="BarsHeld >= 3",
                      qty_type="percent", quantity=.1, max_positions=3)
        first.update(a or {})
        second.update(b or {})
        if clock:
            first["decision_timeframe"] = second["decision_timeframe"] = clock
        return [AdvancedStrategy(**first), AdvancedStrategy(**second)]
    return build


def _strict(build, frame, options):
    options = {**options, "include_refused_entries": True}
    reference = _rows(run_backtest(build(), frame, CAPITAL, {**options, "core": "python", "bar_core": "off"}))
    candidate = _rows(run_backtest(build(), frame, CAPITAL, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    for key in ("engine_warnings", "engine_warning_details", "build_warning_details"):
        assert [row.get(key) for row in candidate] == [row.get(key) for row in reference], key
    assert [row.get("refused_entries") for row in candidate] == [row.get("refused_entries") for row in reference]
    return reference


def _reasons(reference):
    return {(row.get("cap_name"), row.get("cap_owner_type")) for row in reference[-1]["refused_entries"]}


def _caps(reference):
    return {name for name, _ in _reasons(reference)}


def _refused(build, frame, options, text):
    candidate = _rows(run_backtest(build(), frame, CAPITAL, {**options, "core": "rust"}))
    fallback = next((row["core_fallback"] for row in candidate if row.get("core_fallback")), None)
    assert fallback is not None and text in fallback["reason"], fallback
    assert all(row.get("core_path") == "python" for row in candidate)


SHAPES = [("1d", None), ("1h", "1d")]


def _shape(timeframe, seed):
    return _frame(seed, n_sym=5, hourly=timeframe == "1h")


# (a) MaxNewEntries: the bar's new-entry fills, counted at the fill (driver.py B.4)
@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("cap", [1, 2])
def test_max_new_entries(timeframe, clock, cap):
    reference = _strict(_pair(clock=clock), _shape(timeframe, 11),
                        _options("sequential", timeframe, max_new_entries=cap, allow_multi_strategy_same_symbol=True))
    assert "max_new_entries" in _caps(reference)


def test_max_new_entries_with_a_resting_order_and_a_market_order():
    build = _pair({"entry_limit": "C * 1.01"}, {"quantity": .05})
    reference = _strict(build, _shape("1d", 12), _options("sequential", "1d", max_new_entries=2, entry_order_days=3,
                                                          allow_multi_strategy_same_symbol=True))
    assert "max_new_entries" in _caps(reference)


# (b) account MinFreeCash at the fill: the cash before the fill less principal and commission (driver.py B.3)
@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("shared", [True, False])
def test_min_free_cash(timeframe, clock, shared):
    reference = _strict(_pair({"quantity": .15}, {"quantity": .15}, clock=clock), _shape(timeframe, 13),
                        _options("sequential", timeframe, min_free_cash=45_000.0 if shared else 22_000.0,
                                 shared_cash=shared, allow_multi_strategy_same_symbol=True))
    assert "min_free_cash" in _caps(reference)


def test_min_free_cash_and_max_new_entries_together():
    reference = _strict(_pair({"quantity": .2}), _shape("1d", 14),
                        _options("sequential", "1d", min_free_cash=40_000.0, max_new_entries=2,
                                 allow_multi_strategy_same_symbol=True))
    assert {"min_free_cash", "max_new_entries"} <= _caps(reference)


# (c) StatsGroup symbol and category counts at the allocation (allocator.try_schedule), in Python's order
@pytest.mark.parametrize("timeframe,clock", SHAPES)
def test_group_max_same_symbol(timeframe, clock):
    groups = [{"name": "grp", "strategies": ["a", "b"], "max_same_symbol": 1}]
    reference = _strict(_pair(clock=clock), _shape(timeframe, 15),
                        _options("sequential", timeframe, stats_groups=groups, allow_multi_strategy_same_symbol=True))
    assert ("max_same_symbol", "stats_group") in _reasons(reference)


def test_group_max_same_symbol_does_not_count_a_working_order():
    # [PY] the group symbol counts start from the held positions: a member's resting order leaves the symbol free
    groups = [{"name": "grp", "strategies": ["a", "b"], "max_same_symbol": 1}]
    reference = _strict(_pair({"entry_limit": "C * 0.985"}), _shape("1d", 16),
                        _options("sequential", "1d", stats_groups=groups, entry_order_days=3,
                                 allow_multi_strategy_same_symbol=True))
    assert ("max_same_symbol", "stats_group") in _reasons(reference)


@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("cap", [1, 2])
def test_group_max_same_category(timeframe, clock, cap):
    # X_CAT is 1 or 2 by symbol: held positions and this pass's cells of both members share the group's count
    groups = [{"name": "grp", "strategies": ["a", "b"], "MaxSameCat": cap}]
    reference = _strict(_pair({"category": "X_CAT"}, {"category": "X_CAT"}, clock=clock), _shape(timeframe, 17),
                        _options("sequential", timeframe, stats_groups=groups, allow_multi_strategy_same_symbol=True))
    assert ("max_same_category", "stats_group") in _reasons(reference)


def test_group_category_ties_with_a_working_order_and_the_strategy_cap():
    # a's resting limit orders hold category capacity; a's own MaxSameCat and the group's both bind
    groups = [{"name": "grp", "strategies": ["a", "b"], "max_same_cat": 2, "max_same_symbol": 2}]
    build = _pair({"category": "X_CAT", "max_same_cat": 1, "entry_limit": "C * 0.99"}, {"category": "X_CAT"})
    reference = _strict(build, _shape("1d", 18), _options("sequential", "1d", stats_groups=groups, entry_order_days=3,
                                                          allow_multi_strategy_same_symbol=True))
    assert {("max_same_category", "stats_group"), ("max_same_category", "strategy")} <= _reasons(reference)


def test_group_counts_with_max_per_turn_trim():
    # [PY] the MaxPerTurn trim comes after the allocator: a trimmed cell holds its group symbol and category
    groups = [{"name": "grp", "strategies": ["a", "b"], "max_same_symbol": 1, "max_same_cat": 2}]
    build = _pair({"category": "X_CAT", "max_per_turn": 1}, {"category": "X_CAT"})
    reference = _strict(build, _shape("1d", 19), _options("sequential", "1d", stats_groups=groups,
                                                          allow_multi_strategy_same_symbol=True))
    assert "max_per_turn" in _caps(reference)


@pytest.mark.parametrize("cap", ["max_same_symbol", "max_same_category"])
@pytest.mark.parametrize("holder", ["trimmed", "zero_size"])
def test_group_count_held_by_a_cell_that_makes_no_order(cap, holder):
    # [PY] try_schedule counts a MaxPerTurn-trimmed cell and a cell sized to zero at the fill in the group: a later
    # member's candidate is refused behind it
    group = {"max_same_symbol": 1} if cap == "max_same_symbol" else {"max_same_cat": 1}
    groups = [{"name": "grp", "strategies": ["a", "b"], **group}]
    a = {"category": "X_CAT", **({"max_per_turn": 1} if holder == "trimmed" else {"qty_type": "money", "quantity": 20})}
    extra = {} if holder == "trimmed" else {"qty_round_step": 1.0}
    reference = _strict(_pair(a, {"category": "X_CAT"}), _shape("1d", 31),
                        _options("sequential", "1d", stats_groups=groups, allow_multi_strategy_same_symbol=True,
                                 **extra))
    rows = reference[-1]["refused_entries"]
    held = "max_per_turn" if holder == "trimmed" else "qty_zero_after_sizing"
    key = (lambda row: (row["date"], row["symbol"])) if cap == "max_same_symbol" else (lambda row: row["date"])
    holders = {key(row) for row in rows if row["strategy"] == "a" and row["cap_name"] == held}
    behind = {key(row) for row in rows if row["strategy"] == "b" and row["cap_name"] == cap
              and row["cap_owner_type"] == "stats_group"}
    assert holders & behind


@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("cap", [1, 2])
def test_group_max_same_category_with_the_realtest_selector(timeframe, clock, entry_time, cap):
    # the selector of every script: a group's positions, orders and this pass's entries in the candidate's category
    fields = {"category": "X_CAT", "entry_time": entry_time}
    reference = _strict(_pair(fields, {**fields, "max_same_cat": 1}, clock=clock), _shape(timeframe, 20),
                        _options("realtest", timeframe, allow_multi_strategy_same_symbol=True,
                                 stats_groups=[{"name": "grp", "strategies": ["a", "b"], "MaxSameCat": cap}]))
    assert ("max_same_category", "stats_group") in _reasons(reference)


def test_group_category_cap_counts_waiting_orders_with_the_realtest_selector():
    groups = [{"name": "grp", "strategies": ["a", "b"], "max_same_cat": 1}]
    build = _pair({"category": "X_CAT", "entry_limit": "C * 0.97"}, {"category": "X_CAT"})
    reference = _strict(build, _shape("1d", 18), _options("realtest", "1d", stats_groups=groups, entry_order_days=3,
                                                          allow_multi_strategy_same_symbol=True))
    assert ("max_same_category", "stats_group") in _reasons(reference)


def test_group_category_cap_over_a_target_strategy_stays_refused():
    def build():
        return [*_pair({"category": "X_CAT"})()[:1],
                AdvancedStrategy(name="t", side="long", position_mode="target", entry_setup="", exit_rule="",
                                 quantity_expr="20", qty_type="shares", entry_time="next_open", exit_time="next_open")]
    groups = [{"name": "grp", "strategies": ["a", "t"], "max_same_cat": 1}]
    _refused(build, _shape("1d", 20), _options("realtest", "1d", stats_groups=groups),
             "StatsGroup MaxSameCat with a target strategy in the group")


# (d) leverage
@pytest.mark.parametrize("timeframe,clock", SHAPES)
def test_leverage_clip(timeframe, clock):
    # (d) the buying-power clip at the fill: the account's leverage less the running long book
    build, frame = _pair({"quantity": .4}, {"quantity": .4}, clock=clock), _shape(timeframe, 21)
    options = _options("sequential", timeframe, max_leverage=2.0, allow_multi_strategy_same_symbol=True)
    reference = _strict(build, frame, {**options, "enable_leverage": True})
    flat = _rows(run_backtest(build(), frame, CAPITAL, {**options, "core": "python", "bar_core": "off"}))
    shares = [[t["shares"] for t in row.get("trades", [])] for row in reference]
    assert shares != [[t["shares"] for t in row.get("trades", [])] for row in flat]


# (e) a MaxSetups formula: read on the strategy's first candidate in symbol order
@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("formula", ["If(C > 45, 1, 2)", "Max(1, 3 - PosCount)"])
def test_max_setups_formula(timeframe, clock, formula):
    reference = _strict(_pair({"max_setups": formula, "max_positions": 5}, clock=clock), _shape(timeframe, 22),
                        _options("sequential", timeframe, allow_multi_strategy_same_symbol=True))
    assert "max_setups" in _caps(reference)


# (f) SetupSkip reading the book
def test_setup_skip_reading_the_book_stays_refused():
    # [PY] reads it at the allocation and again at the fill (recheck_setup_skip_on_scheduled_fill); the core reads it
    # once (a try lifting it differed)
    _refused(_pair({"setup_skip": "NetExp > 0.25"}), _shape("1d", 23), _options("sequential", "1d"),
             "a SetupSkip reading the book with the sequential selector")


# (g) QtyFinal on a market order, sized at the fill
@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("form", [
    dict(qty_type="shares", quantity=60, qty_final="if(C > C[1], Shares * 0.5, Shares + 7)"),
    dict(qty_type="money", quantity=9000, qty_final="Min(Equity * 0.08, Cash * 0.5) * Side"),
    dict(qty_type="shares", quantity=50, qty_final="if(C > C[1], 0, Shares)"),
])
def test_qty_final_market(timeframe, clock, form):
    if clock and form["qty_type"] == "money":
        pytest.skip("[PY] refuses money quantities on a scheduled clock")
    reference = _strict(_pair(form, clock=clock), _shape(timeframe, 24),
                        _options("sequential", timeframe, allow_multi_strategy_same_symbol=True))
    shares = {t["shares"] for row in reference if row.get("strategy_name", row.get("name")) == "a"
              for t in row.get("trades", [])}
    if form["qty_final"].startswith("if(C > C[1], 0"):
        assert "qty_zero_after_sizing" in _caps(reference)
    else:
        assert shares and shares != {float(form["quantity"])}


def test_qty_final_on_a_price_order_stays_refused():
    _refused(_pair({"qty_type": "shares", "quantity": 60, "qty_final": "Shares * 0.5", "entry_limit": "C * 0.99"}),
             _shape("1d", 25), _options("sequential", "1d"), "QtyFinal on price orders with the sequential selector")


# (h) QtyRound / PriceRound formulas on resting orders
def _stepped(seed):
    """X_STEP alternates 10 / 5 bar by bar: a formula step reading it changes on every bar an order rests."""
    frame = _shape("1d", seed)
    dates = frame.index.get_level_values(0)
    rows = dates.unique().sort_values().get_indexer(dates)
    out = frame.assign(X_STEP=np.where(rows % 2 == 0, 10.0, 5.0))
    out.attrs.update(frame.attrs)
    return out


def test_qty_round_formula_on_a_resting_order():
    # (h) the order's QtyRound grid is its creation row's ([PY] _pending_order_creation_bar; engine.rs grid_bar), also
    # where the step changes while it rests
    build = _pair({"qty_type": "percent", "quantity": .1, "qty_round": "X_STEP", "entry_limit": "C * 0.99"})
    frame, options = _stepped(26), _options("sequential", "1d")
    reference = _strict(build, frame, {**options, "entry_order_days": 3})
    one_bar = _rows(run_backtest(build(), frame, CAPITAL, {**options, "core": "python", "bar_core": "off"}))
    a = lambda rows: [t["entry_date"] for row in rows if row.get("strategy_name", row.get("name")) == "a"
                      for t in row.get("trades", [])]
    assert a(reference) != a(one_bar)  # some orders filled after resting (the step changed on their fill bar)


@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_price_round_formula_on_a_resting_order(selector):
    # [PY] driver.py _resolve_stop_limit rounds a working order's stored level again on each later bar with that bar's
    # step; the core does the same (engine.rs resting_check). X_STEP changes while orders rest: on the creation-step
    # core a try differed (raw_entry_price)
    _strict(_pair({"price_round": "If(X_STEP > 7, 0.5, 0.01)", "entry_limit": "C * 0.99"}), _stepped(27),
            _options(selector, "1d", entry_order_days=3))


@pytest.mark.parametrize("selector,message", [
    ("sequential", "a PriceRound formula on a working order on a strategy clock"),
    ("realtest", "a PriceRound formula on a working order that rests past its bar on a strategy clock")])
def test_price_round_formula_on_a_clocked_resting_order_stays_refused(selector, message):
    # no parity case pins the re-rounded level of a clocked resting order, under either selector
    _refused(_pair({"price_round": "If(C > 50, 0.5, 0.01)", "entry_limit": "C * 0.99"}, clock="1d"), _shape("1h", 27),
             _options(selector, "1h", entry_order_days=3), message)


# Row 35 (3) and row 36: NextClose and explicit NextOpen price orders under the sequential selector
def test_next_close_stays_refused():
    # [PY] sizes a scheduled NextClose fill from its decision row's cash and equity (row 35 routing); a try lifting
    # it differed in the sizes
    _refused(_pair({"entry_time": "next_close"}), _shape("1d", 28), _options("sequential", "1d"),
             "NextClose entries require the RealTest selector")


@pytest.mark.parametrize("leg", ["entry_limit", "entry_stop"])
def test_next_open_price_order(leg):
    # Row 36: an explicit NextOpen price order fills at the open or not at all ([PY] price_at_open)
    price = "C * 0.99" if leg == "entry_limit" else "C * 1.01"
    reference = _strict(_pair({"entry_time": "next_open", leg: price}, {"entry_time": "next_open"}), _shape("1d", 29),
                        _options("sequential", "1d", allow_multi_strategy_same_symbol=True))
    assert any(row.get("trades") for row in reference if row.get("strategy_name", row.get("name")) == "a")


# Stop-limit entries and QtyType fraction under the default selector
LEVELS = {"long": {"entry_stop": "C * 1.004", "entry_limit": "C * 1.012"},
          "gap": {"entry_stop": "C * 0.999", "entry_limit": "C * 1.001"},
          "short": {"side": "short", "entry_stop": "C * 0.996", "entry_limit": "C * 0.988"}}


@pytest.mark.parametrize("timeframe,clock", SHAPES)
@pytest.mark.parametrize("days", [0, 3])
@pytest.mark.parametrize("levels", sorted(LEVELS))
def test_stop_limit(timeframe, clock, days, levels):
    reference = _strict(_pair({**LEVELS[levels], "quantity": .4}, {**LEVELS["gap"], "qty_type": "shares", "quantity": 700},
                              clock), _shape(timeframe, 31),
                        _options("sequential", timeframe, entry_order_days=days, allow_multi_strategy_same_symbol=True))
    assert sum(len(row.get("trades") or []) for row in reference if row.get("strategy_name") in ("a", "b")) > 2


@pytest.mark.parametrize("a,b,options", [
    ({}, {}, {}), ({"quantity": 1.}, {}, {}), ({"side": "short"}, {"quantity": 1.}, {}), ({}, {"side": "short"}, {"shared_cash": False}),
    ({"entry_time": "this_close"}, {}, {}), ({"entry_limit": "C * 0.99"}, LEVELS["gap"], {"entry_order_days": 3}),
    ({"qty_round": 10}, {"qty_price": "fill_price"}, {"slippage_bps": 20.}), ({"is_tracker": True}, {}, {}),
    ({"quantity_expr": "IF(C > O, 0.2, 0.4)"}, {"qty_final": "Shares / 10000"}, {"max_volume_participation": .005}),
], ids=["market", "full", "short", "own_cash", "close", "resting", "rounded", "tracker", "formulas"])
def test_fraction_of_the_cash(a, b, options):
    fraction = {"qty_type": "fraction", "quantity": .5}
    _strict(_pair({**fraction, **a}, {**fraction, **b}), _shape("1d", 32),
            _options("sequential", "1d", allow_multi_strategy_same_symbol=True, **options))


def _one_bar(bar=(100., 100., 100., 100.), options=None, run=_strict, **strategy):
    """Three symbols that stand at 100; the orders of row 1 meet ``bar`` on row 2. The fills: (shares, price) in fill order."""
    frame = _frame(1, n_sym=3, bars=6)
    frame[["O", "H", "L", "C"]] = 100.
    frame["X_SCORE"] = [3., 2., 1.] * 6
    frame.loc[(frame.index.get_level_values("date").unique()[2], slice(None)), ["O", "H", "L", "C"]] = bar
    build = lambda: [AdvancedStrategy(**{**dict(name="a", side="long", entry_setup="BarNum == 2", setup_score="X_SCORE",  # noqa: E731
                                                exit_rule="BarsHeld >= 2", max_positions=3), **strategy})]
    reference = run(build, frame, _options("sequential", "1d", commission_fixed=0., entry_order_days=0, **(options or {})))
    return [(trade["shares"], trade["entry_price"]) for trade in
            sorted(reference[0].get("trades") or [], key=lambda trade: trade["symbol"])]


def test_three_fractions_on_one_bar_by_hand():
    # half of 100,000, of the 50,000 left, of the 25,000 left; a short brings its proceeds: 100,000, 150,000, 225,000
    assert _one_bar(qty_type="fraction", quantity=.5) == [(500., 100.), (250., 100.), (125., 100.)]
    assert _one_bar(qty_type="fraction", quantity=1.) == [(1000., 100.)]
    assert _one_bar(qty_type="fraction", quantity=.5, side="short") == [(500., 100.), (750., 100.), (1125., 100.)]
    # sized at the order price: a limit of 80 that the bar reaches
    assert _one_bar((100., 100., 80., 100.), qty_type="fraction", quantity=.5, entry_limit="80") == [
        (625., 80.), (312.5, 80.), (156.25, 80.)]
    # the order price of a stop-limit is its limit, also when it fills at the stop
    assert _one_bar((100., 104., 100., 103.), qty_type="fraction", quantity=.4, entry_stop="102", entry_limit="125")[0] == (320., 102.)


@pytest.mark.parametrize("side,bar,price", [
    ("long", (100., 104., 100., 103.), 102.),    # the stop is met inside the bar: filled there
    ("long", (103., 108., 103., 106.), 103.),    # the open is past the stop and within the limit
    ("long", (110., 112., 104., 111.), 105.),    # a gap past both, back to the limit
    ("long", (110., 112., 106., 111.), None),    # a gap past both, the limit is not reached: no order is filled
    ("short", (100., 100., 96., 97.), 98.),
    ("short", (90., 96., 88., 89.), 95.),
    ("short", (90., 94., 88., 89.), None),
])
def test_stop_limit_with_scarce_cash_by_hand(side, bar, price):
    levels = {"entry_stop": "102", "entry_limit": "105"} if side == "long" else {"entry_stop": "98", "entry_limit": "95"}
    fills = _one_bar(bar, side=side, qty_type="shares", quantity=400, **levels)
    if price is None:
        assert not fills
        return
    # 100,000 pays for two longs of 400 and a part of the third; a short needs no cash
    third = 400. if side == "short" else 100_000. / price - 800.
    assert [shares for shares, _ in fills] == pytest.approx([400., 400., third]) and {px for _, px in fills} == {price}


@pytest.mark.parametrize("core_name", ["python", "rust_only"])  # not _strict: the trade's `fraction` label reads the stop on Rust
def test_a_cap_reads_a_stop_limit_at_its_limit(core_name):
    # QtyPrice: OrderPrice, 60,000 at the limit of 95 under a limit of 60,000: it fits, though the stop of 98 fills it
    fills = _one_bar((100., 100., 96., 97.), {"max_gross_exposure": 60_000.}, side="short", qty_type="percent", quantity=.6,
                     qty_price="order_price", entry_stop="98", entry_limit="95",
                     run=lambda build, frame, options: _rows(run_backtest(build(), frame, CAPITAL, {**options, "core": core_name})))
    assert fills == [(pytest.approx(60_000. / 95.), 98.)]


@pytest.mark.parametrize("own,options,what", [
    ({"qty_type": "fraction"}, {}, "QtyType fraction with the default selector"),
    ({"entry_limit": "C * 0.99"}, {"price_on_market": "close"}, "price_on_market='close' with a price order"),
])
def test_the_shapes_that_stay_out_of_live(own, options, what):
    with pytest.raises(dispatch.RustUnsupported, match=f"{what}.* runs in tests only"):
        dispatch._run_rust(_pair(own)(), _shape("1d", 33), CAPITAL, {**_options("sequential", "1d", **options), "_live_step": True})
