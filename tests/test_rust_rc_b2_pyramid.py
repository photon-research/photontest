"""Row 47 (RC-b2e): pyramid adds on the Rust core beside strategy clocks, account and StatsGroup caps, leverage,
static QtyRound formulas, QtyPrice: OrderPrice route slips and a position-dependent FuturesMargin.

[PY] driver.py pyramid block: an add fills at the close of the row carrying the packed entry signal (on a scheduled
clock the execution row the decision is gathered onto). It sizes like an entry (the buying power left under leverage,
less the close book's long value and the close's earlier add commissions; then the fee clip), checks the account
exposure and dollar caps on the close book, the account symbol cap on the post-add value, and the ordinary StatsGroup
caps with one more position and one more new entry, which it then reserves. Each case runs on the Python loop
(bar_core="off") and on the Rust core (core_path "rust") and equals it exactly; each cap binds (an add is refused).
The base core refused every case by name (the red run). Shapes outside the port keep a narrow named refusal.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
               qty_round_step=0, working_orders_mode="creation_time", fee_model="commission")


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _warnings(result):
    return [[json.dumps(item, sort_keys=True, default=str) for key in ("engine_warning_details", "warning_events")
             for item in row.get(key) or ()] for row in _rows(result)]


def _strict(build, frame, options, capital=100_000.):
    reference = run_backtest(build(), frame.copy(), capital, {**options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(build(), frame.copy(), capital, {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is None, fallback
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
    assert _warnings(reference) == _warnings(candidate)
    for expected, actual in zip(_rows(reference), _rows(candidate)):
        assert actual.get("refused_entries") == expected.get("refused_entries")
    return reference


def _refused(build, frame, options, text, capital=100_000.):
    candidate = run_backtest(build(), frame.copy(), capital, {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is not None and text in fallback["reason"], fallback
    assert all(row.get("core_path") == "python" for row in _rows(candidate))
    reference = run_backtest(build(), frame.copy(), capital, {**options, "core": "python", "bar_core": "off"})
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    return reference


def _daily(prices: dict[str, list[float]]) -> pd.DataFrame:
    """Each bar opens at the prior close, so a NextOpen entry fills at its decision close and an add's execution
    close differs from its decision close."""
    n = len(next(iter(prices.values())))
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = []
    for symbol, close in prices.items():
        close = np.asarray(close, dtype=float)
        open_ = np.r_[close[0], close[:-1]]
        parts.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + 1., "L": np.minimum(open_, close) - 1.,
                                   "C": close, "V": 1e6},
                                  index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index()


def _shares(result, strategy="P"):
    return {t["symbol"]: t["shares"] for row in _rows(result) for t in row["trades"]
            if t.get("strategy", strategy) == strategy}


def _pyramid(**fields):
    return lambda: [AdvancedStrategy(**{**dict(name="P", side="long", entry_setup="BarNum <= 2", entry_time="next_open",
                                                exit_rule="False", qty_type="shares", quantity=100.,
                                                allow_pyramid=True, max_pyramid=1, max_positions=5), **fields})]


HOURLY = {**OPTIONS, "timeframe": "1h", "flexdata_timeframe": "1h", "bar_label": "start",
          "data_validation_mode": "off", "time_index_guard": "off"}
RISING = {"A": [100., 100., 101., 102., 103., 104.], "B": [100., 100., 101., 102., 103., 104.]}


def test_an_add_on_a_daily_clock_over_hourly_bars_fills_at_its_execution_row_close():
    """Daily clock on 24-hour bars, close 100 + k, open half a point lower. Day 0's decision (close 123) enters at
    the 123.5 open of hour 24; day 1's decision (close 147) adds at the close of its execution row, hour 48 (148), not
    at the decision close; day 2's at hour 72 (172). Day 3's decision exits at the next open."""
    rows = 6 * 24
    dates = pd.date_range("2022-01-01", periods=rows, freq="h")
    close = 100. + np.arange(rows)
    frame = pd.DataFrame({"O": close - .5, "H": close + 1., "L": close - 1.5, "C": close, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    build = _pyramid(entry_setup="BarNum <= 3", exit_rule="BarNum == 4", quantity=10., max_pyramid=2,
                     decision_timeframe="1d")
    trade = _strict(build, frame, HOURLY)["trades"][0]
    assert trade["shares"] == 30.
    assert trade["entry_price"] == pytest.approx((123.5 + 148. + 172.) / 3, rel=0, abs=1e-9)


@pytest.mark.parametrize("caps", [{"max_gross_exposure": .35, "exposure_mode": "weight"},
                                  {"max_long_net_exposure": .35, "exposure_mode": "weight"},
                                  {"max_invested": 35_000.}], ids=lambda caps: next(iter(caps)))
def test_account_caps_refuse_the_add_that_breaches_them_on_the_close_book(caps):
    """Two 10,000 entries at 100; at the 101 close A's add takes the book to 30,300 (inside a 35% / 35,000 cap), B's
    would take it to 40,400 and is refused. A's add (decided at the 100 close) fills at its 101 execution close."""
    reference = _strict(_pyramid(), _daily(RISING), {**OPTIONS, **caps})
    assert _shares(reference) == {"A": 200., "B": 100.}
    assert next(t for t in reference["trades"] if t["symbol"] == "A")["entry_price"] == pytest.approx(100.5)


def test_adds_ignore_the_account_new_entry_cap():
    """max_new_entries 1: B enters a bar after A; both still add (an add scales a position, it is no new entry)."""
    reference = _strict(_pyramid(entry_setup="BarNum <= 3"), _daily(RISING), {**OPTIONS, "max_new_entries": 1})
    assert _shares(reference) == {"A": 200., "B": 200.}
    assert sorted(t["entry_date"] for t in reference["trades"]) == [1, 2]


def test_the_account_symbol_cap_reads_the_post_add_value():
    """MaxSymbolExposure 15%: A's 10,000 entry would reach 20,200 with its add (refused), B's 5,000 reaches 10,100."""
    prices = {"A": RISING["A"], "B": [p / 2 for p in RISING["B"]]}
    reference = _strict(_pyramid(), _daily(prices), {**OPTIONS, "max_symbol_exposure": .15})
    assert _shares(reference) == {"A": 100., "B": 200.}


@pytest.mark.parametrize("cap, expected", [
    ({"max_positions": 3}, {"A": 200., "B": 100.}), ({"max_invested": 35_000.}, {"A": 200., "B": 100.}),
    ({"max_gross_exposure": .35}, {"A": 200., "B": 100.}), ({"max_long_exposure": .35}, {"A": 200., "B": 100.}),
    ({"max_new_positions": 1}, {"A": 100., "B": 100.})], ids=lambda value: next(iter(value)))
def test_ordinary_stats_group_caps_count_an_add_as_a_position_and_a_new_entry(cap, expected):
    """A StatsGroup holding the strategy: A's add takes the group's last slot (3 positions, 30,100 of the 35,000 or
    35% caps) and reserves it; B's add is refused by the group, reported as a refused entry. MaxNewPos 1: B enters a
    bar after A (one new entry a bar), so A's add on B's entry bar is a second new entry and is refused."""
    options = {**OPTIONS, "include_refused_entries": True, "stats_groups": {"G": {"strategies": ["P"], **cap}}}
    reference = _strict(_pyramid(), _daily(RISING), options)
    assert _shares(reference) == expected
    assert any(row.get("cap_name") == next(iter(cap)) for row in reference["refused_entries"])


def test_a_leveraged_add_clips_to_the_buying_power_left_and_its_commission():
    """2x leverage on 10,000, 80% of equity per order, a 1.0 commission. The first add fits; the second meets the
    buying power left (twice the open equity less the close book's 15,999.2 long value) and the fee clip."""
    build = _pyramid(entry_setup="BarNum <= 3", qty_type="percent", quantity=.8, max_pyramid=2)
    options = {**OPTIONS, "enable_leverage": True, "max_leverage": 2., "commission_fixed": 1.}
    reference = _strict(build, _daily({"A": [100.] * 6}), options, capital=10_000.)
    shares = reference["trades"][0]["shares"]
    assert 199. < shares < 80. + 79.992 + 79.984


def test_an_add_rounds_with_the_qty_round_formula_of_its_decision_row():
    """QtyRound if(C > 100.5, 10, 1): the add decided at the 100 close (row 2) fills at the 101 close (row 3) and
    rounds 25 shares with step 1 (its decision row), not 10."""
    build = _pyramid(entry_setup="BarNum == 1 or BarNum == 3", quantity=25., qty_round="if(C > 100.5, 10, 1)")
    reference = _strict(build, _daily({"A": [100., 100., 100., 101., 101., 101.]}), OPTIONS)
    assert _shares(reference) == {"A": 50.}


def test_an_order_priced_add_s_close_slip_reads_the_decision_close():
    """QtyPrice: OrderPrice, CloseSlip 0.01 * FillPrice: the add decided at the 90 close fills at the 80 close for
    80.9 (its order price, the decision close, sets the slip), not 80.8."""
    build = _pyramid(entry_setup="BarNum == 1 or BarNum == 3", quantity=1., qty_price="order_price",
                     close_slip="0.01 * FillPrice")
    reference = _strict(build, _daily({"A": [100., 100., 90., 80., 100.]}), OPTIONS)
    trade = reference["trades"][0]
    assert trade["shares"] == 2.
    assert trade["entry_price"] == pytest.approx((100. + 80.9) / 2, rel=0, abs=1e-9)


def _futures(bars=8):
    dates = pd.bdate_range("2025-01-06", periods=bars)
    close = 80. + np.arange(bars) * .5
    return pd.DataFrame({"O": close, "H": close + 1, "L": close - 1, "C": close, "V": 1e6},
                        index=pd.MultiIndex.from_product([dates, ["ES"]], names=["date", "symbol"]))


def test_a_position_dependent_futures_margin_reads_the_pre_add_holding():
    """FuturesMargin 1000 + 10 * Shares: 2 contracts at 1,000; the first add (2 held) at 1,020 blends to 1,010 (4,040
    of collateral), the second (4 held) at 1,040 to 1,020 (6,120). The exit fires only on the 6,120 (with Shares 0 the
    collateral stays at 1,000 a contract, 6,000)."""
    build = lambda: [AdvancedStrategy(name="F", side="long", entry_setup="BarNum <= 3", entry_time="next_open",
                                      exit_rule="S.FuturesMargin > 6100", qty_type="shares", quantity=2,
                                      allow_pyramid=True, max_pyramid=2, futures_margin="1000 + 10 * Shares")]
    options = {"point_value": 50, "selector_mode": "realtest", "liquidate_on_end": True}
    reference = _strict(build, _futures(), options)
    trade = reference["trades"][0]
    assert trade["shares"] == 6.
    assert trade["exit_date"] < len(_futures()) - 1


def test_a_short_add_is_refused_by_the_account_short_net_cap():
    """Short side: two 10,000 short entries at 100; at the 101 close A's add takes the short book to 30,300 (inside
    a 35% short net cap), B's would take it to 40,400 and is refused."""
    options = {**OPTIONS, "max_short_net_exposure": .35, "exposure_mode": "weight"}
    reference = _strict(_pyramid(side="short"), _daily(RISING), options)
    assert {s: abs(q) for s, q in _shares(reference).items()} == {"A": 200., "B": 100.}


def test_a_tracker_add_skips_the_account_caps_but_takes_its_stats_group_slot():
    """A tracker's add ignores a 15,000 account MaxInvested (which would refuse every add) but counts and reserves the
    group's MaxPositions 3: A adds, B's add is refused by the group."""
    options = {**OPTIONS, "max_invested": 15_000., "include_refused_entries": True,
               "stats_groups": {"G": {"strategies": ["P"], "max_positions": 3}}}
    reference = _strict(_pyramid(is_tracker=True), _daily(RISING), options)
    assert _shares(reference) == {"A": 200., "B": 100.}


def test_an_add_on_separate_strategy_cash_clips_to_its_own_cash():
    """Separate cash, 35% (35,000) for P: two 10,000 entries leave 15,000, so A's 10,100 add at 101 fits and B's
    does not (on the shared 100,000 both would add)."""
    build = lambda: [*_pyramid(allocation=.35)(), AdvancedStrategy(name="Q", side="long", entry_setup="False",
                                                                   exit_rule="False", qty_type="shares", quantity=1.)]
    reference = _strict(build, _daily(RISING), {**OPTIONS, "shared_cash": False})
    assert _shares(reference) == {"A": 200., "B": 100.}


def test_two_leveraged_adds_on_one_close_share_the_buying_power_and_its_commissions():
    """2x leverage on 10,000, 60% of equity per order, a 1.0 commission, flat 100 prices: the two 6,000 entries leave
    about 8,000 of buying power; A's 5,998.8 add fits, B's meets the rest less A's add and its commission."""
    build = _pyramid(qty_type="percent", quantity=.6)
    options = {**OPTIONS, "enable_leverage": True, "max_leverage": 2., "commission_fixed": 1.}
    reference = _strict(build, _daily({"A": [100.] * 6, "B": [100.] * 6}), options, capital=10_000.)
    shares = _shares(reference)
    assert shares["A"] == pytest.approx(60. + 59.988, rel=0, abs=1e-9) and 60. < shares["B"] < 110.


def test_an_add_on_a_strategy_clock_meets_an_account_cap_on_its_execution_close():
    """Daily clock on hourly bars, 10 shares, MaxInvested 3,000: the first add (book 1,480 at hour 48, plus 1,480)
    fits; the second (2,960 at hour 72's 172 close is 3,440, plus 1,720) is refused."""
    rows = 6 * 24
    dates = pd.date_range("2022-01-01", periods=rows, freq="h")
    close = 100. + np.arange(rows)
    frame = pd.DataFrame({"O": close - .5, "H": close + 1., "L": close - 1.5, "C": close, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    build = _pyramid(entry_setup="BarNum <= 3", exit_rule="BarNum == 4", quantity=10., max_pyramid=2,
                     decision_timeframe="1d")
    trade = _strict(build, frame, {**HOURLY, "max_invested": 3_000.})["trades"][0]
    assert trade["shares"] == 20.
    assert trade["entry_price"] == pytest.approx((123.5 + 148.) / 2, rel=0, abs=1e-9)


# Narrow refusals: the shapes the port does not trace (named, the run gets Python's result).

def test_a_qty_round_formula_on_a_strategy_clock_stays_refused():
    rows = 6 * 24
    dates = pd.date_range("2022-01-01", periods=rows, freq="h")
    close = 100. + np.arange(rows)
    frame = pd.DataFrame({"O": close - .5, "H": close + 1., "L": close - 1.5, "C": close, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    build = _pyramid(entry_setup="C > 0", quantity=25., decision_timeframe="1d", qty_round="if(C > 130, 10, 1)")
    _refused(build, frame, HOURLY,
             "pyramiding with a static QtyRound formula on a strategy clock")


def test_an_order_priced_add_on_a_limit_entry_stays_refused():
    build = _pyramid(entry_setup="BarNum == 1 or BarNum == 3", quantity=1., qty_price="order_price",
                     close_slip="0.01 * FillPrice", entry_limit="C * 1.1")
    _refused(build, _daily({"A": [100., 100., 90., 80., 100.]}), OPTIONS,
             "pyramid add with QtyPrice: OrderPrice on a price order")


def test_account_caps_beside_resting_price_orders_stay_refused():
    build = lambda: [*_pyramid()(), AdvancedStrategy(name="L", side="long", entry_setup="BarNum == 2",
                                                     entry_limit="C * .5", exit_rule="False", qty_type="shares",
                                                     quantity=10.)]
    _refused(build, _daily(RISING), {**OPTIONS, "max_gross_exposure": .35, "entry_order_days": 3},
             "pyramiding with account exposure caps beside resting price orders")


def test_a_stats_group_formula_cap_with_pyramiding_stays_refused():
    options = {**OPTIONS, "stats_groups": {"G": {"strategies": ["P"], "max_positions": "2 + 1"}}}
    _refused(_pyramid(), _daily(RISING), options, "pyramiding with StatsGroup formula caps")


@pytest.mark.parametrize("cap", [{"max_symbol_exposure": .5}, {"max_entries": "1"}], ids=lambda cap: next(iter(cap)))
def test_bounded_group_caps_and_max_entries_with_pyramiding_stay_refused_as_python_refuses_them(cap):
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run

    options = {**OPTIONS, "stats_groups": {"G": {"strategies": ["P"], **cap}}}
    with pytest.raises(RustUnsupported, match="pyramiding with StatsGroup MaxEntries or bounded caps"):
        run(_pyramid()(), _daily(RISING), 100_000., options)
    with pytest.raises(ValueError, match="pyramiding"):
        run_backtest(_pyramid()(), _daily(RISING), 100_000., {**options, "core": "python", "bar_core": "off"})


def test_pyramiding_in_a_capped_stats_group_beside_a_close_time_target_sleeve_stays_refused():
    """[PY] a ThisClose target boundary runs before the adds and rebuilds the group book (new entries 0): B's entry
    and A's add land on one bar under MaxNewPos 1; the core's book would still count B's entry."""
    target = AdvancedStrategy(name="T", side="long", position_mode="target", entry_setup="", exit_rule="",
                              quantity_expr="0.1", qty_type="weight", entry_time="this_close", exit_time="this_close")
    build = lambda: [*_pyramid(entry_setup="BarNum <= 2 and C >= 100")(), target]
    prices = {"A": RISING["A"], "B": [99., 100., 101., 102., 103., 104.]}
    options = {**OPTIONS, "stats_groups": {"G": {"strategies": ["P"], "max_new_positions": 1}}}
    reference = _refused(build, _daily(prices), options,
                         "pyramiding in a capped StatsGroup beside a NextClose/ThisClose target")
    assert _shares(reference) == {"A": 200., "B": 100.}


@pytest.mark.parametrize("cap", [{"max_long_exposure": .7}, {"max_gross_exposure": .7}], ids=lambda value: next(iter(value)))
def test_an_add_s_stats_group_percent_cap_divides_by_the_strategy_s_own_allocation(cap):
    """Strategy-equity sizing (use_combined_equity False, 50% for P): the add's group percent cap divides by P's own
    S.Alloc (50,000; [PY] _stats_group_cap_base), as an entry's does: A's add takes the group to 30,100 of 35,000,
    B's is refused (over the 100,000 account both would add)."""
    options = {**OPTIONS, "use_combined_equity": False, "include_refused_entries": True,
               "stats_groups": {"G": {"strategies": ["P"], **cap}}}
    reference = _strict(_pyramid(allocation=.5), _daily(RISING), options)
    assert _shares(reference) == {"A": 200., "B": 100.}
    assert any(row.get("cap_name") == next(iter(cap)) for row in reference["refused_entries"])


def test_a_leveraged_add_under_the_sequential_selector_clips_to_the_buying_power_left():
    """The sequential selector with leverage (row 17 d) beside a leveraged add: the add's budget is the same buying
    power left over the close book as under the RealTest selector ([PY] the pyramid block reads no selector)."""
    build = _pyramid(entry_setup="BarNum <= 3", qty_type="percent", quantity=.8, max_pyramid=2)
    options = {**OPTIONS, "selector_mode": "sequential", "allocator_mode": "sequential", "rt_selection_mode": "default",
               "enable_leverage": True, "max_leverage": 2., "commission_fixed": 1.}
    reference = _strict(build, _daily({"A": [100.] * 6}), options, capital=10_000.)
    shares = reference["trades"][0]["shares"]
    assert 199. < shares < 80. + 79.992 + 79.984
