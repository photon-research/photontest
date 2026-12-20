"""slippage_model='sqrt_impact' on the Rust core: Python vs rust_only, trade by trade and the equity curve.

[PY] driver.py _compute_fill_price: each sized fill adds slippage_model_coef * sqrt(|shares| / volume) * 1e4 bps,
adverse to the fill, on top of the slippage; the volume is the symbol's previous completed bar's (D8). An entry is
priced again once sized (DRV1-00) and sized again at that price; a frozen RealTest order keeps its size, clipped again
to the cash or buying power at that price; an exit is priced with the quantity it closes. A size-priced price at or below zero refuses the fill (a forced close settles at zero).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

BASE = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
            fee_model="commission", bar_core="off", slippage_model="sqrt_impact", slippage_model_coef=0.05)


def _frame(n=24, symbols=("A", "B"), seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = []
    for k, symbol in enumerate(symbols):
        close = 100. * np.exp(np.cumsum(rng.normal(0, .02, n)))
        open_ = close * np.exp(rng.normal(0, .01, n))
        high = np.maximum(open_, close) * (1. + rng.uniform(0, .02, n))
        low = np.minimum(open_, close) * (1. - rng.uniform(0, .02, n))
        volume = rng.uniform(300., 3000., n).round()
        parts.append(pd.DataFrame({"O": open_, "H": high, "L": low, "C": close, "V": volume},
                                  index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index()


def _pair(build, frame, options, capital=100_000.):
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for key in ("warning_events",):
        assert candidate.get(key, []) == reference.get(key, [])
    return reference


def _no_impact(build, frame, options, capital=100_000.):
    return run_backtest(build(), frame, capital, {**options, "slippage_model": "none"})


def _strategy(**fields):
    settings = dict(name="S", side="long", entry_setup="BarNum % 5 == 1", entry_time="next_open",
                    exit_rule="BarsHeld >= 2", qty_type="shares", quantity=60., max_positions=2)
    return AdvancedStrategy(**(settings | fields))


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("entry_time", ["next_open", "this_close", "next_close"])
def test_market_entries_and_exits_match_and_pay_the_impact(side, entry_time):
    frame = _frame()
    build = lambda: [_strategy(side=side, entry_time=entry_time)]  # noqa: E731
    reference = _pair(build, frame, BASE)
    plain = _no_impact(build, frame, BASE)
    assert len(reference["trades"]) == len(plain["trades"]) > 2
    sign = 1. if side == "long" else -1.
    for impacted, bare in zip(reference["trades"], plain["trades"]):
        # the first bar has no previous completed bar's volume: no impact there
        assert sign * (impacted["entry_price"] - bare["entry_price"]) > 0. or impacted["entry_date"] == 0
        assert sign * (bare["exit_price"] - impacted["exit_price"]) > 0.


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("kind", ["limit", "stop"])
def test_limit_and_stop_entries(side, kind):
    level = {("long", "limit"): "C * .99", ("long", "stop"): "C * 1.01",
             ("short", "limit"): "C * 1.01", ("short", "stop"): "C * .99"}[side, kind]
    fields = {"entry_limit" if kind == "limit" else "entry_stop": level}
    build = lambda: [_strategy(side=side, entry_time="intraday", entry_setup="BarNum % 3 == 1", **fields)]  # noqa: E731
    reference = _pair(build, _frame(40), BASE)
    assert reference["trades"]


@pytest.mark.parametrize("side", ["long", "short"])
def test_protective_stop_and_target_exits(side):
    stop, limit = ("FillPrice * .98", "FillPrice * 1.02") if side == "long" else ("FillPrice * 1.02", "FillPrice * .98")
    build = lambda: [_strategy(side=side, exit_rule="BarsHeld >= 6", exit_stop=stop, exit_limit=limit)]  # noqa: E731
    reference = _pair(build, _frame(40), BASE)
    assert {trade["exit_kind"] for trade in reference["trades"]} - {"market", "eod", "end_of_data"}


def test_zero_volume_fill_bar_and_first_bar_have_no_impact():
    frame = _frame(12, symbols=("A",))
    frame.loc[(frame.index.get_level_values(0)[3], "A"), "V"] = 0.
    build = lambda: [_strategy(entry_setup="BarNum == 1 or BarNum == 4", entry_time="this_close",  # noqa: E731
                               exit_rule="BarsHeld >= 1", allow_no_volume=True, max_positions=1)]
    reference = _pair(build, frame, BASE)
    plain = _no_impact(build, frame, BASE)
    assert [t["entry_date"] for t in reference["trades"]] == [0, 3]
    for impacted, bare in zip(reference["trades"], plain["trades"]):
        assert impacted["entry_price"] == bare["entry_price"]  # no previous bar; a bar without volume
    # the exit after the bar without volume reads that bar's zero volume: no impact either
    assert reference["trades"][0]["exit_price"] < plain["trades"][0]["exit_price"]
    assert reference["trades"][1]["exit_price"] == plain["trades"][1]["exit_price"]


def test_zero_volume_bar_without_allow_no_volume():
    frame = _frame(16, symbols=("A",))
    frame.loc[(frame.index.get_level_values(0)[[2, 7]], "A"), "V"] = 0.
    _pair(lambda: [_strategy(entry_setup="BarNum % 2 == 1", exit_rule="BarsHeld >= 1", max_positions=1)], frame, BASE)


@pytest.mark.parametrize("qty_type,quantity", [("percent", .6), ("money", 70_000.)])
def test_sequential_entries_resize_at_the_impacted_price(qty_type, quantity):
    """The cash-bound entry is sized again at its size-priced price ([PY] not a frozen RealTest order)."""
    options = {**BASE, "selector_mode": "sequential", "allocator_mode": "sequential", "allow_negative_free_cash": False,
               "slippage_model_coef": .2}
    build = lambda: [_strategy(qty_type=qty_type, quantity=quantity, max_positions=2)]  # noqa: E731
    reference = _pair(build, _frame(), options)
    assert reference["trades"]


def test_realtest_frozen_order_keeps_its_size():
    build = lambda: [_strategy(qty_type="money", quantity=30_000.)]  # noqa: E731
    reference = _pair(build, _frame(), {**BASE, "allow_negative_free_cash": True})
    plain = _no_impact(build, _frame(), {**BASE, "allow_negative_free_cash": True})
    assert [t["shares"] for t in reference["trades"]] == [t["shares"] for t in plain["trades"]]


def test_partial_exits_and_pyramid_adds():
    build = lambda: [_strategy(entry_setup="BarNum % 6 == 1", exit_rule="BarsHeld >= 1",  # noqa: E731
                               exit_qty="0.5", allow_pyramid=True, max_pyramid=2, max_positions=1)]
    reference = _pair(build, _frame(30), BASE)
    assert any(trade.get("partial") for trade in reference["trades"]) or len(reference["trades"]) > 3


def test_pyramid_adds_are_priced_with_their_size():
    build = lambda: [_strategy(entry_setup="BarNum <= 6", exit_rule="BarsHeld >= 5", allow_pyramid=True,  # noqa: E731
                               max_pyramid=3, max_positions=1, qty_type="money", quantity=20_000.)]
    reference = _pair(build, _frame(20, symbols=("A",)), {**BASE, "allow_negative_free_cash": False})
    plain = _no_impact(build, _frame(20, symbols=("A",)), {**BASE, "allow_negative_free_cash": False})
    assert reference["trades"][0]["entry_price"] > plain["trades"][0]["entry_price"]


@pytest.mark.parametrize("extra", [
    {"slippage_bps": 5., "open_slip_bps": 7.},
    {"max_volume_participation": .02},
    {"max_volume_participation": .02, "volume_overflow": "spill"},
    {"exit_volume_participation": .02},
])
def test_with_slippage_commission_and_volume_caps(extra):
    build = lambda: [_strategy(commission="Shares * .01 + 1", slippage="0.02", max_positions=2)]  # noqa: E731
    _pair(build, _frame(30), {**BASE, **extra})


def test_commission_rate_and_slippage_formula():
    build = lambda: [_strategy(commission_rate=5., slippage="FillPrice * .001")]  # noqa: E731
    _pair(build, _frame(30), BASE)


def test_nonpositive_short_entry_is_refused_with_a_warning():
    """coef .2 and 40x the volume: the short entry's price would go below zero ([PY] _refuse_nonpositive_fill)."""
    frame = _frame(10, symbols=("A",))
    frame["V"] = 100.
    options = {**BASE, "slippage_model_coef": .2, "include_refused_entries": True}
    build = lambda: [_strategy(side="short", quantity=4000., entry_setup="BarNum == 2", max_positions=1)]  # noqa: E731
    reference = _pair(build, frame, options)
    assert reference["trades"] == []
    assert any(w["handler"] == "nonpositive_fill_price" for w in reference["warning_events"])


def test_nonpositive_long_exit_holds_and_eod_settles_at_zero():
    frame = _frame(10, symbols=("A",))
    frame["V"] = 100.
    frame.loc[(frame.index.get_level_values(0)[0], "A"), "V"] = 1e7  # the entry's volume (previous bar's)
    options = {**BASE, "slippage_model_coef": .2}
    build = lambda: [_strategy(quantity=4000., entry_setup="BarNum == 1", exit_rule="BarsHeld >= 2", max_positions=1)]  # noqa: E731
    reference = _pair(build, frame, options, capital=10_000_000.)
    assert len(reference["trades"]) == 1 and reference["trades"][0]["exit_price"] == 0.  # settled at the end
    assert any(w["handler"] == "nonpositive_fill_price" for w in reference["warning_events"])


def test_without_sqrt_impact_the_run_does_not_change():
    build = lambda: [_strategy()]  # noqa: E731
    _pair(build, _frame(), {**BASE, "slippage_model": "fixed", "slippage_model_bps": 3.})


# Refusals that stay named.

def _refused(build, frame, options, match):
    with pytest.raises(RustFallbackRefused, match=match):
        run_backtest(build(), frame, 100_000., {**options, "core": "rust_only"})


def _target(timing="next_open", unit="shares", name="T"):
    expr = {"shares": "If(C > C[3], 400, -300)", "weight": "If(C > C[3], 0.4, -0.3)"}[unit]
    return AdvancedStrategy(name=name, side="long", position_mode="target", entry_setup="", exit_rule="",
                            quantity_expr=expr, qty_type=unit, entry_time=timing, exit_time=timing)


@pytest.mark.parametrize("unit", ["shares", "weight"])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
@pytest.mark.parametrize("extra", [{}, {"max_volume_participation": .1}, {"slippage_bps": 4.}],
                         ids=["plain", "participation", "bps"])
def test_target_nets_pay_the_impact_on_their_size(timing, unit, extra):
    """[PY] _quote_target_price: the account's net target order per symbol is priced with its size (shares_context_
    = |net|), as its liquidation with the slot's shares; the Python bar core equals the loop and Rust."""
    options = {**BASE, "fee_model": "commission", "commission_fixed": 1., **extra}
    build = lambda: [_target(timing, unit)]  # noqa: E731
    reference = _pair(build, _frame(40), options)
    kernel = run_backtest(build(), _frame(40), 100_000., {**options, "bar_core": "auto"})
    report = compare_results(reference, kernel, kind="case", exact=True)
    assert report.passed, report.text()
    plain = _no_impact(build, _frame(40), options)
    impacted = [f["execution_price"] for f in reference["target"]["fills"]]
    bare = [f["execution_price"] for f in plain["target"]["fills"]]
    assert impacted != bare


def test_target_beside_an_ordinary_strategy():
    build = lambda: [_target("this_close", "weight"), _strategy(name="O", entry_time="this_close")]  # noqa: E731
    options = {**BASE, "max_volume_participation": .1}
    reference = run_backtest(build(), _frame(40), 100_000., dict(options))
    candidate = run_backtest(build(), _frame(40), 100_000., {**options, "core": "rust_only"})
    assert all(row["core_path"] == "rust" for row in candidate)
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_refuses_qty_price_fill_price_as_python():
    build = lambda: [_strategy(qty_price="fill_price")]  # noqa: E731
    _refused(build, _frame(), BASE, "QtyPrice: FillPrice is refused by the Python engine")
    with pytest.raises(ValueError, match="QtyPrice: FillPrice"):
        run_backtest(build(), _frame(), 100_000., dict(BASE))


def test_a_frozen_order_is_clipped_again_to_the_cash_at_its_impacted_price():
    """[PY] and Rust clip a frozen RealTest size again to the cash at the size-priced price it fills at."""
    options = {**BASE, "allow_negative_free_cash": False, "slippage_model_coef": .2}
    build = lambda: [_strategy(qty_type="percent", quantity=1., max_positions=1)]  # noqa: E731
    reference = _pair(build, _frame(), options)
    first = reference["trades"][0]
    assert first["shares"] * first["entry_price"] <= 100_000. * (1. + 1e-9)  # it used to spend 116k
    assert first["shares"] * first["entry_price"] > 100_000. * .95


def test_nonpositive_short_stop_limit_entry_is_refused_not_an_error():
    """[PY] records the refused fill and continues; the stop-limit price guard does not abort the run."""
    frame = _frame(12, symbols=("A",))
    frame["V"] = 100.
    options = {**BASE, "slippage_model_coef": .2, "include_refused_entries": True}
    build = lambda: [_strategy(side="short", quantity=4000., entry_setup="BarNum % 2 == 0", entry_time="intraday",  # noqa: E731
                               entry_stop="C * .995", entry_limit="C * .9", max_positions=1)]
    reference = _pair(build, frame, options)
    assert reference["trades"] == []
    assert any(w["handler"] == "nonpositive_fill_price" for w in reference["warning_events"])


def test_a_leveraged_frozen_order_is_clipped_again_to_whole_shares():
    """The buying-power clip at the impacted price floors to the quantity grid, on both engines."""
    options = {**BASE, "allow_negative_free_cash": False, "slippage_model_coef": 1., "enable_leverage": True,
               "max_leverage": 2., "qty_round_step": 1.}
    build = lambda: [_strategy(qty_type="money", quantity=20_000., max_positions=1)]  # noqa: E731
    reference = _pair(build, _frame(), options, capital=10_000.)
    assert reference["trades"]
    first = reference["trades"][0]
    assert first["shares"] * first["entry_price"] <= 20_000. * (1. + 1e-9)  # the buying power
    for trade in reference["trades"]:
        assert trade["shares"] == int(trade["shares"])


def test_an_affordable_frozen_qty_final_order_keeps_its_size():
    """Only the budget clip runs again at the impacted price; QtyFinal is not converted a second time."""
    options = {**BASE, "allow_negative_free_cash": False, "slippage_model_coef": .1, "qty_round_step": 1.}
    build = lambda: [_strategy(qty_type="money", quantity=10_000., qty_final="10000", max_positions=1,  # noqa: E731
                               entry_limit="C * 1.05", entry_time="intraday")]
    reference = _pair(build, _frame(), options)
    plain = _no_impact(build, _frame(), options)
    assert [t["shares"] for t in reference["trades"]] == [t["shares"] for t in plain["trades"]]


@pytest.mark.parametrize("model", ["linear", "sqrt"])
def test_impact_model_runs_on_rust(model):
    """543 row 50b: impact_model prices each sized fill as sqrt_impact does (Rust used to refuse it)."""
    options = {**BASE, "slippage_model": "none", "impact_model": model, "impact_model_coef": .05}
    reference = _pair(lambda: [_strategy()], _frame(), options)
    plain = run_backtest([_strategy()], _frame(), 100_000., {**options, "impact_model": "none"})
    assert reference["trades"] and reference["trades"] != plain["trades"]


@pytest.mark.parametrize("core, bar_core", [("python", "off"), ("python", "auto"), ("rust_only", "auto")])
def test_a_resting_frozen_order_is_clipped_again_on_its_creation_grid(core, bar_core):
    """A resting order frozen at 12 shares on a 4-share QtyRound grid that fills after the grid changed to 1: the
    impacted price (10 -> 12) cuts it to the cash, floored to its creation row's grid (8, not 10)."""
    dates = pd.bdate_range("2024-01-02", periods=8)
    close = np.full(8, 10.5)
    open_, low, volume = close.copy(), close - .2, np.full(8, 1e6)
    open_[4], low[4], volume[3] = 10., 9.8, 12.  # bar 4 opens at the limit; 12 shares on 12 volume add 20%
    frame = pd.DataFrame({"O": open_, "H": close + .2, "L": low, "C": close, "V": volume},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 2", entry_time="intraday",
                                entry_limit="10", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=12.,
                                max_positions=1, qty_round="If(BarNum <= 2, 4, 1)")
    options = {**BASE, "slippage_model_coef": .2, "allow_negative_free_cash": False, "entry_order_days": 5,
               "bar_core": bar_core, "core": core}
    result = run_backtest([strategy], frame, 121., options)
    assert core == "python" or result["core_path"] == "rust"
    assert [(t["entry_date"], t["shares"], t["entry_price"]) for t in result["trades"]] == [(4, 8., 12.)]


def _gap_stop(**fields):
    # A long stop at 100 signalled on bar 1 rests on bar 2 and fills at the 120 gap on bar 3.
    dates = pd.bdate_range("2024-01-02", periods=6)
    price = np.array([90., 95., 120., 120., 120., 120.])
    frame = pd.DataFrame({"O": price, "H": price, "L": price, "C": price, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(**{**dict(name="S", side="long", entry_setup="BarNum == 1", entry_stop="100",
                                          entry_time="intraday", exit_rule="BarsHeld >= 1", qty_type="shares",
                                          quantity=12., max_positions=1), **fields})
    return strategy, frame


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_leveraged_resting_stop_floors_its_buying_power_clip_to_its_creation_grid(core):
    """The leveraged clip (1200 / 120 = 10 shares) cuts the 12-share order and floors to its creation grid (4): 8, as
    the cash clip does ([PY] sizing fixes 2026-11-25; before, both engines kept 10)."""
    strategy, frame = _gap_stop(qty_round="If(BarNum == 1, 4, 1)")
    options = {**BASE, "slippage_model": "none", "entry_order_days": 3, "enable_leverage": True, "max_leverage": 2.,
               "core": core}
    result = run_backtest([strategy], frame, 600., options)
    assert core == "python" or result["core_path"] == "rust"
    assert [(t["entry_date"], t["shares"]) for t in result["trades"]][:1] == [(2, 8.)]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_resting_fill_charges_commission_on_the_bar_before_its_fill(core):
    """Codex on 8a38a0bd4: Commission = C / 100 reads the close before the fill (0.95), not the decision close."""
    strategy, frame = _gap_stop(quantity=1., commission="C / 100")
    options = {**BASE, "slippage_model": "none", "entry_order_days": 3, "core": core}
    result = run_backtest([strategy], frame, 10_000., options)
    assert core == "python" or result["core_path"] == "rust"
    trade = result["trades"][0]
    assert (trade["entry_date"], trade["shares"]) == (2, 1.)
    assert trade["entry_commission"] == pytest.approx(.95)


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_resting_fill_fee_clip_floors_to_its_creation_grid(core):
    """Codex fix check on 77805006b: the commission cash clip of a resting order floors to its creation grid (4):
    1,450 cash, 12 shares at 120 plus a 30 commission fit 11 on a 1-share grid, 8 on the creation grid."""
    strategy, frame = _gap_stop(qty_round="If(BarNum == 1, 4, 1)", commission="30")
    options = {**BASE, "slippage_model": "none", "entry_order_days": 3, "allow_negative_free_cash": False,
               "core": core}
    result = run_backtest([strategy], frame, 1_450., options)
    assert core == "python" or result["core_path"] == "rust"
    assert [(t["entry_date"], t["shares"]) for t in result["trades"]][:1] == [(2, 8.)]
