"""Executable quantities and fill prices for the Rust sizing and cost options."""

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused


OPTIONS = {
    "core": "rust_only",
    "selector_mode": "realtest",
    "fee_model": "commission",
    "allow_negative_free_cash": False,
    "liquidate_on_end": True,
}


def _frame(prices=(100.,) * 6):
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=len(prices)), ["A"]],
        names=["date", "symbol"],
    )
    return pd.DataFrame({**dict.fromkeys("OHLC", prices), "V": 1000.}, index=index)


def _result(options, *, capital=10_000., prices=(100.,) * 6, **fields):
    settings = {
        "entry_time": "next_open", "entry_setup": "BarNum == 1", "exit_rule": "False",
        "qty_type": "shares", "quantity": 12.,
    }
    strategy = AdvancedStrategy(name="A", side="long", **(settings | fields))
    result = run_backtest([strategy], _frame(prices), capital, OPTIONS | options)
    assert result["core_path"] == "rust"
    return result


def _run(options, **kwargs):
    return _result(options, **kwargs)["trades"]


@pytest.mark.parametrize("options,capital,fields,expected", [
    ({"qty_min": 10.}, 10_000., {"qty_round": 4.}, [10.]),
    ({"qty_min": 11.}, 10_000., {"qty_round": 4.}, []),
    ({}, 750., {}, [5.]),
    ({"max_invested": 750.}, 10_000., {"reduce": True}, [5.]),
])
def test_lot_overrides_qtyround_and_remains_binding_after_cash_or_reduce(
    options, capital, fields, expected,
):
    trades = _run({"qty_lot_size": 5.} | options, capital=capital, **fields)
    assert [trade["shares"] for trade in trades] == pytest.approx(expected)


def test_lot_partial_exit_uses_the_position_fraction():
    trades = _run({"qty_lot_size": 5.}, exit_rule="BarsHeld >= 1 and ExitNum == 0", exit_qty=".25")
    assert [trade["shares"] for trade in trades] == pytest.approx([2.5, 7.5])


def test_lot_cash_cut_of_a_resting_stop_floors_at_its_gap_price():
    trades = _run(
        {"qty_lot_size": 5., "entry_order_days": 3}, capital=1150.,
        prices=(90., 90., 120., 120., 120., 120.), entry_time="intraday", entry_stop="100",
    )
    assert [trade["shares"] for trade in trades] == pytest.approx([5.])
    assert trades[0]["entry_price"] == pytest.approx(120.)
    assert trades[0]["entry_date"] == 2


def test_lot_working_order_keeps_its_frozen_qtyfinal_when_cash_fits():
    trades = _run(
        {"qty_lot_size": 5., "qty_min": 8., "entry_order_days": 3},
        prices=(90., 90., 100., 100., 100., 100.), entry_time="intraday",
        entry_stop="100", qty_final="5",
    )
    assert [trade["shares"] for trade in trades] == pytest.approx([5.])
    assert trades[0]["entry_date"] == 2


def test_lot_does_not_warn_about_an_unused_qtyround_step():
    result = _result({"qty_lot_size": 5.}, qty_round="C[20]")
    assert [trade["shares"] for trade in result["trades"]] == pytest.approx([10.])
    assert not any(event["handler"] == "round_step_missing" for event in result["warning_events"])


def test_reduce_keeps_the_admitted_lot_when_the_order_rests_or_fills_immediately():
    options = {"qty_lot_size": 5., "max_invested": 750., "entry_order_days": 3}
    prices = (90., 90., 100., 100., 100., 100.)
    trades = _run(options, prices=prices, entry_time="intraday", entry_stop="100", reduce=True)
    assert [trade["shares"] for trade in trades] == pytest.approx([5.])
    assert trades[0]["entry_date"] == 2

    # The same stop fills and keeps the admitted lot if touched during its creation bar.
    trades = _run(options, prices=(90.,) + prices[2:] + (100.,),
                  entry_time="intraday", entry_stop="100", reduce=True)
    assert [trade["shares"] for trade in trades] == pytest.approx([5.])
    assert trades[0]["entry_date"] == 1


@pytest.mark.parametrize("capital,expected", [(10_000., 20.), (1750., 15.)])
def test_lot_applies_to_pyramid_adds(capital, expected):
    trades = _run({"qty_lot_size": 5.}, capital=capital, entry_setup="BarNum <= 3",
                  allow_pyramid=True, max_pyramid=1)
    assert [trade["shares"] for trade in trades] == pytest.approx([expected])


def test_lot_with_reduce_and_an_explicit_qtyround():
    # batch B: the reduced order is floored to the lot after the allocation pass, as [PY] does
    trades = _run({"qty_lot_size": 5., "max_invested": 750.}, reduce=True, qty_round=0.)
    assert [trade["shares"] for trade in trades] == pytest.approx([5.])


@pytest.mark.parametrize("qty_round,expected", [(None, []), (0., [.5])])
def test_lot_reduce_with_a_bounded_cash_floor_checks_the_dollar_minimum(qty_round, expected):
    trades = _run(
        {
            "qty_lot_size": .5, "allow_negative_free_cash": True, "rt_group_caps": True,
            "stats_groups": {"__strategy_caps_0_A": {"strategies": ["A"], "min_free_cash": 0.}},
        },
        capital=1.2, prices=(1.5,) * 6, quantity=2., max_positions=1, reduce=True, qty_round=qty_round,
    )
    assert [trade["shares"] for trade in trades] == pytest.approx(expected)


@pytest.mark.parametrize("mode,quantity,step,expected", [
    ("floor", 12., 5., 10.),
    ("ceil", 12., 5., 15.),
    ("ceil", .3, .1, .3),
    ("round", .15, .1, .2),
    ("round", 12.5, 5., 10.),
    ("round", 17.5, 5., 20.),
])
def test_round_mode_uses_the_quantity_grid(mode, quantity, step, expected):
    trades = _run({"qty_round_mode": mode, "qty_round_step": step}, quantity=quantity)
    assert [trade["shares"] for trade in trades] == pytest.approx([expected])


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("mode", ["ceil", "round"])
def test_round_up_is_limited_by_available_cash(selector, mode):
    trades = _run({"qty_round_mode": mode, "qty_round_step": 5., "selector_mode": selector},
                  capital=1450., quantity=13.)
    assert [trade["shares"] for trade in trades] == pytest.approx([10.])


def test_exposure_cap_evaluates_the_rounded_up_order_and_reduce_floors_it():
    options = {"qty_round_mode": "ceil", "qty_round_step": 5., "max_invested": 1400.}
    assert _run(options) == []
    assert [trade["shares"] for trade in _run(options, reduce=True)] == pytest.approx([10.])


def test_declared_qtyround_forces_floor_even_with_a_global_ceil_mode():
    trades = _run({"qty_round_mode": "ceil", "qty_lot_size": 5.}, qty_round=0.)
    assert [trade["shares"] for trade in trades] == pytest.approx([10.])


def test_round_up_under_a_sequential_account_cap():
    """C19 (W4.4): the sequential selector checks MaxInvested at the fill; 12 rounded up to 15 at 100 breaks 1,400."""
    assert _run({"qty_round_mode": "ceil", "qty_round_step": 5., "selector_mode": "sequential",
                 "max_invested": 1400.}) == []
    assert [t["shares"] for t in _run({"qty_round_mode": "ceil", "qty_round_step": 5., "selector_mode": "sequential",
                                       "max_invested": 1600.})] == pytest.approx([15.])


def test_fixed_slippage_compounds_route_cost_on_entry_and_forced_close():
    trades = _run({"slippage_model": "fixed", "slippage_model_bps": 50.,
                   "open_slip_bps": 100., "close_slip_bps": 200.})
    assert len(trades) == 1
    assert trades[0]["entry_price"] == pytest.approx(100. * 1.01 * 1.005)
    assert trades[0]["exit_price"] == pytest.approx(100. * .98 * .995)


def test_fixed_slippage_respects_cash_at_executed_price():
    trades = _run({"slippage_model": "fixed", "slippage_model_bps": 1000., "qty_round_step": 1.},
                  capital=1050., quantity=10.)
    assert [trade["shares"] for trade in trades] == pytest.approx([9.])
    assert trades[0]["entry_price"] == pytest.approx(110.)


def test_fixed_slippage_keeps_the_order_price_as_the_reduce_constraint():
    trades = _run({"slippage_model": "fixed", "slippage_model_bps": 100., "max_invested": 950.,
                   "qty_round_step": 1.}, reduce=True)
    assert [trade["shares"] for trade in trades] == pytest.approx([9.])
    assert trades[0]["entry_price"] == pytest.approx(101.)


def test_fixed_slippage_charges_external_target_fills():
    result = _result(
        {"slippage_model": "fixed", "slippage_model_bps": 50., "qty_lot_size": 5.},
        position_mode="target", quantity_expr="if(BarNum < 3, 12, 0)", entry_setup="", exit_rule="",
    )
    episode, = result["target"]["trade_episodes"]
    assert episode["quantity"] == pytest.approx(10.)
    assert episode["entry_execution_price"] == pytest.approx(100.5)
    assert episode["exit_execution_price"] == pytest.approx(99.5)


def test_sqrt_impact_runs_on_rust():
    # parity: tests/test_rust_sqrt_impact.py
    trades = _run({"slippage_model": "sqrt_impact", "slippage_model_coef": .2})
    assert trades[0]["entry_price"] == pytest.approx(100. * (1. + .2 * (12. / 1000.) ** .5))
