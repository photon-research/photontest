"""All-cash long entries leave room for their entry commissions."""

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_step_inputs import _simulate


@pytest.fixture(params=["loop", "numba", "rust"])
def run(request):
    def backtest(strategy, capital=10_000., prices=(100.,) * 6, trace=None, **options):
        dates = pd.bdate_range("2024-01-02", periods=len(prices))
        index = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"])
        frame = pd.DataFrame({**dict.fromkeys("OHLC", prices), "V": 1e6}, index=index)
        settings = {
            "selector_mode": "realtest",
            "fee_model": "commission",
            "allow_negative_free_cash": False,
            "liquidate_on_end": True,
            "qty_round_step": 1.,
            "core": "rust_only" if request.param == "rust" else "python",
            "bar_core": "auto" if request.param == "numba" else "off",
        } | options
        if trace is not None:
            settings["trace_strategies"] = [strategy.name]
        if request.param == "rust":
            result = run_backtest([strategy], frame, capital, settings)
            assert result["core_path"] == "rust"
            return result["trades"]
        _, state, _ = _simulate([strategy], frame, settings, capital)
        assert state.core_path == ("core" if request.param == "numba" else None)
        if trace is not None:
            trace.extend(state.allocator_trace)
        return state.trades[0]

    return backtest


@pytest.mark.parametrize(
    "settings,fields,shares,commission",
    [
        pytest.param({"commission_fixed": 1.}, {}, 99., 1., id="fixed"),
        pytest.param({}, {"commission": "FillShares * 2"}, 98., 196., id="per-share"),
        pytest.param({}, {"commission": "FillShares * 25"}, 80., 2000., id="many-lot-cut"),
        pytest.param({"entry_fee_rate": 200.}, {}, 98., 196., id="bps"),
        pytest.param({"commission_fixed": 1., "qty_lot_size": 5.}, {}, 95., 1., id="lot"),
        pytest.param({"commission_fixed": 1., "qty_round_mode": "ceil"}, {}, 99., 1., id="ceil"),
        pytest.param({"commission_fixed": 1., "qty_round_mode": "round"}, {}, 99., 1., id="round"),
        pytest.param({"commission_fixed": 1.}, {"side": "short"}, 100., 1., id="short"),
        pytest.param({"commission_fixed": 1.}, {"quantity": 90.}, 90., 1., id="ample"),
        pytest.param({"commission_fixed": 1., "qty_round_step": 0.}, {}, 99.99, 1., id="fractional"),
        pytest.param({}, {"commission": "FillPrice * FillShares / 5000 + 1"}, 99., 2.98, id="formula"),
        pytest.param({"commission_fixed": 1., "point_value": 2.}, {}, 49., 1., id="point-value"),
        pytest.param({"commission_fixed": 1., "allow_negative_free_cash": True}, {}, 100., 1., id="margin"),
    ],
)
def test_entry_fee_fits_cash(run, settings, fields, shares, commission):
    strategy = AdvancedStrategy(**({
        "name": "Cash", "side": "long", "entry_setup": "BarNum == 1",
        "exit_rule": "BarsHeld >= 2", "entry_time": "next_open",
        "qty_type": "shares", "quantity": 100.,
    } | fields))
    trade, = run(strategy, **settings)
    assert abs(trade["shares"]) == pytest.approx(shares)
    assert trade["entry_commission"] == pytest.approx(commission)
    if strategy.side == "long" and not settings.get("allow_negative_free_cash"):
        principal = trade["shares"] * trade["entry_price"] * settings.get("point_value", 1.)
        assert principal + trade["entry_commission"] <= 10_000.


@pytest.mark.parametrize("cash", [.99, 1.])
def test_cash_at_or_below_entry_fee_cannot_open_a_tiny_trade(run, cash):
    strategy = AdvancedStrategy(
        "Cash", "long", "BarNum == 1", "False", entry_time="next_open",
        qty_type="shares", quantity=1.,
    )
    assert not run(strategy, capital=cash, commission_fixed=1., qty_round_step=0.)


def test_resting_order_uses_actual_fill_price_and_fee(run):
    strategy = AdvancedStrategy(
        "Cash", "long", "BarNum == 1", "False", entry_time="intraday",
        entry_stop="90", qty_type="shares", quantity=100.,
        commission="FillPrice / 10",
    )
    trade, = run(strategy, prices=(80., 80., 80., 100., 100., 100.), entry_order_days=4)
    assert trade["entry_date"] == 3
    assert trade["entry_price"] == 100.
    assert trade["shares"] == 99.
    assert trade["entry_commission"] == 10.


@pytest.mark.parametrize("run", ["loop"], indirect=True)
def test_fill_trace_reports_the_cash_affordable_quantity(run):
    strategy = AdvancedStrategy(
        "Cash", "long", "BarNum == 1", "False", entry_time="next_open",
        qty_type="shares", quantity=100.,
    )
    trace = []
    trade, = run(strategy, trace=trace, commission_fixed=1.)
    filled, = (event for event in trace if event.get("outcome") == "filled")
    assert filled["filled_shares"] == trade["shares"] == 99.


@pytest.mark.parametrize("run", ["loop", "numba"], indirect=True)
@pytest.mark.parametrize("quantity,shares,commission", [(10., 10., 12.), (100., 99., 3.1)])
def test_frozen_entry_fee_sees_cash_and_positions_after_principal(run, quantity, shares, commission):
    strategy = AdvancedStrategy(
        "Cash", "long", "BarNum == 1", "False", entry_time="next_open",
        qty_type="shares", quantity=quantity, commission="1 + Cash * 0.001 + 2 * PosCount",
    )
    trade, = run(strategy)
    assert trade["shares"] == shares
    assert trade["entry_commission"] == pytest.approx(commission)
