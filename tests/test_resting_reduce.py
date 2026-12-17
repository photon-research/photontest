"""A working order carries the shares admitted by Reduce."""

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_step_inputs import _simulate


@pytest.fixture(params=[("python", "off", None), ("python", "auto", "core"),
                        ("rust_only", "off", "rust")], ids=["loop", "numba", "rust"])
def run(request):
    core, bar_core, expected_core = request.param

    def backtest(strategies, prices, **options):
        dates = pd.bdate_range("2024-01-02", periods=len(next(iter(prices.values()))))
        frame = pd.concat({symbol: pd.DataFrame({**dict.fromkeys("OHLC", path), "V": 1000.}, index=dates)
                           for symbol, path in prices.items()}, names=["symbol", "date"]).swaplevel().sort_index()
        settings = {"core": core, "bar_core": bar_core, "selector_mode": "realtest",
                    "fee_model": "commission", "allow_negative_free_cash": False,
                    "liquidate_on_end": True, "entry_order_days": 4} | options
        if core == "rust_only":
            result = run_backtest(strategies, frame, 10_000., settings)
            rows = result if isinstance(result, list) else [result]
            assert all(row["core_path"] == expected_core for row in rows)
            return [trade for row in rows if row.get("name") != "PORTFOLIO" for trade in row["trades"]]
        _, state, _ = _simulate(strategies, frame, settings, 10_000.)
        assert state.core_path == expected_core
        return [trade for trades in state.trades for trade in trades]

    return backtest


def _strategy(side, kind, qty_type, **fields):
    defaults = {"entry_setup": "BarNum == 1", "exit_rule": "False", "entry_time": "intraday",
                "qty_type": qty_type, "quantity": 12. if qty_type == "shares" else .12,
                f"entry_{kind}": "100"}
    return AdvancedStrategy("Resting", side, **(defaults | fields))


@pytest.mark.parametrize("side,kind,untouched", [("long", "stop", 90.), ("long", "limit", 110.),
                                                 ("short", "stop", 110.), ("short", "limit", 90.)])
@pytest.mark.parametrize("qty_type", ["shares", "percent"])
@pytest.mark.parametrize("rounding,expected", [({}, 7.5), ({"qty_lot_size": 5.}, 5.)])
def test_resting_order_keeps_reduce_cut(run, side, kind, untouched, qty_type, rounding, expected):
    strategy = _strategy(side, kind, qty_type, reduce=True)
    prices = {"A": (untouched,) * 4 + (100.,) * 2}
    trade, = run([strategy], prices, max_invested=750., **rounding)
    assert trade["entry_date"] == 4
    assert trade["entry_price"] == pytest.approx(100.)
    assert trade["shares"] == pytest.approx(expected)


@pytest.mark.parametrize("floor,expected", [("C * 5", [5.]), ("C * 7", [])])
def test_resting_reduce_dollar_floor_uses_the_rounded_admission(run, floor, expected):
    strategy = _strategy("long", "stop", "shares", reduce=floor)
    trades = run([strategy], {"A": (90., 90., 100., 100.)}, max_invested=750., qty_round_step=5.)
    assert [trade["shares"] for trade in trades] == pytest.approx(expected)


@pytest.mark.parametrize("reduce,cap,expected", [(False, 1300., [12.]), (False, 750., []),
                                                  (True, 1300., [12.])])
def test_resting_order_without_a_reduce_cut(run, reduce, cap, expected):
    strategy = _strategy("long", "stop", "shares", reduce=reduce)
    trades = run([strategy], {"A": (90., 90., 100., 100.)}, max_invested=cap)
    assert [trade["shares"] for trade in trades] == pytest.approx(expected)


@pytest.mark.parametrize("reduce", [False, True])
def test_a_cash_sizing_difference_without_a_reduce_cut_keeps_its_resting_size(run, reduce):
    strategy = _strategy("long", "limit", "shares", reduce=reduce, quantity=120.)
    trades = run([strategy], {"A": (150., 150., 100., 100.)}, max_invested=13_000.)
    assert [trade["shares"] for trade in trades] == pytest.approx([100.])


@pytest.mark.parametrize("untouched,quantity,cap,second_quantity,expected", [
    (90., 12., 750., 2.5, {3: 7.5}),
    # Reduce admits 150 shares, but at its $100 stop the resting order can only afford 100.
    (50., 210., 15_000., 50., {2: 50., 3: 100.}),
    (50., 210., 15_000., 51., {3: 100.}),
])
def test_resting_reduce_reserves_only_the_working_quantity(run, untouched, quantity, cap, second_quantity, expected):
    resting = _strategy("long", "stop", "shares", reduce=True, quantity=quantity,
                        entry_setup="C < 100 and BarNum == 1")
    second = AdvancedStrategy("Second", "short", "C == 100 and BarNum == 2", "False",
                              entry_time="next_open", qty_type="shares", quantity=second_quantity)
    trades = run([resting, second], {"A": (untouched,) * 3 + (100., 100.), "B": (100.,) * 5},
                 max_invested=cap)
    assert len(trades) == len(expected)
    assert {trade["entry_date"]: trade["shares"] for trade in trades} == pytest.approx(expected)
