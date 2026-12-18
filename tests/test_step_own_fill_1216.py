"""Broker-confirmed priced entries use the ordinary lifecycle on both cores."""
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.session import StepSession
from tests.engine_corpus import _realtest_options, result_items


SYMBOL = "XXX"
CAPITAL = 100_000.0
SIGNAL = 34


def priced_book(dates, kind="limit", side="long", level=99.0, **strategy_options):
    frame = pd.DataFrame(
        {"O": 100.0, "H": 100.5, "L": 99.5, "C": 100.0, "V": 10000.0, "go": 0.0},
        index=pd.MultiIndex.from_product([dates, [SYMBOL]], names=["date", "symbol"]),
    )
    frame.loc[(dates[SIGNAL], SYMBOL), "go"] = 1.0
    fields = dict(
        name="priced", side=side, entry_setup="go > 0", entry_time="intraday",
        exit_rule="BarsHeld >= 3", exit_time="next_open", qty_type="shares", quantity=100,
        **{f"entry_{kind}": str(level)},
    )
    fields.update(strategy_options)
    if kind == "limit":
        fields["limit_extra"] = "0.01"
    return AdvancedStrategy(**fields), frame


@pytest.mark.parametrize("core", ["python", "rust_only"])
@pytest.mark.parametrize(
    "kind,side,level,edge,reported,physical,broker_price,expected_qty,expected_price,resting_bars",
    [
        ("limit", "long", 99., 99., 100., 100., 98.75, 100., 98.75, 0),
        ("limit", "long", 99., 99., 0., 0., None, 0., None, 0),
        ("limit", "long", 99., 99., 100., 0., None, 0., None, 0),
        ("limit", "short", 101., 101., 100., 100., 101.25, -100., 101.25, 0),
        ("stop", "long", 101., 100.5, 120., 120., 101.25, 100., 101.25, 0),
        ("stop", "short", 99., 99.5, 100., 100., None, -100., 99., 0),
        ("limit", "long", 99., 99.5, 100., 60., 98.75, 60., 98.75, 0),
        ("limit", "long", 99., 99.5, 60., 60., float("inf"), 60., 99., 0),
        ("limit", "long", 99., 98.5, 60., 30., 98.75, 60., 99., 0),
        ("limit", "long", 99., 99.5, 60., 60., 98.75, 60., 98.75, 1),
    ],
    ids=["touch", "unfilled", "internal", "short-limit", "long-stop-capped", "short-stop-no-price",
         "partial-beyond-bar", "invalid-price", "model-touch", "resting"],
)
def test_own_priced_entry(core, kind, side, level, edge, reported, physical,
                          broker_price, expected_qty, expected_price, resting_bars):
    dates = pd.bdate_range("2026-09-01", periods=40)
    exit_rule = f"BarsHeld >= 3 and FillPrice == {expected_price}" if expected_price is not None else "False"
    strategy, frame = priced_book(dates, kind, side, level, exit_rule=exit_rule)
    fill_row = SIGNAL + 1 + resting_bars
    fill_bar = dates[fill_row]
    high_edge = (side, kind) in (("short", "limit"), ("long", "stop"))
    frame.loc[(fill_bar, SYMBOL), "H" if high_edge else "L"] = edge
    fills = []

    def run(end):
        data = frame[frame.index.get_level_values("date") <= end]
        options = _realtest_options(core=core, bar_core="off", fill_corrections=tuple(fills),
                                    entry_order_days=1 + resting_bars, liquidate_on_end=False)
        orders = emit_next_bar_orders([strategy], data, CAPITAL, options)
        assert all((item.get("core_path") == "rust") == (core == "rust_only") for item in result_items(orders.result))
        return orders

    session = StepSession(run) if core == "python" else None

    def step(end):
        # Live runs Rust Orders directly. Only the Python loop takes StepSession snapshots.
        if session is None:
            return run(end)
        session.advance(end)
        return session.result

    (order,) = step(dates[SIGNAL]).orders.itertuples(index=False)
    assert (order.action, order.order_type, order.quantity) == ("entry", kind, 100.)
    if resting_bars:
        fills.append(dict(order_key=order.order_key, filled_quantity=0., average_fill_price=None))
        resting = step(dates[fill_row - 1])
        assert resting.positions.empty
        (order,) = resting.orders.itertuples(index=False)
    fills.append(dict(order_key=order.order_key, filled_quantity=reported,
                      physical_quantity=physical, average_fill_price=broker_price))

    after_fill = step(fill_bar)
    if not expected_qty:
        assert after_fill.positions.empty
        return
    (position,) = after_fill.positions.itertuples(index=False)
    assert (position.quantity, position.entry_ts, position.entry_price) == (expected_qty, fill_bar, expected_price)
    assert after_fill.orders.empty
    for row in range(fill_row + 1, fill_row + 4):
        after_exit = step(dates[row])
    assert after_exit.positions.empty
    (result,) = [item for item in result_items(after_exit.result) if item["strategy_name"] == "priced"]
    (trade,) = result["trades"]
    assert pd.Timestamp(result["bar_dates"][trade["exit_date"]]) == dates[fill_row + 3]
    assert trade["entry_price"] == expected_price
