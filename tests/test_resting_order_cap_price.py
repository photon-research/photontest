"""A resting order counts at its order price in the decision-time caps (owner decision 2026-11-15).

The cap guards the book the order makes when it fills, and a limit or stop fills at its own price, which also sized
it. RealTest's guide: constraint sizes use OrderPrice, so a resting order counts at quantity x order price.
Before, an order resting from an earlier bar counted at the current mark. Equal on the Python loop, the compiled
Python core and the Rust core.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_step_inputs import _digest, _simulate


def _frame(bbb_day=1):
    """AAA trades at 100 and never reaches the 50 limit; BBB's signal is on day 2 (``bbb_day`` 1)."""
    dates = pd.date_range("2025-01-06", periods=6)
    rows = []
    for k, d in enumerate(dates):
        rows.append(dict(date=d, symbol="AAA", O=100.0, H=101.0, L=99.0, C=100.0, V=1e6, sig=k == 0))
        rows.append(dict(date=d, symbol="BBB", O=100.0, H=101.0, L=99.0, C=100.0, V=1e6, sig=k == bbb_day))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _strategies():
    rest = AdvancedStrategy(name="Rest", side="long", qty_type="shares", quantity=100.0, max_positions=1,
                            symbols=["AAA"], entry_setup="sig", exit_rule="0")
    rest.entry_limit = "50"
    buy = AdvancedStrategy(name="Buy", side="long", qty_type="shares", quantity=10.0, max_positions=1,
                           symbols=["BBB"], entry_setup="sig", exit_rule="0")
    return [rest, buy]


# The resting AAA order holds 100 x 50 = 5,000 of a 65 % (6,500) group cap, so BBB's 1,000 fits; at the 100 mark it
# would hold 10,000 and BBB would be refused.
OPTIONS = {"use_prev_bar_for_entries": True, "selector_mode": "realtest", "exposure_mode": "weight",
           "entry_order_days": 5, "liquidate_on_end": True,
           "stats_groups": {"Risk": {"strategies": ["Rest", "Buy"], "max_gross_exposure": 0.65}}}


def _trades(result, name):
    rows = result if isinstance(result, list) else [result]
    return [t for r in rows if r.get("strategy_name") == name for t in r.get("trades") or []]


def test_a_resting_order_counts_at_its_order_price_on_every_engine():
    loop_result, loop, _ = _simulate(_strategies(), _frame(), {**OPTIONS, "bar_core": "off"}, 10000.0)
    _, core, _ = _simulate(_strategies(), _frame(), {**OPTIONS, "bar_core": "auto"}, 10000.0)
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    assert len(_trades(loop_result, "Buy")) == 1 and not _trades(loop_result, "Rest")


def _hourly(days=5):
    dates = pd.date_range("2025-01-01", periods=24 * days, freq="h")
    frames = [pd.DataFrame({"O": 100.0, "H": 100.5, "L": 99.5, "C": 100.0, "V": 1000.0, "date": dates, "symbol": s})
              for s in ("AAA", "BBB")]
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    return frame


HOURLY = {"timeframe": "1h", "selector_mode": "realtest", "qty_round_step": 0, "liquidate_on_end": True,
          "exposure_mode": "weight", "bars_per_session": 24, "trading_days_per_year": 365,
          "stats_groups": {"Risk": {"strategies": ["Rest", "Buy"], "max_gross_exposure": 0.17}}}


def test_a_daily_order_resting_through_hourly_bars_counts_at_its_order_price_on_rust():
    """A daily 1,000-share limit at 5 rests all day (5,000, 5 %); an hourly 10 % entry later that day fits a 17 % cap
    (at the 100 mark the order would hold 100 % and refuse it)."""
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    rest = AdvancedStrategy(name="Rest", side="long", decision_timeframe="1d", qty_type="shares", quantity=1000.0,
                            max_positions=1, symbols=["AAA"], entry_setup="BarNum == 2", exit_rule="0")
    rest.entry_limit = "5"
    buy = AdvancedStrategy(name="Buy", side="long", qty_type="percent", quantity=0.1, max_positions=1,
                           symbols=["BBB"], entry_setup="BarNum == 60", exit_rule="0")
    reference = run_backtest([rest, buy], _hourly(), 100000.0, {**HOURLY, "core": "python", "bar_core": "off"})
    result = run_backtest([rest, buy], _hourly(), 100000.0, {**HOURLY, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    assert len(_trades(reference, "Buy")) == 1 and not _trades(reference, "Rest")


def _close_strategies(buy_shares):
    rest = AdvancedStrategy(name="Rest", side="long", qty_type="shares", quantity=100.0, max_positions=1,
                            symbols=["AAA"], entry_setup="sig", exit_rule="0")
    rest.entry_limit = "50"
    buy = AdvancedStrategy(name="Buy", side="long", qty_type="shares", quantity=float(buy_shares), max_positions=1,
                           symbols=["BBB"], entry_setup="sig", entry_time="this_close", exit_rule="0")
    return [rest, buy]


# The AAA limit (100 x 50 = 5,000) dies unfilled on the bar of BBB's ThisClose signal and frees exactly its 5,000 for
# the close: BBB's 6,000 fits the 6,500 cap and its 7,000 does not. Releasing at the 100 mark would free 10,000 (both
# fit); keeping the order at the mark while releasing at its order price would leave 5,000 (neither). Days 1: the
# order dies on its first bar (placed that bar); days 2: it rested from an earlier bar.
@pytest.mark.parametrize("days", [1, 2])
@pytest.mark.parametrize("buy_shares, buys", [(60, 1), (70, 0)])
def test_a_dead_order_frees_its_order_price_value_for_the_close(days, buy_shares, buys):
    options = {**OPTIONS, "entry_order_days": days}
    frame = _frame(bbb_day=days)
    loop_result, loop, _ = _simulate(_close_strategies(buy_shares), frame, {**options, "bar_core": "off"}, 10000.0)
    _, core, _ = _simulate(_close_strategies(buy_shares), frame, {**options, "bar_core": "auto"}, 10000.0)
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    assert len(_trades(loop_result, "Buy")) == buys and not _trades(loop_result, "Rest")
    if days != 1:
        return  # the Rust core supports only entry_order_days 1; its orders keep their own price
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    result = run_backtest(_close_strategies(buy_shares), frame, 10000.0, {**options, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(loop_result, result, kind="case")
    assert comparison.passed, comparison.text()


# The bounded category book follows the same rule: the AAA limit placed and dead on day 2 is booked at 5,000 and
# releases 5,000, so BBB's 7,000 still breaks the 6,500 cap (releasing at the 100 mark would leave -5,000 and admit it).
@pytest.mark.parametrize("buy_shares, buys", [(60, 1), (70, 0)])
def test_a_dead_order_frees_its_order_price_value_in_the_bounded_books(buy_shares, buys):
    options = {**OPTIONS, "entry_order_days": 1,
               "stats_groups": {"Risk": {"strategies": ["Rest", "Buy"], "max_category_invested": 6500.0}}}
    frame = _frame()
    loop_result, loop, _ = _simulate(_close_strategies(buy_shares), frame, {**options, "bar_core": "off"}, 10000.0)
    _, core, _ = _simulate(_close_strategies(buy_shares), frame, {**options, "bar_core": "auto"}, 10000.0)
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    assert len(_trades(loop_result, "Buy")) == buys and not _trades(loop_result, "Rest")
