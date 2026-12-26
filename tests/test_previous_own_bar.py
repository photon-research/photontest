"""A stock's previous bar is its own last one, also after a halt or beside a symbol that trades on more days.

The same stock runs alone, on its own bars, and beside a symbol with a bar on every day. Its trades are the same.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest

DAYS = pd.date_range("2024-01-01", periods=60)
OPTIONS = {"selector_mode": "realtest", "timeframe": "1d", "fee_model": "commission", "slippage_bps": 0.0}


@pytest.fixture(params=["rust_only", "python"])
def core(request):
    if request.param == "rust_only":
        pytest.importorskip("photon_rust_core")
    return request.param


def _bars(seed: int, symbol: str) -> pd.DataFrame:
    rng = np.random.default_rng([seed, symbol == "STK"])
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(DAYS))))
    open_ = close * (1 + rng.normal(0, 0.008, len(DAYS)))
    return pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.006, len(DAYS)))),
        "Low": np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.006, len(DAYS)))), "Close": close, "Volume": 1e6,
        "Range": 1.0 + rng.random(len(DAYS)), "Lot": 10.0,
    }, index=pd.MultiIndex.from_arrays([DAYS, [symbol] * len(DAYS)], names=["date", "symbol"]))


def _strategy(**fields) -> AdvancedStrategy:
    return AdvancedStrategy(**{
        "name": "own", "side": "long", "symbols": ["STK"], "entry_setup": "C > 0", "exit_rule": "0", "quantity": 100,
        "qty_type": "shares", "entry_time": "next_open", "allow_missing_bar": True, **fields})


def _trades(core: str, frame: pd.DataFrame, strategy: AdvancedStrategy, **options) -> list[tuple]:
    result = run_backtest(strategy, frame.copy(), 100_000.0, {**OPTIONS, "core": core, **options})
    days = frame.index.get_level_values(0).unique()
    return [(days[trade["entry_date"]], days[trade["exit_date"]], round(trade["entry_price"], 4),
             round(trade["exit_price"], 4), round(trade["shares"], 4), trade["exit_kind"], round(trade["pnl"], 2),
             round(trade.get("value_out", 0.0), 4))
            for trade in result["trades"] if trade["symbol"] == "STK"]


LEAVE = {"exit_rule": "BarsHeld >= 2", "exit_time": "next_open"}
LATE = {"exit_rule": "BarsHeld >= 6", "exit_time": "next_open"}
CASES = {
    "stop reads the close": {"exit_stop": "C - 1.5"},
    "stop reads the close before": {"exit_stop": "C[1] - 1.5"},
    "stop reads a column": {"exit_stop": "FillPrice - Range"},
    "target reads the close": {"exit_limit": "C + 1.5"},
    "stop reads its own last level": {"exit_stop": "Max(C - 3, Nz(PrevExitStop, 0))"},
    "part of a target reads data": {"exit_limit": "FillPrice * 1.02", "exit_limit_qty": "IF(C > 0, 0.5, 1)", **LATE},
    "lot of a part is a column": {"exit_stop": "FillPrice * 0.98", "exit_stop_qty": "0.45", "qty_round": "Lot", **LATE},
    "lot of a part of a target": {"exit_limit": "FillPrice * 1.02", "exit_limit_qty": "0.45", "qty_round": "Lot", **LATE},
    "rule at the next close": {"exit_rule": "C < C[1]", "exit_time": "next_close"},
    "stop at the next close": {"exit_stop": "C[1] - 0.5", "exit_stop_time": "next_close"},
    "target at the next close": {"exit_limit": "C[1] + 0.5", "exit_limit_time": "next_close"},
    "stop at the next open": {"exit_stop": "C[1] - 0.5", "exit_stop_time": "next_open"},
    "target at the next open": {"exit_limit": "C[1] + 0.5", "exit_limit_time": "next_open"},
    "commission reads the close": {"commission": "C * 0.5", **LEAVE},
    "commission of a stop": {"commission": "C * 0.5", "exit_stop": "C - 1.5"},
    "recorded value of an exit at the open": {"exit_trade_value": "C", **LEAVE},
    "exit of a limit entry": {"entry_limit": "C - 1", "exit_stop": "C - 2"},
    "entry at the next close": {"entry_time": "next_close", **LEAVE},
    "a daily clock on daily bars": {"decision_timeframe": "1d", "exit_stop": "C - 1.5", "commission": "C * 0.5"},
    "short": {"side": "short", "exit_stop": "C + 1.5", "exit_limit": "C - 3"},
}
#: The Rust core hands a slip formula that reads market data to the Python engine.
PYTHON_ONLY = {
    "slip at the open": {"open_slip": "C * 0.001", **LEAVE},
    "slip of a stop at the open": {"stop_slip": "C * 0.001", "exit_stop": "C - 1.5"},
}


def _alone_and_beside(core: str, fields: dict, holes) -> tuple[list, list]:
    alone, beside = [], []
    for seed in range(6):
        stock = _bars(seed, "STK")
        stock = stock.drop(stock.index[holes(seed)])
        alone.append(_trades(core, stock, _strategy(**fields)))
        beside.append(_trades(core, pd.concat([stock, _bars(seed, "COIN")]).sort_index(), _strategy(**fields)))
    assert sum(map(len, alone)) >= 15  # the case trades
    return alone, beside


HOLES = {
    "single days": lambda seed: np.sort(np.random.default_rng(seed).choice(np.arange(8, 56), 7, replace=False)),
    "weekends": lambda seed: np.flatnonzero(DAYS.dayofweek > 4),
    "a halt of four days": lambda seed: np.arange(20 + seed, 24 + seed),  # five days without a bar end the data
}


@pytest.mark.parametrize("holes", HOLES)
@pytest.mark.parametrize("case", CASES)
def test_a_stock_trades_beside_another_symbol_as_it_does_alone(core, case, holes):
    alone, beside = _alone_and_beside(core, CASES[case], HOLES[holes])
    assert beside == alone


@pytest.mark.parametrize("case", PYTHON_ONLY)
def test_a_slip_formula_reads_the_stocks_own_last_bar(case):
    alone, beside = _alone_and_beside("python", PYTHON_ONLY[case], HOLES["single days"])
    assert beside == alone


@pytest.mark.parametrize("case", ["stop reads the close", "stop at the next close", "rule at the next close", "stop at the next open"])
def test_an_hourly_strategy_beside_a_daily_one_trades_as_it_does_alone(core, case):
    hours = pd.date_range("2024-01-01", periods=240, freq="h")
    frames = [_bars(seed, symbol).iloc[np.arange(240) % len(DAYS)].set_axis(
        pd.MultiIndex.from_arrays([hours, [symbol] * 240], names=["date", "symbol"])) for seed, symbol in ((1, "STK"), (2, "COIN"))]
    frame = pd.concat([frames[0].drop(frames[0].index[[30, 31, 50, 77, 78, 101, 130, 163]]), frames[1]]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    hourly = _strategy(**{**CASES[case], "allow_missing_bar": None})
    daily = AdvancedStrategy(name="daily", side="long", entry_setup="0", exit_rule="0", quantity=1, qty_type="shares", decision_timeframe="1d")
    options = {**OPTIONS, "timeframe": "1h", "bar_label": "start", "core": core}
    alone, mixed = run_backtest([hourly], frame, 100_000.0, options), run_backtest([hourly, daily], frame, 100_000.0, options)
    trades = [[(trade["entry_date"], trade["exit_date"], round(trade["exit_price"], 4), trade["exit_kind"])
               for trade in (result[0] if isinstance(result, list) else result)["trades"]] for result in (alone, mixed)]  # [0]: the book
    assert trades[0] == trades[1] and len(trades[0]) >= 10


@pytest.mark.parametrize("wait", [None, True])
def test_a_part_is_whole_lots_on_the_day_after_a_missing_bar(core, wait):
    parts = []
    for seed in range(6):
        stock = _bars(seed, "STK")
        frame = pd.concat([stock.drop(stock.index[HOLES["single days"](seed)]), _bars(seed, "COIN")]).sort_index()
        strategy = _strategy(exit_stop="FillPrice * 0.98", exit_stop_qty="0.45", qty_round="Lot", allow_missing_bar=wait, **LATE)
        result = run_backtest(strategy, frame, 100_000.0, {**OPTIONS, "core": core})
        parts += [trade["shares"] for trade in result["trades"] if trade["partial"]]
    assert len(parts) >= 15 and all(shares % 10 == 0 for shares in parts), parts


def _flat(prices, column, usual, value, *, hole=True, event=8) -> pd.DataFrame:
    """STK with these closes, without a bar on day 7, and COIN; ``column`` holds ``value`` on day ``event``."""
    frames = []
    for symbol, closes in (("STK", prices), ("COIN", [50.0] * len(prices))):
        close = np.asarray(closes, dtype=float)
        frame = pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": 1e6, column: usual},
                             index=pd.MultiIndex.from_arrays([DAYS[:len(close)], [symbol] * len(close)], names=["date", "symbol"]))
        if symbol == "STK":
            frame.iloc[event, -1] = value
            frame = frame.drop(frame.index[7]) if hole else frame
        frames.append(frame)
    return pd.concat(frames).sort_index()


@pytest.mark.parametrize("stop", ["C * 0.95", "FillPrice * 0.95"])
@pytest.mark.parametrize("prices,column,usual,value,shares", [
    ([100.0] * 8 + [50.0] * 8, "split_ratio", 1.0, 2.0, 200.0), ([100.0] * 8 + [97.0] * 8, "dividend", 0.0, 3.0, 100.0)])
def test_a_split_or_dividend_after_a_missing_bar_moves_no_money(core, stop, prices, column, usual, value, shares):
    """The stop from the bar before the hole rests in the new units, and the cash is booked once."""
    frame = _flat(prices, column, usual, value)
    strategy = _strategy(exit_stop=stop, exit_rule="BarsHeld >= 9", exit_time="next_open")
    (trade, *_) = _trades(core, frame, strategy, corporate_action_policy="separate_actions")
    assert trade[1] == DAYS[11] and trade[4] == shares and trade[5] == "market"
    result = run_backtest(strategy, frame, 100_000.0, {**OPTIONS, "core": core, "corporate_action_policy": "separate_actions"})
    assert float(np.asarray(result["equity"] if "equity" in result else result["equity_curve"]).ravel()[-1]) == pytest.approx(100_000.0)


def _exits(core, frame, **options):
    strategy = _strategy(exit_stop="C[1] - 5", allow_missing_bar=None)
    orders = emit_next_bar_orders([strategy], frame, 100_000.0, {**OPTIONS, "core": core, **options}).orders
    return [round(price, 4) for price in orders.loc[orders["action"] == "exit", "stop_price"]]


def test_a_bar_that_live_did_not_get_is_no_missing_trading_day(core):
    """100, 120 not delivered, 110: the close before is unknown there, and the stock's own last one after a halt."""
    frame = _flat([90.0] * 6 + [100.0, 120.0, 110.0], "Range", 1.0, 1.0)
    assert _exits(core, frame) == [95.0]
    assert _exits(core, frame, stale_symbols={DAYS[7]: ["STK"]}) == []


@pytest.mark.parametrize("fields", [{"exit_stop": "C - 1.5"}, {"exit_rule": "C < C[1]", "exit_time": "next_close"},
                                    {"entry_limit": "C - 1", "exit_limit": "C + 2"}], ids=["stop", "next close", "limit"])
def test_tomorrows_bar_changes_nothing_that_is_done(core, fields):
    stock, coin = _bars(3, "STK"), _bars(3, "COIN")
    stock = stock.drop(stock.index[HOLES["single days"](3)])
    known = _trades(core, pd.concat([stock, coin]).sort_index(), _strategy(**fields))
    for day in stock.index.get_level_values(0)[25:45:4]:
        moved, gone = stock.copy(), stock.drop((day, "STK"))
        moved.loc[(day, "STK"), ["High", "Close", "Volume", "Range"]] *= 1.3
        for other in (moved, gone):
            trades = _trades(core, pd.concat([other, coin]).sort_index(), _strategy(**fields))
            assert [trade for trade in trades if trade[1] < day] == [trade for trade in known if trade[1] < day]


@pytest.mark.parametrize("fields", [{"exit_stop": "C[1] - 5", "exit_limit": "C + Range"}, {"entry_limit": "C - 1", "exit_stop": "C - 9", "entry_time": "intraday"}],
                         ids=["held", "waiting entry"])
def test_tomorrows_orders_are_those_of_the_stock_alone(core, fields):
    """The orders for the next bar, as live asks for them, on each day from the one before a hole to three after it."""
    stock, coin = _bars(2, "STK"), _bars(2, "COIN")
    stock = stock.drop(stock.index[[20, 21, 30]])
    both, seen = pd.concat([stock, coin]).sort_index(), 0
    children = "entry_limit" in fields
    for day in (19, 22, 23, 24, 29, 31, 32):
        rows = [emit_next_bar_orders([_strategy(**{**fields, "allow_missing_bar": None})], frame[frame.index.get_level_values(0) <= DAYS[day]],
                                     100_000.0, {**OPTIONS, "core": core}, next_timestamp=DAYS[day + 1], price_entry_children=children).orders
                [["action", "order_type", "quantity", "stop_price", "limit_price"]].round(6).reset_index(drop=True) for frame in (stock, both)]
        pd.testing.assert_frame_equal(*rows)
        seen += len(rows[0])
    assert seen >= 7


@pytest.mark.parametrize("empty", [[0, 1, 2, 4], [2]], ids=["listed late", "a missing day"])
def test_many_candidates_are_skipped_by_the_day_before_whatever_the_first_stock_lacks(empty):
    """The Python engine checks over 64 candidates at once: at the open of day 3 by the closes of day 2, not of day 1 or day 3."""
    frames = []
    for number in range(70):
        close = np.full(6, 90.0)
        close[2] = 110.0 if number % 2 else 90.0  # known at that open: the odd stocks are skipped
        close[[1, 3]] = 200.0 - close[2]
        frame = pd.DataFrame({"Open": 100.0, "High": 120.0, "Low": 80.0, "Close": close, "Volume": 1e6},
                             index=pd.MultiIndex.from_arrays([DAYS[:6], [f"S{number:02d}"] * 6], names=["date", "symbol"]))
        frame.iloc[[] if number else empty] = np.nan
        frames.append(frame)
    strategy = AdvancedStrategy(name="many", side="long", entry_setup="BarNum = 3", setup_skip="C > 100 or NetExp > 99", exit_rule="BarsHeld >= 1",
                                quantity=1, qty_type="shares", entry_time="next_open", max_positions=70)
    result = run_backtest(strategy, pd.concat(frames).sort_index(), 100_000.0, {"timeframe": "1d", "core": "python"})
    bought = {trade["symbol"] for trade in result["trades"] if trade["entry_date"] == 3 and trade["symbol"] != "S00"}
    assert bought == {f"S{number:02d}" for number in range(2, 70, 2)}, bought
