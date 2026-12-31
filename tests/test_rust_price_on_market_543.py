"""543 row 10 (P5-b4): price_on_market="close" on the Rust core, equal to the Python loop.

[PY] driver_entry_semantics.resolve_market_entry: a market entry of a strategy without an EntryTime (and without the
RealTest timing defaults, which give it NextOpen) fills at its fill bar's close as a close fill: after the bar's
opening and intrabar fills, in the re-entry pass after intrabar exits (_reentry_fillable_mask), with close
watermarks (_reset_trailing_watermarks). Its decision row, sizing anchor and slippage route stay NextOpen's; price
orders and strategies with an EntryTime are unchanged. Parity is Rust (core="rust_only") == Python loop, exact; every
case trades and the option changes the trades.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.engine_cases import _frame
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _run(strategies, frame, options, core, capital=100000.):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame.copy(), capital, {**options, "core": core, "bar_core": "off"})


def _trades(result):
    rows = [row for row in _rows(result) if row.get("strategy_name") == "PORTFOLIO"] or _rows(result)
    return sorted((str(t.get("strategy") or rows[0].get("strategy_name")), t["symbol"], int(t["entry_date"]),
                   float(t["shares"]), float(t["entry_price"]), float(t["exit_price"]))
                  for t in rows[0].get("trades") or [])


def _equal_on_rust(strategies, frame, options):
    loop = _run(strategies, frame, options, "python")
    rust = _run(strategies, frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, report.text()
    assert _trades(loop)
    return loop


def _frame_543():
    return _frame(np.random.default_rng(54310), pd.bdate_range("2023-01-02", periods=140), 4, gaps=False,
                  nan_fields=False)


def _book(tracker=False, **changes):
    specs = [
        dict(name="A", side="long", entry_setup="C < C[1] and C[1] < C[2]", setup_score="-ROC(C, 3)",
             exit_rule="BarsHeld >= 3", exit_stop="Lowest(L, 4)", qty_type="percent", quantity=0.25,
             max_positions=2),
        dict(name="B", side="short", entry_setup="C > C[1] and C[1] > C[2]", setup_score="ROC(C, 3)",
             exit_rule="C < C[1]", exit_stop="Highest(H, 5) * 1.01", qty_type="shares", quantity=60.,
             max_positions=2),
        # a price order and an explicit NextOpen market entry beside them: the option leaves both unchanged
        dict(name="C", side="long", entry_setup="C > MA(C, 10)", entry_limit="C * 0.995", exit_rule="BarsHeld >= 2",
             qty_type="shares", quantity=40., max_positions=2),
        dict(name="D", side="long", entry_setup="C <= Lowest(C, 5)", entry_time="next_open", exit_rule="BarsHeld >= 2",
             qty_type="percent", quantity=0.1, max_positions=1),
    ]
    if tracker:
        specs.append(dict(name="T", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2", qty_type="shares",
                          quantity=30., max_positions=3, is_tracker=True))
    return [AdvancedStrategy(**{**spec, **changes.get(spec["name"], {})}) for spec in specs]


@pytest.mark.parametrize("options", [
    {"selector_mode": "realtest"},
    {"selector_mode": "realtest", "slippage_bps": 4.0, "open_slip_bps": 6.0},  # NextOpen's route: the open bps
    {"selector_mode": "realtest", "block_same_bar_reentry": False, "max_gross_exposure": 60000.},
    {"selector_mode": "sequential"},
    {"selector_mode": "sequential", "fee_model": "commission", "commission_fixed": 1.0, "slippage_bps": 2.0},
], ids=["realtest", "realtest_costs", "realtest_reentry", "sequential", "sequential_costs"])
@pytest.mark.parametrize("tracker", [False, True], ids=["real", "tracker"])
def test_price_on_market_close_runs_on_rust_equal_to_python(options, tracker):
    options = {"liquidate_on_end": True, **options, "price_on_market": "close"}
    loop = _equal_on_rust(_book(tracker), _frame_543(), options)
    assert _trades(loop) != _trades(_run(_book(tracker), _frame_543(), {**options, "price_on_market": "open"}, "python"))


def test_a_price_order_without_a_level_fills_at_the_close_and_is_sized_before_the_open():
    """A limit of exactly 0 is a market order: decided at a close of 50, sized there (half of 100,000 = 1,000 shares) and
    filled at the next close, 40; the open of 80 in between is not known when the order goes out."""
    frame = _frame_543()
    frame = frame.loc[frame.index.get_level_values("symbol") == frame.index[0][1]].iloc[:8].copy()
    frame[["O", "H", "L", "C"]] = [[50., 50., 50., 50.]] * 3 + [[80., 80., 40., 40.]] + [[40., 40., 40., 40.]] * 4
    strategy = AdvancedStrategy(name="z", side="long", entry_setup="BarNum == 3", entry_limit="0", exit_rule="BarsHeld >= 2",
                                qty_type="percent", quantity=0.5, max_positions=1)
    options = {"selector_mode": "sequential", "liquidate_on_end": True, "price_on_market": "close"}
    (_, _, row, shares, price, _), = _trades(_equal_on_rust([strategy], frame, options))
    assert (row, shares, price) == (3, 1000., 40.)


def test_price_on_market_close_fills_at_the_fill_bar_close():
    frame = _frame_543()
    loop = _equal_on_rust(_book(), frame, {"selector_mode": "realtest", "liquidate_on_end": True,
                                           "price_on_market": "close"})
    # the engine reads float32 prices
    closes = {symbol: set(frame["C"].xs(symbol, level="symbol").to_numpy(np.float32).astype(float).tolist())
              for symbol in frame.index.get_level_values("symbol").unique()}
    market = [t for t in _trades(loop) if t[0] in ("A", "B")]
    assert market and all(t[4] in closes[t[1]] for t in market)


def test_realtest_timing_defaults_ignore_price_on_market():
    # allocator_mode='realtest' resolves an omitted EntryTime to NextOpen ([PY] resolve_entry_time): no close fill
    options = {"allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True}
    loop = _equal_on_rust(_book(), _frame_543(), {**options, "price_on_market": "close"})
    assert _trades(loop) == _trades(_run(_book(), _frame_543(), options, "python"))


@pytest.mark.parametrize("changes,options,match", [
    ({"A": {"open_slip": "0.01"}}, {}, "price_on_market='close' with open_slip"),
    ({"A": {"entry_trade_value": "FillPrice * 2"}}, {}, "price_on_market='close' with entry_trade_value"),
    ({}, {"use_prev_bar_for_entries": False}, "use_prev_bar_for_entries=False requires explicit EntryTime"),
    ({}, {"entry_order_days": 0}, "price_on_market='close' with entry_order_days=0 or leverage"),
    ({}, {"enable_leverage": True, "max_leverage": 2.0}, "price_on_market='close' with entry_order_days=0 or lev"),
], ids=["route_formula", "entry_trade_value", "unshifted", "day_orders", "leverage"])
def test_price_on_market_close_shapes_outside_the_port_stay_refused(changes, options, match):
    options = {"selector_mode": "realtest", "liquidate_on_end": True, "price_on_market": "close", **options}
    with pytest.raises(RustFallbackRefused, match=match):
        _run(_book(**changes), _frame_543(), options, "rust_only")


# ---------------------------------------------------------------- RC review ffd7ff48b: the port's cost and exit gaps

@pytest.mark.parametrize("costs", [
    {"fee_bps": 3.0, "slippage_bps": 4.0},  # fee fast path: one multiplication with slippage_bps
    {"fee_bps": 3.0, "open_slip_bps": 4.0},  # a fill-type bps: the full path, the fee last
    {"impact_model": "linear", "impact_model_coef": 1.0},
    {"impact_model": "sqrt", "impact_model_coef": 0.5, "fee_bps": 2.0},
    {"slippage_model": "sqrt_impact", "slippage_model_coef": 0.05},
], ids=["fee_fast", "fee_full", "impact_linear", "impact_sqrt_fee", "sqrt_impact"])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_price_on_market_close_with_fill_price_costs_equal_to_python(costs, selector):
    # the close market fill takes the same cost stack as any fill: fee_bps (fast or full path), impact_model and
    # sqrt_impact size-price it with its shares against the previous completed bar's volume ([PY] _compute_fill_price)
    options = {"selector_mode": selector, "liquidate_on_end": True, "price_on_market": "close", **costs}
    book = lambda: _book(price_order=selector == "realtest")  # noqa: E731
    loop = _equal_on_rust(book(), _frame_543(), options)
    bare = {key: value for key, value in options.items() if key not in costs}
    assert _trades(loop) != _trades(_run(book(), _frame_543(), bare, "python"))


def _close_exit_book(entry_time=None):
    # every exit is due at the first close it sees: an always-true ThisClose ExitRule (A) and ThisClose stops already
    # through the price (B short, L long)
    return [AdvancedStrategy(name="A", side="long", entry_setup="C < C[1]", setup_score="-ROC(C, 3)",
                             exit_rule="BarsHeld >= 0", exit_time="this_close", qty_type="percent", quantity=0.2,
                             max_positions=2, entry_time=entry_time),
            AdvancedStrategy(name="B", side="short", entry_setup="C > C[1]", setup_score="ROC(C, 3)",
                             exit_rule="BarsHeld >= 6", exit_stop="C * 0.5", exit_stop_time="this_close",
                             qty_type="shares", quantity=50., max_positions=2, entry_time=entry_time),
            AdvancedStrategy(name="L", side="long", entry_setup="C > C[2]", setup_score="ROC(C, 2)",
                             exit_rule="BarsHeld >= 6", exit_stop="C * 2", exit_stop_time="this_close",
                             qty_type="shares", quantity=40., max_positions=2, entry_time=entry_time)]


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_price_on_market_close_entry_meets_close_time_exits_on_its_entry_bar(selector):
    # [PY] the close market fill comes before the bar's close-time exits (exit_time / exit_stop_time = 'this_close'):
    # each position exits at the close it entered (BarsHeld 0), under both selectors; an explicit ThisClose entry of
    # the RealTest selector instead waits for the next close (its deferred close batch fills after the close exits)
    options = {"selector_mode": selector, "liquidate_on_end": True, "price_on_market": "close"}
    def held(result):  # bars from entry to exit of every trade, per strategy, from the portfolio row
        rows = [row for row in _rows(result) if row.get("strategy_name") == "PORTFOLIO"] or _rows(result)
        return [(str(t["strategy"]), int(t["exit_date"]) - int(t["entry_date"])) for t in rows[0]["trades"]]

    trades = held(_equal_on_rust(_close_exit_book(), _frame_543(), options))
    assert {name for name, _ in trades} == {"A", "B", "L"}
    assert all(bars == 0 for _, bars in trades)
    if selector == "realtest":
        explicit = held(_equal_on_rust(_close_exit_book("this_close"), _frame_543(),
                                       {**options, "price_on_market": "open"}))
        assert explicit and sum(bars >= 1 for _, bars in explicit) > 0.9 * len(explicit)


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_price_on_market_close_beside_an_explicit_this_close_strategy(selector):
    # an explicit ThisClose strategy listed first competes for the cash with the close market entries. RealTest
    # selector: its close batch fills after the close exits, on Rust as on Python. Sequential selector: [PY]
    # _fill_order_candidates fills the NextOpen-class close market entry first; the core does not copy that order yet
    def book():
        return [AdvancedStrategy(name="E", side="long", entry_setup="C < C[1]", setup_score="-ROC(C, 3)",
                                 entry_time="this_close", exit_rule="BarsHeld >= 2", qty_type="percent",
                                 quantity=0.6, max_positions=2),
                *_book(price_order=selector == "realtest")]
    options = {"selector_mode": selector, "liquidate_on_end": True, "price_on_market": "close"}
    if selector == "sequential":
        with pytest.raises(RustFallbackRefused, match="beside a ThisClose or NextClose strategy under the sequential"):
            _run(book(), _frame_543(), options, "rust_only")
        return
    loop = _equal_on_rust(book(), _frame_543(), options)
    assert {t[0] for t in _trades(loop)} >= {"A", "B", "E"}
    assert _trades(loop) != _trades(_run(book(), _frame_543(), {**options, "price_on_market": "open"}, "python"))
