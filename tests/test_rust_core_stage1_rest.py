"""W4.4/W4.5 (stage 1 rest, stage 5 by census rank): rows lifted from Appendix C run on Rust equal to Python."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.rust_core_reference import python_carry_reference  # noqa: F401

from photontest import AdvancedStrategy
from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _parity(strategies, frame, capital=100_000.0, *, options=None):
    opts = {"timeframe": "1d", "selector_mode": "realtest", "fee_model": "commission", "liquidate_on_end": True,
            **(options or {})}
    reference = run_backtest(strategies, frame, capital, dict(opts))
    candidate = run_backtest(strategies, frame, capital, {**opts, "core": "rust"})
    rows = _rows(candidate)
    assert all(row.get("core_path") == "rust" for row in rows), [row.get("core_fallback") for row in rows]
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference, candidate


def _refused(strategies, frame, match, capital=100_000.0, *, options=None):
    from photontest.engine.rust.dispatch import RustFallbackRefused
    opts = {"timeframe": "1d", "selector_mode": "realtest", "fee_model": "commission", "liquidate_on_end": True,
            **(options or {}), "core": "rust_only"}
    with pytest.raises(RustFallbackRefused, match=match):
        run_backtest(strategies, frame, capital, opts)


_CLOSE_ENTRY_COSTS = "beside close entries under the sequential selector"


def _corpus(name):
    family, seed = name.rsplit(":", 1)
    strategies, frame, options, capital = getattr(corpus, family)(int(seed))[:4]
    return _parity(strategies, frame, capital, options=options)


def _frame(n=40, symbols=("A", "B"), seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    dates = pd.bdate_range("2024-01-02", periods=n)
    for j, sym in enumerate(symbols):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n))) * (1 + j)
        open_ = close * (1 + rng.normal(0, 0.003, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        parts.append(pd.DataFrame({"date": dates, "symbol": sym, "O": open_, "H": high, "L": low, "C": close,
                                   "V": 1e6}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _hourly(days=12, symbols=("A", "B"), seed=1):
    rng = np.random.default_rng(seed)
    parts = []
    dates = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    for j, sym in enumerate(symbols):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(dates)))) * (0.9 + 0.2 * j)
        open_ = close * (1 + rng.normal(0, 0.001, len(dates)))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, len(dates))))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, len(dates))))
        parts.append(pd.DataFrame({"date": dates, "symbol": sym, "O": open_, "H": high, "L": low, "C": close,
                                   "V": 1e6}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    return frame


def _trades(result):
    row = _rows(result)[0]
    return [(t["symbol"], t["entry_date"], t["exit_date"]) for t in row["trades"]]


# C12: block_same_bar_reentry=False (StockMonthlyMomentum) and entry_require_flat_prev_close=True


def test_same_bar_reentry_after_an_intrabar_stop():
    """An intrabar stop exit, then a same-bar entry of the cell (the re-entry pass): blocked by default."""
    strategy = AdvancedStrategy(name="r", side="long", entry_setup="1", exit_stop="FillPrice * 0.997",
                                exit_rule="BarsHeld >= 4", qty_type="percent", quantity=0.4, max_positions=2,
                                entry_time="this_close")
    counts = {}
    for block in (True, False):
        reference, _ = _parity(strategy, _frame(), options={"block_same_bar_reentry": block})
        counts[block] = len(_rows(reference)[0]["trades"])
    assert counts[False] > counts[True]


@pytest.mark.parametrize("flat", [True, False])
def test_entry_require_flat_prev_close(flat):
    strategy = AdvancedStrategy(name="f", side="long", entry_setup="1", exit_rule="BarsHeld >= 2",
                                qty_type="percent", quantity=0.4, max_positions=2)
    _parity(strategy, _frame(), options={"block_same_bar_reentry": False, "entry_require_flat_prev_close": flat})


# C16: QtyPrice: FillPrice with the sequential selector (StockHighBreakout, StockMeanReversion)


@pytest.mark.parametrize("entry", [{}, {"entry_limit": "C * 0.995"}])
@pytest.mark.parametrize("slip", [0.0, 25.0])
def test_fill_price_sizing_under_the_sequential_selector(entry, slip):
    strategy = AdvancedStrategy(name="fp", side="long", entry_setup="C > C[1]", setup_score="C / C[3]",
                                exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.3, max_positions=3,
                                qty_price="fill_price", **entry)
    _parity(strategy, _frame(60, ("A", "B", "C", "D")), options={
        "selector_mode": "sequential", "open_slip_bps": slip, "limit_slip_bps": slip, "entry_fee_rate": 1.0,
        "exit_fee_rate": 1.0, "entry_order_days": 2})


# C12: account_model='usdt_crypto_spot' (long-only, no leverage)


def test_usdt_crypto_spot_account_runs_long_books():
    frame = _frame(40, ("BTCUSDT", "ETHUSDT"))
    strategy = AdvancedStrategy(name="spot", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                qty_type="percent", quantity=0.45, max_positions=2)
    _parity(strategy, frame, options={
        "account_model": "usdt_crypto_spot", "asset_class": "crypto_spot",
        "instrument_metadata_by_symbol": {s: {"settlement_currency": "USDT"} for s in ("BTCUSDT", "ETHUSDT")}})


# C13: account exposure caps in dollars (exposure_mode='absolute', the Python default)


@pytest.mark.parametrize("caps", [{"max_gross_exposure": 45_000.0}, {"max_long_net_exposure": 30_000.0},
                                  {"max_net_exposure": 20_000.0}, {"min_net_exposure": -15_000.0},
                                  {"max_short_net_exposure": 25_000.0, "max_gross_exposure": 60_000.0}])
def test_dollar_account_exposure_caps(caps):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 3", qty_type="money", quantity=12_000.0, max_positions=4)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[2] / C",
                             exit_rule="BarsHeld >= 2", qty_type="money", quantity=9_000.0, max_positions=4)
    _parity([long, short], _frame(60, ("A", "B", "C", "D", "E")), options={
        "allow_opposite_same_sym": True, "exposure_mode": "absolute", **caps})


def test_dollar_caps_bind_where_weight_caps_would_not():
    long = AdvancedStrategy(name="L", side="long", entry_setup="1", exit_rule="BarsHeld >= 5",
                            qty_type="money", quantity=10_000.0, max_positions=5)
    dollars, _ = _parity(long, _frame(30, ("A", "B", "C", "D", "E")), options={"max_gross_exposure": 25_000.0})
    weights, _ = _parity(long, _frame(30, ("A", "B", "C", "D", "E")),
                         options={"max_gross_exposure": 0.5, "exposure_mode": "weight"})
    # 25,000 dollars hold two 10,000 positions, half the equity holds four
    assert len(_rows(dollars)[0]["trades"]) < len(_rows(weights)[0]["trades"])


# C26 / C30: a Slippage formula reading Cash, Equity (the strategy's live cash, the bar's equity base) and BarsHeld
# (0 on an entry, the exit's bars held on an exit)


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close"])
@pytest.mark.parametrize("stop", [None, "FillPrice * 0.99"])
def test_slippage_reads_bars_held_cash_and_equity(selector, entry_time, exit_time, stop):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                                exit_rule="BarsHeld >= 3", entry_time=entry_time, exit_time=exit_time, exit_stop=stop,
                                qty_type="percent", quantity=0.3, max_positions=3,
                                slippage="0.01 + 0.02 * BarsHeld + Equity * 1e-7 + Cash * 2e-7")
    frame, options = _frame(50, ("A", "B", "C", "D")), {"selector_mode": selector}
    if selector == "sequential" and stop and entry_time == "this_close":
        # KNOWN_BUGS Review-A-2: the intrabar exit's Cash read sees the bar's close entries
        _refused(strategy, frame, _CLOSE_ENTRY_COSTS, options=options)
    else:
        _parity(strategy, frame, options=options)


@pytest.mark.parametrize("options", [{"shared_cash": False}, {"entry_order_days": 2, "selector_mode": "sequential"}])
def test_slippage_cash_and_equity_with_separate_books(options):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.3, max_positions=3,
                         entry_limit="C * 0.997", slippage="Equity * 1e-6 + Cash * 2e-6")
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         qty_type="percent", quantity=0.2, max_positions=2, slippage="Cash * 1e-6 + 0.01 * BarsHeld")
    _parity([a, b], _frame(50, ("A", "B", "C", "D")), options=options)


def test_slippage_bars_held_on_a_daily_clock_keeps_a_refusal():
    from photontest.engine.rust.dispatch import RustFallbackRefused
    strategy = AdvancedStrategy(name="d", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                                qty_type="percent", quantity=0.3, max_positions=3, slippage="0.01 * BarsHeld",
                                decision_timeframe="1w")
    with pytest.raises((RustFallbackRefused, ValueError)):
        run_backtest(strategy, _frame(60), 100_000.0, {"timeframe": "1d", "core": "rust_only"})


def test_slippage_equity_with_strategy_equity_sizing_keeps_a_refusal():
    from photontest.engine.rust.dispatch import RustFallbackRefused
    strategy = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                                qty_type="percent", quantity=0.3, max_positions=3, slippage="Equity * 1e-6")
    with pytest.raises(RustFallbackRefused, match="Slippage formula reading Equity"):
        run_backtest(strategy, _frame(30), 100_000.0, {"timeframe": "1d", "use_combined_equity": False,
                                                        "core": "rust_only"})


# C12: account min_free_cash on the RealTest selector ([PY] warns and leaves the frozen-share path unchanged) and
# allow_exit_rule_on_entry_bar=False


@pytest.mark.parametrize("floor", [20_000.0, 95_000.0])
def test_account_min_free_cash_on_the_realtest_selector(floor):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                                exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.3, max_positions=3)
    reference, candidate = _parity(strategy, _frame(50, ("A", "B", "C", "D")), options={"min_free_cash": floor})
    handlers = lambda result: [w.get("handler") for w in _rows(result)[0].get("engine_warning_details") or []]
    assert "min_free_cash_eval" in handlers(reference) and handlers(candidate) == handlers(reference)


def test_account_min_free_cash_with_the_sequential_selector_runs():
    # row 17 (b): checked at each entry fill (tests/test_rust_rc_b2_sequential.py)
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                                qty_type="percent", quantity=0.3, max_positions=3)
    _parity(strategy, _frame(30), options={"selector_mode": "sequential", "min_free_cash": 50_000.0})


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close"])
@pytest.mark.parametrize("allow", [False, True])
def test_allow_exit_rule_on_entry_bar(entry_time, exit_time, allow):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                                exit_rule="C > O", entry_time=entry_time, exit_time=exit_time, qty_type="percent",
                                quantity=0.3, max_positions=3)
    _parity(strategy, _frame(50, ("A", "B", "C", "D")), options={"allow_exit_rule_on_entry_bar": allow})


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close"])
@pytest.mark.parametrize("formula", ["0.01 + 0.1 * NetExp + 0.05 * PosCount",
                                     "0.02 * GrossExp - 0.01 * ShortExp + 0.03 * LongExp"])
def test_slippage_reads_the_opening_book_and_positions(selector, exit_time, formula):
    long = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 3", exit_time=exit_time, exit_stop="FillPrice * 0.99",
                            qty_type="percent", quantity=0.3, max_positions=3, slippage=formula)
    short = AdvancedStrategy(name="t", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                             qty_type="percent", quantity=0.2, max_positions=2)
    _parity([long, short], _frame(50, ("A", "B", "C", "D")),
            options={"selector_mode": selector, "allow_opposite_same_sym": True})


# C19: the sequential selector with account exposure, dollar and symbol caps ([PY] kernel _fill_gate at each fill)

_SEQ_CAPS = [
    {"exposure_mode": "weight", "max_gross_exposure": 1.0, "max_symbol_exposure": 0.4},
    {"exposure_mode": "weight", "max_long_net_exposure": 0.6, "max_short_net_exposure": 0.3},
    {"exposure_mode": "weight", "max_net_exposure": 0.2, "min_net_exposure": -0.2},
    {"exposure_mode": "absolute", "max_gross_exposure": 40_000.0, "max_net_exposure": 15_000.0},
    {"max_invested": 30_000.0, "max_long_invested": 25_000.0, "max_short_invested": 12_000.0},
    {"max_symbol_exposure": 0.15},
]


@pytest.mark.parametrize("caps", _SEQ_CAPS)
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_sequential_selector_with_account_caps(caps, entry_time):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 3", entry_time=entry_time, qty_type="percent", quantity=0.12,
                            max_positions=5)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[2] / C",
                             exit_rule="BarsHeld >= 2", entry_time=entry_time, qty_type="money", quantity=9_000.0,
                             max_positions=4)
    _parity([long, short], _frame(60, ("A", "B", "C", "D", "E", "F")), options={
        "selector_mode": "sequential", "allow_opposite_same_sym": True, **caps})


@pytest.mark.parametrize("caps", _SEQ_CAPS[:1] + _SEQ_CAPS[3:4])
def test_sequential_caps_with_price_orders_and_order_price(caps):
    """A limit entry resting past its bar, and QtyPrice: OrderPrice (the caps read the order price)."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C / C[2]", entry_limit="C * 0.998",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.25, max_positions=4,
                         qty_price="OrderPrice")
    b = AdvancedStrategy(name="b", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         qty_type="percent", quantity=0.2, max_positions=3)
    _parity([a, b], _frame(60, ("A", "B", "C", "D", "E")), options={
        "selector_mode": "sequential", "entry_order_days": 2, **caps})


def test_sequential_caps_bind():
    strategy = AdvancedStrategy(name="L", side="long", entry_setup="1", exit_rule="BarsHeld >= 5",
                                qty_type="percent", quantity=0.3, max_positions=5)
    frame = _frame(30, ("A", "B", "C", "D", "E"))
    free, _ = _parity(strategy, frame, options={"selector_mode": "sequential"})
    capped, _ = _parity(strategy, frame, options={"selector_mode": "sequential", "exposure_mode": "weight",
                                                  "max_gross_exposure": 0.65})
    assert len(_rows(capped)[0]["trades"]) < len(_rows(free)[0]["trades"])


@pytest.mark.parametrize("options, match", [
    ({"stats_groups": [{"name": "g", "strategies": ["L"], "max_positions": 1}]},
     "sequential selector with StatsGroup caps other than MaxSameSym and MaxSameCat"),
])
def test_sequential_selector_keeps_named_refusals(options, match):
    from photontest.engine.rust.dispatch import RustFallbackRefused
    strategy = AdvancedStrategy(name="L", side="long", entry_setup="1", exit_rule="BarsHeld >= 2",
                                qty_type="percent", quantity=0.3, max_positions=3)
    with pytest.raises(RustFallbackRefused, match=match):
        run_backtest(strategy, _frame(), 100_000.0, {"timeframe": "1d", "selector_mode": "sequential",
                                                     "core": "rust_only", **options})


# C26: EntrySkip reading Equity and AccountEquity (StarterBook's stock sleeve gate)


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("skip", ["0.10 * Equity > 0.30 * AccountEquity", "AccountEquity < 99500",
                                  "Equity < 49800 or AccountEquity > 100300"])
def test_entry_skip_reads_equity_and_account_equity(selector, skip):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.2, max_positions=3,
                         allocation=0.5, allocation_basis="combined", allocation_scale=0.5)
    b = AdvancedStrategy(name="b", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         qty_type="percent", quantity=0.2, max_positions=3, entry_skip=skip,
                         allocation=0.5, allocation_basis="combined", allocation_scale=0.5)
    reference, _ = _parity([a, b], _frame(60, ("A", "B", "C", "D")), options={"selector_mode": selector,
                                                                             "use_combined_equity": True})
    if "<" in skip:  # the gate binds on some bars only (b takes 71 entries unskipped)
        assert 0 < len(_rows(reference)[1]["trades"]) < 71


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_entry_skip_reads_account_equity_with_separate_cash(entry_time):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                         entry_time=entry_time, qty_type="percent", quantity=0.3, max_positions=3, allocation=0.5)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         entry_time=entry_time, qty_type="percent", quantity=0.3, max_positions=3, allocation=0.5,
                         entry_skip="AccountEquity < 99700 or Equity < 49600")
    _parity([a, b], _frame(60, ("A", "B", "C")), options={"shared_cash": False, "allow_opposite_same_sym": True})


# Quantity reading AccountEquity ([PY] driver._account_equity_value) and S.M2M (the strategy snapshot's
# mark-to-market, driver_runtime.compute_strategy_runtime_snapshot) at the formula bar


@pytest.mark.parametrize("shared_cash", [True, False])
@pytest.mark.parametrize("quantity", ["AccountEquity * 0.1 / C", "(OwnEquity - S.M2M) * 0.2 / C"])
def test_quantity_reads_account_equity_and_strategy_m2m(shared_cash, quantity):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.2, max_positions=3, allocation=0.5)
    b = AdvancedStrategy(name="b", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         qty_type="shares", quantity_expr=quantity, max_positions=3, allocation=0.5)
    reference, _ = _parity([a, b], _frame(60, ("A", "B", "C", "D")),
                           options={"selector_mode": "realtest", "shared_cash": shared_cash})
    assert _rows(reference)[1]["trades"]


@pytest.mark.parametrize("qty_price,match", [("order_price", "with the sequential selector"),
                                              ("fill_price", "with the sequential selector|QtyPrice: FillPrice")])
@pytest.mark.parametrize("quantity", ["(100000 + S.M2M) * 0.1 / C", "OwnEquity * 0.1 / C",
                                      "AccountEquity * 0.1 / C"])
def test_sequential_quantity_reading_the_strategy_marks_keeps_a_named_refusal(quantity, qty_price, match):
    """[PY] sizes each sequential order at its fill (_fill_one_entry), so a second entry of the bar sees the first
    fill's cash and marks (6/74 and 10/74 trade events matched when the core sized them at allocation); QtyPrice:
    FillPrice with these reads stays refused too."""
    b = AdvancedStrategy(name="b", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         entry_time="next_open", qty_type="shares", quantity_expr=quantity, qty_price=qty_price,
                         max_positions=3)
    _refused([b], _frame(60, ("A", "B", "C", "D")), match, options={"selector_mode": "sequential"})


@pytest.mark.parametrize("entry_time", ["this_close", "next_close"])
@pytest.mark.parametrize("quantity", ["AccountEquity * 0.1 / C", "(OwnEquity - S.M2M) * 0.2 / C"])
def test_close_entry_quantity_reads_account_equity_and_strategy_m2m(quantity, entry_time):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                         entry_time=entry_time, qty_type="percent", quantity=0.2, max_positions=3, allocation=0.5)
    b = AdvancedStrategy(name="b", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         entry_time=entry_time, qty_type="shares", quantity_expr=quantity, max_positions=3,
                         allocation=0.5)
    reference, _ = _parity([a, b], _frame(60, ("A", "B", "C", "D")), options={"selector_mode": "realtest"})
    assert _rows(reference)[1]["trades"]


def test_quantity_account_and_m2m_reads_keep_named_refusals():
    frame = _bars(_held_a_and_b(120))
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 2 and C[1] > 60", exit_rule="BarsHeld >= 10",
                         qty_type="shares", quantity=5, max_positions=1)
    for quantity in ("AccountEquity / 1000", "1 + S.M2M / 100"):
        # same-bar open: [PY] marks the book at this bar's close, after the open the entry fills at (look-ahead)
        b = AdvancedStrategy(name="b", side="long", entry_setup="BarNum == 3 and C[1] < 60", exit_rule="BarsHeld >= 1",
                             qty_type="shares", quantity_expr=quantity, max_positions=1)
        _refused([a, b], frame, "same-bar open", 1000.0, options={"use_prev_bar_for_entries": False})
        target = AdvancedStrategy(name="t", side="long", position_mode="target", entry_setup="", exit_rule="",
                                  quantity_expr=quantity, qty_type="shares")
        _refused([target], frame, "target mode", 1000.0)


# C17: close- and open-qualified ExitStop / ExitLimit ([PY] kernel _close_exits / _open_exits)

_LEVEL_TIMES = [None, "this_close", "next_close", "next_open"]


@pytest.mark.parametrize("stop_time", _LEVEL_TIMES)
@pytest.mark.parametrize("limit_time", [None, "this_close", "next_close", "next_open"])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close", "next_close"])
def test_close_and_open_qualified_levels(stop_time, limit_time, exit_time):
    if stop_time is None and limit_time is None:
        pytest.skip("intraday levels: covered elsewhere")
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 6", exit_stop="FillPrice * 0.99", exit_limit="FillPrice * 1.012",
                            exit_stop_time=stop_time, exit_limit_time=limit_time, exit_time=exit_time,
                            qty_type="percent", quantity=0.2, max_positions=3)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 4",
                             exit_stop="Highest(H, 3)", exit_limit="L[BarsHeld] * 0.99", entry_time="this_close",
                             exit_stop_time=stop_time, exit_limit_time=limit_time, exit_time=exit_time,
                             qty_type="percent", quantity=0.15, max_positions=2)
    reference, _ = _parity([long, short], _frame(80, ("A", "B", "C", "D")),
                           options={"allow_opposite_same_sym": True, "slippage_bps": 3.0, "stop_slip_bps": 7.0})
    exits = {t.get("exit_reason") or t.get("exit_kind") for row in _rows(reference) for t in row["trades"]}
    assert exits


@pytest.mark.parametrize("stop_time", ["this_close", "next_close", "next_open"])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_qualified_stops_with_exit_qty_slippage_and_commission(stop_time, selector):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                                exit_rule="BarsHeld >= 5", exit_stop="FillPrice * (0.995 - 0.001 * BarsHeld)",
                                exit_stop_qty="0.5", exit_stop_time=stop_time, qty_type="percent", quantity=0.25,
                                max_positions=3, slippage="0.01 + 0.01 * IsExit", commission="0.5 + 0.01 * BarsHeld",
                                stop_slip="0.02")
    _parity(strategy, _frame(70, ("A", "B", "C")), options={"selector_mode": selector})


def test_qualified_stops_keep_a_named_refusal_on_a_strategy_clock():
    from photontest.engine.rust.dispatch import RustFallbackRefused
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                                exit_stop="FillPrice * 0.99", exit_stop_time="next_close", decision_timeframe="1d",
                                qty_type="percent", quantity=0.3, max_positions=2)
    with pytest.raises(RustFallbackRefused, match="close- or open-qualified ExitStop"):
        run_backtest(strategy, _hourly(), 100_000.0, {"timeframe": "1h", "bar_label": "end", "core": "rust_only"})


# C26: a Commission formula reading Equity (the account cash at the fill)


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("stop_time", [None, "this_close", "next_open"])
def test_commission_reads_equity(selector, stop_time):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 4", exit_stop="FillPrice * 0.99", exit_stop_time=stop_time,
                            qty_type="percent", quantity=0.25, max_positions=3, commission="1 + Equity * 1e-5")
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3",
                             entry_time="this_close", qty_type="percent", quantity=0.2, max_positions=2,
                             commission="0.5 + Equity * 2e-5 * IsExit")
    frame, options = _frame(60, ("A", "B", "C", "D")), {"selector_mode": selector, "allow_opposite_same_sym": True}
    if selector == "sequential" and stop_time is None:
        _refused([long, short], frame, _CLOSE_ENTRY_COSTS, options=options)  # KNOWN_BUGS Review-A-2
    else:
        _parity([long, short], frame, options=options)


def test_commission_reads_equity_with_separate_cash():
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                         qty_type="percent", quantity=0.3, max_positions=3, allocation=0.5,
                         commission="Equity * 1e-5")
    b = AdvancedStrategy(name="b", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         qty_type="percent", quantity=0.3, max_positions=3, allocation=0.5,
                         commission="Equity * 1e-5")
    _parity([a, b], _frame(50, ("A", "B", "C")), options={"shared_cash": False})


# C26: an intraday ExitStop / ExitLimit reading NetExp and its parts (the book at the end of the open phase)


@pytest.mark.parametrize("read", ["NetExp", "GrossExp", "LongExp", "ShortExp", "S.NetExp"])
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_intraday_levels_read_the_opening_book(read, entry_time, selector):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 6", exit_stop=f"FillPrice * (1 - 0.01 * (1 + {read}))",
                            exit_limit=f"FillPrice * (1.01 + 0.01 * {read})", entry_time=entry_time,
                            qty_type="percent", quantity=0.25, max_positions=3)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 4",
                             exit_stop=f"FillPrice * (1 + 0.012 * (1 + {read}))", entry_limit="C * 1.002",
                             qty_type="percent", quantity=0.2, max_positions=2)
    _parity([long, short], _frame(70, ("A", "B", "C", "D")), options={
        "selector_mode": selector, "allow_opposite_same_sym": True})


# A strategy clock or a Session: tests/test_rust_parity_p3_exit_levels.py (543 row 33).


# C8: a PriceRound formula on a strategy clock reading the bar's own H/L/C/V (the step of the previous observed bar)


@pytest.mark.parametrize("price_round", ["0.01 + 0.49 * (C > 100)", "0.05 + 0 * C[3]", "Max(0.01, (H - L) / 20)"])
@pytest.mark.parametrize("clock", ["1d", "4h"])
def test_price_round_on_a_strategy_clock_reads_the_previous_observed_bar(price_round, clock):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                         entry_limit="C * 0.999", exit_rule="BarsHeld >= 3", exit_stop="FillPrice * 0.99",
                         decision_timeframe=clock, price_round=price_round, qty_type="percent", quantity=0.3,
                         max_positions=2)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 4",
                         exit_limit="FillPrice * 0.995", price_round=price_round, qty_type="percent",
                         quantity=0.2, max_positions=2)
    _parity([a, b], _hourly(15, ("A", "B", "C")), options={"timeframe": "1h", "bar_label": "end",
                                                           "allow_opposite_same_sym": True})


@pytest.mark.parametrize("read", ["NetExp", "GrossExp", "ShortExp"])
@pytest.mark.parametrize("stop_time", ["this_close", "next_close", "next_open"])
def test_qualified_levels_reading_the_book_keep_a_refusal(read, stop_time):
    """[PY]'s qualified-phase LongExp values a position at its entry value; the core would mark it at the close or open
    (W4.5 fix check): the refusal stays."""
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 6", exit_stop=f"FillPrice * (1 - 0.01 * (1 + {read}))",
                            exit_stop_time=stop_time, exit_limit=f"FillPrice * (1.01 + 0.01 * {read})",
                            exit_limit_time=stop_time, qty_type="percent", quantity=0.25, max_positions=3)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 4",
                             exit_stop=f"FillPrice * (1 + 0.012 * (1 + {read}))", qty_type="percent", quantity=0.2,
                             max_positions=2)
    _refused([long, short], _frame(70, ("A", "B", "C", "D")), "not supported there yet",
             options={"allow_opposite_same_sym": True})


# Batch A review fixes (Codex review of ee2968987..0b01bd23a). Where Python is unsound the Rust run is pinned to the
# sound value and Python's to its own (KNOWN_BUGS Review-A-1 .. Review-A-4).


def _bars(rows_by_symbol, timeframe="1d"):
    """{symbol: [(O, H, L, C) or None for a missing row, ...]} on business days from 2024-01-02."""
    n = max(len(rows) for rows in rows_by_symbol.values())
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = [{"date": dates[i], "symbol": sym, "O": r[0], "H": r[1], "L": r[2], "C": r[3], "V": 1e6}
             for sym, rows in rows_by_symbol.items() for i, r in enumerate(rows) if r is not None]
    frame = pd.DataFrame(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = timeframe
    return frame


def _both(strategies, frame, capital, options):
    opts = {"timeframe": "1d", "fee_model": "commission", "liquidate_on_end": True, **options}
    reference = run_backtest(strategies, frame, capital, dict(opts))
    candidate = run_backtest(strategies, frame, capital, {**opts, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    return _rows(reference), _rows(candidate)


def _held_a_and_b(close_a):
    """a holds 5 A bought at 100 (cash 500); b's EntrySkip reads AccountEquity on the row where A closes at close_a."""
    return {"A": [(100, 100, 100, 100), (100, 100, 100, 100), (100, 121, 99, close_a)] + [(close_a,) * 4] * 3,
            "B": [(50, 50, 50, 50)] * 6}


@pytest.mark.parametrize("close_a", [100, 120])
def test_same_bar_open_entry_skip_marks_the_account_at_the_previous_close(close_a):
    """Review-A-1: a same-bar open entry decides at the open; Rust marks the held 5 A at the previous close (500 + 500),
    [PY] at this bar's close (500 + 600 when A closes at 120: look-ahead)."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 2 and C[1] > 60", exit_rule="BarsHeld >= 10",
                         qty_type="shares", quantity=5, max_positions=1)
    b = AdvancedStrategy(name="b", side="long", entry_setup="BarNum == 3 and C[1] < 60", exit_rule="BarsHeld >= 1",
                         qty_type="shares", quantity=1, max_positions=1, entry_skip="AccountEquity > 1050")
    reference, candidate = _both([a, b], _bars(_held_a_and_b(close_a)), 1000.0,
                                 {"use_prev_bar_for_entries": False, "selector_mode": "realtest"})
    assert len(candidate[1]["trades"]) == 1
    assert len(reference[1]["trades"]) == (1 if close_a == 100 else 0)


def test_entry_skip_account_equity_carries_a_gap_mark():
    """A held position's wholly missing row is valued at its carried close ([PY] kernel _scope_mark): 500 + 5 x 120."""
    rows = _held_a_and_b(120)
    rows["A"][3] = None
    rows["A"].append((120,) * 4)
    rows["B"].append((50,) * 4)
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1 and C > 60", exit_rule="BarsHeld >= 10",
                         qty_type="shares", quantity=5, max_positions=1)
    b = AdvancedStrategy(name="b", side="long", entry_setup="BarNum == 4 and C < 60", exit_rule="BarsHeld >= 1",
                         qty_type="shares", quantity=1, max_positions=1, entry_skip="AccountEquity > 1050")
    reference, _ = _parity([a, b], _bars(rows), 1000.0)
    assert not _rows(reference)[1]["trades"]


@pytest.mark.parametrize("cost", ["slippage", "commission"])
def test_sequential_intrabar_exit_costs_beside_close_entries_are_refused(cost):
    """Review-A-2: A stops at 95 intrabar while the sequential main pass already booked B's ThisClose buy (10 x 50);
    [PY]'s exit cost reads the cash after that buy (400). Rust refuses the combination; B alone on the next open, or no
    account read in the cost, runs."""
    frame = _bars({"A": [(100, 100, 100, 100)] * 3 + [(100, 100, 90, 92)] + [(92,) * 4] * 2,
                   "B": [(50, 50, 50, 50)] * 6})
    formula = {"slippage": "IsExit * Cash * 0.001"} if cost == "slippage" else {"commission": "Equity * 0.001 * IsExit"}
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1 and C > 60", exit_rule="BarsHeld >= 10",
                         exit_stop="95", qty_type="shares", quantity=1, max_positions=1, **formula)
    b = AdvancedStrategy(name="b", side="long", entry_setup="BarNum == 4 and C < 60", exit_rule="BarsHeld >= 1",
                         entry_time="this_close", qty_type="shares", quantity=10, max_positions=1)
    reference = _rows(run_backtest([a, b], frame, 1000.0, {"timeframe": "1d", "fee_model": "commission",
                                                          "liquidate_on_end": True, "selector_mode": "sequential"}))
    assert reference[0]["trades"][0]["pnl"] == pytest.approx({"slippage": -5.4, "commission": -5.495}[cost])
    _refused([a, b], frame, _CLOSE_ENTRY_COSTS, 1000.0, options={"selector_mode": "sequential"})
    b_open = AdvancedStrategy(name="b", side="long", entry_setup="BarNum == 4 and C < 60", exit_rule="BarsHeld >= 1",
                              qty_type="shares", quantity=10, max_positions=1)
    _both([a, b_open], frame, 1000.0, {"selector_mode": "sequential"})


@pytest.mark.parametrize("cap", [100.0, 120.0])
def test_sequential_fill_gate_drops_an_exited_position(cap):
    """Review-A-3: 80 long A and 80 short B; B stops intrabar, then c's 30 long B fills in the re-entry pass. The live
    net is 80 + 30 = 110: Rust refuses it under a 100 net cap; [PY] still offsets the exited short (net 30)."""
    frame = _bars({"A": [(10, 10, 10, 10)] * 6,
                   "B": [(20, 20, 20, 20)] * 3 + [(20, 23, 20, 20)] + [(20, 20, 20, 20)] * 2})
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1 and C < 15", exit_rule="BarsHeld >= 20",
                         qty_type="shares", quantity=8, max_positions=1)
    b = AdvancedStrategy(name="b", side="short", entry_setup="BarNum == 1 and C > 15", exit_rule="BarsHeld >= 20",
                         exit_stop="22", qty_type="shares", quantity=4, max_positions=1)
    c = AdvancedStrategy(name="c", side="long", entry_setup="BarNum == 4 and C > 15", exit_rule="BarsHeld >= 1",
                         entry_time="this_close", qty_type="shares", quantity=1.5, max_positions=1)
    reference, candidate = _both([a, b, c], frame, 1000.0, {"selector_mode": "sequential", "max_net_exposure": cap})
    assert len(reference[2]["trades"]) == 1
    assert len(candidate[2]["trades"]) == (0 if cap == 100.0 else 1)


@pytest.mark.parametrize("gap_open", [100, 200])
def test_fill_priced_sequential_order_sizes_at_the_fill(gap_open):
    """A 150 money order with QtyRound 1 is 0 shares at the 200 signal close: under QtyPrice: FillPrice the sequential
    selector sizes it again at the fill, 1 share at a 100 open ([PY] _fill_scheduled_py), none at 200."""
    frame = _bars({"A": [(200, 200, 200, 200)] * 2 + [(gap_open,) * 4] * 3})
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 1", qty_type="money",
                         quantity=150, qty_round=1, qty_price="fill_price", max_positions=1)
    reference, _ = _parity(a, frame, 1000.0, options={"selector_mode": "sequential", "include_refused_entries": True})
    assert len(_rows(reference)[0]["trades"]) == (1 if gap_open == 100 else 0)


def test_next_close_level_needs_a_previous_row():
    """[PY] _close_exits: a NextClose level reads the grid's previous row; on the first row there is none."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1", exit_rule="BarsHeld >= 3",
                         exit_limit="105", exit_limit_time="next_close", qty_type="shares", quantity=1, max_positions=1)
    reference, _ = _parity(a, _bars({"A": [(100, 111, 99, 110)] + [(110, 111, 109, 110)] * 3}), 1000.0,
                           options={"use_prev_bar_for_entries": False})
    assert [t["exit_date"] for t in _rows(reference)[0]["trades"]] == [1]


def test_spot_account_never_buys_on_credit():
    """Review-A-4: a spot account (no leverage) spends at most its cash, allow_negative_free_cash or not: Rust buys 10
    of the 15 asked, as Python does without the option; [PY] with it buys 15 on credit."""
    frame = _bars({"BTCUSDT": [(100, 100, 100, 100)] * 5})
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 2", qty_type="money",
                         quantity=1500, max_positions=1)
    spot = {"selector_mode": "realtest", "account_model": "usdt_crypto_spot", "asset_class": "crypto_spot",
            "instrument_metadata_by_symbol": {"BTCUSDT": {"settlement_currency": "USDT"}}}
    reference, candidate = _both([a], frame, 1000.0, {**spot, "allow_negative_free_cash": True})
    assert [t["shares"] for t in reference[0]["trades"]] == [15.0]
    assert [t["shares"] for t in candidate[0]["trades"]] == [10.0]
    opts = {"timeframe": "1d", "fee_model": "commission", "liquidate_on_end": True, **spot}
    report = compare_results(run_backtest([a], frame, 1000.0, dict(opts)), candidate, kind="case")
    assert report.passed, report.text()


def test_spot_capital_sizing_buys_within_cash():
    """Review-A-4, fix check #9: capital sizing on a spot account. fixed_sizing_capital=2000 gives 2,000 of buying power
    against 1,000 cash; the 1,500 order at 100 buys 10 (the cash), not 15 ([PY] buys 15 on credit)."""
    frame = _bars({"BTCUSDT": [(100, 100, 100, 100)] * 5})
    a = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 2", qty_type="money",
                         quantity=1500, max_positions=1)
    spot = {"selector_mode": "realtest", "account_model": "usdt_crypto_spot", "asset_class": "crypto_spot",
            "instrument_metadata_by_symbol": {"BTCUSDT": {"settlement_currency": "USDT"}}, "fixed_sizing_capital": 2000.0}
    reference, candidate = _both([a], frame, 1000.0, spot)
    assert [t["shares"] for t in candidate[0]["trades"]] == [10.0]
    assert [t["shares"] for t in reference[0]["trades"]] == [15.0]


def test_cost_reads_keep_named_refusals():
    from photontest.engine.rust.dispatch import RustFallbackRefused
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", entry_limit="C * 0.999", exit_rule="BarsHeld >= 6",
                         slippage="0.01 + 0.05 * BarsHeld", qty_type="percent", quantity=0.3, max_positions=2)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                         decision_timeframe="4h", qty_type="percent", quantity=0.2, max_positions=2)
    with pytest.raises(RustFallbackRefused, match="reading BarsHeld in a book with a strategy clock"):
        run_backtest([a, b], _hourly(), 100_000.0, {"timeframe": "1h", "bar_label": "end", "core": "rust_only",
                                                   "allow_opposite_same_sym": True})
    c = AdvancedStrategy(name="c", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="percent",
                         quantity=0.2, max_positions=3)
    t = AdvancedStrategy(name="t", side="long", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", qty_type="percent",
                         quantity=0.5, max_positions=2, is_tracker=True, allocation=0.1, slippage="Equity * 0.00001")
    with pytest.raises(RustFallbackRefused, match="a tracker's Slippage formula reading Equity"):
        run_backtest([c, t], _frame(), 100_000.0, {"timeframe": "1d", "core": "rust_only", "use_combined_equity": True})


def test_qualified_levels_and_book_levels_keep_probe_refusals():
    """Corpus probe 2026-11-27: a form that differs from [PY] keeps a named refusal until its cause is found (the
    EntryScore one is lifted in batch B: tests/test_rust_core_batch_b.py)."""
    from photontest.engine.rust.dispatch import RustFallbackRefused
    spill = AdvancedStrategy(name="g", side="short", entry_setup="C >= Highest(C, 6)", exit_rule="BarsHeld >= 3",
                             exit_stop="FillPrice * (1 + 0.03 * (1 + GrossExp))", qty_type="shares", quantity=10,
                             max_positions=1)
    with pytest.raises(RustFallbackRefused, match="with volume spill"):
        run_backtest(spill, _frame(), 100_000.0, {"timeframe": "1d", "core": "rust_only",
                                                  "max_volume_participation": 0.005, "volume_overflow": "spill"})
