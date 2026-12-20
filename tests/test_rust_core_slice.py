"""Rust core phase 2 slice vs the Python engine: strict case comparison on seeded synthetic hourly panels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.rust_core_reference import python_carry_reference  # noqa: F401
from tests.rust_core_reference import daily_last_row_bars_held

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

OPTIONS = {"timeframe": "1h", "selector_mode": "realtest", "allocator_mode": "realtest", "rt_selection_mode": "turns",
           "shared_cash": True, "use_combined_equity": True, "realtest_cost_semantics": True,
           "fee_model": "commission", "liquidate_on_end": True, "allow_negative_free_cash": True,
           "qty_round_step": 0.0, "rt_source_lifecycle": True}


def _frame(seed: int, n_sym: int = 6, bars: int = 240, gaps: float = 0.0, day_edges: bool = False) -> pd.DataFrame:
    # day_edges keeps each day's first and last hour in the random gaps: a Daily clock over hourly bars then has
    # the shapes both cores agree on (Rust's rules for a day without its last hour or its first bars are
    # Rust-only, KNOWN_BUGS Daily-Intraday-1, tested in test_daily_last_hour_fill.py)
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=bars, freq="h")
    parts = []
    for k in range(n_sym):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, bars)))
        o = c * np.exp(rng.normal(0, 0.003, bars))
        h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.004, bars)))
        lo = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.004, bars)))
        v = rng.uniform(100, 1000, bars)
        keep = rng.random(bars) >= gaps
        if day_edges:
            keep |= np.isin(idx.hour, (0, 23))
        keep[: 5 + 7 * k] = k % 3 != 2  # some symbols start late
        parts.append(pd.DataFrame({"date": idx[keep], "symbol": f"S{k}", "O": o[keep], "H": h[keep], "L": lo[keep],
                                   "C": c[keep], "V": v[keep]}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    return frame


def _daily_clock(strategies) -> bool:
    return any(getattr(s, "decision_timeframe", None) == "1d" for s in strategies)


def _strategy(name: str, side: str, **over) -> AdvancedStrategy:
    fields = dict(
        entry_setup="C < C[1] * 0.995 and V > 0" if side == "long" else "C > C[1] * 1.005 and V > 0",
        entry_limit="C - 0.004 * C" if side == "long" else "C + 0.004 * C",
        exit_rule="bars_held >= 3 or V <= 0", exit_time="next_open",
        commission="(0.00125 + 0.002) * FillValue", qty_type="percent", quantity=0.1, max_positions=3,
        max_per_turn=1, setup_score="C[1] / C", qty_round=0.0, price_round=0.0, qty_price="order_price",
    )
    fields.update(over)
    return AdvancedStrategy(name=name, side=side, **fields)


CASES = {
    "market_next_open": lambda: [_strategy("A", "long", entry_limit=None, entry_time="next_open"),
                                 _strategy("B", "short", entry_limit=None, entry_time="next_open")],
    "long": lambda: [_strategy("L", "long")],
    "short": lambda: [_strategy("S", "short")],
    "two_turns": lambda: [_strategy("A", "long", max_per_turn=2), _strategy("B", "short", quantity=0.05,
                                                                              max_positions=2)],
    "allocation_basis_default_price": lambda: [
        _strategy("A", "long", allocation=0.4, qty_price=None, slippage="0.001 * FillPrice"),
        _strategy("B", "short", allocation=0.6, qty_price=None, slippage="0.001 * FillPrice")],
    "allocation_basis_default_price_mixed": lambda: [
        _strategy("D", "long", allocation=0.4, qty_price=None, slippage="0.001 * FillPrice",
                  decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 0.985",
                  exit_rule="BarsHeld >= 2", max_per_turn=99),
        _strategy("H", "short", allocation=0.6, qty_price=None, slippage="0.001 * FillPrice")],
    "atr_ma": lambda: [_strategy("M", "long", entry_setup="C < MA(C, 10) and ATR(5) > 0",
                                 entry_limit="C - 0.5 * ATR(5)", exit_rule="C > MA(C, 10) or bars_held >= 5")],
    "stops": lambda: [_strategy("T", "long", exit_stop="fill_price * 0.985", exit_limit="fill_price * 1.006",
                                exit_rule="bars_held >= 6"),
                      _strategy("U", "short", exit_stop="fill_price * 1.01", exit_limit="fill_price * 0.995",
                                exit_rule="bars_held >= 6")],
    "stops_explicit_intraday": lambda: [
        _strategy("T", "long", exit_stop="fill_price * 0.985", exit_limit="fill_price * 1.006",
                  exit_limit_time="intraday", exit_rule="bars_held >= 6"),
        _strategy("U", "short", exit_stop="fill_price * 1.01", exit_limit="fill_price * 0.995",
                  exit_stop_time="intraday", exit_rule="bars_held >= 6")],
    "dynamic_offset_stops": lambda: [
        _strategy("A", "long", exit_stop="C[BarsHeld] - 0.5 * ATR(3)[BarsHeld]",
                  exit_rule="BarsHeld >= 6"),
        _strategy("B", "short", entry_limit=None, entry_stop="C * 0.996",
                  exit_stop="C[BarsHeld] + 0.5 * ATR(3)[BarsHeld]", exit_rule="BarsHeld >= 6")],
    "slip_round": lambda: [_strategy("R", "long", slippage="0.0025 * fill_price - if(is_exit, 0.0025 * fill_price, 0)",
                                     price_round="0.01", exit_limit="fill_price * 1.004")],
    "skip": lambda: [_strategy("A", "long"),
                     _strategy("B", "long", entry_setup="C < C[1] * 0.997 and V > 0",
                               entry_skip="Extern(@A, Shares) > 0", max_positions=4)],
    "entryscore_skip": lambda: [
        _strategy("A", "long", entry_setup="C > 0", setup_score="1", entry_limit=None,
                  entry_time="next_open", entry_score="-C", max_per_turn=99, max_positions=6),
        _strategy("B", "long", entry_setup="C > 0", setup_score="1", entry_limit=None,
                  entry_time="next_open", entry_skip="Extern(@A, Shares) > 0", max_per_turn=99, max_positions=6),
        _strategy("C", "long", entry_setup="C > 0", setup_score="1", entry_limit=None,
                  entry_time="next_open", entry_score="if(C >= C[1], C, NaN)", max_per_turn=99, max_positions=6)],
    "entryscore_thisclose": lambda: [
        _strategy("A", "long", entry_setup="C > 0", setup_score="1", entry_limit=None,
                  entry_time="this_close", max_per_turn=99, max_positions=6),
        _strategy("B", "long", entry_setup="C > 0", setup_score="1", entry_limit=None,
                  entry_time="this_close", entry_score="#Rank(C)", entry_skip="Extern(@A, Shares) > 0",
                  max_per_turn=99, max_positions=6)],
    "daily": lambda: [_strategy("D", "long", decision_timeframe="1d", entry_setup="C < C[1] and V > 0",
                                entry_limit="C - 0.01 * C", exit_rule="C > C[1] or bars_held == 2",
                                exit_limit="fill_price * 1.03", exit_stop="fill_price * 0.97", max_positions=3,
                                max_per_turn=99),
                      _strategy("H", "long")],
    "stop_entries": lambda: [_strategy("A", "long", entry_limit=None, entry_stop="C * 1.004",
                                       price_round="0.25", max_per_turn=2),
                             _strategy("B", "short", entry_limit=None, entry_stop="C * 0.996",
                                       price_round="0.25", max_per_turn=2)],
    "daily_stop_entries": lambda: [_strategy("D", "short", decision_timeframe="1d", entry_limit=None,
                                             entry_setup="C > 0", entry_stop="C * 0.985",
                                             exit_rule="BarsHeld >= 2", max_per_turn=99),
                                   _strategy("H", "long", entry_limit=None, entry_stop="C * 1.004")],
    "group_book": lambda: [_strategy("A", "long", entry_setup="C > 0", max_per_turn=2),
                           _strategy("B", "long", entry_setup="C > 0", max_per_turn=2),
                           _strategy("C", "short", entry_setup="C > 0", max_per_turn=2)],
    "symbol_reservations": lambda: [
        _strategy("D", "long", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 0.5",
                  quantity=0.1, max_per_turn=99),
        _strategy("H", "long", quantity=0.025)],
    "group_entries_daily": lambda: [_strategy("H", "long", entry_setup="C > 0", max_per_turn=3),
                                    _strategy("D", "short", decision_timeframe="1d", entry_setup="C > 0",
                                              entry_limit="C * 1.015", exit_rule="BarsHeld >= 2",
                                              max_per_turn=99),
                                    _strategy("E", "long", decision_timeframe="1d", entry_setup="C > 0",
                                              entry_limit="C * 0.985", exit_rule="BarsHeld >= 2",
                                              max_per_turn=99)],
    "setupskip_netexp": lambda: [_strategy("A", "long", entry_setup="C > 0", quantity=0.2,
                                           max_per_turn=3, setup_skip="NetExp > 0.45"),
                                 _strategy("B", "short", entry_setup="C > 0", quantity=0.2,
                                           max_per_turn=3, setup_skip="NetExp < -0.25")],
    "setupskip_own_order_fraction": lambda: [
        _strategy("A", "long", entry_setup="C > 0", setup_score="1", quantity=0.1,
                  max_positions=6, max_per_turn=99, exit_rule="BarsHeld >= 6",
                  setup_skip="OrderSum(Side * FillFraction) > 0.2"),
        _strategy("D", "long", decision_timeframe="1d", entry_setup="C > 0", setup_score="1",
                  entry_limit="C * 0.5", quantity=0.1, max_positions=6, max_per_turn=99,
                  exit_rule="BarsHeld >= 2", setup_skip="OrderSum(Side * FillFraction) > 0.2")],
    "setupskip_own_order_alias_source": lambda: [
        _strategy("A", "long", entry_setup="C > 0", setup_score="1", quantity=0.1,
                  max_positions=6, max_per_turn=99, exit_rule="BarsHeld >= 6", setup_skip="NetExp > 0.2"),
        _strategy("D", "long", decision_timeframe="1d", entry_setup="C > 0", setup_score="1",
                  entry_limit="C * 0.5", quantity=0.1, max_positions=6, max_per_turn=99,
                  exit_rule="BarsHeld >= 2", setup_skip="NetExp > 0.2")],
    "maxsetups": lambda: [_strategy("A", "long", entry_setup="C > 0", max_positions=6,
                                    max_per_turn=99, max_setups="3 - PosCount", entry_limit="C * 0.99"),
                          _strategy("B", "short", entry_setup="C > 0", max_positions=5,
                                    max_per_turn=99, max_setups="2.5 - PosCount")],
    "thisclose": lambda: [_strategy("A", "long", entry_setup="C > 0", quantity=0.2,
                                    exit_rule="BarsHeld >= 4"),
                          _strategy("B", "short", entry_setup="C > 0", entry_limit=None,
                                    entry_time="this_close", quantity=0.2, max_per_turn=2,
                                    entry_skip="Extern(@A, Shares) > 0")],
    "commission_lifetime": lambda: [_strategy("A", "long",
                                              commission="if(IsExit, Sum(Shares * C * 0.0001, BarsHeld), 0.5)"),
                                    _strategy("B", "short",
                                              commission="if(IsExit, Sum(Side * Shares * C * 0.0001, BarsHeld), 0)")],
}
CASES["thisclose_mixed"] = lambda: [
    _strategy("D", "long", decision_timeframe="1d", entry_setup="C > C[1]", max_per_turn=99),
    _strategy("T", "short", entry_setup="C > C[1]", entry_limit=None,
              entry_time="this_close", exit_rule="BarsHeld >= 3"),
]
CASES["commission_lifetime_daily"] = lambda: [
    _strategy("D", "long", decision_timeframe="1d", entry_setup="C > 0", max_per_turn=99,
              commission="if(IsExit, Sum(Shares * C * 0.0001, BarsHeld), 0)"),
    _strategy("H", "short"),
]
CASES["dynamic_offset_stops_mixed"] = lambda: [
    *CASES["dynamic_offset_stops"](),
    _strategy("D", "long", decision_timeframe="1d", entry_setup="0", setup_score="1"),
]
EXTRA = {
    "analysis_window": ("two_turns", {"analysis_start": "2024-01-10", "analysis_end": "2024-01-20"}),
    "stops_barpath": ("stops", {"rt_same_bar_entry_exit_policy": "realtest_bar_path"}),
    "group_same_symbol": ("group_book", {"allow_opposite_same_sym": True, "stats_groups": {
        "Pair": {"strategies": ["A", "B"], "max_same_symbol": 1},
        "Combined": {"members": ["ALL"], "max_same_symbol": 2}}}),
    "group_gross": ("group_book", {"rt_group_caps": True, "allow_opposite_same_sym": True, "stats_groups": {
        "Pair": {"strategies": ["A", "B"], "max_gross_exposure": 0.35},
        "Combined": {"members": ["ALL"], "max_gross_exposure": 0.55},
        "Single": {"strategies": ["C"], "max_gross_exposure": 0.15}}}),
    "account_symbol": ("group_book", {"max_symbol_exposure": 0.15, "allow_opposite_same_sym": True}),
    "combined_symbol": ("group_book", {"rt_group_caps": True, "allow_opposite_same_sym": True, "stats_groups": {
        "Combined": {"members": ["ALL"], "max_symbol_exposure": 0.15}}}),
    "group_symbol_resting": ("symbol_reservations", {"rt_group_caps": True, "stats_groups": {
        "Combined": {"members": ["ALL"], "max_symbol_exposure": 0.15, "max_gross_exposure": 1.0}}}),
    "group_entries": ("group_book", {"stats_groups": {
        "Book": {"strategies": ["A", "B", "C"], "max_entries": "Max(0, 3 - PosCount)"}}}),
    "group_entries_mixed": ("group_entries_daily", {"stats_groups": {
        "DailyBook": {"strategies": ["D", "E"], "max_entries": "Max(0, 3 - PosCount)"}}}),
    "maxsetups_cap_slots": ("maxsetups", {"stats_groups": {
        "Book": {"strategies": ["A", "B"], "max_same_symbol": 1}}}),
    "thisclose_live_skip": ("thisclose", {"allow_opposite_same_sym": True}),
    "entryscore_group": ("entryscore_skip", {"stats_groups": {
        "Book": {"strategies": ["A", "B", "C"], "max_entries": "Max(0, 2 - PosCount)"}}}),
    "setupskip_own_order_library": ("setupskip_own_order_alias_source", {"library": {
        "NetExp": "PendingFraction", "PendingFraction": "OrderSum(Side * FillFraction)"}}),
    "setupskip_netexp_static_library": ("setupskip_own_order_alias_source", {"library": {"NetExp": 0}}),
}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("case", sorted([*CASES, *EXTRA]))
def test_slice_matches_python(case: str, seed: int) -> None:
    gaps = 0.03 if seed == 2 else 0.0
    build, extra = (CASES[case], {}) if case in CASES else (CASES[EXTRA[case][0]], EXTRA[case][1])
    options = {**OPTIONS, **extra}
    # commission_lifetime_daily: one more hour, so the closing liquidation is on a day's first hour; at a last-hour
    # exit the cores differ by design (test_daily_commission_lifetime_sum_at_a_last_hour_exit)
    bars = 241 if case == "commission_lifetime_daily" else 240
    frame = _frame(seed, bars=bars, gaps=gaps, day_edges=_daily_clock(build()))
    reference = run_backtest(build(), frame, 100_000.0, dict(options))
    candidate = run_backtest(build(), frame, 100_000.0, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert rows[0]["core_path"] == "rust", rows[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.reference_events > 0
    assert report.passed, report.text()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_daily_commission_lifetime_sum_at_a_last_hour_exit(seed: int) -> None:
    # KNOWN_BUGS Daily-Intraday-1 case 1 (Rust-only, native agrees): the closing liquidation fills on 1/10 23:00, the
    # day's last hour, and its Commission reads BarsHeld during that row: the days held before it (1/9 for an entry
    # on 1/9, none for one on 1/10). `Sum(Shares * C * 0.0001, BarsHeld)` then sums that many Daily values ending
    # with the forming 1/10 one; [PY] counts 1/10's own close in BarsHeld and adds the 1/9 value too.
    build = CASES["commission_lifetime_daily"]
    frame = _frame(seed, gaps=0.03 if seed == 2 else 0.0, day_edges=True)
    candidate = run_backtest(build(), frame, 100_000.0, {**OPTIONS, "core": "rust"})
    reference = run_backtest(build(), frame, 100_000.0, dict(OPTIONS))
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    dates = pd.DatetimeIndex(reference[0]["bar_dates"])
    last = [t for t in candidate[0]["trades"] if t["exit_date"] == len(dates) - 1]
    assert last and str(dates[-1]) == "2024-01-10 23:00:00"
    for trade, python in zip(last, [t for t in reference[0]["trades"] if t["exit_date"] == len(dates) - 1]):
        closes = frame.xs(trade["symbol"], level="symbol")["C"]
        daily = closes.groupby(closes.index.normalize()).last()  # each day's close (the Daily bar)
        held = int(dates[trade["entry_date"]].normalize() < pd.Timestamp("2024-01-10"))
        assert (trade["bars_held"], python["bars_held"]) == (held, held + 1)
        value = trade["shares"] * daily.iloc[::-1].iloc[:held].sum() * 0.0001
        assert trade["exit_commission"] == pytest.approx(round(value, 2), abs=1e-9), trade


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_daily_flat_scope_gate_with_true_parameter_alternative(seed: int, reverse: bool) -> None:
    alternatives = ["Extern(@Peer, Shares == 0)", "AllowBoth == 1"]
    if reverse:
        alternatives.reverse()
    setup = "C > C[1] and (" + " or ".join(alternatives) + ")"

    def build():
        return [_strategy("D", "long", decision_timeframe="1d", entry_setup=setup, max_per_turn=99),
                _strategy("Peer", "short")]

    options = {**OPTIONS, "parameters": {"AllowBoth": 1}}
    frame = _frame(seed, gaps=0.03 if seed == 2 else 0.0, day_edges=True)
    reference = run_backtest(build(), frame, 100_000., dict(options))
    candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert reference[0]["trades"]
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()


@pytest.mark.parametrize("side", ["long", "short"])
def test_stop_touch_gap_and_rounding_match_python(side: str) -> None:
    # 10.125 rounds away from zero to 10.25. Both equality at the rounded
    # trigger and a gap past it must fill, while a high/low just short must not.
    prices = [(10, 10.24, 9.75, 10), (10, 10.25, 9.75, 10),
              (10.5, 10.75, 10.25, 10.5), (10, 10.25, 9.75, 10)]
    parts = []
    dates = pd.date_range("2024-01-01", periods=4, freq="h")
    for name, fill in [("MISS", prices[0]), ("TOUCH", prices[1]), ("GAP", prices[2])]:
        values = np.array([prices[3], fill, prices[3], prices[3]], dtype=float)
        if side == "short":
            values = 20.5 - values[:, [0, 2, 1, 3]]
        part = pd.DataFrame(values, columns=list("OHLC"),
                            index=pd.MultiIndex.from_product([dates, [name]], names=["date", "symbol"]))
        part["V"] = 1000.0
        parts.append(part)
    frame = pd.concat(parts).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    # The short raw trigger also ties at 10.125, rounding up to 10.25.
    # A constant score admits the first signal; the generic C[1]/C score is
    # missing on BarNum 1 and would reject every candidate before order creation.
    strategy = lambda: [_strategy("A", side, entry_setup="BarNum == 1", setup_score="1", entry_limit=None,
                                   entry_stop="10.125", price_round="0.25", quantity=0.1,
                                   exit_rule="False", max_positions=3, max_per_turn=99)]
    reference = run_backtest(strategy(), frame, 100_000.0, dict(OPTIONS))
    candidate = run_backtest(strategy(), frame, 100_000.0, {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    trades = {trade["symbol"]: trade for trade in reference["trades"]}
    assert set(trades) == {"TOUCH", "GAP"}
    assert trades["TOUCH"]["entry_price"] == 10.25
    assert trades["GAP"]["entry_price"] == (10.5 if side == "long" else 10.0)
    assert all(trade["entry_kind"] == "stop" for trade in trades.values())
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_commission_lifetime_dvf_matches_python(tmp_path, seed: int) -> None:
    frame = _frame(seed, bars=96)
    path = tmp_path / "carry.csv"
    dates = pd.date_range("2024-01-01 01:00", periods=24, freq="4h")
    records = [(date.strftime("%Y-%m-%d"), date.strftime("%H:%M"), f"S{k}",
                (0.0001, -0.0002, 0.0)[(i + k) % 3])
               for i, date in enumerate(dates) for k in range(6)]
    pd.DataFrame(records, columns=["Date", "Time", "Symbol", "CarryRate"]).to_csv(path, index=False)
    options = {**OPTIONS, "data_definitions": {"CarryRate": {
        "expression": "#DataValueFile #DVFFill", "bar_size": "1h", "value_file": str(path)}}}

    def build():
        return [_strategy("A", "long", commission="if(IsExit, Sum(Side * Shares * C * CarryRate, BarsHeld), 0)"),
                _strategy("B", "short", commission="if(IsExit, Sum(Side * Shares * C * CarryRate, BarsHeld), 0)")]

    reference = run_backtest(build(), frame, 100_000.0, dict(options))
    candidate = run_backtest(build(), frame, 100_000.0, {**options, "core": "rust"})
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    assert any(trade["exit_commission"] != 0.0 for row in reference for trade in row["trades"])
    report = compare_results(reference, candidate, kind="case")
    assert report.reference_events > 0
    assert report.passed, report.text()


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("kind", ["stop", "limit"])
@pytest.mark.parametrize("price", [0.035157, 0.035158])
@pytest.mark.parametrize("outside", [False, True])
def test_float32_entry_trigger_equivalence(side: str, kind: str, price: float, outside: bool) -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="h")
    source_price = np.float32(price)
    values = np.full(6, source_price, dtype=np.float32)
    if outside:
        # Move the fill bar one representable price beyond the non-fill side.
        # The market then has a different float32 identity from the raw anchor.
        higher = (side == "short") == (kind == "stop")
        values[2:] = np.nextafter(source_price, np.float32(np.inf if higher else -np.inf))
    frame = pd.DataFrame({field: values.copy() for field in "OHLC"},
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    frame["V"] = np.float32(1000.)
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        return [_strategy("A", side, entry_setup="BarNum == 2", setup_score="1",
                          entry_limit="C" if kind == "limit" else None,
                          entry_stop="C" if kind == "stop" else None,
                          price_round="0.000001", qty_type="shares", quantity=10.,
                          exit_rule="BarsHeld >= 1", max_positions=1)]

    reference = run_backtest(build(), frame, 100_000., dict(OPTIONS))
    candidate = run_backtest(build(), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    for result in (reference, candidate):
        assert len(result["trades"]) == (0 if outside else 1)
        if not outside:
            trade = result["trades"][0]
            assert trade["entry_kind"] == kind
            assert trade["entry_date"] == 2
            assert trade["raw_entry_price"] == float(source_price)
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("gap", [False, True])
def test_daily_attached_limit_uses_raw_entry_fill(side: str, gap: bool) -> None:
    dates = pd.date_range("2024-01-01", periods=72, freq="h")
    frame = pd.DataFrame({"O": 100., "H": 100.5, "L": 99.5, "C": 100., "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    raw_fill = (102. if gap else 101.) if side == "long" else (98. if gap else 99.)
    entry_open = raw_fill if gap else 100.
    frame.loc[(dates[24], "S"), ["O", "H", "L", "C"]] = [
        entry_open, max(entry_open, 101.5), min(entry_open, 98.5), entry_open]
    factor = 1.1 if side == "long" else 0.9
    raw_target = raw_fill * factor
    exec_fill = raw_fill * (1.01 if side == "long" else 0.99)
    # Touch the raw-fill target, while remaining short of the slipped-fill target.
    touch = (raw_target + exec_fill * factor) / 2.
    frame.loc[(dates[28], "S"), "H" if side == "long" else "L"] = touch
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        return [_strategy("D", side, decision_timeframe="1d", entry_setup="BarNum == 1", setup_score="1",
                          entry_limit=None, entry_stop="C * 1.01" if side == "long" else "C * 0.99",
                          slippage="if(IsExit, 0, 0.01 * FillPrice)", exit_limit=f"FillPrice * {factor}",
                          exit_rule="0", qty_price=None, qty_type="shares", quantity=10.,
                          max_positions=1, price_round="0.01")]

    reference = run_backtest(build(), frame, 100_000., dict(OPTIONS))
    candidate = run_backtest(build(), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    for result in (reference, candidate):
        assert len(result["trades"]) == 1
        trade = result["trades"][0]
        assert trade["entry_date"] == 24
        assert trade["exit_date"] == 28
        assert trade["raw_entry_price"] == raw_fill
        assert trade["raw_exit_price"] == pytest.approx(raw_target)
        assert trade["exit_kind"] == "limit"
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("scenario", ["slip_025", "slip_075", "decimal_half", "binary_product"])
def test_execution_price_decimal_half_and_binary_rounding(side: str, scenario: str) -> None:
    stop = scenario == "decimal_half"
    if scenario == "binary_product":
        level, step = "0.3", "0.1"
        open_price, high, low = (0.4 if side == "long" else 0.2), 0.5, 0.1
        expected_raw = expected_exec = 3 * 0.1
    elif stop:
        level, step = "0.02005", "0.0001"
        open_price, high, low = (0.019 if side == "long" else 0.021), 0.022, 0.018
        expected_raw = expected_exec = 0.0201
    else:
        level, step = "0.02", "0.0001"
        open_price, high, low = (0.03 if side == "long" else 0.01), 0.04, 0.005
        expected_raw = 0.02
        expected_exec = {("long", "slip_025"): 0.02, ("short", "slip_025"): 0.02,
                         ("long", "slip_075"): 0.0202, ("short", "slip_075"): 0.0199}[(side, scenario)]
    rate = {"slip_025": 0.0025, "slip_075": 0.0075}.get(scenario, 0.)
    dates = pd.date_range("2024-01-01", periods=6, freq="h")
    frame = pd.DataFrame({"O": open_price, "H": high, "L": low, "C": open_price, "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        return [_strategy("A", side, entry_setup="BarNum == 2", setup_score="1",
                          entry_limit=None if stop else level, entry_stop=level if stop else None,
                          price_round=step, slippage=f"if(IsExit, 0, {rate} * FillPrice)",
                          qty_price=None, qty_type="shares", quantity=10., exit_rule="BarsHeld >= 1")]

    reference = run_backtest(build(), frame, 100_000., dict(OPTIONS))
    candidate = run_backtest(build(), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    for result in (reference, candidate):
        assert len(result["trades"]) == 1
        trade = result["trades"][0]
        assert trade["entry_date"] == 2
        assert trade["raw_entry_price"] == expected_raw
        assert trade["entry_price"] == expected_exec
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("cap", ["occupancy", "gross", "symbol", "working_gross", "positions", "working_gross_score"])
def test_group_numeric_reservations_survive_intrabar_close(cap: str) -> None:
    working = cap in {"working_gross", "working_gross_score"}
    scored = cap == "working_gross_score"
    dates = pd.date_range("2024-01-01", periods=6, freq="h")
    frame = pd.DataFrame({"O": 101., "H": 102., "L": 99., "C": 101.5, "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["R", "S"] if working else ["S"]],
                                                          names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        strategies = [
            _strategy("A", "long", symbols=["S"], entry_setup="BarNum == 2", setup_score="1", entry_limit="100",
                      quantity=0.05 if working else 0.1, exit_limit="FillPrice * 1.01", exit_rule="0", max_positions=1,
                      entry_score="1" if scored else None),
            _strategy("B", "long", symbols=["S"], entry_setup="BarNum == 2", setup_score="1", entry_limit="100",
                      quantity=0.075 if working else 0.1, exit_rule="BarsHeld >= 1", max_positions=1)]
        if working:
            # Anchor reservation is 10%; at the open this unfilled order uses
            # 20.2%. With A's retained 5.05%, B's 7.5% breaches the 30% cap.
            # P is allocated first; scored A materializes first and swaps their priorities.
            strategies.insert(0, _strategy("P", "long", symbols=["R"], entry_setup="BarNum == 2", setup_score="1",
                                            entry_limit="50", quantity=0.1, exit_rule="0", max_positions=1,
                                            entry_score="-1" if scored else None))
        return strategies

    group = {"members": ["ALL"], "max_same_symbol": 1}
    if cap in {"gross", "working_gross", "working_gross_score"}:
        group["max_gross_exposure"] = 0.3 if working else 0.15
    elif cap == "symbol":
        group["max_symbol_exposure"] = 0.15
    elif cap == "positions":
        group["max_positions"] = 1
    options = {**OPTIONS, "rt_group_caps": True, "rt_same_bar_entry_exit_policy": "realtest_bar_path",
               "stats_groups": {"Combined": group}}
    reference = run_backtest(build(), frame, 100_000., dict(options))
    candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    for label, result in (("python", reference), ("rust", candidate)):
        trades = {row["strategy_name"]: row["trades"] for row in result}
        assert len(trades["A"]) == 1
        assert trades["A"][0]["entry_date"] == trades["A"][0]["exit_date"] == 2
        assert trades["A"][0]["exit_kind"] == "limit"
        # Q1: A's later intrabar exit cannot fund B's earlier price-order touch,
        # even when occupancy is the only cap and the exit frees its slot.
        assert not trades["B"], (label, trades["B"])
        if working:
            assert not trades["P"]
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


def test_thisclose_releases_expired_daily_reservation() -> None:
    dates = pd.date_range("2024-01-01", periods=72, freq="h")
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
                         index=pd.MultiIndex.from_product([dates,["S0"]],names=["date","symbol"]))
    frame.attrs.update(timeframe="1h",bar_label="start")
    def build():
        return [_strategy("D","long",decision_timeframe="1d",entry_setup="C > 0",setup_score="1",entry_limit="C * 0.8",
                          exit_rule="False",max_per_turn=99),
                _strategy("T","short",entry_setup="BarNum == 24 or BarNum == 48 or BarNum == 72",setup_score="1",entry_limit=None,
                          entry_time="this_close",exit_rule="BarsHeld >= 1")]
    options = {**OPTIONS,"stats_groups":{"Combined":{"members":["ALL"],"max_same_symbol":1}}}
    reference=run_backtest(build(),frame,100_000.,dict(options))
    candidate=run_backtest(build(),frame,100_000.,{**options,"core":"rust"})
    assert candidate[0]["core_path"]=="rust",candidate[0].get("core_fallback")
    rt=reference[1]["trades"]
    assert any(trade["entry_date"] == 47 for trade in rt)
    report=compare_results(reference,candidate,kind="case")
    assert report.passed,report.text()


@pytest.mark.parametrize("missing_row, expected_exit", [(3, 5), (4, 6)])
def test_mixed_clock_hourly_exit_across_missing_rows(missing_row: int, expected_exit: int) -> None:
    dates = pd.date_range("2024-01-01", periods=72, freq="h")
    frame = pd.DataFrame({"O": 100., "H": 102., "L": 98., "C": 100., "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["S", "Z"]], names=["date", "symbol"]))
    frame = frame.drop(index=(dates[missing_row], "S"))
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        return [_strategy("H", "long", entry_setup="BarNum == 2", setup_score="1", entry_limit="C",
                          exit_rule="BarsHeld >= 3", max_per_turn=99),
                _strategy("D", "long", decision_timeframe="1d", entry_setup="0", setup_score="1")]

    reference = run_backtest(build(), frame, 100_000., dict(OPTIONS))
    candidate = run_backtest(build(), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for result in (reference, candidate):
        trades = {trade["symbol"]: trade for trade in result[0]["trades"]}
        assert set(trades) == {"S", "Z"}
        assert {trade["entry_date"] for trade in trades.values()} == {2}
        assert trades["S"]["exit_date"] == expected_exit
        assert trades["Z"]["exit_date"] == 5


def _lifecycle_match(build, frame, options, capital=100_000., rust_only=()):
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert rows[0]["core_path"] == "rust", rows[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=[*case1, *rust_only])
    assert report.passed, report.text()
    return reference, candidate


def test_frozen_long_entries_clip_to_live_cash_at_gapped_fill():
    dates = pd.bdate_range("2024-01-02", periods=4)
    frame = pd.DataFrame({"O": 100., "H": 201., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]))
    frame.loc[(dates[1], slice(None)), "O"] = 200.

    def build():
        return [AdvancedStrategy(name="L", side="long", entry_setup="BarNum == 1", entry_time="next_open",
            exit_rule="False", max_positions=2, qty_type="percent", quantity=.75)]

    reference, _ = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d", "allow_negative_free_cash": False})
    assert len(reference["trades"]) == 1
    assert reference["trades"][0]["shares"] == 500.


def test_category_cap_keeps_entry_category_until_the_position_exits():
    dates = pd.bdate_range("2024-01-02", periods=7)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000., "bucket": 1.},
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]))
    frame.loc[(dates[2:], "A"), "bucket"] = 2.

    def build():
        return [AdvancedStrategy(name="L", side="long", entry_setup="C > 0", entry_time="next_open",
            exit_rule="BarsHeld >= 2", max_positions=2, category="bucket", max_same_cat=1,
            qty_type="shares", quantity=10.)]

    reference, _ = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d"})
    trades = reference["trades"]
    assert trades[0]["entry_date"] == 1
    assert all(t["entry_date"] >= 3 for t in trades[1:])


def test_observed_daily_clock_and_day_order_rests_until_session_end():
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=hour)
        for day in pd.bdate_range("2024-01-02", periods=4) for hour in (10, 11, 12)])
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    frame.loc[(dates[2], "S"), "L"] = 94.
    frame.attrs.update(timeframe="1h", bar_label="end")

    def build():
        return [AdvancedStrategy(name="D", side="long", decision_timeframe="1d", entry_setup="C > 0",
                    entry_time="next_open", exit_rule="False", qty_type="shares", quantity=10.),
                AdvancedStrategy(name="H", side="long", decision_timeframe="1h", entry_setup="BarNum == 1",
                    entry_time="intraday", entry_limit="95", entry_order_tif="day", exit_rule="False",
                    qty_type="shares", quantity=10.)]

    # Three declared bars per day: a day completes at its own third bar (Q6).
    reference, _ = _lifecycle_match(build, frame, {**OPTIONS, "bar_label": "end", "bars_per_session": 3})
    assert reference[0]["trades"][0]["entry_date"] == 3
    assert reference[1]["trades"][0]["entry_date"] == 2


def test_tracker_keeps_its_own_capital_and_does_not_change_account_trades():
    frame = _frame(71, n_sym=2, bars=96)

    def build():
        return [_strategy("Real", "long", entry_setup="C > 0", entry_limit=None, entry_time="next_open",
                          quantity=.8, max_positions=2),
                _strategy("Tracker", "short", decision_timeframe="1d", is_tracker=True, entry_setup="C > 0",
                          entry_limit=None, entry_time="next_open", quantity=.8, max_positions=2)]

    reference, candidate = _lifecycle_match(build, frame, OPTIONS)
    assert reference[1]["trades"]
    assert all(t.get("tracker") for t in candidate[1]["trades"])
    # An idle daily sleeve keeps the real strategy on the same clock preparation path.
    idle = build()[1]
    idle.entry_setup = "0"
    idle_reference = run_backtest([build()[0], idle], frame, 100_000., dict(OPTIONS))
    assert reference[0]["trades"] == idle_reference[0]["trades"]


def test_price_order_highest_arms_with_available_bars():
    # 1h native control (wave_d/h1_mask_clock H3): no full-lookback hold; the level arms after the first bar
    dates = pd.date_range("2024-01-02 10:00", periods=6, freq="h")
    values = np.arange(100., 106.)
    frame = pd.DataFrame({"O": values, "H": values + 1, "L": values - 1, "C": values, "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="end")

    def build():
        return [AdvancedStrategy(name="S", side="long", entry_setup="C > 0", entry_stop="Highest(H, 3)",
            allow_missing_bar=True, exit_rule="False", max_positions=1, qty_type="shares", quantity=10.)]

    reference, _ = _lifecycle_match(build, frame, {**OPTIONS, "bar_label": "end", "time_index_guard": "off"})
    assert reference["trades"][0]["entry_date"] == 1


def test_tracker_intrabar_exit_does_not_open_a_real_reentry_pass():
    dates = pd.date_range("2024-01-02", periods=6, freq="h")
    frame = pd.DataFrame({"O": 100., "H": 100., "L": 100., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    frame.loc[(dates[2], "S"), "H"] = 102.
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        return [AdvancedStrategy(name="Tracker", side="short", is_tracker=True, entry_setup="BarNum == 1",
                    entry_time="next_open", exit_stop="FillPrice * 1.01", exit_rule="False",
                    qty_type="shares", quantity=10.),
                AdvancedStrategy(name="Real", side="long", entry_setup="BarNum >= 2", entry_time="next_open",
                    exit_rule="False", qty_type="shares", quantity=10.)]

    options = {**OPTIONS, "allow_opposite_same_sym": True, "stats_groups": {
        "Pair": {"members": ["Tracker", "Real"], "max_same_symbol": 1}}}
    reference, _ = _lifecycle_match(build, frame, options)
    assert reference[0]["trades"][0]["exit_date"] == 2
    assert reference[1]["trades"][0]["entry_date"] == 3


def test_group_new_position_quota_releases_an_unfilled_order_before_thisclose():
    dates = pd.date_range("2024-01-02", periods=6, freq="h")
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="start")

    def build():
        return [_strategy("Miss", "long", entry_setup="BarNum == 2", setup_score="1", entry_limit="80",
                          qty_type="shares", quantity=1., exit_rule="False"),
                _strategy("Close", "long", entry_setup="BarNum == 3", setup_score="1", entry_limit=None,
                          entry_time="this_close", qty_type="shares", quantity=1., exit_rule="False")]

    options = {**OPTIONS, "stats_groups": {"Pair": {"members": ["Miss", "Close"], "max_new_positions": 1}}}
    reference, _ = _lifecycle_match(build, frame, options)
    assert not reference[0]["trades"]
    assert reference[1]["trades"][0]["entry_date"] == 2


def test_metadata_category_ids_retain_float64_precision():
    dates = pd.bdate_range("2024-01-02", periods=4)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.,
                          "sector": [16_777_216., 16_777_217.] * len(dates)},
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]))

    def build():
        return [AdvancedStrategy(name="Sectors", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="False", category="sector", max_same_cat=1, max_positions=2,
                    qty_type="shares", quantity=10.)]

    reference, _ = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d"})
    assert {t["symbol"] for t in reference["trades"]} == {"A", "B"}


def test_categorical_input_with_numeric_text_is_its_label_code_on_rust():
    # Row 51: [PY] stores the text "100" as its label code 1 (shared_cache.encode_categorical_column), so
    # `sector == 100` is never true on either core
    dates = pd.bdate_range("2024-01-02", periods=4)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000., "sector": "100"},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))

    def build():
        return [AdvancedStrategy(name="L", side="long", entry_setup="sector == 100", entry_time="next_open",
            exit_rule="False", qty_type="shares", quantity=10.)]

    options = {**OPTIONS, "timeframe": "1d"}
    reference = run_backtest(build(), frame, 100_000., dict(options))
    candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert not reference["trades"]
    assert report.passed, report.text()


@pytest.mark.parametrize("entry_time", ["this_close", "next_open"])
@pytest.mark.parametrize("offset", ["0", "1", "Lookback"])
def test_runtime_setup_offsets_use_historical_operands(entry_time, offset):
    frame = _frame(40, n_sym=2, bars=24)
    frame["Lookback"] = np.where(np.arange(len(frame)) % 3, 1., 2.)
    strategies = [AdvancedStrategy(name="Main", side="long", qty_type="shares", quantity=2.,
        entry_setup=f"C > C[{offset}] and Extern(@Idle, Shares == 0)", entry_time=entry_time,
        exit_rule="BarsHeld >= 2", exit_time="this_close", max_positions=2),
        AdvancedStrategy(name="Idle", side="short", qty_type="shares", quantity=1.,
            entry_setup="BarNum == 8", entry_time="this_close", exit_rule="BarsHeld >= 3",
            exit_time="this_close", max_positions=1)]
    reference = run_backtest(strategies, frame, 10_000., dict(OPTIONS))
    candidate = run_backtest(strategies, frame, 10_000., {**OPTIONS, "core": "rust"})
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("explicit_selector", [False, True])
def test_close_exit_precedes_deferred_close_entry_skip(explicit_selector):
    frame = _frame(4, n_sym=1, bars=8)
    strategies = [AdvancedStrategy(name="Exit", side="long", qty_type="shares", quantity=1.,
        entry_setup="BarNum == 1", entry_time="this_close", exit_rule="BarsHeld >= 1", exit_time="this_close"),
        AdvancedStrategy(name="Enter", side="long", qty_type="shares", quantity=1.,
            entry_setup="BarNum == 2", entry_time="this_close", exit_rule="BarsHeld >= 1",
            entry_skip="Extern(@Exit, Shares) > 0", exit_time="this_close")]
    options = dict(OPTIONS)
    if not explicit_selector:
        options.pop("selector_mode")
    reference = run_backtest(strategies, frame, 10_000., options)
    assert reference[1]["trades"]
    candidate = run_backtest(strategies, frame, 10_000., {**options, "core": "rust"})
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("entry_time", ["this_close", "next_open"])
@pytest.mark.parametrize("stat", ["RTWinAmt", "Extern(@Fast, RTWinAmt)", "Extern(@combined, RTWinAmt)"])
def test_intraday_winamt_counts_closed_net_pieces_and_resets_at_midnight(selector, entry_time, stat):
    dates = pd.date_range("2024-09-06 20:00", periods=40, freq="h")
    c = 100. + np.arange(len(dates))
    frame = pd.DataFrame({"O": c, "H": c + 1., "L": c - 1., "C": c, "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="end")
    strategies = [AdvancedStrategy(name="Fast", side="long", entry_setup=f"BarNum % 2 == {int(entry_time == 'this_close')}",
        entry_time=entry_time, exit_rule="BarsHeld >= 1", exit_time="this_close",
        quantity_expr=f"1 + {stat} / 100", qty_type="shares", commission="0.1")]
    opts = {**OPTIONS, "selector_mode": selector, "allocator_mode": selector,
            "rt_selection_mode": "default", "bar_label": "end", "time_index_guard": "off",
            "use_prev_bar_for_entries": False}
    reference = run_backtest(strategies, frame, 10_000., opts)
    candidate = run_backtest(strategies, frame, 10_000., {**opts, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    trades = reference["trades"]
    assert trades[0]["shares"] == 1.
    assert any(t["shares"] > 1. for t in trades)
    midnight = next(t for t in trades if dates[t["entry_date"]].hour == 0)
    assert midnight["shares"] == 1.
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("stat", ["Extern(@Peer, RTWinAmt)", "Extern(@combined, RTWinAmt)"])
def test_intraday_winamt_scopes_include_other_strategies_closed_pieces(stat):
    frame = _frame(4, n_sym=1, bars=48)
    # Rising closes make each already closed piece profitable, with different holding periods per strategy.
    c = 100. + np.arange(len(frame))
    frame.loc[:, ["O", "H", "L", "C"]] = np.column_stack([c, c + 1., c - 1., c])
    strategies = [AdvancedStrategy(name="Fast", side="long", entry_setup="BarNum % 2 == 1",
        entry_time="this_close", exit_rule="BarsHeld >= 1", exit_time="this_close",
        quantity_expr=f"1 + {stat} / 100", qty_type="shares"),
        AdvancedStrategy(name="Peer", side="long", entry_setup="BarNum % 3 == 1", entry_time="this_close",
            exit_rule="BarsHeld >= 2", exit_time="this_close", quantity=1., qty_type="shares")]
    reference, _ = _lifecycle_match(lambda: strategies, frame, {**OPTIONS, "time_index_guard": "off"})
    assert any(t["shares"] > 1. for t in reference[0]["trades"])


@pytest.mark.parametrize("exit_time", ["this_close", "next_close"])
@pytest.mark.parametrize("global_timing", [False, True])
def test_daily_close_exit_uses_last_period_close_when_symbol_misses_boundary(exit_time, global_timing):
    frame = _frame(14, n_sym=2, bars=73)
    dates = frame.index.get_level_values("date").unique()
    frame = frame.drop(index=(dates[47], "S0"))
    strategies = [AdvancedStrategy(name="Daily", side="long", decision_timeframe="1d", symbols=["S0"],
        entry_setup="BarNum == 1", entry_time="next_open", exit_rule="C > 0", exit_time=None if global_timing else exit_time,
        qty_type="shares", quantity=1.),
        AdvancedStrategy(name="Idle", side="long", entry_setup="0", exit_rule="0", qty_type="shares", quantity=1.)]
    options = {**OPTIONS, "time_index_guard": "off"}
    if global_timing:
        options["exit_time"] = exit_time
    # KNOWN_BUGS Daily-Intraday-1 case 1 (Rust-only): the 1/2 open long closes at 1/2's close (S0's 22:00 bar, read
    # on the day's 23:00 row): no close held before it, Bars 0; [PY] counts that day's own close
    rust_only = [ExpectedDifference(candidate_values={"bars_held": 0}, predicate=lambda piece: (
        piece["strategy"] == "Daily" and piece["entry_date"] == 24 and piece["exit_date"] == 47))]
    reference, _ = _lifecycle_match(lambda: strategies, frame, options, rust_only=rust_only)
    assert reference[0]["trades"][0]["exit_date"] == 47


def test_next_close_exit_queues_until_the_next_available_symbol_close():
    frame = _frame(9, n_sym=2, bars=8)
    dates = frame.index.get_level_values("date").unique()
    frame = frame.drop(index=(dates[2], "S0"))
    strategies = [AdvancedStrategy(name="Main", side="long", symbols=["S0"],
        entry_setup="BarNum == 1", entry_time="next_open", exit_rule="BarNum == 2", exit_time="next_close",
        qty_type="shares", quantity=1.),
        AdvancedStrategy(name="Idle", side="long", entry_setup="0", exit_rule="0", qty_type="shares", quantity=1.)]
    reference, _ = _lifecycle_match(lambda: strategies, frame, {**OPTIONS, "time_index_guard": "off"})
    assert reference[0]["trades"][0]["exit_date"] == 3


def test_non_utc_winamt_calendar_runs_on_rust():
    # Row 57(b): WinAmt counts the pieces closed on the bar's local date ([PY] rt_calendar_dates), sent per row
    frame = _frame(6, n_sym=1, bars=40)
    frame.index = pd.MultiIndex.from_arrays([
        frame.index.get_level_values("date").tz_localize("America/New_York"),
        frame.index.get_level_values("symbol")], names=["date", "symbol"])
    strategy = AdvancedStrategy(name="Local", side="long", entry_setup="BarNum % 2 == 1",
        entry_time="this_close", exit_rule="BarsHeld >= 1", exit_time="this_close",
        qty_type="shares", quantity_expr="1 + RTWinAmt / 100")
    options = {**OPTIONS, "time_index_guard": "off"}
    reference = run_backtest(strategy, frame, 10_000., {**options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(strategy, frame, 10_000., {**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close", "next_close"])
@pytest.mark.parametrize("entry_fee", [2., -2.])
@pytest.mark.parametrize("tracker", [False, True])
def test_partial_market_exits_retain_entry_and_split_costs(side, exit_time, entry_fee, tracker):
    dates = pd.bdate_range("2024-08-29", periods=7)
    values = np.array([100., 102., 104., 103., 105., 106., 108.])
    frame = pd.DataFrame({"O": values, "H": values + 1, "L": values - 1,
                          "C": values, "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    def build():
        return [AdvancedStrategy(name="pieces", side=side, is_tracker=tracker, entry_setup="BarNum == 1",
            entry_time="next_open", exit_rule="BarsHeld >= 1", exit_time=exit_time,
            exit_qty="if(ExitNum == 0, 0.33, 1)", qty_type="shares", quantity=10.,
            commission=f"if(IsExit, Shares * 0.1, {entry_fee})", max_positions=1)]
    reference, candidate = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d", "bar_core": "off"})
    pieces = candidate["trades"]
    assert len(pieces) == 2
    assert [t["partial"] for t in pieces] == [True, False]
    assert [t["shares"] for t in pieces] == pytest.approx([3.3, 6.7])
    assert [t["qty_in"] for t in pieces] == [10., 10.]
    assert pieces[0]["entry_date"] == pieces[1]["entry_date"] == 1
    assert sum(t["entry_commission"] for t in pieces) == pytest.approx(entry_fee)
    assert sum(t["exit_commission"] for t in pieces) == pytest.approx(1.)


@pytest.mark.parametrize("kind", ["stop", "limit"])
@pytest.mark.parametrize("daily", [False, True])
def test_partial_price_exit_quantity_overrides_and_owner_period_freeze(kind, daily):
    frame = _frame(44, n_sym=1, bars=120)
    frame.loc[:, "O"] = 100.
    frame.loc[:, "H"] = 102.
    frame.loc[:, "L"] = 98.
    frame.loc[:, "C"] = 100.
    def build():
        fields = {f"exit_{kind}": "99" if kind == "stop" else "101",
                  f"exit_{kind}_qty": "if(ExitNum == 0, 0.25, 1)"}
        return [AdvancedStrategy(name="price_pieces", side="long", entry_setup="BarNum == 1",
            entry_time="next_open", exit_rule="0", exit_qty="0", qty_type="shares", quantity=8.,
            decision_timeframe="1d" if daily else None, **fields)]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "bar_core": "off"})
    pieces = candidate["trades"]
    assert [t["shares"] for t in pieces] == [2., 6.]
    assert all(t["exit_kind"] == kind for t in pieces)
    assert pieces[1]["exit_date"] - pieces[0]["exit_date"] == (24 if daily else 1)


@pytest.mark.parametrize("fraction", ["0", "-1", "2", "NaN"])
def test_partial_exit_fraction_clamps_and_nonfinite_means_full(fraction):
    frame = _frame(45, n_sym=1, bars=8)
    def build():
        return [AdvancedStrategy(name="fraction", side="long", entry_setup="BarNum == 1",
            entry_time="next_open", exit_rule="1", exit_time="this_close", exit_qty=fraction,
            qty_type="shares", quantity=4.)]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "bar_core": "off"})
    assert len(candidate["trades"]) == 1
    assert candidate["trades"][0]["exit_kind"] == ("eod" if fraction in {"0", "-1"} else "market")


def test_partial_calendar_exit_keeps_original_date_and_open_account_marks():
    from photontest.normalize import normalize_expression
    dates = pd.to_datetime(["2024-02-28", "2024-02-29", "2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06"])
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    age = normalize_expression("Days(EntryDate,BarDate)", source="realtest")
    def build():
        return [AdvancedStrategy(name="calendar", side="long", entry_setup="BarNum == 1 or BarNum == 5",
            entry_time="this_close", exit_rule=f"{age} >= 2", exit_time="this_close",
            exit_qty="if(ExitNum == 0, 0.25, 1)", qty_type="shares", quantity=10.)]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d", "bar_core": "off", "liquidate_on_end": False})
    assert [t["exit_date"] for t in candidate["trades"]] == [2, 3]
    assert [t["shares"] for t in candidate["trades"]] == [2.5, 7.5]
    assert all(t["entry_date"] == 0 for t in candidate["trades"])
    account = candidate["account_summary"]
    assert account["position_mark_value"] == 1000.
    assert account["free_cash"] + account["position_mark_value"] == candidate["portfolio_equity_curve"][-1]


def test_partial_next_open_exit_freezes_queued_fraction():
    frame = _frame(46, n_sym=2, bars=8)
    dates = frame.index.get_level_values("date").unique()
    frame = frame.drop(index=(dates[2], "S0"))
    def build():
        return [AdvancedStrategy(name="queued", side="long", symbols=["S0"], entry_setup="BarNum == 1",
            entry_time="next_open", exit_rule="BarsHeld >= 1", exit_time="next_open",
            exit_qty="if(BarNum == 2, 0.25, 1)", qty_type="shares", quantity=10.)]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "bar_core": "off"})
    assert [t["shares"] for t in candidate["trades"]] == [2.5, 7.5]
    assert [t["exit_date"] for t in candidate["trades"]] == [3, 4]


# A bare S.NetPct is refused (the unfinished period's value, always 0 in a formula); only S.NetPct[1] is a case.
@pytest.mark.parametrize("previous,stat", [(previous, stat) for previous in (False, True)
                                           for stat in ("WinAmt", "WinPct", "Exits", "Entries", "NetPct", "TWEQ")
                                           if previous or stat != "NetPct"], ids=lambda value: str(value))
def test_daily_statistic_snapshot_counts_closed_partial_pieces(stat, previous):
    from photontest.normalize import normalize_expression
    dates = pd.bdate_range("2024-08-26", periods=6)
    frame = pd.DataFrame({"O": np.repeat([100., 110., 105., 108., 99., 100.], 2)},
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]))
    frame["C"] = frame["O"]
    frame["H"], frame["L"], frame["V"] = frame["O"] + 1, frame["O"] - 1, 1000.
    frame["Gate"] = 0.
    frame.loc[(dates[0], "A"), "Gate"] = 1.
    frame.loc[(dates[2], "B"), "Gate"] = 1.
    expr = normalize_expression(f"10 + S.{stat}" + ("[1]" if previous else ""), source="realtest")
    def build():
        return [AdvancedStrategy(name="daily_stat", side="long", entry_setup="Gate", entry_time="this_close",
            exit_rule="BarsHeld >= 1", exit_time="this_close", exit_qty="if(ExitNum == 0, 0.5, 1)",
            qty_type="shares", quantity_expr=expr, max_positions=2)]
    reference, candidate = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d", "bar_core": "off"})
    assert any(t["partial"] for t in candidate["trades"])
    second = next(t for t in reference["trades"] if t["symbol"] == "B")
    if stat == "WinAmt":
        assert second["qty_in"] == 60.  # five shares closed at +10 before the entry snapshot
    elif stat == "Exits":
        assert second["qty_in"] == 11.  # the earlier partial piece counts even while A is held
    elif stat == "WinPct":
        assert second["qty_in"] == pytest.approx(10.1)


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("scope", ["Extern(@producer,S.WinAmt)", "Combined(S.WinAmt)"])
def test_intraday_partial_winamt_sizes_before_the_next_close_piece(selector, scope):
    from photontest.normalize import normalize_expression
    frame = _frame(47, n_sym=1, bars=6)
    frame.loc[:, "C"] = [100., 110., 105., 108., 99., 100.]
    frame.loc[:, "O"] = frame["C"]
    frame.loc[:, "H"], frame.loc[:, "L"] = frame["C"] + 1, frame["C"] - 1
    def build():
        return [AdvancedStrategy(name="producer", side="long", entry_setup="BarNum == 1", entry_time="this_close",
            exit_rule="BarsHeld >= 1", exit_time="this_close", exit_qty="if(ExitNum == 0, 0.5, 1)",
            qty_type="shares", quantity=10.),
            AdvancedStrategy(name="observer", side="long", entry_setup="BarNum == 3", entry_time="this_close",
                exit_rule="0", qty_type="shares", quantity_expr=normalize_expression(f"1 + {scope}/100", source="realtest"))]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "bar_core": "off", "selector_mode": selector,
        "allocator_mode": selector, "allow_multi_strategy_same_symbol": True,
        # Turns needs the realtest selector (L2: an error, it was silently 'default' under sequential)
        "rt_selection_mode": "turns" if selector == "realtest" else "default"})
    assert candidate[1]["trades"][0]["qty_in"] == 1.5


@pytest.mark.parametrize("field", ["commission", "quantity_expr"])
def test_piece_counter_outside_exit_formulas_falls_back_precisely(field):
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run as rust_run
    frame = _frame(48, n_sym=1, bars=6)
    strategy = AdvancedStrategy(name="unsupported_counter", side="long", entry_setup="BarNum == 1",
        entry_time="this_close", exit_rule="BarsHeld >= 1", exit_time="this_close", exit_qty="0.5",
        qty_type="shares", quantity=4., **{field: "1 + ExitNum + FillQty"})
    options = {**OPTIONS, "bar_core": "off"}
    with pytest.raises(RustUnsupported, match=f"{field}: ExitNum/FillQty are supported only in exit formulas"):
        rust_run([strategy], frame, 10000., options)
    # Python itself rejects this field context; the whole-run fallback preserves that error.
    for core in ("python", "rust"):
        with pytest.raises(ValueError, match="does not support runtime identifiers"):
            run_backtest([strategy], frame, 10000., {**options, "core": core})


@pytest.mark.parametrize("quantity", ["S.StartEquity / 1000", "S.TWEQ * 10"])
def test_default_allocation_statistics_use_own_account_starting_basis(quantity):
    from photontest.normalize import normalize_expression
    dates = pd.bdate_range("2024-01-02", periods=4)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    def build():
        return [AdvancedStrategy(name=name, side="long", entry_setup="BarNum == 1", entry_time="this_close",
            exit_rule="0", qty_type="shares", quantity_expr=normalize_expression(quantity, source="realtest"))
            for name in ("first", "second")]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "timeframe": "1d", "bar_core": "off",
        "allow_multi_strategy_same_symbol": True}, capital=10000.)
    assert candidate[0]["trades"][0]["qty_in"] == candidate[1]["trades"][0]["qty_in"] == 10.


def test_sparse_hourly_winamt_uses_the_declared_clock_and_resets_each_date():
    from photontest.normalize import normalize_expression
    dates = pd.date_range("2024-01-01 12:00", periods=6, freq="24h")
    values = np.array([100., 110., 105., 108., 99., 100.])
    frame = pd.DataFrame({"O": values, "H": values + 1, "L": values - 1, "C": values, "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="start")
    def build():
        return [AdvancedStrategy(name="producer", side="long", entry_setup="BarNum == 1", entry_time="this_close",
            exit_rule="BarsHeld >= 1", exit_time="this_close", exit_qty="if(ExitNum == 0, 0.5, 1)",
            qty_type="shares", quantity=10.),
            AdvancedStrategy(name="observer", side="long", entry_setup="BarNum == 3", entry_time="this_close",
                exit_rule="0", qty_type="shares", quantity_expr=normalize_expression("1 + Extern(@producer,S.WinAmt)/100", source="realtest"))]
    _, candidate = _lifecycle_match(build, frame, {**OPTIONS, "bar_core": "off", "allow_multi_strategy_same_symbol": True})
    assert candidate[1]["trades"][0]["qty_in"] == 1.


@pytest.mark.parametrize("start", ["2024-01-01", "2024-01-03"])
def test_weekly_decisions_hold_count_and_base_strategy_clocks(start):
    dates = pd.bdate_range(start, periods=31)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    def build():
        return [AdvancedStrategy(name="W", side="long", decision_timeframe="1w", entry_setup="C > 0",
                    entry_time="next_open", exit_time="next_open", exit_rule="BarsHeld >= 2",
                    qty_type="shares", quantity=10.),
                AdvancedStrategy(name="D", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="BarsHeld >= 3", qty_type="shares", quantity=10.)]
    reference, _ = _lifecycle_match(build, frame, {"selector_mode":"realtest", "allocator_mode":"realtest",
        "qty_round_step":0, "liquidate_on_end":True, "bar_core":"off"})
    assert reference[0]["trades"]


def test_nonfinite_runtime_sizing_warnings_follow_allocation_gates_and_order():
    dates = pd.bdate_range("2024-01-01", periods=9)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "symbol"]))
    frame.loc[(slice(None), "A"), ["O", "H", "L", "C"]] = [98., 99., 97., 98.]
    def build():
        return [AdvancedStrategy(name="Q", side="long", entry_setup="True", entry_time="next_open",
            exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10., max_positions=1,
            quantity_expr="if(C < 100, pow(10, 400) + 0 * equity, 10)", setup_score="-C")]
    reference, candidate = _lifecycle_match(build, frame, {"selector_mode":"realtest", "allocator_mode":"realtest",
        "qty_round_step":0, "liquidate_on_end":True, "bar_core":"off"})
    assert reference["warning_events"]
    for field in ("warning_events", "fallback_events", "fallback_counts", "engine_warning_details", "engine_warnings"):
        assert candidate.get(field, []) == reference.get(field, [])
    # A3c: each entry the infinite size skipped is counted, on both cores alike
    assert reference["nonfinite_quantity"]["count"] > 0
    assert candidate["nonfinite_quantity"] == reference["nonfinite_quantity"]


@pytest.mark.parametrize("rule", ["C < C[1]", "BarsHeld >= 1"])
def test_weekly_rule_exit_survives_a_missing_decision_day_bar(rule):
    dates = pd.bdate_range("2024-01-01", periods=21)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 89., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["B", "Z"]], names=["date", "symbol"]))
    frame.loc[(dates[5:10], "B"), "C"] = 90.
    frame = frame.drop(index=(dates[9], "B"))
    def build():
        return [AdvancedStrategy(name="W", side="long", symbols=["B"], decision_timeframe="1w",
            entry_setup="BarNum == 1", entry_time="next_open", exit_time="next_open", exit_rule=rule,
            qty_type="shares", quantity=10.)]
    reference, _ = _lifecycle_match(build, frame, {"selector_mode":"realtest", "allocator_mode":"realtest",
        "qty_round_step":0, "liquidate_on_end":True, "bar_core":"off", "rt_source_lifecycle":True})
    assert reference["trades"][0]["exit_date"] == (10 if rule == "C < C[1]" else 15)


def test_weekly_calendar_exit_with_a_wholly_missing_symbol_week():
    from photontest.normalize import normalize_expression
    age = normalize_expression("Days(EntryDate,BarDate)", source="realtest")
    dates = pd.bdate_range("2024-01-01", periods=26)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
        index=pd.MultiIndex.from_product([dates, ["B", "Z"]], names=["date", "symbol"]))
    frame = frame.drop(index=[(date, "B") for date in dates[10:15]])
    def build():
        return [AdvancedStrategy(name="W", side="long", symbols=["B"], decision_timeframe="1w",
            entry_setup="BarNum == 1", entry_time="next_open", exit_time="next_open",
            exit_rule=f"({age}) >= 7", qty_type="shares", quantity=10.)]
    # 1d: B's wholly missing week is 5 sessions without a bar, so it closes on row 14 (data_ended; was the weekly
    # exit on row 15)
    reference, _ = _lifecycle_match(build, frame, {"selector_mode":"realtest", "allocator_mode":"realtest",
        "qty_round_step":0, "liquidate_on_end":True, "bar_core":"off", "rt_source_lifecycle":True})
    assert [(t["exit_date"], t["exit_kind"]) for t in reference["trades"]] == [(14, "data_ended")]
