"""P8-A (R10): since-entry watermarks and trade excursions on the Rust core, strictly against Python.

HighSinceEntry/LowSinceEntry start at the entry's raw fill, CloseHigh/CloseLowSinceEntry at a close-time entry's raw
fill (else NaN). The highs and lows take the bar's high and low after the open exits and again after the main fill
pass (a position opened then takes the whole bar; a re-entry or close-phase fill does not), the closes take the bar's
close after the re-entry and release passes. The open-phase and intrabar formulas (open exit rules, resting levels and
their ExitQty, an exit attached to a mid-bar entry) read the prior close's copy (the entry for a position opened this
bar); the close-phase exits read the live values. Splits divide them. MAE/MFE are 0 without track_excursions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
          working_orders_mode="creation_time")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options=RT, capital=100_000.0):
    reference = _rows(run_backtest(build(), frame, capital, {**options, "core": "python"}))
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return reference[-1]["trades"]


def _fallback(build, frame, options=RT, capital=100_000.0):
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert candidate[-1]["core_path"] != "rust"
    return str((candidate[-1].get("core_fallback") or {}).get("reason"))


def _frame(n=60, symbols=("A", "B", "C"), seed=7, drop=(), vol=0.02):
    """Random daily bars with real ranges; ``drop`` holds (symbol, row) bars left out (gaps)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    frames = []
    for symbol in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
        o = c * np.exp(rng.normal(0, vol / 2, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
        f = pd.DataFrame(dict(O=o, H=h, L=l, C=c, V=1e6),
                         index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        keep = [r for r in range(n) if (symbol, r) not in drop]
        frames.append(f.iloc[keep])
    return pd.concat(frames).sort_index()


def _hourly(days=12, hours=(10, 11, 12, 13, 14, 15), symbols=("A", "B"), seed=5, drop=()):
    rng = np.random.default_rng(seed)
    rows = []
    for symbol in symbols:
        price = 100.0
        for day in range(days):
            for hour in hours:
                o = price
                price *= float(np.exp(rng.normal(0, 0.012)))
                if (symbol, day, hour) in drop:
                    continue
                rows.append({"date": pd.Timestamp(2025, 1, 6) + pd.Timedelta(days=day, hours=hour), "symbol": symbol,
                             "O": o, "H": max(o, price) * (1 + abs(rng.normal(0, 0.004))),
                             "L": min(o, price) * (1 - abs(rng.normal(0, 0.004))), "C": price, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _strategy(name="x", side="long", symbols=("A", "B", "C"), setup="BarNum % 5 == 1", exit_rule="BarsHeld >= 12",
              **kw):
    kw.setdefault("qty_type", "shares")
    kw.setdefault("quantity", 10.0)
    return AdvancedStrategy(name=name, side=side, symbols=list(symbols), entry_setup=setup, exit_rule=exit_rule, **kw)


def _kinds(trades):
    return {t["exit_kind"] for t in trades}


# 1. trailing stops, long and short, absolute and percent, open entries


@pytest.mark.parametrize("side, stop", [("long", "HighSinceEntry * 0.97"), ("short", "LowSinceEntry * 1.03"),
                                        ("long", "HighestSinceEntry - 2"), ("short", "TrailLow + 2")])
def test_trailing_stop_from_the_since_entry_extreme(side, stop):
    trades = _strict(lambda: [_strategy(side=side, exit_stop=stop)], _frame())
    assert "stop" in _kinds(trades)


@pytest.mark.parametrize("side, stop", [("long", "CloseHighSinceEntry * (1 - 0.03)"),
                                        ("short", "CloseLowSinceEntry * (1 + 0.03)")])
def test_percent_trail_from_the_close_watermark_starts_nan_for_an_open_entry(side, stop):
    # an open entry has no close watermark until its first close: no level that bar
    trades = _strict(lambda: [_strategy(side=side, exit_stop=stop)], _frame(seed=11))
    assert "stop" in _kinds(trades)


def test_trailing_limit_and_stop_rest_together():
    trades = _strict(lambda: [_strategy(exit_stop="HighSinceEntry * 0.96",
                                        exit_limit="LowSinceEntry * 1.08")], _frame(seed=3))
    assert {"stop", "limit"} <= _kinds(trades)


# 2. exit rules: the open phase reads the prior close, the close phase the live values


@pytest.mark.parametrize("exit_time", ["next_open", "this_close", "next_close"])
def test_exit_rule_reads_the_watermarks_by_phase(exit_time):
    rule = "C < CloseHighSinceEntry * 0.97 or L < HighSinceEntry * 0.94 or BarsHeld >= 15"
    trades = _strict(lambda: [_strategy(exit_rule=rule, exit_time=exit_time)], _frame(seed=21))
    assert len(trades) >= 5


def test_exit_rule_on_the_live_high_differs_from_the_prior_close():
    # the bar's own high only reaches the close-phase rule
    rule = "H >= HighSinceEntry and BarsHeld >= 2"
    trades = _strict(lambda: [_strategy(exit_rule=rule, exit_time="this_close")], _frame(seed=4))
    assert trades


# 3. intrabar limit/stop entries: the watermark starts at the entry's fill; attached exits read it


@pytest.mark.parametrize("entry", [dict(entry_limit="C * 0.99"), dict(entry_stop="C * 1.005")])
@pytest.mark.parametrize("same_bar", [False, True])
def test_intrabar_entry_watermark_starts_at_its_fill(entry, same_bar):
    options = {**RT, "same_bar_entry_exit": same_bar}
    trades = _strict(lambda: [_strategy(setup="BarNum % 3 == 1", exit_stop="HighSinceEntry * 0.985",
                                        exit_rule="BarsHeld >= 6", **entry)], _frame(seed=8), options)
    assert "stop" in _kinds(trades)


@pytest.mark.parametrize("entry", [dict(entry_limit="C * 0.995"), dict(entry_time="this_close"), {}])
def test_watermarks_start_at_the_raw_fill_not_the_slipped_one(entry):
    # with slippage the execution price moves away from the raw fill; HighSinceEntry, LowSinceEntry (and the closes
    # of a close entry) start at the raw fill, which a resting stop set on the entry bar reads
    options = {**RT, "slippage_bps": 25.0, "same_bar_entry_exit": True}
    trades = _strict(lambda: [_strategy(setup="BarNum % 3 == 1", exit_stop="HighSinceEntry * 0.997",
                                        exit_limit="LowSinceEntry * 1.004",
                                        exit_rule="C < CloseLowSinceEntry or BarsHeld >= 4", **entry)],
                     _frame(seed=31, vol=0.01), options)
    assert {"stop", "limit"} & _kinds(trades)


# 4. close entries: the close watermark starts at the close fill


@pytest.mark.parametrize("entry_time", ["this_close", "next_close"])
def test_close_entry_seeds_the_close_watermark(entry_time):
    trades = _strict(lambda: [_strategy(entry_time=entry_time, exit_stop="CloseHighSinceEntry * 0.97",
                                        exit_rule="C < LowSinceEntry * 0.97 or BarsHeld >= 10")], _frame(seed=13))
    assert "stop" in _kinds(trades)


def test_sequential_close_entry_takes_the_bar_range():
    # the sequential selector fills a ThisClose entry in the main pass: its high and low take the whole bar
    options = {**RT, "allocator_mode": "sequential", "selector_mode": "sequential"}
    trades = _strict(lambda: [_strategy(entry_time="this_close",
                                        exit_rule="C < HighSinceEntry * 0.97 or BarsHeld >= 10")], _frame(seed=17),
                     options)
    assert trades


# 5. partial exits, pyramids, re-entries


def test_partial_trailing_exits_keep_the_watermarks():
    trades = _strict(lambda: [_strategy(exit_stop="HighSinceEntry * 0.975",
                                        exit_stop_qty="if(HighSinceEntry > FillPrice * 1.02, 0.5, 1)",
                                        exit_rule="BarsHeld >= 20")], _frame(seed=2))
    assert any(t.get("partial") for t in trades) or len(trades) >= 2


def test_exit_qty_reads_the_watermark():
    trades = _strict(lambda: [_strategy(exit_rule="C < CloseHighSinceEntry * 0.98 or BarsHeld >= 20",
                                        exit_qty="if(CloseHighSinceEntry > FillPrice * 1.03, 0.5, 1)")],
                     _frame(seed=6))
    assert trades


def test_pyramid_adds_do_not_move_the_watermarks():
    options = {**RT, "qty_round_step": 0, "fee_model": "commission"}
    trades = _strict(lambda: [_strategy(setup="C > O", exit_stop="HighSinceEntry * 0.96",
                                        exit_rule="BarsHeld >= 10", allow_pyramid=True, max_pyramid=2,
                                        commission="0.5")], _frame(seed=9), options)
    assert trades


def test_reentry_after_a_trailing_exit_starts_afresh():
    trades = _strict(lambda: [_strategy(setup="C > 0", exit_stop="HighSinceEntry * 0.985", exit_rule="BarsHeld >= 8",
                                        max_positions=2)], _frame(seed=12))
    entries = sorted((t["symbol"], t["entry_date"]) for t in trades)
    assert len(entries) == len(set(entries)) and len(trades) >= 6


def test_two_strategies_keep_their_own_watermarks():
    trades = _strict(lambda: [_strategy(name="l", exit_stop="HighSinceEntry * 0.97"),
                              _strategy(name="s", side="short", setup="BarNum % 4 == 2",
                                        exit_stop="LowSinceEntry * 1.03")], _frame(seed=14))
    assert {t["strategy"] for t in trades} == {"l", "s"}


# 6. gaps, splits


def test_missing_bars_leave_the_watermarks():
    drop = {("A", r) for r in (8, 9, 17, 30)} | {("B", r) for r in (3, 22, 23)}
    trades = _strict(lambda: [_strategy(exit_stop="HighSinceEntry * 0.97",
                                        exit_rule="C < CloseHighSinceEntry * 0.95 or BarsHeld >= 12")],
                     _frame(seed=7, drop=drop))
    assert "stop" in _kinds(trades)


def test_a_split_divides_the_watermarks():
    frame = _frame(seed=19, vol=0.01)
    frame["split_ratio"] = 1.0
    rows = frame.index.get_level_values("date") >= frame.index.get_level_values("date").unique()[20]
    for column in ("O", "H", "L", "C"):
        frame.loc[rows & (frame.index.get_level_values("symbol") == "A"), column] /= 2.0
    frame.loc[(frame.index.get_level_values("date").unique()[20], "A"), "split_ratio"] = 2.0
    options = {**RT, "corporate_action_policy": "separate_actions"}
    # 8b C: a decision before the split reads the watermarks in that close's units on both engines
    _strict(lambda: [_strategy(setup="BarNum % 9 == 1", exit_stop="HighSinceEntry * 0.95",
                               exit_rule="C < CloseHighSinceEntry * 0.93 or BarsHeld >= 15")], frame, options)


# 7. hourly bars, daily strategies on hourly bars


def test_hourly_trailing_stop():
    options = {**RT, "timeframe": "1h", "time_index_guard": "off"}
    trades = _strict(lambda: [_strategy(symbols=("A", "B"), setup="BarNum % 7 == 1",
                                        exit_stop="HighSinceEntry * 0.99",
                                        exit_rule="C < CloseHighSinceEntry * 0.985 or BarsHeld >= 12")],
                     _hourly(), options)
    assert "stop" in _kinds(trades)


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_daily_strategy_on_hourly_bars(entry_time):
    options = {**RT, "timeframe": "1h", "time_index_guard": "off", "qty_round_step": 1.0}
    drop = {("B", 4, hour) for hour in (14, 15)}
    trades = _strict(lambda: [_strategy(symbols=("A", "B"), setup="C > O", decision_timeframe="1d",
                                        entry_time=entry_time, exit_stop="HighSinceEntry * 0.985",
                                        exit_rule="C < CloseHighSinceEntry * 0.98 or BarsHeld >= 4")],
                     _hourly(drop=drop), options)
    assert trades


# 8. MAE/MFE without track_excursions are 0


def test_mae_mfe_are_zero_without_track_excursions():
    # MFE > 0.01 never fires; MAE == 0 always holds
    trades = _strict(lambda: [_strategy(exit_rule="MFE > 0.01 or (MAE == 0 and BarsHeld >= 6)",
                                        exit_stop="if(MAE < -0.02, FillPrice, NaN)")], _frame(seed=1))
    assert {t["exit_kind"] for t in trades} <= {"market", "end_of_data", "eod"}


# 9. the reads the core does not reproduce stay refused


@pytest.mark.parametrize("field, value", [
    ("slippage", "if(IsExit, (HighSinceEntry - LowSinceEntry) * 0.01, 0)"),
    ("exit_trade_value", "HighSinceEntry * Shares"),
    ("exit_rule", "PositionSum(HighSinceEntry) > 0"),
])
def test_unported_watermark_reads_stay_refused(field, value):
    build = lambda: [_strategy(**{field: value}),
                     _strategy(name="y", setup="BarNum % 4 == 2", exit_rule="BarsHeld >= 3")]
    assert "not supported yet" in _fallback(build, _frame())


def test_execution_fill_watermark_basis_stays_refused():
    reason = _fallback(lambda: [_strategy(exit_stop="HighSinceEntry * 0.97")], _frame(),
                       {**RT, "rt_fillprice_pre_fee": False})
    assert "rt_fillprice_pre_fee" in reason


# 10. found by the R10 sweep: a non-finite ExitQty warns, and a queued exit survives another exit's partial fill


def test_non_finite_exit_qty_warns_and_closes_all():
    # an open entry has no close watermark before its first close: the stop's ExitQty is NaN that bar
    trades = _strict(lambda: [_strategy(setup="BarNum % 3 == 1", exit_stop="HighSinceEntry * 0.99",
                                        exit_stop_qty="if(CloseLowSinceEntry < FillPrice, 0.5, 1)",
                                        exit_limit="FillPrice * 1.01", exit_limit_qty="if(C[1] > 1e9, 0.5, NaN)")],
                     _frame(seed=23))
    assert {"stop", "limit"} & _kinds(trades)


def _flat(drop_row, gap_row, rows=10):
    dates = pd.bdate_range("2024-09-02", periods=rows)
    frames = []
    for symbol in ("A", "B"):
        f = pd.DataFrame(dict(O=100.0, H=101.0, L=99.0, C=100.0, V=1e6),
                         index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        if symbol == "A":
            f.iloc[gap_row, :4] = (95.0, 96.0, 94.0, 95.0)
            f = f.drop(f.index[drop_row])
        frames.append(f)
    return pd.concat(frames).sort_index()


def test_a_queued_close_exit_survives_a_partial_stop():
    # the next_close rule exit decided on row 2 meets A's missing row 3 and queues; row 4 gaps through the stop,
    # which closes half at the open; the queued exit still closes the rest at that close (the rule itself, read on
    # the missing row, is NaN and would fire only a bar later)
    build = lambda: [_strategy(symbols=("A", "B"), setup="BarNum == 1", exit_rule="C > 0 and BarNum >= 3",
                               exit_time="next_close", exit_stop="FillPrice * 0.97", exit_stop_qty="0.5",
                               max_positions=2)]
    trades = _strict(build, _flat(3, 4))
    a = {t["exit_kind"]: t["exit_date"] for t in trades if t["symbol"] == "A"}
    assert a == {"stop": 4, "market": 4}


def test_a_non_finite_close_rule_warns():
    # the next_close rule read on A's missing row is NaN: [PY] warns it (exit_rule_eval) and exits a bar later
    build = lambda: [_strategy(symbols=("A", "B"), setup="BarNum == 1", exit_rule="C > 0 and BarsHeld >= 3",
                               exit_time="next_close", exit_stop="FillPrice * 0.97", exit_stop_qty="0.5",
                               max_positions=2)]
    trades = _strict(build, _flat(4, 5))
    assert {t["exit_kind"]: t["exit_date"] for t in trades if t["symbol"] == "A"} == {"stop": 5, "market": 6}


# 11. track_excursions: each open trade's MAE/MFE from the bar's range (signed fractions of the execution fill), once
# per bar after the main fill pass; 0 at entry, kept through partial exits; the open-phase and intrabar formulas
# read the prior close's, the close phase the live ones; the trades carry them (mae/mfe, reported as mae_pnl/mfe_pnl)

EXC = {**RT, "track_excursions": True}


def _excursions(trades):
    return [(t["symbol"], t["entry_date"], t["exit_date"], t.get("mae_pnl"), t.get("mfe_pnl")) for t in trades]


def _strict_exc(build, frame, options=EXC):
    trades = _strict(build, frame, options)
    candidate = _rows(run_backtest(build(), frame, 100_000.0, {**options, "core": "rust"}))[-1]["trades"]
    assert _excursions(candidate) == _excursions(trades)  # bit for bit, not only within the comparison tolerance
    assert all("mae_pnl" in t and "mfe_pnl" in t for t in trades)
    return trades


@pytest.mark.parametrize("side", ["long", "short"])
def test_trades_carry_their_excursions(side):
    trades = _strict_exc(lambda: [_strategy(side=side, exit_rule="BarsHeld >= 6")], _frame(seed=41))
    assert any(t["mae_pnl"] < 0 for t in trades) and any(t["mfe_pnl"] > 0 for t in trades)


@pytest.mark.parametrize("side", ["long", "short"])
def test_mae_mfe_locks(side):
    trades = _strict_exc(lambda: [_strategy(side=side, exit_rule="MAE < -0.03 or MFE > 0.05 or BarsHeld >= 15",
                                            exit_stop="if(MFE > 0.02, FillPrice, NaN)")], _frame(seed=42))
    assert "stop" in _kinds(trades)


@pytest.mark.parametrize("exit_time", ["next_open", "this_close", "next_close"])
def test_excursion_rule_reads_the_phase(exit_time):
    _strict_exc(lambda: [_strategy(exit_rule="MAE < -0.02 or BarsHeld >= 10", exit_time=exit_time)], _frame(seed=43))


@pytest.mark.parametrize("entry", [dict(entry_limit="C * 0.99"), dict(entry_stop="C * 1.005"),
                                   dict(entry_time="this_close"), dict(entry_time="next_close")])
def test_excursions_start_at_the_entry(entry):
    # an intrabar entry takes its whole entry bar; a close-phase (deferred) entry does not
    options = {**EXC, "slippage_bps": 15.0}
    _strict_exc(lambda: [_strategy(setup="BarNum % 3 == 1", exit_stop="if(MAE < -0.01, FillPrice * 0.98, NaN)",
                                   exit_rule="MFE > 0.03 or BarsHeld >= 6", **entry)], _frame(seed=44), options)


def test_sequential_close_entry_takes_the_bar_excursion():
    options = {**EXC, "allocator_mode": "sequential", "selector_mode": "sequential"}
    _strict_exc(lambda: [_strategy(entry_time="this_close", exit_rule="MAE < -0.02 or BarsHeld >= 8")],
                _frame(seed=45), options)


def test_partial_exits_keep_the_excursions():
    trades = _strict_exc(lambda: [_strategy(exit_stop="HighSinceEntry * 0.98",
                                            exit_stop_qty="if(MFE > 0.01, 0.5, 1)",
                                            exit_qty="if(MAE < -0.01, 0.5, 1)",
                                            exit_rule="MAE < -0.02 or BarsHeld >= 12")], _frame(seed=46))
    assert any(t.get("partial") for t in trades)


def test_pyramid_adds_blend_the_excursion_basis():
    options = {**EXC, "qty_round_step": 0, "fee_model": "commission"}
    _strict_exc(lambda: [_strategy(setup="C > O", exit_rule="MAE < -0.03 or BarsHeld >= 10", allow_pyramid=True,
                                   max_pyramid=2, commission="0.5")], _frame(seed=47), options)


def test_excursions_over_gaps_and_a_split():
    frame = _frame(seed=48, vol=0.015, drop={("A", 9), ("A", 10), ("B", 30)})
    frame["split_ratio"] = 1.0
    dates = frame.index.get_level_values("date").unique()
    later = (frame.index.get_level_values("date") >= dates[25]) & (frame.index.get_level_values("symbol") == "B")
    for column in ("O", "H", "L", "C"):
        frame.loc[later, column] /= 2.0
    frame.loc[(dates[25], "B"), "split_ratio"] = 2.0
    options = {**EXC, "corporate_action_policy": "separate_actions"}
    _strict_exc(lambda: [_strategy(setup="BarNum % 6 == 1", exit_rule="MAE < -0.04 or MFE > 0.06 or BarsHeld >= 14")],
                frame, options)


def test_hourly_and_daily_on_hourly_excursions():
    options = {**EXC, "timeframe": "1h", "time_index_guard": "off", "qty_round_step": 1.0}
    _strict_exc(lambda: [_strategy(symbols=("A", "B"), setup="BarNum % 7 == 1",
                                   exit_rule="MAE < -0.01 or MFE > 0.015 or BarsHeld >= 12")], _hourly(), options)
    _strict_exc(lambda: [_strategy(symbols=("A", "B"), setup="C > O", decision_timeframe="1d",
                                   exit_stop="if(MFE > 0.01, FillPrice, NaN)",
                                   exit_rule="MAE < -0.01 or BarsHeld >= 4")], _hourly(), options)
