"""Engine features of a hedged daily + 1h crypto book, equal on the Python engine and the Rust core.

StratNum / @Name, Combined PositionSum / OrderSum in SetupSkip, Combined MaxNetExp / MinNetExp, per-route
slippage formulas, static StrategyScore, DailySetup and NoNaN.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.strategy_numbers import resolve_strategy_numbers
from tests.rust_core_reference import daily_last_row_bars_held

pytest.importorskip("photon_rust_core")


def _hourly(symbols=("AAA", "BBB", "CCC", "DDD"), days=12, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=24 * days, freq="h")
    frames = []
    for k, symbol in enumerate(symbols):
        close = 100.0 * (1 + k) * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, len(dates)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, len(dates)))
        frames.append(pd.DataFrame({"O": open_, "H": high, "L": low, "C": close, "V": 1000.0,
                                    "date": dates, "symbol": symbol}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    return frame


OPTIONS = {"timeframe": "1h", "selector_mode": "realtest", "qty_round_step": 0, "liquidate_on_end": True,
           "exposure_mode": "weight", "fee_model": "commission", "bars_per_session": 24, "trading_days_per_year": 365}


def _parity(strategies, frame, options):
    reference = run_backtest(strategies, frame, 100000.0, {**options, "core": "python", "bar_core": "off"})
    result = run_backtest(strategies, frame, 100000.0, {**options, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    case1 = daily_last_row_bars_held(reference, result, frame, options)  # Daily-Intraday-1 case 1 only
    comparison = compare_results(reference, result, kind="case", expected=case1)
    assert comparison.passed, comparison.text()
    rows = reference if isinstance(reference, list) else [reference]
    trades = sum(len(r.get("trades") or []) for r in rows if r.get("strategy_name") != "PORTFOLIO")
    assert trades, "the case must trade"
    return reference, result


def test_stratnum_and_names_resolve_outside_aggregate_items():
    a = AdvancedStrategy(name="Alpha", side="long", entry_setup="1", exit_rule="1",
                         strategy_score="1000 - StratNum",
                         setup_skip="Combined(PositionSum(IIF(StratNum == @Beta, 0, Side * FillFraction))) > 0.5 "
                                    "and Extern(@Beta, Shares) == 0")
    b = AdvancedStrategy(name="Beta", side="short", entry_setup="StratNum == @beta", exit_rule="1")
    options = {"library": {"Book": "Combined(OrderSum(IIF(StratNum == @Alpha, Side, 0)))"}}
    out = resolve_strategy_numbers([a, b], options)
    assert out[0].strategy_score == "(1000 - 1)"
    assert "if((stratnum == 2), 0" in out[0].setup_skip.lower() and "extern(@beta, shares)" in out[0].setup_skip.lower()
    assert out[1].entry_setup == "(2 == 2)"
    assert options["library"]["Book"].lower() == "combined(ordersum(if((stratnum == 1), side, 0)))"
    with pytest.raises(ValueError, match="StratNum in a Library item"):
        resolve_strategy_numbers([a], {"library": {"X": "StratNum + 1"}})


def _book(frame_symbols=4):
    # A daily limit buyer, an hourly long and an hourly short; the hourly long skips while the book without the
    # short (positions plus this bar's orders) is above 15 %.
    book = ("100 * Combined(PositionSum(IIF(StratNum == @Shorty, 0, Side * FillFraction)) + "
            "OrderSum(IIF(StratNum == @Shorty, 0, Side * FillFraction)))")
    slips = dict(open_slip="8 / 10000 * FillPrice", close_slip="8 / 10000 * FillPrice",
                 limit_slip="2 / 10000 * FillPrice", stop_slip="15 / 10000 * FillPrice")
    daily = AdvancedStrategy(name="DailyDip", side="long", decision_timeframe="1d", qty_type="percent",
                             quantity=0.1, max_positions=3, entry_setup="C < C[1]", entry_limit="C * 0.995",
                             exit_rule="BarsHeld >= 2", strategy_score="IIF(0, 1000, 0) - StratNum", **slips)
    hourly = AdvancedStrategy(name="HourLong", side="long", qty_type="percent", quantity=0.08, max_positions=3,
                              max_per_turn=1, entry_setup="C > C[3]", setup_skip=f"{book} > 15",
                              exit_rule="BarsHeld >= 5", strategy_score="IIF(0, 1000, 0) - StratNum", **slips)
    short = AdvancedStrategy(name="Shorty", side="short", qty_type="percent", quantity=0.06, max_positions=2,
                             entry_setup="C < C[2]", exit_rule="BarsHeld >= 4", exit_stop="FillPrice * 1.02",
                             strategy_score="1000 - StratNum", **slips)
    return [daily, hourly, short]


def test_book_setupskip_aggregates_route_slips_and_scores_match():
    frame = _hourly()
    _parity(_book(), frame, OPTIONS)


def test_combined_net_caps_match():
    frame = _hourly()
    groups = {"Combined": {"strategies": "ALL", "max_net_exposure": 0.12, "min_net_exposure": -0.05,
                           "max_gross_exposure": 0.6}}
    reference, _ = _parity(_book(), frame, {**OPTIONS, "stats_groups": groups})
    uncapped = run_backtest(_book(), frame, 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"})
    count = lambda rows: sum(len(r.get("trades") or []) for r in rows if r.get("strategy_name") != "PORTFOLIO")
    assert count(reference) < count(uncapped), "the net band must bind in this case"


def test_daily_setup_gates_hourly_entries_match():
    frame = _hourly()
    hourly = AdvancedStrategy(name="Gated", side="long", qty_type="percent", quantity=0.05, max_positions=4,
                              entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                              qty_round="NoNaN(C * 0 + 0.001, 0)")
    hourly.daily_setup = "C > MA(C, 2)"
    ungated = AdvancedStrategy(name="Free", side="long", qty_type="percent", quantity=0.05, max_positions=4,
                               entry_setup="C > C[1]", exit_rule="BarsHeld >= 3")
    reference, _ = _parity([hourly], frame, OPTIONS)
    free = run_backtest([ungated], frame, 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"})
    assert len(reference["trades"]) < len(free["trades"])


def _hedged_book():
    book = "100 * Combined(PositionSum(IIF(StratNum == @Hedge, 0, Side * FillFraction)))"
    shorts = f"Min(3, Max(0, rt_round(({book} - 5) / 5)))"
    daily = AdvancedStrategy(name="DailyDip", side="long", decision_timeframe="1d", qty_type="percent",
                             quantity=0.1, max_positions=4, entry_setup="C < C[1]", entry_limit="C * 0.995",
                             exit_rule="BarsHeld >= 2")
    hourly = AdvancedStrategy(name="HourLong", side="long", qty_type="percent", quantity=0.08, max_positions=3,
                              entry_setup="C > C[3]", exit_rule="BarsHeld >= 5")
    hedge = AdvancedStrategy(name="Hedge", side="short", qty_type="percent", quantity=0.05, max_positions=3,
                             setup_score="-C", entry_setup=f"C > 0 and {shorts} > 0",
                             exit_rule=f"PositionSum(C < This(C)) + 1 > {shorts} + 1 or BarsHeld >= 6",
                             exit_stop="FillPrice * 1.05")
    groups = {"__strategy_caps_2_Hedge": {"strategies": ["Hedge"],
                                          "max_new_positions": f"Max(0, {shorts} - S.Positions)"}}
    return [daily, hourly, hedge], groups


def test_hedge_book_reads_match_and_are_causal():
    frame = _hourly()
    strategies, groups = _hedged_book()
    reference, _ = _parity(strategies, frame, {**OPTIONS, "stats_groups": groups})
    hedge = next(r for r in reference if r.get("strategy_name") == "Hedge")
    assert hedge["trades"], "the hedge must trade"


def _visibility(core):
    # Daily limit buys decided at the 01-02 close: Fills (above the market: fills at the 01-03 open) and Rests
    # (half the price: never fills, rests through 01-03). Hourly probes on BBB read their position / order sums.
    frame = _hourly(symbols=("AAA", "BBB", "CCC"), days=6)
    daily = [AdvancedStrategy(name=name, side="long", decision_timeframe="1d", qty_type="percent", quantity=0.1,
                              max_positions=1, symbols=[symbol], entry_setup="BarNum == 2",
                              entry_limit=f"C * {mult}", exit_rule="BarsHeld >= 3")
             for name, symbol, mult in (("Fills", "AAA", 1.5), ("Rests", "CCC", 0.5))]
    probes = [AdvancedStrategy(name=name, side="long", qty_type="shares", quantity=1, max_positions=1,
                               symbols=["BBB"], entry_setup=f"{expr} > 5", exit_rule="1")
              for name, expr in (("SeePos", "100 * Combined(PositionSum(IIF(StratNum == @Fills, Side * FillFraction, 0)))"),
                                 ("SeeOrd", "100 * Combined(OrderSum(IIF(StratNum == @Rests, Side * FillFraction, 0)))"))]
    options = {**OPTIONS, "allow_multi_strategy_same_symbol": True, "core": core,
               **({"bar_core": "off"} if core == "python" else {})}
    return run_backtest([*daily, *probes], frame, 100000.0, options), frame


@pytest.mark.parametrize("core", ["python", "rust"])
def test_book_reads_see_fills_from_their_bar_close_and_resting_orders_while_they_rest(core):
    results, frame = _visibility(core)
    port = results[-1]
    assert core == "python" or (port["core_path"] == "rust" and not port.get("core_fallback")), port.get("core_fallback")
    dates = pd.DatetimeIndex(frame.index.get_level_values(0).unique())
    entries = {r["strategy_name"]: sorted(dates[t["entry_date"]] for t in r["trades"]) for r in results[:-1]}
    assert entries["Fills"] == [pd.Timestamp("2025-01-03 00:00")]
    assert entries["Rests"] == []
    # the position is visible from the close of its fill bar (first probe entry at the next bar) up to the close
    # before the one that decides its exit at the 01-06 00:00 open: at the 01-05 23:00 close its exit is decided,
    # so that close's book leaves it out (RealTest: S.Positions equals PositionSum(Not(exit rule))).
    assert entries["SeePos"][0] == pd.Timestamp("2025-01-03 01:00")
    assert entries["SeePos"][-1] == pd.Timestamp("2025-01-05 23:00")
    # the resting order is visible at every close of its day (00:00 .. 23:00), never after
    assert entries["SeeOrd"][0] == pd.Timestamp("2025-01-03 01:00")
    assert entries["SeeOrd"][-1] == pd.Timestamp("2025-01-04 00:00")


def test_mixed_book_calendar_reads_match_without_a_session():
    # A daily strategy on an hourly test: hourly calendar reads use the scheduled clock's bar-end time on both
    # cores (also after a whole-day Session is dropped).
    frame = _hourly(days=5)
    daily = AdvancedStrategy(name="Daily", side="long", decision_timeframe="1d", qty_type="percent", quantity=0.1,
                             max_positions=2, entry_setup="C > C[1]", exit_rule="BarsHeld >= 1")
    hourly = AdvancedStrategy(name="AtFive", side="long", qty_type="percent", quantity=0.05, max_positions=4,
                              entry_setup="(Day == 3 or Day == 4) and BarTime == 0", exit_rule="BarsHeld >= 2")
    _parity([daily, hourly], frame, OPTIONS)


def _max_new_case(formula):
    hedge = AdvancedStrategy(name="Hedge", side="short", qty_type="percent", quantity=0.05, max_positions=3,
                             setup_score="-C", entry_setup="C > 0", exit_rule="BarsHeld >= 3")
    long_ = AdvancedStrategy(name="HourLong", side="long", qty_type="percent", quantity=0.08, max_positions=3,
                             entry_setup="C > C[3]", exit_rule="BarsHeld >= 5")
    library = {"aaa_dd": "Extern($AAA, C / Highest(H, 24) - 1)",
               "aaa_day": "Extern(~Daily, Extern($AAA, C / C[1] - 1))",
               "booknet": "100 * Combined(PositionSum(Side * FillFraction)) * IIF(aaa_dd < -0.01, 0.5, 0.2)"}
    options = {**OPTIONS, "library": library,
               "stats_groups": {"__strategy_caps_1_Hedge": {"strategies": ["Hedge"], "max_new_positions": formula}}}
    return [long_, hedge], options


@pytest.mark.parametrize("formula", [
    "Max(0, 2 - S.Positions)",  # S.Positions alone reads the book at the previous close on both cores
    "Max(0, IIF(aaa_dd < -0.01, 3, 1) - S.Positions)",
    "Max(0, IIF(aaa_day < 0, 3, 1) - S.Positions)",
    "Max(0, rt_round(booknet / 5) + 1 - S.Positions)",
])
def test_max_new_formula_reads_fixed_symbol_library_values(formula):
    strategies, options = _max_new_case(formula)
    _parity(strategies, _hourly(), options)


@pytest.mark.parametrize("core", ["python", "rust"])
def test_max_new_formula_refuses_an_inline_symbol_extern(core):
    strategies, options = _max_new_case("Max(0, IIF(Extern($AAA, C / Highest(H, 24) - 1) < -0.01, 3, 1) - S.Positions)")
    with pytest.raises(ValueError, match="Library item"):
        run_backtest(strategies, _hourly(), 100000.0, {**options, "core": core, "bar_core": "off"})
