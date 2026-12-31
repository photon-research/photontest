"""Plan 543 row 37(a, b) (P4-b2): Weekly and Monthly strategy clocks on a Daily test, and Extern(~Weekly/~Monthly)
reads on a plain Daily book, run [PY]'s own legacy plans (strategy_clock.build_strategy_clock_plan over the daily
dates; expression_preparation's unscheduled path) as native clocks on Rust, when no symbol misses a day between its
first and its last bar. Rust (core="rust") == Python loop,
compare_results exact, Rust path asserted. [PY]'s market-order clock slice (no entry limits/stops) stays an error on
both cores (same text)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust import dispatch
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = {"data_validation_mode": "off", "time_index_guard": "off", "timeframe": "1d", "bar_core": "off",
           "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True, "qty_round_step": 0}


def _frame(rows=260, seed=7, holes=False, ends=None):
    """Three symbols over business days, one listing late; ``holes``: one misses a month and scattered days; ``ends``: its last day."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=rows)
    frames = []
    for symbol, start in [("AAA", 0), ("LATE", rows // 6), ("GAP", 0)]:
        n = rows - start
        c = 50 * np.exp(np.cumsum(rng.normal(0, .012, n)))
        o = c * (1 + rng.normal(0, .003, n))
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": o, "H": np.maximum(o, c) * 1.004,
                          "L": np.minimum(o, c) * .996, "C": c, "V": rng.integers(1000, 9000, n).astype(float)})
        if holes and symbol == "GAP":
            f = f.drop(index=sorted(set(range(n // 3, n // 3 + 22)) | set(rng.choice(n, n // 30).tolist())))
        frames.append(f[f.date <= ends] if ends and symbol == "GAP" else f)
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d", bar_label="start")
    return frame


def _strategy(**kw):
    kw.setdefault("name", "S")
    kw.setdefault("entry_time", "next_open")
    kw.setdefault("qty_type", "shares")
    if "quantity_expr" not in kw:
        kw.setdefault("quantity", 10.0)
    return AdvancedStrategy(side="long", **kw)


CASES = {
    # 37(a): Weekly forms the core's own Weekly clock refused (ThisClose, NextClose exits, portfolio reads)
    "weekly_this_close": lambda: [_strategy(bar_size="weekly", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                            entry_time="this_close", exit_time="this_close")],
    "weekly_next_close_exit": lambda: [_strategy(bar_size="weekly", entry_setup="C > C[1]",
                                                 exit_rule="BarsHeld >= 2", exit_time="next_close")],
    "weekly_equity_quantity": lambda: [_strategy(bar_size="weekly", entry_setup="C > C[1]",
                                                 exit_rule="BarsHeld >= 2", quantity_expr="Equity * 0.05 / C")],
    "weekly_beside_daily": lambda: [_strategy(bar_size="weekly", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2"),
                                    _strategy(name="D", entry_setup="C > C[2]", exit_rule="BarsHeld >= 4")],
    # 37(b): Monthly strategy clocks and Monthly reads on a Daily book
    "monthly_market": lambda: [_strategy(bar_size="monthly", entry_setup="C > C[1]", exit_rule="BarsHeld >= 1")],
    "monthly_ma": lambda: [_strategy(bar_size="monthly", entry_setup="C > MA(C, 3)", exit_rule="C < MA(C, 3)")],
    "monthly_this_close_beside_daily": lambda: [
        _strategy(bar_size="monthly", entry_setup="C > C[1]", exit_rule="BarsHeld >= 1", entry_time="this_close"),
        _strategy(name="D", entry_setup="C < C[3]", exit_rule="BarsHeld >= 2")],
    "daily_reads_monthly_extern": lambda: [_strategy(entry_setup="C > Extern(~Monthly, C)",
                                                     exit_rule="BarsHeld >= 3")],
    "daily_reads_weekly_extern": lambda: [_strategy(entry_setup="C > Extern(~Weekly, MA(C, 2))",
                                                    exit_rule="BarsHeld >= 3")],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_legacy_weekly_monthly_clocks_rust_equals_python(case):
    frame = _frame()
    reference = run_backtest(CASES[case](), frame.copy(deep=True), 1e5, dict(OPTIONS))
    candidate = run_backtest(CASES[case](), frame.copy(deep=True), 1e5, {**OPTIONS, "core": "rust"})
    row = candidate[0] if isinstance(candidate, list) else candidate
    assert row["core_path"] == "rust", row.get("core_fallback")
    assert len((reference[0] if isinstance(reference, list) else reference)["trades"]) > 0
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_legacy_clock_slice_errors_match():
    """[PY] expression_preparation: a Weekly entry limit is outside the market-order clock slice; Rust raises the
    same error instead of running it."""
    build = lambda: [_strategy(bar_size="weekly", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                               entry_limit="C * 0.99")]
    errors = []
    for core in ("python", "rust_only"):
        with warnings.catch_warnings(), pytest.raises(ValueError) as caught:
            warnings.simplefilter("ignore")
            run_backtest(build(), _frame(), 1e5, {**OPTIONS, "core": core})
        errors.append(str(caught.value))
    assert "does not support entry_limit in the market-order clock slice" in errors[0]
    assert errors[0] in errors[1]


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("case", [case for case in sorted(CASES) if "close" in case])
def test_a_missed_day_beside_a_trade_at_the_close(case, live):
    """[PY] sells at the last close on a decision day without the symbol's bar, the core waits: a test goes to Python. Live has no order
    for such a day, and goes on: the book stopped at the first missed day, with its sales."""
    build, frame = CASES[case], _frame(holes=True)
    if live:
        dispatch._run_rust(build(), frame, 1e5, {**OPTIONS, "_live_step": True})
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_backtest(build(), frame, 1e5, {**OPTIONS, "core": "rust"})
    row = out[0] if isinstance(out, list) else out
    assert row["core_path"] == "python"
    assert "only when no symbol misses a day" in row["core_fallback"]["reason"]


@pytest.mark.parametrize("gaps", [dict(ends="2024-07-17"), dict(holes=True)], ids=["ends", "misses days"])
@pytest.mark.parametrize("case", [*sorted(CASES), "weekly_group", "monthly_group"])
def test_a_stock_that_ends_early_or_misses_days_runs_on_rust_with_the_same_trades(case, gaps):
    """GAP leaves the market on a Wednesday in the middle of a month, and is held there at least once; or it misses a month and single days."""
    if "holes" in gaps and "close" in case:
        return  # the test above
    options = dict(OPTIONS)
    build = CASES.get(case, CASES["weekly_this_close" if "ends" in gaps else "weekly_equity_quantity"] if case == "weekly_group" else CASES["monthly_market"])
    if case.endswith("_group"):
        options["stats_groups"] = {"G": {"members": ["S"], "max_entries": 1}}
    frame = _frame(**gaps)
    rust, python = (run_backtest(build(), frame.copy(deep=True), 1e5, {**options, "core": core}) for core in ("rust_only", "python"))
    report = compare_results(python, rust, kind="case", exact=True)
    assert report.passed, report.text()


def test_a_monthly_position_in_a_stock_that_ends_is_closed_at_its_last_close():
    """By hand: bought at the first open of March, GAP's last bar is Wednesday July 17."""
    build = lambda: [_strategy(bar_size="monthly", entry_setup="Month == 2", exit_rule="False", symbols=["GAP"])]
    frame, options = _frame(ends="2024-07-17"), {**OPTIONS, "core": "rust_only"}
    trade, = run_backtest(build(), frame, 1e5, options)["trades"]
    dates, own = sorted(set(frame.index.get_level_values(0))), frame.xs("GAP", level=1)
    assert str(dates[trade["entry_date"]])[:10] == "2024-03-01" and trade["entry_price"] == pytest.approx(own.O["2024-03-01"])
    assert trade["exit_price"] == pytest.approx(own.C.iloc[-1]) and dates[trade["exit_date"]] >= own.index[-1]


@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_a_later_missing_day_leaves_earlier_weekly_rows_unchanged(selector):
    """A missing day moves the whole run off the legacy plan onto the core's own Weekly clock; the rows before it must
    not move. Both routes size a sequential Weekly entry at its decision close (it sized at the fill price on the
    core's own clock: a later missing bar changed earlier entry sizes)."""
    frame = _frame(rows=160)
    build = lambda: [_strategy(bar_size="weekly", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", max_positions=3,
                               qty_type="percent", quantity=0.3)]
    options = {**OPTIONS, "core": "rust_only", "selector_mode": selector}
    if selector == "sequential":
        options.pop("allocator_mode")
    whole = run_backtest(build(), frame, 1e5, options)
    dates = frame.index.get_level_values(0)
    for hole_row in (60, 120):
        day = pd.bdate_range("2024-01-02", periods=160)[hole_row]
        cut = run_backtest(build(), frame.loc[~((frame.index.get_level_values(1) == "GAP") & (dates == day))], 1e5,
                           options)
        assert cut["core_path"] == "rust"
        np.testing.assert_array_equal(np.asarray(cut["equity_curve"])[:hole_row],
                                      np.asarray(whole["equity_curve"])[:hole_row])
        before = lambda result: sorted((t["entry_date"], t["symbol"], t["shares"]) for t in result["trades"]
                                       if t["entry_date"] < hole_row)
        assert before(cut) == before(whole) and len(before(whole)) > 0
    # the Python engine (one plan for both frames) sizes those entries the same way
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = run_backtest(build(), frame.loc[~((frame.index.get_level_values(1) == "GAP") & (dates == day))],
                                 1e5, {**options, "core": "python"})
    np.testing.assert_allclose(np.asarray(reference["equity_curve"])[:hole_row],
                               np.asarray(cut["equity_curve"])[:hole_row], rtol=1e-12)


def _script(tmp_path, frame, strategy, core):
    from photontest.realtest_execution import run_rts
    frame.to_csv(tmp_path / "bars.csv", index=False)
    path = tmp_path / "book.rts"
    path.write_text(f"Settings:\n    DataFile: bars.csv\n    AccountSize: 100000\n    StartDate: {frame.date.min()}\n    EndDate: Latest\n{strategy}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_rts(path, engine_options={"core": core})
    dates = sorted(set(frame.date))
    return result, [(t["symbol"], dates[t["entry_date"]], dates[min(t["exit_date"], len(dates) - 1)]) for t in result.results[0]["trades"]]


@pytest.mark.parametrize("core", ["rust_only", "python"])
@pytest.mark.parametrize("clock, turn", [("Weekly", "2023-06-02"), ("Monthly", "2023-06-30")])
def test_a_place_freed_at_the_close_is_taken_at_the_same_close(tmp_path, clock, turn, core):
    """One place, held by A until June: B is bought at the close that sells A, not a week or a month later."""
    days = pd.bdate_range("2023-01-02", "2023-12-29")
    price = lambda symbol, month: (100 if month <= 5 else 90) if symbol == "A" else (50 if month < 5 else 60)
    frame = pd.DataFrame([(f"{day:%Y-%m-%d}", symbol, *[price(symbol, day.month)] * 4, 1e6) for day in days for symbol in "AB"],
                         columns="date symbol open high low close volume".split())
    _, trades = _script(tmp_path, frame, f"""Strategy: S
    Side: Long
    BarSize: {clock}
    EntrySetup: (Symbol = $A and C > 95) or (Symbol = $B and C > 55)
    ExitRule: Symbol = $A and C < 95
    EntryTime: ThisClose
    ExitTime: ThisClose
    QtyType: Percent
    Quantity: 50
    MaxPositions: 1
""", core)
    assert [(symbol, bought) for symbol, bought, _ in trades][1:] == [("B", turn)] and trades[0][2] == turn


def test_a_monthly_stock_beside_a_coin_trades_in_months_that_begin_on_a_weekend(tmp_path):
    """Bought at each month's first open and sold a month later, alone and beside a coin with weekends (on the Python engine)."""
    stock, coin = (pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "symbol": name, "open": 100., "high": 100., "low": 100., "close": 100., "volume": 1e6})
                   for days, name in ((pd.bdate_range("2023-01-02", "2023-12-29"), "STK"), (pd.date_range("2023-01-02", "2023-12-31"), "COIN")))
    strategy = """Strategy: S
    Side: Long
    BarSize: Monthly
    EntrySetup: Symbol = $STK
    ExitRule: BarsHeld >= 1
    QtyType: Percent
    Quantity: 50
"""
    _, alone = _script(tmp_path, stock, strategy, "rust")
    _, beside = _script(tmp_path, pd.concat([stock, coin]).sort_values(["date", "symbol"]), strategy, "rust")
    assert [bought for _, bought, _ in beside] == [bought for _, bought, _ in alone] and len(alone) > 4


def test_a_weekly_script_on_hourly_bars_trades_as_the_same_rule_in_python(tmp_path):
    """By hand: a week on bars around the clock ends on Sunday at midnight, so every buy and sale is at the first open of a Monday."""
    from photontest.realtest_execution import run_rts
    rng, hours = np.random.default_rng(5), pd.date_range("2024-01-01", periods=24 * 70, freq="h")  # January 1, 2024 is a Monday
    close = np.round(50 * np.exp(np.cumsum(rng.normal(0, .01, len(hours)))), 2)
    bars = pd.DataFrame({"O": np.r_[close[0], close[:-1]], "C": close, "V": 1000.}, index=pd.MultiIndex.from_product([hours, ["AAA"]], names=["date", "symbol"]))
    bars["H"], bars["L"] = bars[["O", "C"]].max(axis=1), bars[["O", "C"]].min(axis=1)
    rule = dict(entry_setup="C > C[1]", exit_rule="BarsHeld >= 1")
    table = pd.DataFrame({"date": hours.strftime("%Y-%m-%d"), "time": hours.strftime("%H:%M"), "symbol": "AAA", **{
        name: bars[letter].to_numpy() for name, letter in zip(("open", "high", "low", "close", "volume"), "OHLCV")}})
    table.to_csv(tmp_path / "bars.csv", index=False)
    (tmp_path / "book.rts").write_text("""Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: Start
Settings:
    BarSize: Hourly
Strategy: S
    Side: Long
    BarSize: Weekly
    EntrySetup: C > C[1]
    ExitRule: BarsHeld >= 1
    QtyType: Shares
    Quantity: 10
""")
    bars.attrs.update(timeframe="1h", bar_label="start")
    days = lambda result: [(t["entry_date"], t["exit_date"]) for t in result["trades"]]
    found = [days(run_rts(tmp_path / "book.rts", engine_options={"core": core}).results[0]) for core in ("rust_only", "python")]
    found.append(days(run_backtest([_strategy(decision_timeframe="1w", **rule)], bars, 1e5, {"timeframe": "1h", "core": "rust_only", "liquidate_on_end": True})))
    ends = close[167::168]
    by_hand = [168 * (week + 1) for week in range(1, 9) if ends[week] > ends[week - 1]]
    assert found[0] == found[1] == found[2] and set(row for row, _ in found[0]) <= set(by_hand) and len(found[0]) >= 3
    assert all((sold - bought) == 168 for bought, sold in found[0][:-1])
    live = [_strategy(bar_size="weekly", decision_timeframe="1w", **rule)]  # as the script writes it
    dispatch._run_rust(live, bars, 1e5, {"timeframe": "1h", "_live_step": True})  # tests/test_live_new_shapes.py: the orders


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("clock", ["weekly", "monthly"])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_a_size_reads_the_strategys_own_equity(clock, timing, live):
    """S.Equity of a script is OwnEquity: 30 percent of it, worked out from the trades before, at the close of the decision."""
    build = lambda: [_strategy(bar_size=clock, entry_setup="C > C[1]", exit_rule="BarsHeld >= 1", quantity_expr="0.3 * OwnEquity / C", symbols=["AAA"],
                               entry_time=timing, exit_time=timing),
                     _strategy(name="D", entry_setup="C < C[3]", exit_rule="BarsHeld >= 4", quantity=50, symbols=["GAP"])]
    frame = _frame()
    if live:
        dispatch._run_rust(build(), frame, 1e5, {**OPTIONS, "_live_step": True})  # tests/test_live_new_shapes.py: the orders
        return
    rust, python = (run_backtest(build(), frame, 1e5, {**OPTIONS, "core": core}) for core in ("rust_only", "python"))
    report = compare_results(python, rust, kind="case", exact=True)
    assert report.passed, report.text()
    trades = [t for t in rust[0]["trades"] if t["symbol"] == "AAA"]
    closes, equity = frame.xs("AAA", level=1).C.to_numpy(), 1e5  # one account
    for trade in trades:
        decided = trade["entry_date"] - (timing == "next_open")
        assert trade["shares"] == pytest.approx(0.3 * equity / closes[decided], rel=1e-5)
        equity += trade["shares"] * (trade["exit_price"] - trade["entry_price"])
    assert len(trades) >= 2


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("clock", ["weekly", "monthly"])
def test_an_ordinary_strategy_beside_a_target_strategy_trades_as_alone(clock, live):
    ordinary = lambda: _strategy(bar_size=clock, entry_setup="C > C[1]", exit_rule="BarsHeld >= 1")
    target = lambda: AdvancedStrategy(name="T", side="long", position_mode="target", entry_setup="", exit_rule="", entry_time="next_open", qty_type="shares", quantity_expr="if(C > MA(C, 20), 30, 0)")
    frame, options = _frame(), {**OPTIONS, "core": "rust_only"}
    if live:
        dispatch._run_rust([ordinary(), target()], frame, 1e6, {**options, "_live_step": True})  # tests/test_live_new_shapes.py: the orders
        return
    both = run_backtest([ordinary(), target()], frame, 1e6, options)
    alone, = _rows(run_backtest([ordinary()], frame, 1e6, options))
    targets, = _rows(run_backtest([target()], frame, 1e6, options))
    trades = lambda row: [(t["symbol"], t["entry_date"], t["exit_date"], t["shares"], t["exit_price"]) for t in row["trades"]]
    fills = lambda row: [(f["symbol"], f["bar_index"], f["signed_quantity"], f["execution_price"]) for f in row["target"]["fills"]]
    assert trades(both[0]) == trades(alone) and fills(both[1]) == fills(targets) and len(trades(alone)) > 4 and len(fills(targets)) > 20
    python = run_backtest([ordinary(), target()], frame, 1e6, {**OPTIONS, "core": "python"})
    np.testing.assert_allclose(both[-1]["equity_curve"], python[-1]["equity_curve"], rtol=1e-9)


def _rows(result):
    return result if isinstance(result, list) else [result]
