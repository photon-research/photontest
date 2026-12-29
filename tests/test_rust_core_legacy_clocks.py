"""Plan 543 row 37(a, b) (P4-b2): Weekly and Monthly strategy clocks on a Daily test, and Extern(~Weekly/~Monthly)
reads on a plain Daily book, run [PY]'s own legacy plans (strategy_clock.build_strategy_clock_plan over the daily
dates; expression_preparation's unscheduled path) as native clocks on Rust, when no symbol misses a day after its
first bar. Rust (core="rust") == Python loop,
compare_results exact, Rust path asserted. [PY]'s market-order clock slice (no entry limits/stops) stays an error on
both cores (same text)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = {"data_validation_mode": "off", "time_index_guard": "off", "timeframe": "1d", "bar_core": "off",
           "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True, "qty_round_step": 0}


def _frame(rows=260, seed=7, holes=False):
    """Three symbols over business days, one listing late; ``holes``: one misses a month and scattered days."""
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
        frames.append(f)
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


def test_missing_days_keep_the_earlier_route():
    """A symbol missing days after its first bar: [PY]'s unscheduled path decides, carries and exits around them in
    its own way (an exit on a decision day without the symbol's bar fills at its last close), not ported; the run
    keeps its earlier route (Monthly: refused, Python runs it)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_backtest(CASES["monthly_market"](), _frame(holes=True), 1e5, {**OPTIONS, "core": "rust"})
    row = out[0] if isinstance(out, list) else out
    assert row["core_path"] == "python"
    assert "strategy clock 1mo on a 1d test" in row["core_fallback"]["reason"]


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
