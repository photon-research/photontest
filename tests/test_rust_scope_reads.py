"""Rust core scope and read gaps the crypto book hit (docs/plans/MISSING_FUNCTIONALITY_PLAN_2026-11-17.md batch 3).

Each construct ran on the Python core and made the Rust core refuse; the Rust core must now run it and equal Python.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")


def _frame(days=120, symbols=("AAA", "BBB", "CCC", "DDD")):
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for k, symbol in enumerate(symbols):
        close = 100 * np.exp(np.cumsum(rng.normal(0.001 * (k - 1), 0.02, days)))
        for d, c in zip(dates, close):
            rows.append(dict(date=d, symbol=symbol, O=c * (1 + rng.normal(0, 0.003)), H=c * 1.01, L=c * 0.99, C=c,
                             V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


OPTIONS = {"selector_mode": "realtest", "liquidate_on_end": True}


def _equal_on_rust(strategies, options=None, frame=None):
    from photontest.engine.rust.compare import compare_results
    options = {**OPTIONS, **(options or {})}
    frame = _frame() if frame is None else frame
    reference = run_backtest(strategies, frame, 100000.0, {**options, "core": "python"})
    result = run_backtest(strategies, frame, 100000.0, {**options, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    return reference


def _trades(result, name):
    rows = result if isinstance(result, list) else [result]
    return [t for r in rows if r.get("strategy_name") == name for t in r.get("trades") or []]


def _rts(tmp_path, body, core, late_first=False):
    from photontest.realtest_execution import run_rts
    frame = _frame().reset_index()
    if late_first:  # the first symbol is listed 30 days late
        frame = frame[~((frame.symbol == "AAA") & (frame.date < frame.date.min() + pd.Timedelta(days=30)))]
    tmp_path.mkdir(parents=True, exist_ok=True)
    csv = tmp_path / "bars.csv"
    pd.DataFrame({"Date": frame.date.dt.strftime("%m/%d/%Y"), "Symbol": frame.symbol, "Open": frame.O,
                  "High": frame.H, "Low": frame.L, "Close": frame.C, "Volume": frame.V}).to_csv(csv, index=False)
    text = f"""Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full
    SaveAs: scope.rtd

Settings:
    DataFile: scope.rtd
    AccountSize: 100000
{body}"""
    script = tmp_path / "scope.rts"
    script.write_text(text)
    return run_rts(script, source_text=text, file_bindings={str(csv): str(csv)},
                   engine_options={"core": core}, output_dir=str(tmp_path / f"out_{core}")).results


def _rts_equal(tmp_path, body, late_first=False):
    from photontest.engine.rust.compare import compare_results
    reference = _rts(tmp_path, body, "python", late_first)
    result = _rts(tmp_path, body, "rust", late_first)
    port = result[-1]
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    return reference


def test_a_stats_group_scope_reads_the_groups_shares_on_rust(tmp_path):
    """A group opposite-side rule: Shorts may not open a symbol a long strategy of the group holds."""
    def strategy(name, side, setup):
        return f"""
Strategy: {name}
    Side: {side}
    EntrySetup: {setup}
    ExitRule: BarsHeld >= 7
    MaxPositions: 2
    QtyType: Percent
    Quantity: 10
"""
    body = (strategy("LongA", "Long", "BarNum > 10 and C > MA(C, 10)")
            + strategy("LongB", "Long", "BarNum > 10 and C > MA(C, 20)")
            + strategy("Shorts", "Short", "BarNum > 10 and C < MA(C, 5) and Shares = 0 and Extern(@longs, Shares = 0)")
            + "\nStatsGroup: longs\n    Using: LongA, LongB\n")
    reference = _rts_equal(tmp_path, body)
    assert _trades(reference, "Shorts") and _trades(reference, "LongA")
    ungated = _rts(tmp_path / "ungated", body.replace(" and Extern(@longs, Shares = 0)", ""), "python")
    assert len(_trades(ungated, "Shorts")) > len(_trades(reference, "Shorts"))  # the rule blocked some shorts


def test_a_max_new_pos_formula_reading_breadth_runs_on_rust(tmp_path):
    """MaxNewPos follows the share of symbols above their 10-day average (a
    cross-sectional Data item, the same on every symbol)."""
    body = """
Data:
    breadth: #avg(C > MA(C, 10))

Strategy: Hedge
    Side: Short
    EntrySetup: BarNum > 12
    ExitRule: BarsHeld >= 4
    MaxPositions: 4
    MaxNewPos: IIF(breadth > 0.5, 0, 2)
    QtyType: Percent
    Quantity: 5
"""
    reference = _rts_equal(tmp_path, body)
    assert _trades(reference, "Hedge")
    late = _rts_equal(tmp_path / "late", body, late_first=True)  # symbol 0 (Python's reading symbol) late
    assert _trades(late, "Hedge")
    always = _rts(tmp_path / "always", body.replace("IIF(breadth > 0.5, 0, 2)", "2"), "python")
    assert len(_trades(always, "Hedge")) > len(_trades(reference, "Hedge"))  # breadth closed the gate


def _brake_book(field_lines, hold_qty=40):
    """Hold buys AAA at bar 3 and keeps it; Probe buys the others from bar 40 under a drawdown brake."""
    return f"""
Strategy: Hold
    Side: Long
    EntrySetup: Symbol = $AAA and BarNum = 3
    ExitRule: False
    MaxPositions: 1
    QtyType: Percent
    Quantity: {hold_qty}

Strategy: Probe
    Side: Long
    EntrySetup: Symbol <> $AAA and BarNum >= 40 and C > MA(C, 5){field_lines.get("setup", "")}
{field_lines.get("extra", "")}    ExitRule: BarsHeld >= 5
    MaxPositions: 3
    QtyType: Percent
    Quantity: 10
{field_lines.get("group", "")}"""


@pytest.mark.parametrize("lines", [
    {"setup": " and Combined(S.DDPct) < 0.03"},
    {"extra": "    EntrySkip: Combined(S.DDPct) > 0.03\n"},
    {"extra": "    MaxNewPos: IIF(Combined(S.DDPct) > 0.03, 0, 2)\n"},
])
def test_a_drawdown_brake_in_any_decision_field_runs_on_rust(tmp_path, lines):
    reference = _rts_equal(tmp_path, _brake_book(lines))
    assert _trades(reference, "Probe")
    free = _rts(tmp_path / "free", _brake_book({}), "python")
    assert len(_trades(free, "Probe")) > len(_trades(reference, "Probe"))  # the brake held some entries
