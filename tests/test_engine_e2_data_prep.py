"""Engine batch E2: data-preparation gaps the importer batch exposed, settled against native
RealTest 2.0.99.22.

Native cases and answers: docs/plans/core_step_sessions/realtest_settlement_20261005_e2/.
Data (the cases' prices.csv): 15 Daily bars from 2024-01-02; AAA, CCC from bar 1 and BBB
listing on bar 6; non-monotone closes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from photontest.rts_import import import_rts

DAYS = ["2024-01-%02d" % d for d in (2, 3, 4, 5, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 22)]
PATTERN = [10, 14, 9, 12, 8, 15, 11, 7, 13, 6, 16, 5, 12, 10, 9]
SERIES = {"AAA": (100.0, 10.0, 0), "BBB": (200.0, 7.0, 5), "CCC": (300.0, 3.0, 0)}
SIX = {s: (100.0 * k, 1.0, 0) for k, s in enumerate(("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"), 1)}

HEAD = """Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: prices.csv
    StartDate: Earliest
    EndDate: Latest

Settings:
    BarSize: Daily
    StartDate: 2024-01-02
    EndDate: 2024-01-22
    AccountSize: 100000
"""


def _strategy(setup="0", exit_rule="BarsHeld >= 1", extra="", qty="10", qtytype="Shares") -> str:
    lines = ["Strategy: S", "    Side: Long", f"    EntrySetup: {setup}", f"    ExitRule: {exit_rule}",
             "    EntryTime: NextOpen", "    ExitTime: NextOpen", f"    Quantity: {qty}", f"    QtyType: {qtytype}",
             "    QtyRound: 0", "    Commission: 0", "    Slippage: 0", "    Compounded: False",
             *("    " + line for line in extra.splitlines() if line)]
    return "\n".join(lines) + "\n"


def _write(tmp_path: Path, body: str, series=SERIES) -> Path:
    rows = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for i, day in enumerate(DAYS):
        for sym, (base, step, first) in series.items():
            if i >= first:
                c = base + step * PATTERN[(i - first) % len(PATTERN)]
                rows.append(f"{day},{sym},{c},{c + 1},{c - 1},{c},{1000 + 10 * i}")
    (tmp_path / "prices.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    path = tmp_path / "case.rts"
    path.write_text(HEAD + body, encoding="utf-8")
    return path


def _errors(notes):
    return [note for note in notes if note.level == "error"]


def _run(path: Path, monkeypatch) -> tuple[list[tuple], dict[str, np.ndarray], list[str]]:
    """Import and run through the imported-RTS path; the trades and the prepared library."""
    import photontest.engine.run as engine_run
    import photontest.realtest_execution as rx

    captured: dict = {}
    resolve = engine_run.resolve_library

    def capture(*args, **kwargs):
        captured["mats"] = resolve(*args, **kwargs)
        captured["symbols"] = list(kwargs.get("symbols") or [])
        return captured["mats"]

    monkeypatch.setattr(engine_run, "resolve_library", capture)
    cfg, notes = import_rts(path)
    assert not _errors(notes), _errors(notes)
    data = rx.load_ohlcv_csv(path.parent / "prices.csv", **rx._csv_loader_options(path, {}, cfg))
    cfg, _ = rx._apply_execution_config_overrides(cfg, manifest={}, data_columns=list(data.columns))
    results = rx._run_photon(cfg, {"initial_capital": 100000.0}, data)
    dates = rx._date_strings(data)
    trades = sorted((t["symbol"], dates[int(t["entry_date"])], float(t["entry_price"]))
                    for r in results if r.get("strategy_name") != "PORTFOLIO" for t in r.get("trades") or [])
    return trades, captured["mats"], captured["symbols"]


def _values(mats, symbols, symbol: str, name: str = "val") -> list[float | None]:
    """A symbol's values from its first bar (native scans list a symbol from its listing)."""
    column = np.asarray(mats[name], dtype=float)[:, symbols.index(symbol)]
    first = SERIES[symbol][2]
    return [None if not np.isfinite(v) else round(float(v), 4) for v in column[first:]]


def _native(text: str) -> list[float | None]:
    return [None if v == "n/a" else float(v) for v in text.split()]


# Native scan rows (ObsV) per case for AAA and BBB (BBB from its own first bar).
NATIVE = {
    "Highest(H, min(BarNum, 4))": (
        "201 241 241 241 241 251 251 251 251 231 261 261 261 261 221",
        "271 299 299 299 299 306 306 306 306 292"),
    "Lowest(C, min(BarNum, 4))": (
        "200 200 190 190 180 180 180 170 170 160 160 150 150 150 150",
        "270 270 263 263 256 256 256 249 249 242"),
    "MA(V * C, min(BarNum, 4)) / 1000": (
        "200.0000 221.2000 212.0667 215.7000 212.5000 217.5250 224.7250 213.5500 228.8500 206.8250 "
        "222.6750 218.8250 218.3250 231.2250 213.8750",
        "283.5000 299.6900 293.5967 296.8775 295.7625 300.6675 307.1825 300.2225 312.6700 297.7650"),
}


@pytest.mark.parametrize("formula", sorted(NATIVE))
def test_avail_alias_windows_are_built_on_the_plain_run_path(tmp_path, monkeypatch, formula) -> None:
    # Item 1: the importer lowers these to highest_H_4_avail / lowest_C_4_avail /
    # ma_dollar_4_avail; the plain (no library data block) path had no such matrix.
    path = _write(tmp_path, f"\nData:\n    val: {formula}\n\n" + _strategy())
    _trades, mats, symbols = _run(path, monkeypatch)
    aaa, bbb = NATIVE[formula]
    np.testing.assert_allclose(np.array(_values(mats, symbols, "AAA"), dtype=float),
                               np.array(_native(aaa), dtype=float), rtol=1e-6)
    np.testing.assert_allclose(np.array(_values(mats, symbols, "BBB"), dtype=float),
                               np.array(_native(bbb), dtype=float), rtol=1e-6)


def test_avail_alias_on_the_direct_engine_path(monkeypatch) -> None:
    import pandas as pd

    import photontest.engine.run as run_module
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine import run_backtest

    captured: dict = {}

    class _Captured(Exception):
        pass

    def capture(_strategies, matrices, *_args, **_kwargs):
        captured.update(matrices)
        raise _Captured

    monkeypatch.setattr(run_module, "compile_portfolio", capture)
    closes = [10.0, 14.0, 9.0, 12.0]
    frame = pd.DataFrame({"date": pd.to_datetime(DAYS[:4]), "symbol": "AAA", "C": closes})
    for name in ("O", "H", "L"):
        frame[name] = frame["C"]
    frame["V"] = 1.0
    frame = frame.set_index(["date", "symbol"])[["O", "H", "L", "C", "V"]]
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C >= highest_H_3_avail",
                                exit_rule="False", qty_type="shares", quantity=1.0)
    with pytest.raises(_Captured):
        run_backtest(strategy, frame, 10_000.0, {"use_library_data_block": False})
    by_lower = {key.lower(): value for key, value in captured.items()}
    np.testing.assert_array_equal(by_lower["highest_h_3_avail"][:, 0], [10.0, 14.0, 14.0, 14.0])


def test_symbol_constant_on_a_plain_daily_run(tmp_path, monkeypatch) -> None:
    # Item 2, native s_symbol_daily: BBB alone, on its bar 2 (2024-01-10), enters next open 263.
    path = _write(tmp_path, "\n" + _strategy(setup="Symbol = $BBB and BarNum = 2"))
    trades, _mats, _symbols = _run(path, monkeypatch)
    assert trades == [("BBB", "2024-01-11", 263.0)]


@pytest.mark.parametrize(("formula", "aaa", "bbb"), [
    # g_pr_minbn: available-bar windows; one bar reads 1.
    ("PercentRank(C, min(BarNum, 4))",
     "1 100 0 66.6667 0 100 33.3333 0 66.6667 0 100 0 66.6667 33.3333 33.3333",
     "1 100 0 66.6667 0 100 33.3333 0 66.6667 0"),
    # g_pr_avg: a cross-sectional input still windows over each symbol's own bars.
    ("PercentRank(avgc, min(BarNum, 4))",
     "1 100 0 66.6667 0 100 66.6667 0 66.6667 0 100 33.3333 66.6667 66.6667 33.3333",
     "1 0 0 66.6667 0 100 33.3333 66.6667 66.6667 33.3333"),
    # g_hi_expr: a window function over an expression.
    ("Highest(C * 2 - 1, min(BarNum, 4))",
     "399 479 479 479 479 499 499 499 499 459 519 519 519 519 439",
     "539 595 595 595 595 609 609 609 609 581"),
    # g_hi_static: a static Data count.
    ("Highest(H, min(BarNum, lb))",
     "201 241 241 241 241 251 251 251 251 231 261 261 261 261 221",
     "271 299 299 299 299 306 306 306 306 292"),
    # g_roc_minbn equals g_roc_fixed: the offset needs n earlier bars.
    ("ROC(C, min(BarNum, 4))",
     "n/a n/a n/a n/a -10 4.1667 10.5263 -22.7273 27.7778 -36 23.8095 -11.7647 -4.3478 25 -26.9231",
     "n/a n/a n/a n/a -5.1852 2.3490 5.3232 -12.3239 13.6719 -20.6557"),
])
def test_min_barnum_counts_match_native(tmp_path, monkeypatch, formula, aaa, bbb) -> None:
    # Item 3.
    path = _write(tmp_path, f"\nData:\n    lb: 4\n    avgc: #avg C\n    val: {formula}\n\n" + _strategy())
    _trades, mats, symbols = _run(path, monkeypatch)
    assert _values(mats, symbols, "AAA") == _native(aaa)
    assert _values(mats, symbols, "BBB") == _native(bbb)


@pytest.mark.parametrize(("data", "message"), [
    # g_pr_max2: count 2 on bar 1 is n/a natively; g_pr_alias: a bar-varying Data count.
    ("val: PercentRank(C, Max(2, Min(BarNum, 4)))", "varies by bar in another way"),
    ("lb: min(BarNum, 4)\n    val: PercentRank(C, lb)", "varies by bar in another way"),
    ("val: EMA(C, min(BarNum, 4))", "not supported: native RealTest evaluates the count per bar"),
])
def test_other_bar_varying_counts_are_refused_at_import(tmp_path, data, message) -> None:
    path = _write(tmp_path, f"\nData:\n    {data}\n\n" + _strategy())
    errors = _errors(import_rts(path)[1])
    assert len(errors) == 1 and message in errors[0].message, errors


def test_setup_skip_candidate_own_fillfraction_is_refused_at_import(tmp_path) -> None:
    # Item 4: native n_own_15 enters all six 10% orders at 0.15 (the candidate's own
    # fraction) while n_os_15 (OrderSum) enters one; the forms differ, so refuse.
    body = "\nLibrary:\n    NetExpLive: Side * FillFraction\n    NetExp: NetExpLive\n\n" + _strategy(
        setup="BarNum = 2", qty="10", qtytype="Percent", extra="SetupSkip: NetExp > 0.15")
    errors = _errors(import_rts(_write(tmp_path, body, SIX))[1])
    assert [note.path for note in errors] == ["S.SetupSkip"]
    assert "candidate's own" in errors[0].message


def test_unused_string_data_item_is_dropped(tmp_path, monkeypatch) -> None:
    # Item 5, native t_string_unused: the test runs; the item has no effect.
    path = _write(tmp_path, '\nData:\n    sym: "$AAA"\n\n' + _strategy(setup="Symbol = $AAA and BarNum = 2"))
    trades, _mats, _symbols = _run(path, monkeypatch)
    assert trades == [("AAA", "2024-01-04", 190.0)]


def test_used_string_data_item_is_refused_at_import(tmp_path) -> None:
    # Native t_string_obs reads 4 for "$AAA"; t_string_symbol never matches Symbol = sym.
    path = _write(tmp_path, '\nData:\n    sym: "$BBB"\n\n' + _strategy(setup="Symbol = sym and BarNum = 2"))
    errors = _errors(import_rts(path)[1])
    assert [note.path for note in errors] == ["_portfolio.library.sym"]
