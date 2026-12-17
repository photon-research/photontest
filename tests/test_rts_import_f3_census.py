"""Importer fixes ranked by the F3 real-script census, each settled against native RealTest 2.0.99.22.

Native cases and answers: docs/plans/core_step_sessions/realtest_settlement_20261005_importer/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from photontest.loader import load_raw
from photontest.normalize import normalize_expression
from photontest.realtest_execution import _apply_execution_config_overrides
from photontest.realtest_math import round_to_step
from photontest.rts_import import REALTEST_UNLIMITED_POSITIONS, import_rts, normalize_imported_rts_expression

DAYS = ["2024-01-%02d" % d for d in (2, 3, 4, 5, 8, 9, 10, 11, 12, 15)]


def _errors(notes):
    return [note for note in notes if note.level == "error"]


def _write(tmp_path: Path, text: str, name: str = "case.rts") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _prices(path: Path, symbols=("AAA",)) -> Path:
    rows = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for i, day in enumerate(DAYS):
        for k, symbol in enumerate(symbols):
            c = 100.0 * (k + 1) + i
            rows.append(f"{day},{symbol},{c},{c + 1},{c - 1},{c},100000")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _run_trades(tmp_path: Path, script: str) -> list[tuple[int, float, int]]:
    """Import and run a one-symbol Daily case through the imported-RTS execution path."""
    import photontest.realtest_execution as rx

    _prices(tmp_path / "prices.csv")
    source = _write(tmp_path, script)
    cfg, notes = import_rts(source)
    assert not _errors(notes), _errors(notes)
    data = rx.load_ohlcv_csv(tmp_path / "prices.csv", **rx._csv_loader_options(source, {}, cfg))
    cfg, _ = rx._apply_execution_config_overrides(cfg, manifest={}, data_columns=list(data.columns))
    results = rx._run_photon(cfg, {"initial_capital": 100000.0}, data)
    return [(int(t["entry_date"]), float(t["entry_price"]), int(t["exit_date"]))
            for r in results if r.get("strategy_name") != "PORTFOLIO" for t in r.get("trades") or []]


CASE_HEAD = """Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: prices.csv
    StartDate: Earliest
    EndDate: Latest

Settings:
    BarSize: Daily
    StartDate: 2024-01-02
    EndDate: 2024-01-15
    AccountSize: 100000
"""


def _strategy(setup: str, exit_rule: str | None = "BarsHeld >= 1", kind: str = "Strategy", extra: str = "") -> str:
    lines = [f"{kind}: S", "    Side: Long", f"    EntrySetup: {setup}"]
    if exit_rule is not None:
        lines.append(f"    ExitRule: {exit_rule}")
    lines += ["    EntryTime: NextOpen", "    ExitTime: NextOpen", "    Quantity: 10", "    QtyType: Shares",
              "    Commission: 0", "    Slippage: 0", *("    " + line for line in extra.splitlines() if line)]
    return "\n".join(lines) + "\n"


# ── item 1: static resolver ────────────────────────────────────────────────────────────────


def test_static_iif_and_any_case_functions_resolve_max_positions(tmp_path: Path) -> None:
    # Native a_iif_true / a_iif_eq: the static condition selects its branch.
    path = _write(tmp_path, """
Data:
    use_alt: True
    mode: 2
    pool_size: IIF(use_alt, 20, 35)
    slot_scale: (2 + (pool_size/80))/3
    top_n: 3

Strategy: A
    EntrySetup: C > 0
    ExitRule: BarsHeld >= 1
    MaxPositions: round(8 * slot_scale, 0)

Strategy: B
    EntrySetup: C > 0
    ExitRule: BarsHeld >= 1
    MaxPositions: Max(1, Round(top_n, 0)) + if(mode = 2, 1, 0) + MIN(0, 5)

Strategy: C
    EntrySetup: C > 0
    ExitRule: BarsHeld >= 1
    MaxPositions: Round(6 * slot_scale, 0)
""")
    cfg, notes = import_rts(path)
    assert not _errors(notes)
    by_name = {s["name"]: s["max_positions"] for s in cfg["strategies"]}
    # Round(x, 0) keeps x (a_round_*); 4.5 positions allow 5 (a_maxpos_round).
    assert by_name == {"A": 6, "B": 4, "C": 5}


@pytest.mark.parametrize(("value", "expected"), [("2.5", 3), ("3.2", 3), ("3.7", 4), ("4.5", 5)])
def test_fractional_max_positions_rounds_half_up(tmp_path: Path, value: str, expected: int) -> None:
    # Native a_maxpos_25/32/37/round: 3, 3, 4 and 5 positions.
    path = _write(tmp_path, f"Strategy: S\n    EntrySetup: C > 0\n    ExitRule: 1\n    MaxPositions: {value}\n")
    cfg, notes = import_rts(path)
    assert not _errors(notes)
    assert cfg["strategies"][0]["max_positions"] == expected


def test_runtime_iif_condition_still_refuses_max_positions(tmp_path: Path) -> None:
    path = _write(tmp_path, """
Data:
    flag: C > O

Strategy: S
    EntrySetup: C > 0
    ExitRule: 1
    MaxPositions: IIF(flag, 4, 5)
""")
    cfg, notes = import_rts(path)
    assert cfg["strategies"][0]["max_positions"] == REALTEST_UNLIMITED_POSITIONS
    assert any("Could not safely resolve MaxPositions" in note.message for note in _errors(notes))


def test_realtest_round_step_zero_leaves_value_unchanged() -> None:
    # Native a_round_25 / a_round_45 / a_round_m25 / a_round_series0 / a_round_default.
    assert round_to_step(2.5, 0) == 2.5
    assert round_to_step(-2.5, 0) == -2.5
    assert round_to_step(4.5) == 5.0
    assert round_to_step(-1.5, 1, -1) == -1.0
    assert list(round_to_step([100.5, 101.5], 0)) == [100.5, 101.5]


def test_static_if_selects_branch_in_library_formulas(tmp_path: Path) -> None:
    path = _write(tmp_path, """
Parameters:
    live_mode: 1

Library:
    ExpAll: Combined(PositionSum(Side * FillFraction) + OrderSum(Side * FillFraction))
    NetExpLive: OrderSum(Side * FillFraction)
    NetExp: IIF(live_mode = 1, NetExpLive, ExpAll)
    gate: IIF(C > O, 1, 2)

Strategy: S
    EntrySetup: C > 0
    SetupSkip: NetExp > 1
    ExitRule: 1
""")
    cfg, notes = import_rts(path)
    assert not _errors(notes)
    assert cfg["library"]["NetExp"] == "NetExpLive"
    assert cfg["library"]["gate"].startswith("if(")
    # L4.4: the rt-run path runs the imported aliases as written (as run_rts does); no text rewrite.
    executed, _ = _apply_execution_config_overrides(cfg, manifest={}, data_columns=[])
    assert "setupskip_netexp_source" not in executed.get("engine_options", {})
    assert executed["library"]["NetExp"] == "NetExpLive"
    assert executed["strategies"][0]["setup_skip"] == cfg["strategies"][0]["setup_skip"]


# ── item 2: several Import recipes and SymInfoFile ─────────────────────────────────────────


def _multi_import(tmp_path: Path, syminfo: str | None, settings: str = "\nSettings:\n    DataFile: m40.rtd\n") -> Path:
    for name in ("m10.csv", "m40.csv"):
        _prices(tmp_path / name)
    blocks = []
    for name in ("m10", "m40"):
        blocks.append("Import:\n    DataSource: CSV\n    CSVFields: Date, Symbol, Open, High, Low, Close, Volume\n"
                      + (f"    SymInfoFile: {syminfo}\n" if syminfo else "")
                      + f"    CSVFile: {name}.csv\n    SaveAs: {name}.rtd\n")
    return _write(tmp_path, "\n".join(blocks) + settings + "\nStrategy: S\n    EntrySetup: C > 0\n    ExitRule: 1\n")


def test_several_import_recipes_require_settings_datafile(tmp_path: Path) -> None:
    _cfg, notes = import_rts(_multi_import(tmp_path, None, settings=""))
    assert any("Specify Settings DataFile" in note.message for note in _errors(notes))
    assert not any("the last recipe" in note.message for note in notes)


def test_settings_datafile_selects_its_import_recipe(tmp_path: Path) -> None:
    cfg, notes = import_rts(_multi_import(tmp_path, None, "\nSettings:\n    DataFile: m10.rtd\n"))
    assert not _errors(notes)
    assert cfg["data_source"] == str((tmp_path / "m10.csv").resolve())
    _cfg, notes = import_rts(_multi_import(tmp_path, None, "\nSettings:\n    DataFile: other.rtd\n"))
    assert any("names no single Import SaveAs" in note.message for note in _errors(notes))


def test_bound_settings_datafile_keeps_authored_recipe_selection(tmp_path: Path) -> None:
    source = _multi_import(tmp_path, None, "\nSettings:\n    DataFile: m10.rtd\n")
    cfg, notes = import_rts(source, file_bindings={"m10.rtd": tmp_path / "m10.csv"})
    assert not _errors(notes), _errors(notes)
    assert cfg["data_source"] == str((tmp_path / "m10.csv").resolve())
    assert any("the test reads m10.rtd" in note.message for note in notes)


def test_bound_descriptive_syminfo_file_is_accepted(tmp_path: Path) -> None:
    syminfo = tmp_path / "local_syminfo.csv"
    syminfo.write_text("Symbol,Name,Type,Exchange,Currency,Shares,Float,PointValue,TickSize,Margin\n"
                       "AAA,AAA,crypto,Binance USD-M Futures,USDT,0,0,1,0,0\n")
    authored = r"H:\research_data\binance_syminfo.csv"
    result = load_raw(_multi_import(tmp_path, authored), file_bindings={authored: syminfo})
    assert not _errors(result.notes)
    assert any("SymInfoFile merged" in note.message for note in result.notes)


@pytest.mark.parametrize(("column", "value", "reason"), [
    ("PointValue", "50", "requires Type beginning Fut"),
    ("TickSize", "invalid", "TickSize must be"),
])
def test_unproved_or_malformed_syminfo_economics_refuse(tmp_path: Path, column: str, value: str, reason: str) -> None:
    (tmp_path / "syminfo.csv").write_text(f"Symbol,{column}\nAAA,{value}\n")
    _cfg, notes = import_rts(_multi_import(tmp_path, "syminfo.csv"))
    assert any(reason in note.message for note in _errors(notes))


@pytest.mark.parametrize(("column", "value"), [("Type", "Futures"), ("PriceMult", "100"), ("TickSize", "0.0001")])
def test_native_settled_syminfo_economics_are_retained(tmp_path: Path, column: str, value: str) -> None:
    (tmp_path / "syminfo.csv").write_text(f"Symbol,{column}\nAAA,{value}\n")
    cfg, notes = import_rts(_multi_import(tmp_path, "syminfo.csv"))
    assert not _errors(notes)
    assert cfg["engine_options"]["realtest_data_bindings"]["economics"] is True


def test_missing_syminfo_file_asks_for_a_binding(tmp_path: Path) -> None:
    _cfg, notes = import_rts(_multi_import(tmp_path, r"H:\research_data\binance_syminfo.csv"))
    assert any("SymInfoFile is missing; bind it" in note.message for note in _errors(notes))


# ── item 3: Daily BarDate and the script's own PeriodSelected ─────────────────────────────


def test_daily_bardate_entry_matches_native_dates(tmp_path: Path) -> None:
    # Native c_bardate_entry: setups 20240108/09 enter at the next opens 105 and 106.
    trades = _run_trades(tmp_path, CASE_HEAD + "\n" + _strategy("BarDate >= 20240108 and BarDate < 20240110"))
    assert trades == [(5, 105.0, 6), (6, 106.0, 7)]


def test_daily_bardate_data_gate_matches_native_dates(tmp_path: Path) -> None:
    # Native c_bardate_data_gate: gate from 20240111; entries 0112 (108) and 0115 (109).
    script = CASE_HEAD + "\nData:\n    start: 20240111\n    gate: BarDate >= start\n\n" + _strategy("gate")
    assert [trade[:2] for trade in _run_trades(tmp_path, script)] == [(8, 108.0), (9, 109.0)]


def test_own_periodselected_item_is_executed_as_written(tmp_path: Path) -> None:
    # Native c_periodselected_user: the script's item gates entries from 20240110.
    script = CASE_HEAD + "\nData:\n    PeriodSelected: BarDate >= 20240110\n\n" + _strategy("PeriodSelected")
    assert [trade[:2] for trade in _run_trades(tmp_path, script)] == [(7, 107.0), (8, 108.0), (9, 109.0)]


def test_weekly_bardate_and_undefined_periodselected_stay_refused(tmp_path: Path) -> None:
    weekly = _write(tmp_path, "Settings:\n    BarSize: Weekly\n\n" + _strategy("BarDate > 20240101"), "w.rts")
    undefined = _write(tmp_path, _strategy("PeriodSelected"), "p.rts")
    for path in (weekly, undefined):
        _cfg, notes = import_rts(path)
        assert "_portfolio.date_context" in [note.path for note in _errors(notes)]


# ── item 4: omitted ExitRule ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["Strategy", "Benchmark"])
def test_omitted_exit_rule_holds_to_the_end_like_native(tmp_path: Path, kind: str) -> None:
    # Native d_strategy_no_exitrule / d_bench_no_exitrule: one entry at 101, held to the end.
    script = CASE_HEAD + "\n" + _strategy("BarNum = 1", exit_rule=None, kind=kind)
    _prices(tmp_path / "prices.csv")
    assert not _errors(load_raw(_write(tmp_path, script, "v.rts")).notes)
    assert _run_trades(tmp_path, script) == [(1, 101.0, 9)]


# ── item 5: runtime errors become import refusals ──────────────────────────────────────────


def test_entry_setup_netexp_alias_is_refused_at_import(tmp_path: Path) -> None:
    path = _write(tmp_path, """
Library:
    NetExp: Combined(OrderSum(Side * FillFraction) + PositionSum(Side * FillFraction))

Strategy: S
    EntrySetup: C > 0 or NetExp > 1.5
    ExitRule: 1
""")
    _cfg, notes = import_rts(path)
    assert any("EntrySetup is decided before position, order and trade state" in note.message
               for note in _errors(notes))


def test_percentrank_with_bar_dependent_count_is_refused_at_import(tmp_path: Path) -> None:
    # min(BarNum, n) imports since E2 (available-bar windows, native g_pr_minbn); a count
    # that varies by bar in another way (native g_pr_max2: n/a on bar 1) is still refused.
    path = _write(tmp_path, """
Data:
    n: 5
    fixed: PercentRank(C, n)
    growing: PercentRank(C, min(BarNum, 182))
    floored: PercentRank(C, Max(2, Min(BarNum, 182)))

Strategy: S
    EntrySetup: fixed > 50 and growing > 50 and floored > 50
    ExitRule: 1
""")
    _cfg, notes = import_rts(path)
    errors = _errors(notes)
    assert [note.path for note in errors] == ["_portfolio.library.floored"]
    assert "varies by bar in another way" in errors[0].message


# ── item 6: #OnePerDate ────────────────────────────────────────────────────────────────────


def test_oneperdate_symbol_extern_is_the_plain_extern() -> None:
    # Native f_oneperdate_extern{,_gap,_ma} equal f_extern_plain{,_gap} / f_extern_ma.
    lowered = normalize_imported_rts_expression("#OnePerDate Extern($BTCUSDT, MA(C, 3))", resolve_functions=True)
    assert lowered.casefold() == normalize_imported_rts_expression(
        "Extern($BTCUSDT, MA(C, 3))", resolve_functions=True).casefold()


def test_oneperdate_on_a_symbol_formula_is_refused_with_native_reason() -> None:
    # Native f_oneperdate_c: #OnePerDate C returns 0 for every symbol.
    with pytest.raises(ValueError, match="returns 0 for every symbol"):
        normalize_expression("#OnePerDate C", source="realtest")
