"""``photontest learn compare SCRIPT``: each named Strategy (or Template baseline) run alone on the same data,
bindings and holdout, one row each (META_PLAN M2). Also the sizing pattern: ``Quantity`` reading a Learn alias.

The guide example ``examples/columns/learn_filter.rts`` runs on the demo data (``make_demo_data.py``, written to a
temporary folder). Runs use the Python core unless a test names Rust, and a fit store in the temporary folder.
"""
from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest.realtest_execution as realtest_execution
from photontest.cli import main
from tests import learn_fixtures

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "columns" / "learn_filter.rts"


@pytest.fixture(autouse=True)
def _environment(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """The demo bars in tmp_path, and the ``--bind`` that points the example's DataFile at them."""
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(ROOT / "examples" / "columns" / "make_demo_data.py"))
    return ["--bind", f"columns_demo.csv={tmp_path / 'columns_demo.csv'}"]


def _rows(out: str) -> list[str]:
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("learn compare of "))
    assert lines[start + 1].split() == ["strategy", "NetProfit", "CAGR", "MaxDD", "Sharpe", "MAR", "Trades", "core"]
    return lines[start + 2:]


def test_compare_prints_one_row_per_strategy(demo, capsys):
    assert main(["learn", "compare", str(EXAMPLE), *demo, "--core", "python"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (f"learn compare of {EXAMPLE}: each strategy run alone on the same data, bindings "
                                   "and holdout (not the shared-capital portfolio run)")
    rows = _rows(out)
    assert [row.split()[0] for row in rows] == ["Base", "Filtered", "Sized"]
    assert all(row.endswith("  python") for row in rows)
    trades = [int(row.split()[6]) for row in rows]
    assert trades[0] > trades[1] > 0 and trades[2] > 0   # the filter skips some of the setup's trades


def test_strategies_limits_and_orders_the_rows(demo, capsys):
    assert main(["learn", "compare", str(EXAMPLE), *demo, "--core", "python", "--strategies", "filtered,Base"]) == 0
    assert [row.split()[0] for row in _rows(capsys.readouterr().out)] == ["Filtered", "Base"]


def test_a_name_that_is_neither_a_strategy_nor_a_template_is_an_error(demo, capsys):
    assert main(["learn", "compare", str(EXAMPLE), *demo, "--strategies", "Base,Nope"]) == 2
    err = capsys.readouterr().err
    assert "'Nope' is not a Strategy or Template of the script" in err and "Base, Filtered, Sized" in err


# --- the same data, bindings and holdout reach every job --------------------------------------------------------------

SCRIPT = """Settings:
    StartDate: Earliest
    EndDate: Latest

Data:
    IBS: (C - L) / (H - L)
    Setup: IBS < 0.5
    Odds: Learn(target = Barrier(0.03, 0.02, 5), features = [IBS, C / O - 1], rows = Setup, model = logistic, retrain = 20, window = 100)

Template: Common
    Side: Long
    EntrySetup: Setup
    ExitRule: BarsHeld >= 5
    QtyType: Percent
    Quantity: 20
    MaxPositions: 3

Strategy: Filtered
    Using: Common
    EntrySetup: Setup and Odds > 0.45

Strategy: Sized
    Using: Common
    Quantity: 10 + 40 * Max(0, Odds - 0.3)
"""


def _bars(path: Path) -> Path:
    panel = learn_fixtures.planted_edge(seed=3, days=400, symbols=6)
    rows, cols = np.nonzero(np.isfinite(panel.C))
    pd.DataFrame({"Date": panel.dates[rows].strftime("%Y-%m-%d"), "Symbol": np.asarray(panel.symbols)[cols],
                  **{name: np.round(getattr(panel, key)[rows, cols], 4) for name, key in
                     (("Open", "O"), ("High", "H"), ("Low", "L"), ("Close", "C"), ("Volume", "V"))}}
                 ).to_csv(path, index=False)
    return path


def _spy(monkeypatch) -> list:
    """Every run_rts result in this process: (last bar date, symbol count, strategy rows, trades)."""
    seen = []
    original = realtest_execution.run_rts

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        row = result.results[0]
        seen.append((pd.Timestamp(row["bar_dates"][-1]), len(row["symbols"]),
                     [str(item.get("strategy_name")) for item in result.results], copy.deepcopy(row["trades"])))
        return result

    monkeypatch.setattr(realtest_execution, "run_rts", spy)
    return seen


def test_data_and_holdout_reach_every_job_as_in_a_plain_test(tmp_path, capsys, monkeypatch):
    data = _bars(tmp_path / "bars.csv")
    script = tmp_path / "case.rts"
    script.write_text(SCRIPT)
    flags = ["--data", str(data), "--holdout-start", "2017-03-01", "--core", "python"]
    seen = _spy(monkeypatch)
    assert main(["-test", str(script), *flags]) == 0
    (plain,) = seen
    assert plain[0] < pd.Timestamp("2017-03-01")
    seen.clear()
    assert main(["learn", "compare", str(script), *flags]) == 0
    assert [row.split()[0] for row in _rows(capsys.readouterr().out)] == ["Filtered", "Sized"]
    assert len(seen) == 2 and all(run[:2] == plain[:2] for run in seen)
    assert [run[2] for run in seen] == [["Filtered"], ["Sized"]]


def test_a_template_runs_as_a_baseline_like_a_strategy_using_it(tmp_path, capsys, monkeypatch):
    data = _bars(tmp_path / "bars.csv")
    script = tmp_path / "case.rts"
    script.write_text(SCRIPT)
    baseline = tmp_path / "baseline.rts"
    baseline.write_text(SCRIPT.split("Strategy: Filtered")[0] + "Strategy: Common\n    Using: Common\n")
    seen = _spy(monkeypatch)
    flags = ["--data", str(data), "--core", "python"]
    assert main(["-test", str(baseline), *flags]) == 0
    assert main(["learn", "compare", str(script), *flags, "--strategies", "Common,Filtered"]) == 0
    rows = _rows(capsys.readouterr().out)
    assert rows[0].startswith("Common (template) ") and rows[1].startswith("Filtered ")
    expected, got = seen[0][3], seen[1][3]
    assert len(expected) > 5
    pd.testing.assert_frame_equal(pd.DataFrame(got), pd.DataFrame(expected))


# --- sizing by probability ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_quantity_reads_a_learn_alias_directly_and_sizes_as_written(tmp_path, monkeypatch, core):
    """``Quantity: 10 + 40 * Max(0, Odds - 0.3)`` (the guide's ``learn_filter.rts`` uses 0.5) trades exactly as the
    same formula through a Data item (the pattern of ``learn_forecast.rts``), and the size varies with the forecast."""
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    data = _bars(tmp_path / "bars.csv")
    direct = tmp_path / "direct.rts"
    direct.write_text(SCRIPT.replace("Strategy: Filtered\n    Using: Common\n    EntrySetup: Setup and Odds > 0.45\n\n",
                                     ""))
    through = tmp_path / "through.rts"
    through.write_text(direct.read_text().replace("    Odds: Learn(", "    Size: 10 + 40 * Max(0, Odds - 0.3)\n"
                                                  "    Odds: Learn(").replace("Quantity: 10 + 40 * Max(0, Odds - 0.3)",
                                                                             "Quantity: Size"))
    runs = [realtest_execution.run_rts(path, data=str(data), engine_options={"core": core})
            for path in (direct, through)]
    if core == "rust_only":
        assert all(run.core_path == "rust" for run in runs), [run.core_fallback for run in runs]
    trades = [pd.DataFrame(run.results[0]["trades"]) for run in runs]
    assert len(trades[0]) > 5
    pd.testing.assert_frame_equal(trades[0], trades[1])
    notional = trades[0]["entry_price"] * trades[0]["shares"]
    assert notional.max() > 1.3 * notional.min()   # the size follows the forecast, not one fixed percent


def test_the_help_lists_compare(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "learn compare SCRIPT" in " ".join(capsys.readouterr().out.split())


# --- Codex M2 review fixes -------------------------------------------------------------------------------------------


def test_compare_never_writes_a_bound_file_the_script_saves_to(tmp_path, capsys):
    # Review 1: SaveTradesAs: Trades.CSV with --bind trades.csv=sentinel.txt. A binding matches an output name in any
    # case; each run writes its outputs to its own temporary folder only.
    data = _bars(tmp_path / "bars.csv")
    script = tmp_path / "case.rts"
    script.write_text(SCRIPT.replace("    EndDate: Latest\n", "    EndDate: Latest\n    SaveTradesAs: Trades.CSV\n"))
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("KEEP ME\n")
    assert main(["learn", "compare", str(script), "--data", str(data), "--core", "python",
                 "--bind", f"trades.csv={sentinel}"]) == 0
    assert [row.split()[0] for row in _rows(capsys.readouterr().out)] == ["Filtered", "Sized"]
    assert sentinel.read_text() == "KEEP ME\n"
    assert not (tmp_path / "Trades.CSV").exists()


COMBINED = "Combined:\n    MaxPositions: 1\n\n"


def test_a_template_baseline_keeps_the_books_combined_settings(tmp_path, capsys, monkeypatch):
    # Review 3: the baseline is the hand-written Strategy: Common / Using: Common in the same book, Combined included.
    data = _bars(tmp_path / "bars.csv")
    text = SCRIPT.replace("Strategy: Filtered", COMBINED + "Strategy: Filtered", 1)
    script = tmp_path / "case.rts"
    script.write_text(text)
    baseline = tmp_path / "baseline.rts"
    baseline.write_text(text.split("Strategy: Filtered")[0] + "Strategy: Common\n    Using: Common\n")
    seen = _spy(monkeypatch)
    flags = ["--data", str(data), "--core", "python"]
    assert main(["-test", str(baseline), *flags]) == 0
    assert main(["learn", "compare", str(script), *flags, "--strategies", "Common"]) == 0
    expected, got = seen[0][3], seen[1][3]
    assert len(expected) > 5
    pd.testing.assert_frame_equal(pd.DataFrame(got), pd.DataFrame(expected))


def test_default_compare_has_one_solo_row_per_strategy_and_no_statsgroup_row(tmp_path, capsys):
    # Review 5: a StatsGroup is a shared-capital view of several strategies, not a solo run.
    data = _bars(tmp_path / "bars.csv")
    script = tmp_path / "case.rts"
    script.write_text(SCRIPT + "\nStatsGroup: Pair\n    Using: Filtered, Sized\n")
    assert main(["learn", "compare", str(script), "--data", str(data), "--core", "python"]) == 0
    assert [row.split()[0] for row in _rows(capsys.readouterr().out)] == ["Filtered", "Sized"]


def test_rows_on_different_cores_are_an_error(tmp_path, capsys):
    # Review 6: Rust refuses Extern(@Extra, S.Positions), so Extra falls back to Python while Base runs on Rust.
    pytest.importorskip("photon_rust_core")
    data = _bars(tmp_path / "bars.csv")
    block = ("    Side: Long\n    Quantity: 10\n    QtyType: Shares\n    MaxPositions: 1\n    EntrySetup: {setup}\n"
             "    ExitRule: BarsHeld >= 4\n")
    script = tmp_path / "mixed.rts"
    script.write_text("Settings:\n    StartDate: Earliest\n    EndDate: Latest\n\nStrategy: Base\n"
                      + block.format(setup="C > 0") + "\nStrategy: Extra\n"
                      + block.format(setup="C > 0 and Extern(@Extra, S.Positions) = 0"))
    assert main(["learn", "compare", str(script), "--data", str(data)]) == 1
    captured = capsys.readouterr()
    assert "Base: rust" in captured.err and "Extra: python" in captured.err and "--core python" in captured.err
    assert "learn compare of" not in captured.out   # no table that mixes the two cores
    assert main(["learn", "compare", str(script), "--data", str(data), "--core", "python"]) == 0


# --- Codex M2 fix check -----------------------------------------------------------------------------------------------

PLAIN = """Settings:
    StartDate: Earliest
    EndDate: Latest
    AccountSize: 100000
{settings}
{groups}Template: Common
    Side: Long
    QtyType: Shares
    Quantity: 10
    MaxPositions: 2
    EntrySetup: C > 0
    ExitRule: BarsHeld >= 4

Strategy: Base
    Using: Common
"""


def _plain_bars(path: Path) -> Path:
    dates = pd.bdate_range("2024-01-02", periods=12).strftime("%Y-%m-%d")
    pd.DataFrame([(day, symbol, 100.0, 101.0, 99.0, 100.0, 100000) for day in dates for symbol in ("ABC", "XYZ")],
                 columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(path, index=False)
    return path


def _trade_counts(out: str) -> dict[str, int]:
    return {row.split(" (template)")[0].split()[0]: int(row.split()[-2]) for row in _rows(out)}


def test_compare_binds_a_path_written_with_script_path_as_test_does(tmp_path, capsys):
    # Codex M2 fix check 2: DataFile: ?ScriptPath?/portable-bars.csv bound to a local file ran 16 trades in -test and
    # failed in compare ("Unknown RTS file binding"): compare read the script with the placeholder already expanded.
    data = _plain_bars(tmp_path / "local.csv")
    script = tmp_path / "case.rts"
    script.write_text(PLAIN.format(settings="    DataFile: ?ScriptPath?/portable-bars.csv", groups=""))
    bind = ["--bind", f"?ScriptPath?/portable-bars.csv={data}", "--core", "python"]
    assert main(["-test", str(script), *bind]) == 0
    capsys.readouterr()
    assert main(["learn", "compare", str(script), *bind, "--strategies", "Common,Base"]) == 0
    assert _trade_counts(capsys.readouterr().out) == {"Common": 6, "Base": 6}


@pytest.mark.parametrize("bound", ["?ScriptPath?/saved.csv", "?ScriptPath?/SAVED.csv", "{folder}/saved.csv"])
def test_compare_never_writes_a_bound_save_path_written_with_script_path(tmp_path, capsys, bound):
    # Codex M2 fix check 2: SaveTradesAs: ?ScriptPath?/saved.csv with that binding exited 1. Compare matches a binding
    # with a Save*As path after both are resolved (placeholders expanded, any case), and never writes the bound file.
    data = _plain_bars(tmp_path / "bars.csv")
    script = tmp_path / "case.rts"
    script.write_text(PLAIN.format(settings="    SaveTradesAs: ?ScriptPath?/saved.csv", groups=""))
    sentinel = tmp_path / "sentinel.csv"
    sentinel.write_text("KEEP ME\n")
    assert main(["learn", "compare", str(script), "--data", str(data), "--core", "python",
                 "--bind", f"{bound.format(folder=tmp_path)}={sentinel}"]) == 0
    assert _trade_counts(capsys.readouterr().out) == {"Base": 6}
    assert sentinel.read_text() == "KEEP ME\n" and not (tmp_path / "saved.csv").exists()


@pytest.mark.parametrize("group, capped", [
    ("StatsGroup: WholeBook\n\n", False),                       # a StatsGroup without Using takes no strategy, and may have no limit
    ("Combined:\n    MaxPositions: 1\n\n", True),                # Combined without Using takes every strategy
])
def test_a_template_baseline_gets_the_groups_a_hand_written_strategy_gets(tmp_path, capsys, group, capped):
    # Codex M2 fix check 3: a StatsGroup with MaxPositions: 1 and no Using capped compare's baseline (8 trades) while
    # the hand-written Strategy: Common / Using: Common made 16. The baseline is that hand-written text, and the
    # engine decides which groups take it; a Strategy row likewise keeps a group without Using as written.
    data = _plain_bars(tmp_path / "bars.csv")
    flags = ["--data", str(data), "--core", "python"]
    text = PLAIN.format(settings="", groups=group)
    hand = tmp_path / "hand.rts"
    hand.write_text(text.split("Strategy: Base")[0] + "Strategy: Common\n    Using: Common\n")
    script = tmp_path / "case.rts"
    script.write_text(text)
    expected = 3 if capped else 6
    for path in (hand, script):
        result = realtest_execution.run_rts(path, data=str(data), engine_options={"core": "python"})
        assert len(result.results[0]["trades"]) == expected
    assert main(["learn", "compare", str(script), *flags, "--strategies", "Common,Base"]) == 0
    assert _trade_counts(capsys.readouterr().out) == {"Common": expected, "Base": expected}
