"""B2 books of sleeve files: a book is ``Include:`` lines plus StatsGroups with ``Budget``. No new syntax.

Fixture ``tests/fixtures/rts_books``: ``book.rts`` includes ``sleeves/dip.rts`` and ``sleeves/trend.rts``. Each
sleeve keeps its Import/Settings under ``#ifdef standalone`` (true only for the root file) and sets its own
``Namespace``, so its Parameters (both define ``Size`` and ``Len``) cannot clash. Both sleeves include
``shared_lib.rts``, a Library with ``Namespace: None``; Include-once loads it a single time.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts
from photontest.rts_import import import_rts, parse_rts_text
from photontest.rts_variants import execute_plan, prepare_alone, run_script, variant_source

FIXTURE = Path(__file__).parent / "fixtures" / "rts_books"
PYTHON_LOOP = {"core": "python", "bar_core": "off"}
RUST = {"core": "rust"}
IMPORT = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full

Settings:
    AccountSize: 100000
    StartDate: Earliest
    EndDate: Latest
"""
# book.rts written out by hand as one file: qualified names and the Budget-scaled Quantity.
FLAT = IMPORT + """
Library:
    UpTrend: C > MA(C, 50)
    Stretch: C / MA(C, 20) - 1

Parameters:
    dip.Size: 10
    dip.Len: 5
    trend.Size: 20
    trend.Len: 30

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: (dip.Size) * (40 / 100)
    EntrySetup: UpTrend and Stretch < -0.01 and C < MA(C, dip.Len)
    ExitRule: BarsHeld >= 3
    MaxPositions: 3

Strategy: TrendFast
    Side: Long
    QtyType: Percent
    Quantity: (trend.Size) * (60 / 100)
    EntrySetup: UpTrend and Stretch > 0 and C > MA(C, trend.Len)
    ExitRule: C < MA(C, trend.Len)
    MaxPositions: 2

Strategy: TrendSlow
    Side: Long
    QtyType: Percent
    Quantity: (trend.Size) * (60 / 100)
    EntrySetup: UpTrend and C > MA(C, 2 * trend.Len)
    ExitRule: C < MA(C, 2 * trend.Len)
    MaxPositions: 2

StatsGroup: DipSleeve
    Using: Dip

StatsGroup: TrendSleeve
    Using: TrendFast, TrendSlow
"""
SLEEVE = """Parameters:
    Size: {size}

Strategy: {name}
    Side: Long
    QtyType: Percent
    Quantity: Size
    EntrySetup: C > MA(C, {length})
    ExitRule: BarsHeld >= 3
"""


@pytest.fixture
def books(tmp_path):
    folder = tmp_path / "rts_books"
    shutil.copytree(FIXTURE, folder)
    return folder


def _run(path, options=RUST, **kwargs):
    result = run_rts(path, engine_options=dict(options), **kwargs)
    if options.get("core") == "rust":
        assert result.core_path == "rust"
    return result


def _assert_same_run(a, b):
    rows_a = {r["strategy_name"]: r for r in a.results}
    rows_b = {r["strategy_name"]: r for r in b.results}
    assert rows_a.keys() == rows_b.keys()
    for name in rows_a:
        if name != "PORTFOLIO":
            assert len(rows_a[name]["trades"]) > 5, name
        for key in ("trades", "equity_curve", "portfolio_equity_curve", "final_equity", "position_history",
                    "order_history", "realtest_period_profit"):
            np.testing.assert_equal(rows_a[name].get(key), rows_b[name].get(key), err_msg=f"{name}.{key}")
    pd.testing.assert_frame_equal(a.tables["stats"], b.tables["stats"])


def _errors(path):
    return [d for d in check_rts(path) if d.severity == "error"]


def _book_with(folder, *files):
    book = folder / "book_dup.rts"
    book.write_text(IMPORT + "".join(f"\nInclude: {name}" for name in files) + "\n")
    return book


@pytest.mark.parametrize("options", [PYTHON_LOOP, RUST], ids=["python", "rust"])
def test_book_equals_flat_copy(books, options):
    assert not _errors(books / "book.rts")
    (books / "flat.rts").write_text(FLAT)
    _assert_same_run(_run(books / "book.rts", options), _run(books / "flat.rts", options))


def _alone_rows(script):
    """The ``alone()`` plan's raw rows (``alone()`` itself drops the trades)."""
    return execute_plan({**prepare_alone(script), "kind": "rows"})


def test_sleeve_standalone_equals_alone(books):
    """With Budget 100, each sleeve file run on its own equals that sleeve's ``alone()`` unit of the book."""
    book = books / "book.rts"
    book.write_text(book.read_text().replace("Budget: 40", "Budget: 100").replace("Budget: 60", "Budget: 100"))
    units = {row["unit"]["name"]: row for row in _alone_rows(book) if row["unit"]["kind"] == "statsgroup"}
    for group, sleeve in (("DipSleeve", "dip.rts"), ("TrendSleeve", "trend.rts")):
        standalone = next(row for row in _alone_rows(books / "sleeves" / sleeve) if row["unit"]["kind"] == "portfolio")
        unit = units[group]
        assert unit["status"] == standalone["status"] == "completed", (unit.get("error"), standalone.get("error"))
        assert unit["core_path"] == standalone["core_path"] == "rust"
        assert len(unit["trades"]) > 5
        assert unit["trades"] == standalone["trades"]
        assert unit["equity"] == standalone["equity"]
        assert unit["metrics"] == standalone["metrics"]


def test_shared_library_included_once(books):
    """``Namespace: None`` keeps the Library names global; both sleeves call them; the file is read once."""
    book = books / "book.rts"
    parsed = parse_rts_text(book.read_text(), source_path=book)
    assert parsed.library == {"UpTrend": "C > MA(C, 50)", "Stretch": "C / MA(C, 20) - 1"}
    shared = str((books / "shared_lib.rts").resolve())
    assert sum(file == shared for file, _ in parsed.source_origins) == len(
        (books / "shared_lib.rts").read_text().splitlines())
    setups = {s.name: s.fields["EntrySetup"] for s in parsed.strategies}
    assert setups["Dip"].startswith("UpTrend and Stretch < -0.01")
    assert setups["TrendFast"].startswith("UpTrend and Stretch > 0")
    assert not _errors(book)
    result = _run(book)
    assert all(len(row["trades"]) > 5 for row in result.results)
    # The trap the Namespace line avoids: without it the items become dip.UpTrend and nobody finds UpTrend.
    lib = books / "shared_lib.rts"
    lib.write_text(lib.read_text().replace("Namespace: None\n", ""))
    messages = [d.message for d in _errors(book)]
    assert any("Unknown variable 'uptrend'" in m and m.startswith("TrendFast.") for m in messages)
    assert any("Unknown variable 'uptrend'" in m and m.startswith("Dip.") for m in messages)


def test_duplicate_parameter_across_files_warns(books):
    """A Parameters name defined in two files: the later one wins (unchanged) and -check warns, naming both."""
    (books / "a.rts").write_text(SLEEVE.format(size=10, name="A", length=5))
    (books / "b.rts").write_text(SLEEVE.format(size=20, name="B", length=10))
    book = _book_with(books, "a.rts", "b.rts")
    assert parse_rts_text(book.read_text(), source_path=book).parameters == {"Size": "20"}
    warnings = [d.message for d in check_rts(book) if d.severity == "warning" and "defined again" in d.message]
    assert len(warnings) == 1
    assert "a.rts" in warnings[0] and "b.rts" in warnings[0] and "Size" in warnings[0]
    assert not _errors(book)
    # Same file twice, and the namespaced fixture book: no warning.
    (books / "same.rts").write_text(IMPORT + "\nParameters:\n    Size: 10\n    Size: 30\n"
                                    + SLEEVE.format(size=40, name="A", length=5))
    for path in (books / "same.rts", books / "book.rts"):
        assert not [d for d in check_rts(path) if "defined again" in d.message], path


def test_duplicate_strategy_across_files_errors(books):
    """Strategy names are not namespaced. Before B2 two files could both define ``Dip`` and the book ran both."""
    (books / "a.rts").write_text(SLEEVE.format(size=10, name="Dip", length=5).replace("Size", "SizeA"))
    (books / "b.rts").write_text(SLEEVE.format(size=20, name="DIP", length=10).replace("Size", "SizeB"))
    book = _book_with(books, "a.rts", "b.rts")
    errors = _errors(book)
    assert [e.message for e in errors if "Strategy" in e.message and "a.rts" in e.message and "b.rts" in e.message]
    with pytest.raises(Exception, match="a.rts"):
        run_rts(book)
    # Unchanged: one file with two blocks of one name still imports as before (no new error).
    one = books / "one.rts"
    one.write_text(IMPORT + "\n" + SLEEVE.format(size=10, name="Dip", length=5)
                   + "\n" + SLEEVE.format(size=10, name="Dip", length=10).split("\n", 3)[3])
    assert not _errors(one)


def test_params_qualified_name(books):
    book = books / "book.rts"
    text = variant_source(book, params={"dip.Size": 5})
    assert "    dip.Size: 5" in text and "    trend.Size: 20" in text
    edited = books / "edited.rts"
    (books / "sleeves" / "dip_edited.rts").write_text(
        (books / "sleeves" / "dip.rts").read_text().replace("Size: 10", "Size: 5"))
    edited.write_text(book.read_text().replace("sleeves/dip.rts", "sleeves/dip_edited.rts"))
    _assert_same_run(run_script(book, params={"dip.Size": 5}), _run(edited))
    with pytest.raises(KeyError) as excinfo:
        variant_source(book, params={"Size": 5})
    message = str(excinfo.value)
    assert "'dip.Size'" in message and "'trend.Size'" in message and "Len" not in message


def test_existing_include_fixtures_unchanged():
    """Scripts without these duplicates import exactly as before: the corpus gets none of the new notes."""
    sample = [p for p in sorted(Path(__file__).parent.joinpath("fixtures").rglob("*.rts"))
              if "include:" in p.read_text(errors="ignore").casefold() and "rts_books" not in p.parts]
    if not sample:
        pytest.skip("no include fixtures in this checkout")
    assert len(sample) >= 3
    for path in sample:
        try:
            _, notes = import_rts(path, read_bars=False)
        except Exception as exc:
            assert "defined again" not in str(exc) and "is defined in" not in str(exc), path
            continue
        assert not [n for n in notes if "defined again" in n.message or "is defined in" in n.message], path
