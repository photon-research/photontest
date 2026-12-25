"""Decision times in a script (``Slot: Times(...)`` of a ``Node:``) and ``Weights:``, the one strategy field that reads
a Node whatever its slot. The scripts run on the synthetic minute bars of ``tests.test_decision_times``."""
from __future__ import annotations

from pathlib import Path
import runpy
import shutil

import pandas as pd
import pytest

import photontest as pt
from photontest import columns
from photontest import tree as t
from photontest.causal_check import CausalCheckError
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts, check_rts_with_additions
from photontest.tree._spec import book_from_spec
from tests import rts_node_fixtures as books
from tests import test_decision_times as bars
from tests.test_rts_nodes import BOOK, _records

pytest.importorskip("photon_rust_core")
F = "tests.rts_node_fixtures"
HEAD = """Import:
    CSVFile: minutes.csv
    BarSize: 1m
    BarTimes: Start
    SaveAs: minutes.rtd

Settings:
    DataFile: minutes.rtd
    BarSize: 1m
    Calendar: XNYS
    AccountSize: 1000000

"""
OPENING = f"""Node: OpenMoves
    Slot: Times("09:31", "every 5m 09:35-11:15", flat = "11:20")
    Parts: Leaf("{F}:gap", size = 0.3), Leaf("{F}:up_5m", lookback = 12)
    Overlays: GrossCap(limit = 0.8)

"""
HOURLY = f"""Node: Band
    Slot: Times("every 1h 10:30-close")
    Parts: Leaf("{F}:band", lookback = 3)

"""
TWO_TIMES = f"""Node: Inner
    Parts: Leaf("{F}:everywhere", size = 0.4)
Node: Early
    Slot: Times("10:00", flat = "11:00")
    Parts: Inner
{HOURLY}Node: Root
    Parts: 0.5 * Early, Band
    EventOverlays: SymbolCaps(long = 0.3)

"""


@pytest.fixture(autouse=True)
def _python_engine_default():
    """Overrides the conftest fixture of the same name: a user names no core."""


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, F)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


def minutes():
    """The synthetic bars in whole cents, as a script fills."""
    frame = bars.minutes()
    out = frame.round(2)
    out.attrs.update(frame.attrs)
    return out


def _script(tmp_path, text, head=HEAD):
    frame = minutes().reset_index()
    at = frame["date"].dt
    pd.DataFrame({"Symbol": frame["symbol"], "Date": at.strftime("%Y-%m-%d"), "Time": at.strftime("%H:%M"),
                  "Open": frame["O"], "High": frame["H"], "Low": frame["L"], "Close": frame["C"],
                  "Volume": frame["V"]}).to_csv(tmp_path / "minutes.csv", index=False)
    path = tmp_path / "times.rts"
    path.write_text(head + text)
    return path


def _errors(path):
    return [item for item in check_rts(path) if item.severity == "error"]


def _trades(result):
    """(day and time, symbol, signed shares, price) of each fill."""
    whole = next((row for row in result if row.get("strategy_name") == "PORTFOLIO"), result[0])
    dates = pd.DatetimeIndex(whole["bar_dates"])
    return [(dates[fill["bar_index"]].strftime("%m-%d %H:%M"), fill["symbol"], fill["signed_quantity"],
             pytest.approx(fill["execution_price"], rel=1e-6)) for fill in whole["target"]["external_fills"]]


# --- Slot: Times -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nodes, read, twin", [(OPENING, "OpenMoves", "OPENING"), (HOURLY, "Band", "HOURLY"),
                                               (TWO_TIMES, "Root", "TWO_TIMES")],
                         ids=["opening", "hourly", "two parts"])
def test_a_times_book_in_a_script_trades_as_in_python(tmp_path, nodes, read, twin):
    path = _script(tmp_path, nodes + f"Strategy: Core\n    Weights: {read}\n")
    assert _errors(path) == []
    scripted = _trades(run_rts(path).results)
    python, _fills = bars.run(pt.weights("Core", getattr(books, twin)), minutes())
    assert len(scripted) > 20 and scripted == _trades(python)


def test_times_go_through_the_spec_and_from_rts(tmp_path):
    path = _script(tmp_path, TWO_TIMES + "Strategy: Core\n    Weights: Root\n")
    spec = t.from_rts(path, "Root")
    assert spec["nodes"][0]["slot"] == {"at": ["10:00"], "flat": "11:00"}
    assert spec["nodes"][1]["slot"] == {"at": ["every 1h 10:30-close"], "flat": None}
    assert book_from_spec(spec).times == books.TWO_TIMES.times
    alone = t.from_rts(path, "Inner")  # a part standing alone takes the slot above it
    assert book_from_spec(alone).times == (t.times("10:00", flat="11:00"),)
    assert len(pt.weights("Core", spec).columns) == 1


def test_the_look_ahead_check_runs_on_a_times_script(tmp_path):
    path = _script(tmp_path, HOURLY + "Strategy: Core\n    Weights: Band\n")
    assert run_rts(path, engine_options={"check_columns": True}).results
    leak = _script(tmp_path, HOURLY.replace(":band", ":peek").replace("lookback = 3", "") + "Strategy: Core\n    Weights: Band\n")
    with pytest.raises(CausalCheckError, match="node 'Band'"):
        run_rts(leak, engine_options={"check_columns": True})


def test_a_times_node_that_is_no_root_runs_as_a_tracker(tmp_path):
    path = _script(tmp_path, TWO_TIMES + "Strategy: Core\n    Weights: Root\n\n"
                                         "Strategy: Part\n    Weights: Early\n    Tracker: True\n")
    rows = {row.get("strategy_name"): row for row in run_rts(path).results}
    assert rows["Part"]["is_tracker"] and rows["Part"]["target"]["metrics"]["fill_count"] > 0


@pytest.mark.parametrize("node, at, message", [
    ('    Slot: Times("9h31")\n', "Slot:", "'9h31' is not a clock time"),
    ('    Slot: Times("every 7m 09:35-10:00")\n', "Slot:", "'7m' is not a step"),
    ('    Slot: Times()\n', "Slot:", "at least one time"),
    ('    Slot: Times(931)\n', "Slot:", 'quoted'),
    ('    Slot: Times("09:31", until = "11:20")\n', "Slot:", "flat"),
    ('    Slot: Morning\n', "Slot:", "CloseToClose, Overnight, Day, NextOpen or Times("),
    ('    Slot: Times("17:00")\n', "Slot:", "'17:00' falls in no session"),
    ('    Slot: Times("09:30")\n', "Slot:", "'09:30' falls in no session"),
    ('    Slot: Times("12:00", flat = "11:00")\n', "Slot:", "at or after the flat time"),
    ("    Slot: Day\n", "Slot:", "Times("),
    ('    Slot: Times("09:31")\n    Overlays: VolTarget(target = 0.1, lookback = 20)\n', "Node:",
     "VolTarget does not work with decision times (Times)"),
    ('    Slot: Times("09:31")\n    Combine: InverseVol(vol_lookback = 20)\n', "Node:",
     "InverseVol does not work with decision times"),
])
def test_the_check_names_what_is_wrong_with_a_slot(tmp_path, node, at, message):
    text = f'Node: Root\n{node}    Parts: Leaf("{F}:everywhere")\n\nStrategy: Core\n    Weights: Root\n'
    path = _script(tmp_path, text)
    hits = [item for item in _errors(path) if message in item.message]
    assert hits, [item.message for item in _errors(path)]
    lines = path.read_text().splitlines()
    assert lines[hits[0].line - 1].strip().startswith(at) and "t.times" not in hits[0].message


def test_the_check_asks_for_finer_bars_and_the_calendar(tmp_path):
    text = OPENING + "Strategy: Core\n    Weights: OpenMoves\n"
    daily = _errors(_script(tmp_path, text, HEAD.replace("    BarSize: 1m\n    Calendar", "    BarSize: Daily\n"
                                                         "    Calendar")))
    assert any("bars finer than a day" in item.message for item in daily)
    mixed = _errors(_script(tmp_path, text, HEAD.replace("BarSize: 1m\n    Calendar", "BarSize: 5m\n    Calendar")))
    assert any("Import has 1m bars and Settings 5m" in item.message for item in mixed)
    path = _script(tmp_path, text, HEAD.replace("    Calendar: XNYS\n", ""))
    assert any("Calendar: XNYS" in item.message for item in check_rts(path) if item.severity == "warning")
    assert run_rts(path, engine_options={"calendar": "XNYS"}).results  # the run option serves too


def test_sweeps_vary_the_numbers_of_a_times_node_and_not_its_times(tmp_path):
    from photontest.rts_variants import list_numbers

    path = _script(tmp_path, OPENING + "Strategy: Core\n    Weights: OpenMoves\n")
    values = [row["value"] for row in list_numbers(path) if row["name"].startswith("openmoves.")]
    assert values == [0.3, 12, 0.8]


def test_the_opening_example_is_one_book_in_both_forms(tmp_path, monkeypatch, capsys):
    """examples/weight_books/opening_book.py and opening_book.rts."""
    folder = Path(__file__).resolve().parents[1] / "examples" / "weight_books"
    for name in ("opening_book.py", "opening_book.rts"):
        shutil.copy(folder / name, tmp_path / name)
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "opening_book")
    monkeypatch.syspath_prepend(str(tmp_path))
    book = runpy.run_path(str(tmp_path / "opening_book.py"), run_name="__main__")["OPENING_BOOK"]
    assert "Sharpe" in capsys.readouterr().out
    path = tmp_path / "opening_book.rts"
    assert _errors(path) == [] and _records(book_from_spec(t.from_rts(path, "Opening"))) == _records(book)
    fills = _trades(run_rts(path).results)
    assert len(fills) > 100 and {at[-5:] for at, *_ in fills} >= {"09:35", "09:45", "11:15", "11:20"}


def test_a_part_with_one_time_and_no_flat_is_held_for_days(tmp_path):
    slow = t.node("slow", t.leaf(books.everywhere, size=0.2), slot=t.times("15:50"))
    book = t.book(slow, *books.OPENING.nodes)
    _rows, fills = bars.run(pt.weights("Core", book), minutes())
    held = fills.assign(day=fills["time"].dt.date).groupby(["symbol", "day"])["signed_quantity"].sum().unstack().cumsum(axis=1)
    assert (held > 0).all(axis=None)


# --- Weights on a times Node --------------------------------------------------------------------------------------------


def test_the_target_fields_on_a_times_node_point_to_weights(tmp_path):
    path = _script(tmp_path, OPENING + BOOK + "    TargetNextOpen: OpenMoves\n    TargetThisClose: OpenMoves\n")
    assert any("Weights: OpenMoves" in item.message for item in _errors(path))


def test_a_script_part_with_decision_times_is_refused_by_name(tmp_path):
    (tmp_path / "child.rts").write_text(HOURLY + "Strategy: Core\n    Weights: Band\n")
    path = _script(tmp_path, 'Node: Swing\n    Parts: Script("child.rts")\n\nStrategy: Core\n    Weights: Swing\n')
    (hit,) = _errors(path)
    assert "child.rts" in hit.message and "decision times (Slot: Times)" in hit.message and "Include" in hit.message


def test_weights_is_marked_as_a_photontest_addition(tmp_path):
    path = _script(tmp_path, HOURLY + "Strategy: Core\n    Weights: Band\n")
    _diagnostics, used, _ = check_rts_with_additions(path)
    assert {"Node", "Weights"} <= {row.name for row, _where in used}


def test_a_python_times_book_trades_through_a_column(tmp_path):
    path = _script(tmp_path, f'''Data:
    Now: Column("{F}:HOURLY", out = "book_open")

Strategy: Core
    DynamicSizing: True
    QtyType: Weight
    Quantity: Now
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPerTurn: 0
''')
    node = _script(tmp_path / "..", HOURLY + "Strategy: Core\n    Weights: Band\n")
    assert _trades(run_rts(path).results) == _trades(run_rts(node).results)


def test_interest_on_the_account_does_not_refuse_a_times_book(tmp_path):
    path = _script(tmp_path, HOURLY + "Strategy: Core\n    Weights: Band\n    Compounded: True\n",
                   HEAD.replace("    AccountSize", "    CashIntPct: 2\n    AccountSize"))
    assert _errors(path) == []


def test_a_budget_scales_a_times_strategy_like_the_python_weight(tmp_path):
    text = OPENING + "Strategy: Core\n    Weights: OpenMoves\n"
    path = _script(tmp_path, text + "\nStatsGroup: Sleeve\n    Using: Core\n    Budget: 45\n")
    assert _errors(path) == []
    scripted = _trades(run_rts(path).results)
    python, _fills = bars.run(pt.weights("Core", books.OPENING, weight=0.45), minutes())
    whole = _trades(run_rts(_script(tmp_path, text)).results)
    assert len(scripted) > 20 and scripted == _trades(python) and scripted != whole
    assert scripted[-1][0][-5:] == whole[-1][0][-5:] == "11:20"
