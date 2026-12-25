"""``Node:`` sections: a weights tree written in a script from installed blocks (``photontest.rts_nodes``).

A Node book and its Python ``photontest.tree`` twin give the same targets and build the same records; nested Nodes,
a Node in an ``Include`` file, sweeps over a Node value, the ``-check`` errors by name, the look-ahead check, a
tracker on a Node, and ``photontest.tree.from_rts`` for Python and live configs. Synthetic bars, textbook books.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import photontest as pt
from photontest import columns
from photontest import tree as t
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.run import run_backtest
from tests.test_weight_sleeve import CAPITAL, _fills, _frame, _run_script

pytest.importorskip("photon_rust_core")

F = "tests.rts_node_fixtures"
BOOK = "Strategy: Book\n    DynamicSizing: True\n    QtyType: Weight\n"
READ_ROOT = BOOK + "    TargetNextOpen: Root\n    TargetThisClose: Root\n"

SLOT_NODES = f"""
Node: Hold
    Slot: CloseToClose
    Parts: Leaf("{F}:fixed", size = 0.5)
Node: Night
    Slot: Overnight
    Parts: Leaf("{F}:fixed", size = 0.3)
Node: Gap
    Slot: Day
    Parts: Leaf("{F}:fixed", symbol = "BBB", size = 0.2)
Node: Root
    Parts: Hold, 0.5 * Night, Gap

"""

NESTED_NODES = f"""
Parameters:
    Look: 1

Node: Mom
    Combine: Priority(budget = 0.8)
    Parts: Leaf("{F}:momentum", lookback = Look), 0.5 * Leaf("{F}:fixed", size = 0.6)
    Overlays: DrawdownBrake(limit = 0.2, floor = 0.5, full_history = True), Block("{F}:SCALE", factor = 0.8)
Node: Equity
    Slot: CloseToClose
    Parts: 0.7 * Mom,
        0.3 * Leaf("{F}:everywhere", size = 0.2)
    Overlays: VolTarget(target = 0.2, lookback = 2, max_scale = 2)
Node: Gap
    Slot: Day
    Parts: Leaf("{F}:fixed", symbol = "BBB", size = 0.3)
Node: Root
    Parts: Equity, 0.5 * Gap
    EventOverlays: IntervalCap(overnight = 1.0, day = 0.9)

"""


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, F)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


def _twin(book: str) -> str:
    """The same sleeve reading the Python twin ``book`` through two Column items."""
    return (f'    TwinOpen: Column("{F}:{book}", out = "book_open")\n'
            f'    TwinClose: Column("{F}:{book}", out = "book_close")\n')


def _bars(tmp_path) -> None:
    """The test bars as the CSV the scripts read (``_run_script`` writes the same file)."""
    out = _frame().reset_index().rename(columns={"date": "Date", "symbol": "Symbol", "O": "Open", "H": "High",
                                                 "L": "Low", "C": "Close", "V": "Volume"})
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.to_csv(tmp_path / "bars.csv", index=False)


def _spec_of(tmp_path, text: str) -> dict:
    from photontest.rts_import import import_rts

    _bars(tmp_path)
    script = tmp_path / "spec.rts"
    script.write_text("Settings:\n    DataFile: bars.csv\n\n" + text)
    config, notes = import_rts(script, read_bars=False)
    assert not [note.message for note in notes if note.level == "error"]
    (spec, *_rest) = config["engine_options"]["feature_providers"]
    return spec["config"]["tree"]


@pytest.mark.parametrize("nodes, twin", [(SLOT_NODES, "SLOTS"), (NESTED_NODES, "NESTED")])
def test_a_node_book_gives_the_same_fills_as_its_python_twin(tmp_path, nodes, twin):
    scripted = _fills(_run_script(tmp_path, "", nodes + READ_ROOT))
    python = _fills(_run_script(tmp_path, _twin(twin), BOOK + "    TargetNextOpen: TwinOpen\n"
                                                             "    TargetThisClose: TwinClose\n"))
    assert scripted and scripted == python
    assert {boundary for _, boundary, *_ in scripted} == {"next_open", "this_close"}


def test_a_node_book_takes_no_turn_limit(tmp_path):
    # RealTest's MaxPerTurn limits no day of a DynamicSizing strategy: AAA enters and BBB is raised on one event
    nodes = f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:resize_and_enter")\n\n'
    first = lambda rows: sorted((symbol, shares > 0) for bar, _, symbol, shares, *_ in _fills(rows)  # noqa: E731
                                if bar == 10)
    for line in ("", "    MaxPerTurn: 1\n"):
        assert first(_run_script(tmp_path, "", nodes + READ_ROOT + line)) == [("AAA", True), ("BBB", True)]


def _records(tree) -> str:
    """The records as text, each function by name (a library block makes a new warm-up lambda per call)."""
    import re

    return re.sub(r" at 0x[0-9a-f]+", "", repr(tree))


def test_the_nodes_build_the_same_records_as_python(tmp_path):
    from photontest.rts_nodes import BLOCK_NAMES
    from photontest.tree._spec import book_from_spec
    from tests import rts_node_fixtures

    for nodes, twin in ((NESTED_NODES, rts_node_fixtures.NESTED), (SLOT_NODES, rts_node_fixtures.SLOTS)):
        assert _records(book_from_spec(_spec_of(tmp_path, nodes + READ_ROOT))) == _records(twin.__photontest_tree__)
    from photontest.tree._spec import BLOCKS

    assert sorted(spec for _spelling, spec in BLOCK_NAMES.values()) == sorted(BLOCKS)  # every block has a script name


def test_a_root_with_its_own_slot_or_overlays_is_one_node_of_its_book(tmp_path):
    spec = _spec_of(tmp_path, f"""
Node: Root
    Slot: CloseToClose
    Parts: Leaf("{F}:fixed", size = 0.5), 0.5 * Leaf("{F}:everywhere")
    Overlays: VolTarget(target = 0.1, lookback = 5)
""" + READ_ROOT)
    (root,) = spec["nodes"]
    assert root["name"] == "Root" and [part["weight"] for part in root["parts"]] == [1.0, 0.5]


def test_a_non_root_node_runs_as_a_tracker(tmp_path):
    tracker = ("Strategy: HoldOnly\n    DynamicSizing: True\n    QtyType: Weight\n    Tracker: True\n"
               "    TargetNextOpen: Hold\n    TargetThisClose: Hold\n")
    rows = _run_script(tmp_path, "", SLOT_NODES + READ_ROOT + "\n" + tracker)
    alone = _run_script(tmp_path, "", SLOT_NODES + READ_ROOT)
    assert "HoldOnly" in {row.get("strategy_name") for row in rows}
    assert _fills(rows) == _fills(alone)


def test_a_node_in_an_include_file_with_a_namespace(tmp_path):
    (tmp_path / "parts.rts").write_text(f"""Namespace: Lib

Parameters:
    size: 0.5

Node: Hold
    Slot: CloseToClose
    Parts: Leaf("{F}:fixed", size = size)
Node: Night
    Slot: Overnight
    Parts: Leaf("{F}:fixed", size = 0.3)
Node: Gap
    Slot: Day
    Parts: Leaf("{F}:fixed", symbol = "BBB", size = 0.2)
""")
    root = "Include: parts.rts\n\nNode: Root\n    Parts: Hold, 0.5 * Night, Gap\n\n"
    included = _fills(_run_script(tmp_path, "", root + READ_ROOT))
    assert included == _fills(_run_script(tmp_path, "", SLOT_NODES + READ_ROOT))


def test_optimize_gives_each_candidate_its_node_value_and_list_numbers_lists_node_numbers(tmp_path, monkeypatch):
    from photontest.rts_variants import list_numbers

    seen = []
    original = columns.script_column_provider

    def spy(config):
        if config.get("tree"):
            mom = config["tree"]["nodes"][0]["parts"][0]["node"]
            seen.append((mom["parts"][0]["params"]["lookback"], config["tree"]["nodes"][1]["weight"]))
        return original(config)

    monkeypatch.setattr(columns, "script_column_provider", spy)
    text = NESTED_NODES.replace("Look: 1", "Look: from 1 to 3 step 1 {x}").replace("0.5 * Gap", "GapW * Gap")
    text = text.replace("Parameters:\n", "Parameters:\n    GapW: 0.5\n") + READ_ROOT
    _run_script(tmp_path, "", text)  # writes the bars and the script
    from photontest.realtest_execution import run_rts

    seen.clear()
    run_rts(str(tmp_path / "book.rts"), mode="optimize", output_dir=tmp_path / "opt",
            engine_options={"core": "rust_only"})
    assert sorted(set(seen)) == [(1, 0.5), (2, 0.5), (3, 0.5)]
    rows = list_numbers(tmp_path / "book.rts")
    assert any(row["name"].startswith("mom.parts@") and row["value"] == 0.5 for row in rows)
    assert any(row["name"].startswith("equity.overlays@") and row["value"] == 0.2 for row in rows)


def _check(tmp_path, text: str):
    from photontest.rts_check import check_rts

    _bars(tmp_path)
    script = tmp_path / "check.rts"
    script.write_text("Settings:\n    DataFile: bars.csv\n\n" + text)
    return [item for item in check_rts(script) if item.severity == "error"], text.splitlines()


LEAF = f'Leaf("{F}:fixed")'


@pytest.mark.parametrize("nodes, at, message", [
    (f"Node: Root\n    Parts: {LEAF}\n    Overlays: Kelly(fraction = 0.5)\n", "Overlays: Kelly",
     "Kelly is no block"),
    (f'Node: Root\n    Parts: {LEAF}\n    Overlays: Hedge(symbol = "AAA", lookback = 5)\n', "Overlays: Hedge",
     "Hedge is an event overlay"),
    ("Node: Root\n    Parts: Nope\n", "Parts: Nope", "Nope is no Node"),
    (f"Node: Root\n    Parts: {LEAF}\nNode: A\n    Parts: B\nNode: B\n    Parts: A\n", "Parts: B", "cycle"),
    (f"Node: Root\n    Parts: A, B\nNode: A\n    Slot: Day\n    Parts: C\nNode: B\n    Slot: Day\n"
     f"    Parts: 0.5 * C\nNode: C\n    Parts: {LEAF}\n", "Parts: 0.5 * C", "a Node has one parent"),
    (f"Node: Root\n    Parts: A\nNode: A\n    Slot: Day\n    Parts: {LEAF}\n"
     "    EventOverlays: IntervalCap(overnight = 1, day = 1)\n", "EventOverlays", "only a root Node"),
    (f"Node: Root\n    Parts: {LEAF}\n    Weight: 2\n", "Weight", "Weight is no Node field"),
    (f"Node: Root\n    Overlays: VolTarget(target = 0.1, lookback = 5)\n    Parts: A, B\n"
     f"Node: A\n    Slot: Day\n    Parts: {LEAF}\nNode: B\n    Slot: Overnight\n    Parts: {LEAF}\n",
     "Node: Root", "children of different slots"),
    (f'Node: Root\n    Parts: Leaf("{F}:fixed", size = Missing)\n', "Parts", "Missing is not a Parameters name"),
])
def test_check_names_each_node_error_at_its_line(tmp_path, nodes, at, message):
    errors, lines = _check(tmp_path, nodes + READ_ROOT)
    hits = [item for item in errors if message in item.message]
    assert hits, [item.message for item in errors]
    # the script starts after three lines of Settings
    expected = next(number for number, line in enumerate(lines, 4) if line.strip().startswith(at))
    assert expected in {item.line for item in hits}, [(item.line, item.message) for item in hits]


def test_check_refuses_a_node_read_without_weight_sizing_and_a_name_clash(tmp_path):
    text = (f'Data:\n    Root: C\n\nNode: Root\n    Parts: Leaf("{F}:fixed")\n\n'
            "Strategy: Book\n    DynamicSizing: True\n    QtyType: Percent\n"
            "    TargetNextOpen: Root\n    TargetThisClose: Root\n")
    messages = [item.message for item in _check(tmp_path, text)[0]]
    assert any("set QtyType: Weight" in m for m in messages), messages
    assert any("share a name" in m for m in messages), messages


def test_the_check_marks_node_as_a_photontest_addition(tmp_path):
    from photontest.rts_check import check_rts_with_additions

    _check(tmp_path, SLOT_NODES + READ_ROOT)
    _diagnostics, used, _ = check_rts_with_additions(tmp_path / "check.rts")
    assert "Node" in {row.name for row, _where in used}


def test_a_leak_in_a_node_leaf_stops_the_run(tmp_path):
    """Checked from Python by ``causal_check``, from a script by the run option ``check_columns``."""
    from photontest.causal_check import CausalCheckError
    from photontest.realtest_execution import run_rts

    _bars(tmp_path)
    path = tmp_path / "book.rts"
    path.write_text("Settings:\n    DataFile: bars.csv\n\n"
                    f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:peek")\n\n' + READ_ROOT)
    spec = t.from_rts(path, "Root")
    strategies, specs = pt.weights("Book", spec, causal_check="on")
    with pytest.raises(CausalCheckError, match="cut test"):
        run_backtest(strategies, _frame(), CAPITAL, {"core": "rust_only", "feature_providers": specs})
    run_rts(str(path), options={"core": "rust_only"})  # off by default; ``options`` as in pt.run_backtest
    for name in ("engine_options", "options"):
        with pytest.raises(CausalCheckError, match="cut test"):
            run_rts(str(path), **{name: {"core": "rust_only", "check_columns": True}})


@pytest.mark.parametrize("leaf, leaks", [("peek", True), ("fixed", False)])
def test_the_command_line_and_an_agent_can_run_the_look_ahead_check(tmp_path, monkeypatch, capsys, leaf, leaks):
    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest.cli import main
    from photontest_mcp.desk_bridge import DeskBridge
    from photontest_mcp.server import PhotonTestMCPServer

    _bars(tmp_path)
    path = tmp_path / "book.rts"
    path.write_text("Settings:\n    DataFile: bars.csv\n\n"
                    f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:{leaf}")\n\n' + READ_ROOT)
    passed = "look-ahead check passed: 'Root_open', 'Root_close'"
    assert main(["-test", str(path), "--check-columns", "--no-trial-log"]) == (2 if leaks else 0)
    shown = capsys.readouterr()
    assert "cut test" in shown.err if leaks else f"info: {passed}" in shown.out.splitlines(), shown
    monkeypatch.setattr(DeskBridge, "discover", lambda: None)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(tmp_path)])
    answer = server.handle_tool_call("run_rts_script", {"path": str(path), "engine_options": {"check_columns": True}})
    assert answer["success"] is not leaks and ("cut test" if leaks else passed) in str(answer), answer


def test_a_leaf_must_be_a_column_with_one_output(tmp_path):
    from photontest.feature_providers import FeatureProviderError

    with pytest.raises(FeatureProviderError, match="a leaf is a column with one output"):
        _run_script(tmp_path, "", f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:two_outputs")\n\n'
                    + READ_ROOT)


# --- from_rts: the script's Nodes in a Python or live config --------------------------------------------------------


def _python_fills(column) -> list:
    strategies, specs = pt.weights("Book", column)
    rows = run_backtest(strategies, _frame(), CAPITAL, {"core": "rust_only", "feature_providers": specs})
    return _fills(rows if isinstance(rows, list) else [rows])


def test_from_rts_gives_the_tree_the_script_runs_and_the_same_targets(tmp_path):
    """The loaded tree is the one the script's run builds, and a Python sleeve over it trades as the twin does."""
    _bars(tmp_path)
    (tmp_path / "book.rts").write_text("Settings:\n    DataFile: bars.csv\n\n" + NESTED_NODES + READ_ROOT)
    spec = t.from_rts(tmp_path / "book.rts", "root")
    assert spec == _spec_of(tmp_path, NESTED_NODES + READ_ROOT)
    loaded = _python_fills(spec)
    assert loaded and loaded == _python_fills(f"{F}:NESTED")


def test_from_rts_gives_a_non_root_node_standing_alone_and_names_errors(tmp_path):
    _run_script(tmp_path, "", NESTED_NODES + READ_ROOT)
    (mom,) = t.from_rts(tmp_path / "book.rts", "Mom")["nodes"]
    assert mom["name"] == "Mom" and mom["slot"] == "close_to_close" and mom["weight"] == 1.0
    with pytest.raises(ValueError, match="has no Node 'Nope'"):
        t.from_rts(tmp_path / "book.rts", "Nope")


def test_the_column_spec_names_every_leaf_and_user_block(tmp_path):
    from photontest.columns import column_spec_targets

    config = {"tree": _spec_of(tmp_path, NESTED_NODES + READ_ROOT)}
    assert sorted(column_spec_targets(config)) == sorted(f"{F}:{name}" for name in ("momentum", "fixed", "SCALE",
                                                                                 "everywhere"))


def test_a_leaf_weight_is_given_to_the_combiner():
    from photontest.tree._book import _fold

    class Bars:
        C = _frame()["C"].unstack()
        O = _frame()["O"].unstack()

    def half(bars):
        return bars.C * 0 + 0.5

    tree = t.book(t.node("n", t.leaf(half), t.leaf(half, weight=0.4), slot="close_to_close"))
    assert float(_fold(tree, Bars, {})["book_close"].iloc[-1, 0]) == pytest.approx(0.5 + 0.2)


# --- review fixes: RealTest items named Node, leaf warm-up defaults, user blocks --------------------------------------


@pytest.mark.parametrize("text, section, item", [
    ("Data:\n    Node: C > 2\n", "data", "C > 2"),
    ("Parameters:\n    Node: Fast\n", "parameters", "Fast"),
    ("Library:\n    Node: C - O\n", "library", "C - O"),
    ("Parameters:\nNode: 5\n", "parameters", "5"),
    ("Data:\nNode: C > O\n", "data", "C > O"),
    ("Data:\nNode: C\n", "data", "C"),  # a name, but no Node fields follow: an item named Node
    ("Data:\nNode: C\nUp: C > O\n", "data", "C"),
])
def test_an_item_named_node_stays_an_item(text, section, item):
    """RealTest scripts may name an item Node: only a column-zero ``Node: <name>`` line starts a Node section."""
    from photontest.rts_import import parse_rts_text

    script = parse_rts_text("Settings:\n    DataFile: bars.csv\n\n" + text + "\nStrategy: S\n    Side: Long\n")
    assert script.nodes == {}
    assert getattr(script, section)["Node"] == item
    assert [strategy.name for strategy in script.strategies] == ["S"]


def test_a_column_zero_node_with_node_fields_after_it_starts_a_node_section():
    from photontest.rts_import import parse_rts_text

    script = parse_rts_text(f"Settings:\n    DataFile: bars.csv\n\nData:\n    Up: C > O\nNode: C\n\n    Parts: {LEAF}\n"
                            "\nStrategy: S\n    Side: Long\n")
    assert set(script.nodes) == {"C"} and "Node" not in script.data and script.data["Up"] == "C > O"


def test_a_leaf_warmup_gets_the_function_defaults_the_script_did_not_write(tmp_path):
    """``warmup=lambda lookback: lookback`` with ``Leaf("m:slow")``: the leaf's default 2 fills the warm-up, and it
    does not become a leaf parameter."""
    from photontest.tree._spec import book_from_spec

    rows = _run_script(tmp_path, "", f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:slow")\n\n' + READ_ROOT)
    assert _fills(rows)
    (leaf,) = book_from_spec({"nodes": [{"name": "Root", "slot": "close_to_close",
                                        "parts": [{"leaf": f"{F}:slow"}]}]}).nodes[0].children
    assert leaf.params == () and leaf.bars_needed({}) == 2 and leaf.bars_needed({"lookback": 5}) == 5


@pytest.mark.parametrize("name", ["reexported", "Scaler", "pd"])
def test_a_user_block_is_a_part_or_a_function_of_its_module(name):
    from photontest.tree._spec import book_from_spec

    spec = {"nodes": [{"name": "Root", "slot": "close_to_close", "parts": [{"leaf": f"{F}:fixed"}],
                       "overlays": [{"block": f"{F}:{name}"}]}]}
    with pytest.raises(ValueError, match="is not a t.overlay"):
        book_from_spec(spec)
    spec["nodes"][0]["overlays"] = [{"block": f"{F}:_scale", "params": {"factor": 0.5}}]
    assert book_from_spec(spec).nodes[0].overlays[0].name == "_scale"


def test_the_library_blocks_read_from_a_script_as_in_python(tmp_path):
    from photontest.tree._spec import book_from_spec

    spec = _spec_of(tmp_path, f"""
Node: Hold
    Slot: CloseToClose
    Combine: Priority(budget = 1, tiers = [2, 1])
    Parts: Leaf("{F}:fixed", size = 0.5), Leaf("{F}:momentum", lookback = 2)
    Overlays: GrossCap(limit = 1.2), Scale(factor = 0.8), WeekdayScale(factors = {{"Fri": 0.9}}),
        VolRatio(short = 5, long = 20), DispersionScale(symbols = ["AAA", "BBB"], period = 3, window = 30),
        AtrGate(symbol = "AAA", short = 2, long = 10, rules = [[1.2, 0.5]])
Node: Root
    Parts: Hold
    EventOverlays: Hedge(symbol = "AAA", lookback = 10, threshold = 0.01, side = "short"),
        IntervalCap(overnight = 1, day = 1, separate = True),
        SymbolCaps(long = 0.4, classes = {{"funds": {{"symbols": ["BBB"], "long": 0.6}}}}),
        PairNetting(pairs = [["AAA", "BBB"]]), MinChange(absolute = 0.01),
        EventWindow(input = "Earn", scale = 0.5), StressScale(symbol = "BBB", span = 5, window = 5),
        DrawdownLadder(triggers = [0.1, 0.2], sizes = [0.5, 0.25], buffer = 0.02)

""" + READ_ROOT)
    from tests.rts_node_fixtures import fixed, momentum

    twin = t.book(
        t.node("Hold", t.leaf(fixed, size=0.5),
               t.leaf(momentum, warmup=momentum.__photontest_column__.warmup, lookback=2), slot="close_to_close",
               combine=t.priority(1.0, tiers=[2, 1]),
               overlays=[t.gross_cap(1.2), t.scale(0.8), t.weekday_scale({"Fri": 0.9}), t.vol_ratio(5, 20),
                         t.dispersion_scale(["AAA", "BBB"], period=3, window=30),
                         t.atr_gate("AAA", short=2, long=10, rules=[[1.2, 0.5]])]),
        event_overlays=[t.hedge("AAA", 10, threshold=0.01, side="short"), t.interval_cap(1.0, 1.0, separate=True),
                        t.symbol_caps(long=0.4, classes={"funds": {"symbols": ["BBB"], "long": 0.6}}),
                        t.pair_netting([["AAA", "BBB"]]), t.min_change(absolute=0.01),
                        t.event_window("Earn", scale=0.5), t.stress_scale("BBB", span=5, window=5),
                        t.drawdown_ladder([0.1, 0.2], [0.5, 0.25], buffer=0.02)])
    built = book_from_spec(spec)
    assert _records(built) == _records(twin)
    assert built.event_overlays[5].inputs == ("Earn",)


def test_risk_weights_and_rebalance_dates_read_from_a_script_as_in_python(tmp_path):
    from photontest.tree._spec import book_from_spec
    from tests.rts_node_fixtures import fixed, momentum

    spec = _spec_of(tmp_path, f"""
Node: Hold
    Slot: CloseToClose
    Combine: InverseVol(vol_lookback = 20)
    Parts: 2 * Leaf("{F}:fixed", size = 0.5), Leaf("{F}:momentum", lookback = 2)
    Overlays: Rebalance(when = "month_end")
Node: Root
    Parts: Hold, Days
Node: Days
    Slot: Overnight
    Combine: InverseVol
    Parts: Leaf("{F}:fixed", size = 0.2)
    Overlays: Rebalance(when = 10)

""" + READ_ROOT)
    twin = t.book(t.node("Hold", t.leaf(fixed, size=0.5, weight=2.0),
                         t.leaf(momentum, warmup=momentum.__photontest_column__.warmup, lookback=2),
                         slot="close_to_close", combine=t.inverse_vol(20), overlays=[t.rebalance("month_end")]),
                  t.node("Days", t.leaf(fixed, size=0.2), slot="overnight", combine=t.inverse_vol(),
                         overlays=[t.rebalance(10)]))
    assert _records(book_from_spec(spec)) == _records(twin)


def test_a_mapping_brace_is_a_value_only_inside_a_node_section():
    from photontest.rts_import import _strip_comments

    text = ('Strategy: S\n    EntrySetup: C > O {"Note": slow version}\n\n'
            'Node: Core\n    EventOverlays: IntervalCap(overnight = 1, day = 1, margin = {"Y": 0.5})\n')
    cleaned = _strip_comments(text)
    assert "Note" not in cleaned  # a top-level RealTest comment stays a comment
    assert 'margin = {"Y": 0.5}' in cleaned
    # a brace comment after the Node header still opens the Node section
    commented = text.replace("Node: Core\n", "Node: Core {core allocation}\n")
    cleaned = _strip_comments(commented)
    assert 'margin = {"Y": 0.5}' in cleaned and "core allocation" not in cleaned


# --- Weights: the one field that reads a Node ------------------------------------------------------------------------


def test_weights_is_the_four_lines_on_a_daily_node(tmp_path):
    four = _fills(_run_script(tmp_path, "", SLOT_NODES + READ_ROOT))
    assert four and four == _fills(_run_script(tmp_path, "", SLOT_NODES + "Strategy: Book\n    Weights: root\n"))
    assert four == _fills(_run_script(
        tmp_path, "", SLOT_NODES + "Template: Reads\n    Weights: Root\n\nStrategy: Book\n    Using: Reads\n"))


def test_weights_keeps_the_other_fields_of_the_strategy(tmp_path):
    fills = _fills(_run_script(tmp_path, "", SLOT_NODES + "Strategy: Book\n    Weights: Root\n    Symbols: BBB\n"))
    assert {symbol for _, _, symbol, *_ in fills} == {"BBB"}


@pytest.mark.parametrize("extra", ["DynamicSizing: True", "QtyType: Weight", "TargetNextOpen: Root", "Quantity: 1",
                                   "TargetThisClose: Root", "EntryTime: NextOpen", "ExitTime: NextOpen"])
def test_weights_beside_the_fields_it_stands_for_is_refused_by_name(tmp_path, extra):
    errors, lines = _check(tmp_path, SLOT_NODES + f"Strategy: Book\n    Weights: Root\n    {extra}\n")
    (hit,) = errors
    assert f"Weights and {extra.split(':')[0]}" in hit.message and "Weights" in lines[hit.line - 4]


def test_weights_must_name_a_node(tmp_path):
    (hit,) = _check(tmp_path, SLOT_NODES + "Strategy: Book\n    Weights: Rot\n")[0]
    assert "'Rot' is no Node" in hit.message and "Hold, Night, Gap, Root" in hit.message
    (hit,) = _check(tmp_path, "Strategy: Book\n    Weights: Root\n")[0]
    assert "no Node" in hit.message


def test_a_weights_script_read_with_weights_nests_as_its_nodes(tmp_path):
    (tmp_path / "child.rts").write_text(SLOT_NODES + "Strategy: Book\n    Weights: Root\n")
    spec = _spec_of(tmp_path, 'Node: Swing\n    Parts: Script("child.rts")\n\nStrategy: Book\n    Weights: Swing\n')
    assert [item["name"] for item in spec["nodes"]] == ["Swing__Hold", "Swing__Night", "Swing__Gap"]


def test_weights_is_marked_as_a_photontest_addition(tmp_path):
    from photontest.rts_check import check_rts_with_additions

    _check(tmp_path, SLOT_NODES + "Strategy: Book\n    Weights: Root\n")
    _diagnostics, used, _ = check_rts_with_additions(tmp_path / "check.rts")
    assert "Weights" in {row.name for row, _where in used}


# --- Budget on a strategy that reads a Node --------------------------------------------------------------------------

BUDGET = "\nStatsGroup: Sleeve\n    Using: Book\n    Budget: {}\n"


def _cents(rows):
    """The fills with prices in cents, as a script fills."""
    return [(*fill[:4], round(fill[4], 2), fill[5]) for fill in _fills(rows)]


def _python_rows(sleeve, tmp_path):
    """The rows of a Python run on the prices the scripts read."""
    import pandas as pd

    _bars(tmp_path)
    data = pd.read_csv(tmp_path / "bars.csv", parse_dates=["Date"]).rename(
        columns={"Date": "date", "Symbol": "symbol", "Open": "O", "High": "H", "Low": "L", "Close": "C", "Volume": "V"})
    rows = run_backtest([sleeve], data.set_index(["date", "symbol"]).sort_index().round(2), CAPITAL, {"core": "rust_only"})
    return rows if isinstance(rows, list) else [rows]


@pytest.mark.parametrize("read", ["Strategy: Book\n    Weights: Root\n", READ_ROOT], ids=["Weights", "four lines"])
def test_a_budget_scales_both_targets_of_a_weights_strategy(tmp_path, read):
    from tests.rts_node_fixtures import SLOTS

    hand = _fills(_run_script(tmp_path, _twin("SLOTS"), BOOK + "    TargetNextOpen: TwinOpen * 0.45\n"
                                                               "    TargetThisClose: TwinClose * 0.45\n"))
    budget = _fills(_run_script(tmp_path, "", SLOT_NODES + read + BUDGET.format(45)))
    assert budget and budget == hand
    python = _python_rows(pt.weights("Book", SLOTS, weight=0.45), tmp_path)
    assert _cents(python) == _cents(_run_script(tmp_path, "", SLOT_NODES + read + BUDGET.format(45)))
    # by hand: the first close asks AAA for (0.5 held + 0.5 * 0.3 overnight) * 45 % = 29.25 % of 100,000 at 100.00
    assert budget[0][:4] == (0, "this_close", "AAA", 292)
    whole = _fills(_run_script(tmp_path, "", SLOT_NODES + read))
    assert whole[0][:4] == (0, "this_close", "AAA", 650)


@pytest.mark.parametrize("read", ["Strategy: Book\n    Weights: Root\n", READ_ROOT], ids=["Weights", "four lines"])
def test_the_recipe_from_a_script_to_paper_keeps_its_budget(tmp_path, monkeypatch, capsys, read):
    """The reference's steps (section 8, "Take a script book live"): print the tree, paste it into the module."""
    import pprint
    import re

    page = (Path(__file__).resolve().parents[1] / "docs" / "reference" / "WEIGHT_BOOKS_REFERENCE.md").read_text()
    (recipe,) = re.findall(r"^```python\n(# once: .*?)^```", page, re.S | re.M)
    line, rest = re.match(r"# once: ([^\n]*)\n(.*)", recipe, re.S).groups()
    script = _run_script(tmp_path, "", SLOT_NODES + read + BUDGET.format("Part") + "\nParameters:\n    Part: 45\n")
    (tmp_path / "book.rts").rename(tmp_path / "sample_book.rts")
    monkeypatch.chdir(tmp_path)
    exec(line.replace('"Core"', '"Root"'), {"pprint": pprint, "t": t})
    module, pasted = {"pt": pt}, re.subn(r"\{.*\}.*", lambda _: capsys.readouterr().out, rest, count=1)
    assert pasted[1] == 1
    exec(pasted[0], module)
    paper = module["paper_book"]()
    assert _cents(_python_rows(paper, tmp_path)) == _cents(script)
    # asked for with another weight, that one counts; without a Budget the tree says nothing
    asked = _fills(_python_rows(pt.weights("Book", module["CORE"], weight=1), tmp_path))
    assert asked[0][3] == 650 and "weight" not in t.from_rts(_without_budget(tmp_path, read), "Root")


def _without_budget(tmp_path, read):
    _run_script(tmp_path, "", SLOT_NODES + read)
    return tmp_path / "book.rts"


def test_a_budget_leaves_a_missing_target_missing_and_a_zero_zero(tmp_path):
    held = f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:fixed", size = 0.5)\n\n'
    night = held.replace("CloseToClose", "Overnight")
    read = "Strategy: Book\n    Weights: Root\n" + BUDGET.format(45)
    # held through the open: the open target is missing, so no fill there; overnight: it is zero, so all is sold
    assert {row[1] for row in _fills(_run_script(tmp_path, "", held + read))} == {"this_close"}
    first = _fills(_run_script(tmp_path, "", night + read))[:2]
    assert [(row[1], row[3]) for row in first] == [("this_close", 225), ("next_open", -225)]


def test_expand_writes_weights_as_it_was_and_names_a_budget_it_cannot_write(tmp_path):
    from photontest.rts_check import RtsRefusal, check_rts
    from photontest.rts_expand import expand_rts

    text = SLOT_NODES + "Default: Base\n\nTemplate: Base\n    Commission: 0\n\nStrategy: Book\n    Weights: Root\n"
    _check(tmp_path, text)
    expanded = expand_rts(tmp_path / "check.rts")
    assert "Weights: Root" in expanded and "DynamicSizing" not in expanded and "TargetNextOpen" not in expanded
    (tmp_path / "check.rts").write_text(expanded)
    assert [item for item in check_rts(tmp_path / "check.rts") if item.severity == "error"] == []
    _check(tmp_path, text + BUDGET.format(45))
    with pytest.raises(RtsRefusal, match="has a Budget and reads a Node"):
        expand_rts(tmp_path / "check.rts")


def test_a_budget_on_a_rebalanced_node_keeps_its_shares_like_the_python_weight(tmp_path):
    from tests.rts_node_fixtures import everywhere

    node = (f'Node: Root\n    Slot: CloseToClose\n    Parts: Leaf("{F}:everywhere", size = 0.5)\n'
            '    Overlays: Rebalance(when = "week_end")\n\nStrategy: Book\n    Weights: Root\n')
    scripted = _cents(_run_script(tmp_path, "", node + BUDGET.format(45)))
    book = t.book(t.node("Root", t.leaf(everywhere, size=0.5), slot="close_to_close",
                         overlays=[t.rebalance("week_end")]))
    assert scripted and scripted == _cents(_python_rows(pt.weights("Book", book, weight=0.45), tmp_path))


@pytest.mark.parametrize("strategies, message", [
    ("Strategy: Book\n    Weights: Night\n", "is a part of Node 'Root'"),
    ("Strategy: Book\n    Weights: Root\n\nStrategy: Twin\n    Weights: Root\n    Tracker: True\n",
     "read by strategies with different Budgets"),
], ids=["a part", "two readers"])
def test_a_budget_a_node_cannot_have_is_refused_by_name(tmp_path, strategies, message):
    errors, _lines = _check(tmp_path, SLOT_NODES + strategies + BUDGET.format(45))
    assert [item for item in errors if message in item.message], [item.message for item in errors]


def test_optimize_varies_the_budget_of_a_node_strategy(tmp_path, monkeypatch):
    from photontest.realtest_execution import run_rts

    seen, original = set(), columns.script_column_provider

    def spy(config):
        seen.add(config["params"].get("weight"))
        return original(config)

    text = ("Parameters:\n    Part: from 20 to 60 step 20 {40}\n\n" + SLOT_NODES
            + "Strategy: Book\n    Weights: Root\n" + BUDGET.format("Part"))
    _run_script(tmp_path, "", text)
    monkeypatch.setattr(columns, "script_column_provider", spy)
    run_rts(str(tmp_path / "book.rts"), mode="optimize", output_dir=tmp_path / "opt", engine_options={"core": "rust_only"})
    assert seen == {0.2, 0.4, 0.6}


def test_a_budget_is_a_parameter_and_scales_a_formula_target_too(tmp_path):
    formula = BOOK + "    TargetNextOpen: 0.3\n    TargetThisClose: 0.6\n"
    text = "Parameters:\n    Part: 45\n\n" + formula + BUDGET.format("Part")
    hand = formula.replace("0.3", "0.3 * 0.45").replace("0.6", "0.6 * 0.45")
    assert _fills(_run_script(tmp_path, "", text)) == _fills(_run_script(tmp_path, "", hand))


# --- the order sheet -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("part", [1.0, 0.45])
def test_the_order_sheet_shows_the_last_close_s_weights_as_provisional(tmp_path, capsys, part):
    import json

    import pandas as pd

    from photontest.cli import main
    from tests.rts_node_fixtures import SLOTS

    _bars(tmp_path)
    path = tmp_path / "book.rts"
    path.write_text("Settings:\n    DataFile: bars.csv\n    AccountSize: 100000\n\n" + SLOT_NODES
                    + "Strategy: Book\n    Weights: Root\n" + (BUDGET.format(45) if part != 1 else ""))
    assert main(["-orders", str(path), "--output", str(tmp_path / "out"), "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    shown = {row["symbol"]: row for row in answer["weights_at_last_close"]}
    latest = pt.latest_weights(pt.weights("Book", SLOTS, weight=part), _frame())["this_close"]
    assert {symbol: row["weight"] for symbol, row in shown.items()} == pytest.approx(latest[latest != 0].to_dict())
    held = {row["symbol"]: row["held"] for row in answer["undecided_at_close"]}
    assert shown and all(row["shares"] == held[symbol] > 0 for symbol, row in shown.items())
    text = Path(answer["artifacts"]["OrdersText"]).read_text()
    last = pd.Timestamp(_frame().index[-1][0])
    assert f"At the close of {last.month}/{last.day}/{last:%y} it decided:" in text and "unable to generate" not in text
    assert f"    AAA: {latest['AAA']:.2%} of the account (holds {held['AAA']:g} shares)" in text
    assert "PROVISIONAL, no orders: the close of" in text
