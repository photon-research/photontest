"""MCP --python-dir: the agent writes Python column modules into one folder that the person who started the server
trusts, for that process only (agent_columns.<name>). Off by default; a script, a config or a tool call never trusts
code. Synthetic bars and textbook rules."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import columns
from photontest.app_services.services.data_catalog import DataCatalog
from photontest_mcp.desk_bridge import DeskBridge
from photontest_mcp.server import AGENT_TOOLS, PhotonTestMCPServer, main

BOOK = '''"""A weights tree: a trend leaf with a vol-target overlay (close to close) and a reversal leaf (day)."""
from photontest import tree as t


def trend(bars, lookback=20):
    up = bars.C > bars.C.rolling(lookback, min_periods=lookback).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


def reversal(bars, lookback=5):
    move = bars.C / bars.C.shift(lookback) - 1
    return (move.rank(axis=1) <= 2).astype(float) / 2


BOOK = t.column(t.book(
    t.node("trend", t.leaf(trend, warmup=20, lookback=20), slot="close_to_close", weight=0.6,
           overlays=[t.vol_target(0.10, lookback=20)]),
    t.node("swing", t.leaf(reversal, warmup=5, lookback=5), slot="day", weight=0.4),
))
'''
# The same module with a planted look-ahead in the trend leaf (tomorrow's close decides today's weight).
PEEKING = BOOK.replace("up = bars.C > bars.C.rolling(lookback, min_periods=lookback).mean()",
                       "up = bars.C.shift(-1) > bars.C")

SCRIPT = """Settings:
    DataFile: bars.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 100000

Data:
    BookOpen: Column("agent_columns.book:BOOK", out = "book_open")
    BookClose: Column("agent_columns.book:BOOK", out = "book_close")
    TrendOpen: Column("agent_columns.book:BOOK", out = "trend_open")
    TrendClose: Column("agent_columns.book:BOOK", out = "trend_close")

Strategy: Book
    DynamicSizing: True
    QtyType: Weight
    TargetNextOpen: BookOpen
    TargetThisClose: BookClose

Strategy: TrendNode
    Tracker: True
    DynamicSizing: True
    QtyType: Weight
    TargetNextOpen: TrendOpen
    TargetThisClose: TrendClose
"""


def _bars(days: int = 260, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=days)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (days, 5)), axis=0))
    open_ = close * (1 + rng.normal(0, 0.003, close.shape))
    frame = pd.DataFrame({
        "Date": np.repeat(dates.strftime("%Y-%m-%d"), 5), "Symbol": [f"S{i}" for i in range(5)] * days,
        "Open": open_.ravel(), "High": (np.maximum(open_, close) * 1.004).ravel(),
        "Low": (np.minimum(open_, close) * 0.996).ravel(), "Close": close.ravel(), "Volume": 1_000_000.0})
    return frame.round(4)


@pytest.fixture
def clean_agent_state(monkeypatch):
    """Each test starts with no trusted agent folder and leaves none behind."""
    monkeypatch.setattr(columns, "_agent_package_dir", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())
    monkeypatch.delenv(columns.TRUSTED_COLUMN_MODULES_ENV, raising=False)
    monkeypatch.setattr(DeskBridge, "discover", lambda: None)
    yield
    for name in [name for name in sys.modules if name.partition(".")[0] == columns.AGENT_PACKAGE]:
        del sys.modules[name]


@pytest.fixture
def root(tmp_path, clean_agent_state):
    _bars().to_csv(tmp_path / "bars.csv", index=False)
    (tmp_path / "book.rts").write_text(SCRIPT)
    return tmp_path


def _server(root: Path, python_dir: Path | None = None, **kwargs) -> PhotonTestMCPServer:
    server = PhotonTestMCPServer(python_dir=None if python_dir is None else str(python_dir), **kwargs)
    server.session._data_catalog = DataCatalog([str(root)])
    return server


def _call(server, tool, **args):
    answer = server.handle_tool_call(tool, args)
    assert answer["success"], answer
    return answer["result"]


ALONE = """Strategy: TrendNode
    DynamicSizing: True
    QtyType: Weight
    TargetNextOpen: TrendOpen
    TargetThisClose: TrendClose
"""


def _equity(server, run_id):
    return {name: np.asarray(curve, dtype=float) for name, curve in
            _call(server, "get_rts_run", run_id=run_id, part="equity", max_points=5000)["equity"]["curves"].items()}


def _run(server, root):
    return server.handle_tool_call("run_rts_script", {"path": str(root / "book.rts"),
                                                      "output_dir": str(root / "out"),
                                                      "engine_options": {"core": "rust_only"}})


# --- off by default ---------------------------------------------------------------------------------------------------

def test_off_no_agent_tools_and_the_refusal_names_the_option(root):
    server = _server(root)
    assert not AGENT_TOOLS & {tool["name"] for tool in server.get_tool_definitions()}
    assert not server.handle_tool_call("write_column_module", {"name": "book", "source": BOOK})["success"]
    # even a folder that looks right is not trusted without the option
    (root / "py" / "agent_columns").mkdir(parents=True)
    (root / "py" / "agent_columns" / "book.py").write_text(BOOK)
    assert not columns.column_trust("agent_columns.book:BOOK")
    answer = _run(server, root)
    assert not answer["success"] and "--python-dir" in answer["error"], answer


# --- on: write, list, run, read node results ----------------------------------------------------------------------

def test_an_agent_writes_lists_runs_and_reads_node_results_through_mcp_alone(root):
    folder = root / "py"
    server = _server(root, folder)
    assert AGENT_TOOLS <= {tool["name"] for tool in server.get_tool_definitions()}
    written = _call(server, "write_column_module", name="book", source=BOOK)
    assert written["module"] == "agent_columns.book"
    assert Path(written["path"]) == (folder / "agent_columns" / "book.py").resolve()
    [book] = written["columns"]
    assert book["target"] == "agent_columns.book:BOOK" and book["agent"] is True
    assert [(node["name"], node["slot"]) for node in book["tree"]["nodes"]] == [
        ("trend", "close_to_close"), ("swing", "day")]
    listed = {item["target"]: item for item in _call(server, "list_columns")["columns"]}
    assert listed["agent_columns.book:BOOK"]["agent"] is True
    run = _call(server, "run_rts_script", path=str(root / "book.rts"), output_dir=str(root / "out"),
                engine_options={"core": "rust_only"})
    assert run["core_path"] == "rust" and run["desk_running"] is False
    strategies = {item["name"]: item for item in
                  _call(server, "get_rts_run", run_id=run["run_id"], part="strategies")["strategies"]}
    assert {"Book", "TrendNode"} <= set(strategies)
    # The node tracker is the trend node run as its own book: the same node as the only real strategy.
    (root / "alone.rts").write_text(SCRIPT[:SCRIPT.index("Strategy: Book")] + ALONE)
    alone = _call(server, "run_rts_script", path=str(root / "alone.rts"), output_dir=str(root / "out2"),
                  engine_options={"core": "rust_only"})
    tracked = _equity(server, run["run_id"])["Strategy: TrendNode [alloc]"]
    np.testing.assert_allclose(tracked, _equity(server, alone["run_id"])["Combined"], rtol=1e-3)
    assert strategies["TrendNode"]["NetProfit"] == pytest.approx(tracked[-1] - 100_000, abs=0.01)
    assert strategies["TrendNode"]["NetProfit"] == pytest.approx(alone["metrics"]["NetProfit"], abs=100)
    assert strategies["TrendNode"]["NetProfit"] > 1_000  # the made-up trend pays
    _call(server, "delete_column_module", name="book")
    assert not (folder / "agent_columns" / "book.py").exists()
    assert "agent_columns.book" not in sys.modules
    answer = _run(server, root)
    assert not answer["success"] and "--python-dir" in answer["error"]


def test_the_rts_profile_offers_the_tools_and_read_only_does_not(root):
    rts = _server(root, root / "py", profile="rts")
    assert AGENT_TOOLS <= {tool["name"] for tool in rts.get_tool_definitions()}
    reader = _server(root, root / "py", permissions="read_only")
    assert not AGENT_TOOLS & {tool["name"] for tool in reader.get_tool_definitions()}
    refused = reader.handle_tool_call("write_column_module", {"name": "book", "source": BOOK})
    assert not refused["success"] and refused["error_category"] == "PermissionError"
    assert not (root / "py" / "agent_columns" / "book.py").exists()


@pytest.mark.parametrize("name", ["../book", "a.b", "__init__", "_hidden", "class", "", "x" * 65, 3])
def test_a_module_name_is_one_identifier(root, name):
    server = _server(root, root / "py")
    answer = server.handle_tool_call("write_column_module", {"name": name, "source": BOOK})
    assert not answer["success"] and answer["error_category"] == "ValidationError", answer
    assert sorted(path.name for path in (root / "py" / "agent_columns").iterdir()) == ["__init__.py"]


def test_the_command_line_option_reaches_the_server(root, monkeypatch):
    seen = {}
    monkeypatch.setattr("photontest_mcp.server.run_server", lambda **kwargs: seen.update(kwargs) or True)
    main(["--python-dir", str(root / "py")])
    assert seen["python_dir"] == str(root / "py")
    main([])
    assert seen["python_dir"] is None


# --- what is never trusted --------------------------------------------------------------------------------------------

def test_nothing_outside_the_folder_is_trusted(root, monkeypatch):
    _server(root, root / "py")
    outside = root / "elsewhere"
    outside.mkdir()
    (outside / "planted.py").write_text(BOOK)
    monkeypatch.syspath_prepend(str(outside))
    assert not columns.column_trust("planted:BOOK")  # an importable module outside the folder
    # a link inside the folder that leads out of it
    (root / "py" / "agent_columns" / "linked.py").symlink_to(outside / "planted.py")
    assert not columns.column_trust("agent_columns.linked:BOOK")
    # names that are not one module directly in the package
    assert not columns.column_trust("agent_columns.sub.book:BOOK")
    assert not columns.column_trust("agent_columns:BOOK")
    assert "agent_columns.linked:BOOK" not in {item["target"] for item in columns.installed_columns()}
    with pytest.raises(columns.FeatureProviderError, match="--python-dir"):
        columns._resolve("Column 'X'", "agent_columns.linked:BOOK")


def test_a_linked_package_folder_is_refused_at_start(tmp_path, clean_agent_state):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "py").mkdir()
    (tmp_path / "py" / "agent_columns").symlink_to(real)
    with pytest.raises(ValueError, match="not a link"):
        columns.trust_agent_folder(tmp_path / "py")
    assert columns._agent_package_dir is None


# --- look-ahead checks and remembered passes --------------------------------------------------------------------

def test_a_planted_look_ahead_is_caught_and_a_pass_does_not_survive_a_rewrite(root):
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="book", source=BOOK)
    assert _run(server, root)["success"]  # passes, and the pass is remembered
    _call(server, "write_column_module", name="book", source=PEEKING)
    answer = _run(server, root)
    assert not answer["success"], answer
    assert "look-ahead check failed" in answer["error"], answer["error"]
    _call(server, "write_column_module", name="book", source=BOOK)
    assert _run(server, root)["success"]


def test_a_module_that_does_not_load_is_listed_with_its_error_and_never_runs_old_code(root):
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="book", source=BOOK)
    written = _call(server, "write_column_module", name="book", source="def broken(:\n")
    assert written["columns"][0]["error"].startswith("cannot import: SyntaxError")
    answer = _run(server, root)
    assert not answer["success"] and "SyntaxError" in answer["error"]


# --- review fixes: imports between modules, the package, saved copies, routing ---------------------------------------

BOOK_ON_HELPERS = BOOK.replace('from photontest import tree as t\n',
                               'from photontest import tree as t\nfrom agent_columns.helpers import scale\n'
                               ).replace("return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)",
                                         "return scale * up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)")


def test_a_rewritten_or_deleted_helper_module_is_what_the_next_run_uses(root):
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="helpers", source="scale = 1.0\n")
    _call(server, "write_column_module", name="book", source=BOOK_ON_HELPERS)
    full = _run(server, root)["result"]["metrics"]["NetProfit"]
    _call(server, "write_column_module", name="helpers", source="scale = 0.0\n")  # the trend node holds nothing
    assert _run(server, root)["result"]["metrics"]["NetProfit"] != pytest.approx(full)
    _call(server, "delete_column_module", name="helpers")
    answer = _run(server, root)
    assert not answer["success"] and "agent_columns.helpers" in answer["error"], answer


def test_the_package_loads_from_the_folder_only(root, monkeypatch):
    foreign = root / "foreign"
    (foreign / "agent_columns").mkdir(parents=True)
    (foreign / "agent_columns" / "__init__.py").write_text("")
    (foreign / "agent_columns" / "book.py").write_text("raise RuntimeError('foreign code ran')\n")
    monkeypatch.syspath_prepend(str(foreign))
    server = _server(root, root / "py")
    package = sys.modules["agent_columns"]
    assert [Path(item) for item in package.__path__] == [(root / "py" / "agent_columns").resolve()]
    assert str((root / "py").resolve()) not in sys.path
    _call(server, "write_column_module", name="book", source=BOOK)
    assert _run(server, root)["success"]


def test_a_run_keeps_a_saved_copy_of_each_agent_module_it_used(root):
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="helpers", source="scale = 1.0\n")
    _call(server, "write_column_module", name="book", source=BOOK_ON_HELPERS)
    run = _call(server, "run_rts_script", path=str(root / "book.rts"), output_dir=str(root / "out"),
                engine_options={"core": "rust_only"})
    _call(server, "delete_column_module", name="book")
    _call(server, "delete_column_module", name="helpers")
    status = _call(server, "get_rts_run", run_id=run["run_id"])
    assert status["agent_modules"] == run["agent_modules"] and status["desk_running"] is False
    folder = Path(server.session._result_store.get_run(run["run_id"]).artifact_path) / "agent_columns"
    for name, source in (("book", BOOK_ON_HELPERS), ("helpers", "scale = 1.0\n")):
        saved = (folder / f"{name}.py").read_bytes()
        assert saved == source.encode()
        assert run["agent_modules"][f"agent_columns.{name}"] == hashlib.sha256(saved).hexdigest()


class _Desk:
    """A running Desk that must not receive the run."""

    calls: list = []

    def request(self, method, path, payload=None):
        self.calls.append(path)
        raise ConnectionError("sent to Desk")


@pytest.mark.parametrize("case", ["include", "comment"])
def test_sweeps_route_on_the_expanded_script_without_comments(root, monkeypatch, case):
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="book", source=BOOK)
    data = SCRIPT[SCRIPT.index("Data:"):SCRIPT.index("Strategy: Book")]
    if case == "include":
        (root / "items.rts").write_text(data)
        text = SCRIPT.replace(data, "Include: items.rts\n\n")
    else:
        text = SCRIPT.replace(data, "// Data: Column(\"agent_columns.book:BOOK\")\n\n").replace(
            "TargetNextOpen: BookOpen\n    TargetThisClose: BookClose", "TargetThisClose: 0.5")
        text = text[:text.index("Strategy: TrendNode")]
    (root / "case.rts").write_text(text)
    desk = _Desk()
    desk.calls = []
    monkeypatch.setattr(DeskBridge, "discover", lambda: desk)
    answer = server.handle_tool_call("alone_runs", {"path": str(root / "case.rts")})
    if case == "include":
        assert answer["success"] and answer["result"]["desk_running"] is True and not desk.calls, answer
    else:
        assert not answer["success"] and desk.calls, answer  # no agent module named: it goes to Desk


def test_a_rewrite_of_only_a_helper_function_in_the_file_is_checked_again(root):
    """The column functions keep their code; only a helper in the same file changes (edited by hand, so nothing but
    the remembered pass's identity can tell)."""
    source = BOOK.replace("def trend(bars, lookback=20):\n    up = bars.C > bars.C.rolling(lookback, min_periods=lookback).mean()",
                          "def _up(bars, lookback):\n    return bars.C > bars.C.rolling(lookback, min_periods=lookback).mean()"
                          "\n\n\ndef trend(bars, lookback=20):\n    up = _up(bars, lookback)")
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="book", source=source)
    assert _run(server, root)["success"]
    (root / "py" / "agent_columns" / "book.py").write_text(source.replace(
        "return bars.C > bars.C.rolling(lookback, min_periods=lookback).mean()", "return bars.C.shift(-1) > bars.C"))
    answer = _run(server, root)
    assert not answer["success"] and "look-ahead check failed" in answer["error"], answer


def test_an_sk_model_in_an_agent_module_loads_from_the_current_file(root):
    from photontest.learn.learners import _sk_class

    server = _server(root, root / "py")
    for version in (1, 2):
        _call(server, "write_column_module", name="models", source=f"class Model:\n    VERSION = {version}\n")
        assert _sk_class("sk", "agent_columns.models:Model", False).VERSION == version


# --- fix check: helper edits by hand, exact saved bytes, one agent run at a time ------------------------------------

HELPER = """def signal(bars):
    up = bars.C > bars.C.rolling(20, min_periods=20).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)
"""
PLAIN = """import photontest as pt
from agent_columns.helpers import signal


@pt.column("v", warmup=20)
def trend_weight(bars):
    return signal(bars)
"""


def test_a_hand_edit_of_an_imported_helper_makes_the_next_run_check_again(root):
    (root / "plain.rts").write_text(SCRIPT[:SCRIPT.index("Data:")] + 'Data:\n    W: Column("agent_columns.plain:trend_weight")'
                                    "\n\nStrategy: Trend\n    DynamicSizing: True\n    QtyType: Weight\n"
                                    "    TargetNextOpen: W\n    TargetThisClose: W\n")
    server = _server(root, root / "py")
    _call(server, "write_column_module", name="helpers", source=HELPER)
    _call(server, "write_column_module", name="plain", source=PLAIN)
    run = {"path": str(root / "plain.rts"), "output_dir": str(root / "out"), "engine_options": {"core": "rust_only"}}
    first = server.handle_tool_call("run_rts_script", run)
    assert first["success"], first  # checked, and the pass is remembered
    (root / "py" / "agent_columns" / "helpers.py").write_text(HELPER.replace(
        "bars.C > bars.C.rolling(20, min_periods=20).mean()", "bars.C.shift(-1) > bars.C"))  # by hand, no tool
    answer = server.handle_tool_call("run_rts_script", run)
    assert not answer["success"] and "look-ahead check failed" in answer["error"], answer


def test_the_saved_source_is_the_bytes_the_loader_ran(root):
    _server(root, root / "py")
    path = root / "py" / "agent_columns" / "helpers.py"
    path.write_text(HELPER)
    columns._import("agent_columns.helpers")
    path.write_text("scale = 2.0\n")  # changed on disk after the load
    assert columns.agent_sources() == {"agent_columns.helpers": HELPER.encode()}


def test_agent_runs_at_the_same_time_each_save_their_own_modules(root):
    from concurrent.futures import ThreadPoolExecutor

    server = _server(root, root / "py")
    _call(server, "write_column_module", name="helpers", source="scale = 1.0\n")
    _call(server, "write_column_module", name="book", source=BOOK_ON_HELPERS)
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda _: _run(server, root), range(2)))
    assert all(answer["success"] for answer in answers), answers
    for answer in answers:
        assert set(answer["result"]["agent_modules"]) == {"agent_columns.book", "agent_columns.helpers"}
