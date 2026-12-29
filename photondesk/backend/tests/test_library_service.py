"""Tests for LibraryService."""
import sqlite3
import tempfile
from pathlib import Path
import pytest
from photondesk.db import init_db, get_connection
from photondesk.services.library_service import LibraryService

@pytest.fixture
def tmp_root(tmp_path):
    """Create a temp directory with a few .py strategy files."""
    (tmp_path / "simple.py").write_text(
        '"""Simple Strategy\n\nA basic momentum strategy.\n"""\n'
        'from photontest.advanced_strategy import AdvancedStrategy\n'
        'strategy = AdvancedStrategy(\n'
        '    name="Simple",\n'
        '    side="long",\n'
        '    entry_setup="C > MA(C, 20)",\n'
        '    exit_rule="C < MA(C, 20)",\n'
        '    max_positions=5,\n'
        '    qty_type="percent",\n'
        '    quantity=0.2,\n'
        ')\n',
        encoding="utf-8",
    )
    sub = tmp_path / "advanced"
    sub.mkdir()
    (sub / "multi.py").write_text(
        '"""Multi Strategy\n\nTwo sleeves.\n"""\n'
        'from photontest.advanced_strategy import AdvancedStrategy\n'
        's1 = AdvancedStrategy(name="A", side="long", entry_setup="C>0", exit_rule="C<0", max_positions=1, qty_type="percent", quantity=0.5)\n'
        's2 = AdvancedStrategy(name="B", side="short", entry_setup="C<0", exit_rule="C>0", max_positions=1, qty_type="percent", quantity=0.5)\n'
        'strategies = [s1, s2]\n'
        'SYMBOLS = ["SPY", "QQQ"]\n'
        'ENGINE_OPTIONS = {"timeframe": "5m"}\n',
        encoding="utf-8",
    )
    (sub / "__init__.py").write_text("")
    (tmp_path / "sample.pts").write_text(
        "Portfolio: Sample Portfolio\n"
        "InitialCapital: 100000\n"
        "DataSource: demo_etf\n"
        "StartDate: 2020-01-01\n"
        "EndDate: 2024-01-01\n"
        "\n"
        "Strategy: MomentumLong\n"
        "  Side: Long\n"
        "  EntrySetup: C > MA(C, 50)\n"
        "  ExitRule: C < MA(C, 50)\n"
        "  MaxPositions: 5\n"
        "  QtyType: percent\n"
        "  Quantity: 0.2\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# Examples")
    (tmp_path / ".hidden").write_text("skip me")
    return tmp_path

@pytest.fixture
def service(tmp_root):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        svc = LibraryService(conn, builtin_examples_path=tmp_root)
        yield svc
        conn.close()

def test_list_roots_includes_builtin(service, tmp_root):
    roots = service.list_roots()
    assert len(roots) >= 1
    builtin = {r["id"]: r for r in roots if r["builtin"]}
    assert set(builtin) == {"builtin", "builtin-rts"}
    assert builtin["builtin"]["label"] == "Built-in Examples"
    assert builtin["builtin"]["accessible"] is True
    # The RTS examples (examples/rts) show next to the PTS/PY examples, first.
    assert roots[0]["id"] == "builtin-rts" and roots[0]["label"] == "RTS Examples"
    assert builtin["builtin-rts"]["path"].endswith("examples/rts") and builtin["builtin-rts"]["accessible"]

def test_adding_a_folder_twice_returns_it_and_leaves_the_database_writable(service, tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    first = service.add_root(str(folder), "Mine")
    assert service.add_root(str(folder), "Again") == first
    assert [r["path"] for r in service.list_roots()].count(str(folder)) == 1


def test_two_overlapping_adds_of_one_folder_both_return_it(tmp_path, monkeypatch):
    import threading
    import uuid
    from concurrent.futures import ThreadPoolExecutor
    from photondesk.services import library_service

    init_db(tmp_path / "desk.db")
    folder = tmp_path / "mine"
    folder.mkdir()
    both_looked, new_id = threading.Barrier(2, timeout=20), uuid.uuid4

    def id_once_both_found_nothing():
        both_looked.wait()
        return new_id()

    monkeypatch.setattr(library_service.uuid, "uuid4", id_once_both_found_nothing)
    services = [LibraryService(get_connection(tmp_path / "desk.db")) for _ in range(2)]
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda service: service.add_root(str(folder), "Mine"), services)
    assert first == second and first["path"] == str(folder)


def test_a_failed_write_never_locks_the_other_stores(tmp_path):
    db_path = tmp_path / "desk.db"
    init_db(db_path)
    failing, other = get_connection(db_path), get_connection(db_path)
    other.execute("PRAGMA busy_timeout=0")
    insert = "INSERT INTO library_roots (id, label, path, builtin, created_at) VALUES (?, 'a', '/a', 0, '')"
    failing.execute(insert, ("1",))
    with pytest.raises(sqlite3.IntegrityError):
        failing.execute(insert, ("2",))
    other.execute("UPDATE library_roots SET label = 'b'")
    other.commit()
    failing.close()
    other.close()


def test_add_user_root(service, tmp_path):
    user_dir = tmp_path / "user_strats"
    user_dir.mkdir()
    root = service.add_root(str(user_dir), "My Strategies")
    assert root["label"] == "My Strategies"
    assert root["builtin"] is False
    roots = service.list_roots()
    assert len(roots) == 3

def test_add_root_nonexistent_path_raises(service):
    with pytest.raises(ValueError, match="not a valid directory"):
        service.add_root("/nonexistent/path/abc", "Bad")

def test_remove_user_root(service, tmp_path):
    user_dir = tmp_path / "user_strats"
    user_dir.mkdir()
    root = service.add_root(str(user_dir), "Temp")
    service.remove_root(root["id"])
    roots = service.list_roots()
    assert all(r["id"] != root["id"] for r in roots)

def test_remove_builtin_root_raises(service):
    roots = service.list_roots()
    builtin = [r for r in roots if r["id"] == "builtin"][0]
    with pytest.raises(ValueError, match="Cannot remove built-in"):
        service.remove_root(builtin["id"])

# --- Browse tests ---

def test_browse_builtin_returns_tree(service, tmp_root):
    roots = service.list_roots()
    builtin = [r for r in roots if r["id"] == "builtin"][0]
    tree = service.browse(builtin["id"])
    assert tree["type"] == "dir"
    assert tree["path"] == ""
    names = [c["name"] for c in tree["children"]]
    assert "advanced" in names
    assert "simple.py" in names
    assert "README.md" not in names
    assert ".hidden" not in names
    assert "__init__.py" not in names

def test_browse_extracts_py_metadata(service):
    roots = service.list_roots()
    builtin = [r for r in roots if r["id"] == "builtin"][0]
    tree = service.browse(builtin["id"])
    simple = next(c for c in tree["children"] if c["name"] == "simple.py")
    assert simple["type"] == "file"
    assert simple["file_format"] == "py"
    assert simple["title"] == "Simple Strategy"
    assert simple["strategy_count"] == 1

def test_browse_multi_strategy_count(service):
    roots = service.list_roots()
    builtin = [r for r in roots if r["id"] == "builtin"][0]
    tree = service.browse(builtin["id"])
    advanced = next(c for c in tree["children"] if c["name"] == "advanced")
    multi = next(c for c in advanced["children"] if c["name"] == "multi.py")
    assert multi["strategy_count"] == 2

def test_browse_dirs_sorted_first(service):
    roots = service.list_roots()
    builtin = [r for r in roots if r["id"] == "builtin"][0]
    tree = service.browse(builtin["id"])
    children = tree["children"]
    dir_indices = [i for i, c in enumerate(children) if c["type"] == "dir"]
    file_indices = [i for i, c in enumerate(children) if c["type"] == "file"]
    if dir_indices and file_indices:
        assert max(dir_indices) < min(file_indices)

def test_browse_empty_dir_omitted(service, tmp_root):
    (tmp_root / "empty_dir").mkdir()
    tree = service.browse("builtin")
    names = [c["name"] for c in tree["children"]]
    assert "empty_dir" not in names

def test_browse_nonexistent_root_raises(service):
    with pytest.raises(ValueError):
        service.browse("nonexistent-id")

def test_browse_path_traversal_rejected(service, tmp_path):
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    (user_dir / "legit.py").write_text('strategy = "x"')
    root = service.add_root(str(user_dir), "User")
    tree = service.browse(root["id"])
    paths = [c["path"] for c in tree.get("children", [])]
    for p in paths:
        assert not p.startswith("..")

# --- Load tests ---

def test_load_single_strategy_py(service):
    result = service.load("builtin", "simple.py")
    assert result["error"] is None
    assert result["source_format"] == "pts"
    pc = result["portfolio_config"]
    assert pc is not None
    assert len(pc["strategies"]) == 1
    s = pc["strategies"][0]
    assert s["name"] == "Simple"
    assert s["side"] == "long"
    assert s["entry_setup"] == "C > MA(C, 20)"
    assert s["exit_rule"] == "C < MA(C, 20)"
    assert s["max_positions"] == 5
    assert s["qty_type"] == "percent"
    assert s["quantity"] == 0.2
    assert s["slippage"] is None
    assert s["indicators"] == []
    assert s["group"] is None
    assert result["source_text"]
    assert result["metadata"]["title"] == "Simple Strategy"
    assert result["metadata"]["strategy_count"] == 1

def test_load_multi_strategy_py(service):
    result = service.load("builtin", "advanced/multi.py")
    assert result["error"] is None
    pc = result["portfolio_config"]
    assert pc is not None
    assert len(pc["strategies"]) == 2
    assert pc["strategies"][0]["name"] == "A"
    assert pc["strategies"][1]["name"] == "B"
    assert pc["strategies"][1]["side"] == "short"
    assert result["metadata"]["symbols"] == ["SPY", "QQQ"]
    assert result["metadata"]["engine_options"] == {"timeframe": "5m"}
    assert result["metadata"]["strategy_count"] == 2

def test_load_portfolio_config_defaults(service):
    result = service.load("builtin", "simple.py")
    pc = result["portfolio_config"]
    assert pc["initial_capital"] == 100000
    assert pc["data_source"] == ""
    assert pc["start_date"] == "2020-01-01"
    assert pc["end_date"] == "2024-01-01"
    assert pc["benchmark_source"] == ""  # no download on every run
    assert pc["engine_options"] == {}

def test_load_multi_strategy_engine_options(service):
    result = service.load("builtin", "advanced/multi.py")
    pc = result["portfolio_config"]
    assert pc["engine_options"] == {"timeframe": "5m"}

def test_load_malformed_py_returns_fallback(service, tmp_root):
    (tmp_root / "broken.py").write_text("x = 42\n# no strategy here\n")
    result = service.load("builtin", "broken.py")
    assert result["portfolio_config"] is None
    assert result["source_format"] == "py"
    assert result["error"] is not None
    assert "x = 42" in result["source_text"]

def test_load_path_traversal_rejected(service):
    with pytest.raises(ValueError, match="outside root"):
        service.load("builtin", "../../../etc/passwd")

def test_load_nonexistent_file_raises(service):
    with pytest.raises(FileNotFoundError):
        service.load("builtin", "nonexistent.py")

def test_load_pts_file(service):
    result = service.load("builtin", "sample.pts")
    assert result["error"] is None
    assert result["source_format"] == "pts"
    pc = result["portfolio_config"]
    assert pc is not None
    assert pc["name"] == "Sample Portfolio"
    assert "Portfolio: Sample Portfolio" in result["source_text"]


def test_a_py_file_says_what_was_not_read(service):
    """Costs, options, capital, dates and data of the file's own run are not, or not all, taken over."""
    result = service.load("builtin", "simple.py")
    assert result["error"] is None
    said = "Only the rules are sure to come from this .py file. Its costs, options, capital, dates and data were not read"
    assert result["metadata"]["description"].startswith(said) and said in result["source_text"]
