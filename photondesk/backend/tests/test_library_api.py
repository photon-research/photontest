"""API integration tests for library endpoints."""
import tempfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

@pytest.fixture
def app_with_library(tmp_path):
    """Create a FastAPI app with library service pointing at tmp_path."""
    (tmp_path / "hello.py").write_text(
        '"""Hello Strategy\n\nSimple test.\n"""\n'
        'from photontest.advanced_strategy import AdvancedStrategy\n'
        'strategy = AdvancedStrategy(name="Hello", side="long", entry_setup="C>0", exit_rule="C<0", max_positions=1, qty_type="percent", quantity=0.5)\n'
    )
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "deep.py").write_text(
        '"""Deep Strategy\n"""\n'
        'from photontest.advanced_strategy import AdvancedStrategy\n'
        'strategy = AdvancedStrategy(name="Deep", side="short", entry_setup="C<0", exit_rule="C>0", max_positions=1, qty_type="percent", quantity=0.5)\n'
    )
    from photondesk.db import init_db, get_connection
    db_path = Path(tempfile.mkdtemp()) / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    from photondesk.services.library_service import LibraryService
    svc = LibraryService(conn, builtin_examples_path=tmp_path)
    from photondesk.routes.library import router, set_service
    set_service(svc)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app), svc, tmp_path
    set_service(None)
    conn.close()

def test_list_roots(app_with_library):
    client, _, _ = app_with_library
    resp = client.get("/api/library/roots")
    assert resp.status_code == 200
    roots = resp.json()
    assert any(r["builtin"] for r in roots)

def test_add_and_remove_user_root(app_with_library, tmp_path):
    client, _, _ = app_with_library
    user_dir = tmp_path / "user_strats"
    user_dir.mkdir()
    resp = client.post("/api/library/roots", json={"path": str(user_dir), "label": "User"})
    assert resp.status_code == 201
    root_id = resp.json()["id"]
    resp = client.delete(f"/api/library/roots/{root_id}")
    assert resp.status_code == 200

def test_adding_a_folder_again_answers_with_the_one_already_there(app_with_library, tmp_path):
    client, _, _ = app_with_library
    folder = tmp_path / "user_strats"
    folder.mkdir()
    first = client.post("/api/library/roots", json={"path": str(folder), "label": "User"})
    again = client.post("/api/library/roots", json={"path": f"{folder}/", "label": "Again"})
    assert again.status_code == 201 and again.json() == first.json()

def test_delete_builtin_root_forbidden(app_with_library):
    client, _, _ = app_with_library
    resp = client.delete("/api/library/roots/builtin")
    assert resp.status_code == 403

def test_browse_root(app_with_library):
    client, _, _ = app_with_library
    resp = client.get("/api/library/browse/builtin")
    assert resp.status_code == 200
    tree = resp.json()
    assert tree["type"] == "dir"
    names = [c["name"] for c in tree["children"]]
    assert "hello.py" in names
    assert "sub" in names

def test_load_file(app_with_library):
    client, _, _ = app_with_library
    resp = client.get("/api/library/load", params={"root_id": "builtin", "path": "hello.py"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["portfolio_config"] is not None
    assert data["portfolio_config"]["strategies"][0]["name"] == "Hello"
    assert data["metadata"]["title"] == "Hello Strategy"

def test_load_nonexistent_returns_404(app_with_library):
    client, _, _ = app_with_library
    resp = client.get("/api/library/load", params={"root_id": "builtin", "path": "nope.py"})
    assert resp.status_code == 404

def test_browse_nonexistent_root_returns_404(app_with_library):
    client, _, _ = app_with_library
    resp = client.get("/api/library/browse/nonexistent")
    assert resp.status_code == 404
