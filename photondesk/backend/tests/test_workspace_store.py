"""Tests for WorkspaceStore."""

import tempfile
from pathlib import Path

import pytest

from photondesk.db import init_db, get_connection
from photondesk.services.workspace_store import WorkspaceStore


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        yield WorkspaceStore(conn)
        conn.close()


def test_get_all_returns_four_defaults(store):
    layouts = store.get_all()
    assert len(layouts) == 4
    for i, wl in enumerate(layouts):
        assert wl["workspace_id"] == i
        assert wl["name"] == f"Workspace {i + 1}"
        assert wl["layout_json"] is None


def test_save_name_and_layout(store):
    store.save(workspace_id=0, name="Momentum", layout_json={"foo": "bar"})
    layouts = store.get_all()
    ws0 = next(w for w in layouts if w["workspace_id"] == 0)
    assert ws0["name"] == "Momentum"
    assert ws0["layout_json"] == {"foo": "bar"}


def test_save_partial_update_preserves_other(store):
    store.save(workspace_id=1, name="Mean Rev", layout_json=None)
    store.save(workspace_id=2, name="Production", layout_json={"tabs": []})
    all_ws = store.get_all()
    assert next(w for w in all_ws if w["workspace_id"] == 1)["name"] == "Mean Rev"
    assert next(w for w in all_ws if w["workspace_id"] == 2)["layout_json"] == {"tabs": []}
    # workspace 3 untouched
    assert next(w for w in all_ws if w["workspace_id"] == 3)["name"] == "Workspace 4"


def test_save_overwrites_existing(store):
    store.save(workspace_id=0, name="First", layout_json=None)
    store.save(workspace_id=0, name="Second", layout_json={"x": 1})
    ws0 = next(w for w in store.get_all() if w["workspace_id"] == 0)
    assert ws0["name"] == "Second"
    assert ws0["layout_json"] == {"x": 1}
