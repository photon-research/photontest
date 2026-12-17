"""Tests for workspace layout API endpoints."""

import tempfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import init_db, get_connection
from photondesk.services.workspace_store import WorkspaceStore


@pytest.fixture
async def client():
    import photondesk.main as main_module

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._workspace_store = WorkspaceStore(conn)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
        conn.close()
        main_module._workspace_store = None


@pytest.mark.asyncio
async def test_get_workspaces_returns_four(client):
    resp = await client.get("/api/workspaces")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 4
    assert body[0]["workspace_id"] == 0
    assert body[0]["name"] == "Workspace 1"
    assert body[0]["layout_json"] is None


@pytest.mark.asyncio
async def test_put_workspace_saves_name_and_layout(client):
    resp = await client.put("/api/workspaces", json=[
        {"workspace_id": 0, "name": "Momentum", "layout_json": {"tabs": []}},
        {"workspace_id": 1, "name": "Workspace 2", "layout_json": None},
        {"workspace_id": 2, "name": "Workspace 3", "layout_json": None},
        {"workspace_id": 3, "name": "Workspace 4", "layout_json": None},
    ])
    assert resp.status_code == 200

    get_resp = await client.get("/api/workspaces")
    body = get_resp.json()
    assert body[0]["name"] == "Momentum"
    assert body[0]["layout_json"] == {"tabs": []}
    assert body[1]["name"] == "Workspace 2"


@pytest.mark.asyncio
async def test_put_workspace_invalid_id_returns_422(client):
    resp = await client.put("/api/workspaces", json=[
        {"workspace_id": 9, "name": "Bad", "layout_json": None},
        {"workspace_id": 1, "name": "W2", "layout_json": None},
        {"workspace_id": 2, "name": "W3", "layout_json": None},
        {"workspace_id": 3, "name": "W4", "layout_json": None},
    ])
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_put_workspace_wrong_count_returns_422(client):
    resp = await client.put("/api/workspaces", json=[
        {"workspace_id": 0, "name": "Only one", "layout_json": None},
    ])
    assert resp.status_code == 422
