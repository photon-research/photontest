"""Tests for trade annotation API endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import init_db, get_connection
from photondesk.services.session_store import SessionStore
from photondesk.services.run_store import RunStore
from photondesk.services.annotation_store import AnnotationStore
from photondesk.models import SessionCreate


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    annotation_store = AnnotationStore(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._annotation_store = annotation_store
    yield session_store, run_store, annotation_store
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._annotation_store = None


@pytest.fixture()
def session_and_run(stores):
    session_store, run_store, _ = stores
    session = session_store.create(SessionCreate(name="Test", portfolio_config={"strategies": []}))
    run = run_store.create_run(session.id, {"strategies": []}, "demo_etf")
    return session.id, run.id


@pytest.fixture()
def client():
    transport = ASGITransport(app=main_module.app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_list_annotations_empty(client, stores, session_and_run):
    sid, rid = session_and_run
    resp = await client.get(f"/api/sessions/{sid}/runs/{rid}/annotations")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_upsert_annotation_creates(client, stores, session_and_run):
    sid, rid = session_and_run
    resp = await client.put(
        f"/api/sessions/{sid}/runs/{rid}/annotations/0",
        json={"content": "Nice entry", "tags": ["breakout"]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["content"] == "Nice entry"
    assert data["tags"] == ["breakout"]
    assert data["trade_index"] == 0


@pytest.mark.asyncio
async def test_upsert_annotation_updates(client, stores, session_and_run):
    sid, rid = session_and_run
    await client.put(
        f"/api/sessions/{sid}/runs/{rid}/annotations/0",
        json={"content": "first", "tags": []},
    )
    resp = await client.put(
        f"/api/sessions/{sid}/runs/{rid}/annotations/0",
        json={"content": "updated", "tags": ["revised"]},
    )
    assert resp.status_code == 200
    assert resp.json()["content"] == "updated"
    # Verify only one annotation exists
    list_resp = await client.get(f"/api/sessions/{sid}/runs/{rid}/annotations")
    assert len(list_resp.json()) == 1


@pytest.mark.asyncio
async def test_delete_annotation(client, stores, session_and_run):
    sid, rid = session_and_run
    await client.put(
        f"/api/sessions/{sid}/runs/{rid}/annotations/0",
        json={"content": "to delete", "tags": []},
    )
    resp = await client.delete(f"/api/sessions/{sid}/runs/{rid}/annotations/0")
    assert resp.status_code == 204
    # Verify deleted
    list_resp = await client.get(f"/api/sessions/{sid}/runs/{rid}/annotations")
    assert len(list_resp.json()) == 0


@pytest.mark.asyncio
async def test_delete_annotation_not_found(client, stores, session_and_run):
    sid, rid = session_and_run
    resp = await client.delete(f"/api/sessions/{sid}/runs/{rid}/annotations/99")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_annotation_session_ownership(client, stores):
    """Accessing annotations with wrong session_id returns 404."""
    session_store, run_store, _ = stores
    s1 = session_store.create(SessionCreate(name="S1", portfolio_config={"strategies": []}))
    s2 = session_store.create(SessionCreate(name="S2", portfolio_config={"strategies": []}))
    run = run_store.create_run(s1.id, {"strategies": []}, "demo_etf")
    # Try to access run annotations via wrong session
    resp = await client.get(f"/api/sessions/{s2.id}/runs/{run.id}/annotations")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_annotation_run_not_found(client, stores):
    session_store, _, _ = stores
    session = session_store.create(SessionCreate(name="S1", portfolio_config={"strategies": []}))
    resp = await client.get(f"/api/sessions/{session.id}/runs/nonexistent/annotations")
    assert resp.status_code == 404
