"""Tests for journal API endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import init_db, get_connection
from photondesk.services.session_store import SessionStore
from photondesk.services.run_store import RunStore
from photondesk.services.journal_store import JournalStore
from photondesk.models import SessionCreate


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    journal_store = JournalStore(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._journal_store = journal_store
    yield session_store, run_store, journal_store, conn
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._journal_store = None


@pytest.fixture()
def session_and_run(stores):
    session_store, run_store, _, _ = stores
    session = session_store.create(SessionCreate(name="Test", portfolio_config={"strategies": []}))
    run = run_store.create_run(session.id, {"strategies": []}, "demo_etf")
    return session.id, run.id


@pytest.fixture()
def client():
    transport = ASGITransport(app=main_module.app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_list_journal_empty(client, stores, session_and_run):
    sid, _ = session_and_run
    resp = await client.get(f"/api/sessions/{sid}/journal")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_create_journal_entry(client, stores, session_and_run):
    sid, _ = session_and_run
    resp = await client.post(
        f"/api/sessions/{sid}/journal",
        json={"title": "Observation", "content": "Market was volatile"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["title"] == "Observation"
    assert data["entry_type"] == "note"
    assert data["run_id"] is None
    assert data["session_id"] == sid


@pytest.mark.asyncio
async def test_create_journal_entry_with_run(client, stores, session_and_run):
    sid, rid = session_and_run
    resp = await client.post(
        f"/api/sessions/{sid}/journal",
        json={"title": "Run analysis", "content": "Sharpe improved", "run_id": rid, "entry_type": "hypothesis"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["run_id"] == rid
    assert data["entry_type"] == "hypothesis"


@pytest.mark.asyncio
async def test_create_journal_entry_invalid_type(client, stores, session_and_run):
    sid, _ = session_and_run
    resp = await client.post(
        f"/api/sessions/{sid}/journal",
        json={"title": "Bad", "content": "Body", "entry_type": "invalid_type"},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_list_journal_with_run_filter(client, stores, session_and_run):
    sid, rid = session_and_run
    await client.post(f"/api/sessions/{sid}/journal", json={"title": "Session", "content": "S"})
    await client.post(f"/api/sessions/{sid}/journal", json={"title": "Run", "content": "R", "run_id": rid})
    resp = await client.get(f"/api/sessions/{sid}/journal", params={"run_id": rid})
    assert resp.status_code == 200
    entries = resp.json()
    assert len(entries) == 2  # both session-level and run-scoped


@pytest.mark.asyncio
async def test_update_journal_entry(client, stores, session_and_run):
    sid, _ = session_and_run
    create_resp = await client.post(
        f"/api/sessions/{sid}/journal",
        json={"title": "Old", "content": "Old body"},
    )
    entry_id = create_resp.json()["id"]
    resp = await client.put(
        f"/api/sessions/{sid}/journal/{entry_id}",
        json={"title": "New title"},
    )
    assert resp.status_code == 200
    assert resp.json()["title"] == "New title"
    assert resp.json()["content"] == "Old body"  # unchanged


@pytest.mark.asyncio
async def test_update_journal_entry_not_found(client, stores, session_and_run):
    sid, _ = session_and_run
    resp = await client.put(
        f"/api/sessions/{sid}/journal/nonexistent",
        json={"title": "X"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_journal_entry(client, stores, session_and_run):
    sid, _ = session_and_run
    create_resp = await client.post(
        f"/api/sessions/{sid}/journal",
        json={"title": "To delete", "content": "Body"},
    )
    entry_id = create_resp.json()["id"]
    resp = await client.delete(f"/api/sessions/{sid}/journal/{entry_id}")
    assert resp.status_code == 204
    # Verify deleted
    list_resp = await client.get(f"/api/sessions/{sid}/journal")
    assert len(list_resp.json()) == 0


@pytest.mark.asyncio
async def test_delete_journal_entry_not_found(client, stores, session_and_run):
    sid, _ = session_and_run
    resp = await client.delete(f"/api/sessions/{sid}/journal/nonexistent")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_journal_session_not_found(client, stores):
    resp = await client.get("/api/sessions/nonexistent/journal")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_journal_entry_session_ownership(client, stores):
    """Cannot update/delete entries via wrong session."""
    session_store, _, _, _ = stores
    s1 = session_store.create(SessionCreate(name="S1", portfolio_config={"strategies": []}))
    s2 = session_store.create(SessionCreate(name="S2", portfolio_config={"strategies": []}))
    create_resp = await client.post(
        f"/api/sessions/{s1.id}/journal",
        json={"title": "S1 entry", "content": "Body"},
    )
    entry_id = create_resp.json()["id"]
    # Try to update via wrong session
    resp = await client.put(
        f"/api/sessions/{s2.id}/journal/{entry_id}",
        json={"title": "Hacked"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_cascade_delete_session_removes_journal(client, stores, session_and_run):
    sid, _ = session_and_run
    await client.post(f"/api/sessions/{sid}/journal", json={"title": "T", "content": "C"})
    await client.delete(f"/api/sessions/{sid}")
    # Session is gone, journal entries should cascade
    # We can't query them via API since session 404s, but verify via store
    _, _, journal_store, _ = stores
    assert journal_store.list(sid) == []


@pytest.mark.asyncio
async def test_run_delete_nullifies_journal_run_id(client, stores, session_and_run):
    sid, rid = session_and_run
    create_resp = await client.post(
        f"/api/sessions/{sid}/journal",
        json={"title": "Run note", "content": "C", "run_id": rid},
    )
    entry_id = create_resp.json()["id"]
    # Delete the run directly in the DB
    _, _, journal_store, conn = stores
    conn.execute("DELETE FROM runs WHERE id = ?", (rid,))
    conn.commit()
    # Entry should still exist but with run_id = null
    entry = journal_store.get(entry_id)
    assert entry is not None
    assert entry.run_id is None
