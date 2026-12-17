"""Run history (v5): kept scripts, script diffs, restore, named comparisons."""

from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate, SessionUpdate
from photondesk.services.comparison_store import ComparisonStore
from photondesk.services.run_manager import RunManager
from photondesk.services.run_source import diff_lines
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore

PTS_A = """Portfolio: Loop Test
    Capital: 100000
    Data: demo_etf
    StartDate: 2020-01-01
    EndDate: 2024-01-01

Strategy: Momentum
    Side: Long
    # the entry the owner is tuning
    EntrySetup: C > ma_30
    ExitRule: C < ma_30
    MaxPositions: 3
    Quantity: 20%
"""

PTS_B = PTS_A.replace("C > ma_30", "C > ma_50").replace("MaxPositions: 3", "MaxPositions: 5")


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    comparison_store = ComparisonStore(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = RunManager(run_store)
    main_module._comparison_store = comparison_store
    yield session_store, run_store, comparison_store
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None
    main_module._comparison_store = None


@pytest.fixture()
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.fixture(autouse=True)
def no_worker():
    # Only the submit path is under test here; the worker would start a backtest.
    with patch.object(RunManager, "_run_worker_core", lambda *_args: None):
        yield


async def _source_session(client) -> str:
    resp = await client.post("/api/sessions", json={"name": "Loop Test"})
    session_id = resp.json()["id"]
    resp = await client.put(
        f"/api/sessions/{session_id}/source", json={"source_text": PTS_A, "source_format": "pts"}
    )
    assert resp.json()["source_sync_status"] == "synced"
    return session_id


async def _run(client, session_id: str) -> dict:
    resp = await client.post(f"/api/sessions/{session_id}/run")
    assert resp.status_code == 201
    return resp.json()


@pytest.mark.asyncio
async def test_run_keeps_the_exact_source_text(client, stores):
    session_id = await _source_session(client)
    run = await _run(client, session_id)

    resp = await client.get(f"/api/runs/{run['id']}/source")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_text"] == PTS_A  # comments and layout kept
    assert body["source_format"] == "pts"
    assert body["source_kind"] == "session"
    assert body["portfolio_config"]["strategies"][0]["entry_setup"] == "C > ma_30"
    assert run["source_kind"] == "session"


@pytest.mark.asyncio
async def test_source_left_behind_by_a_guided_edit_is_not_kept(client, stores):
    session_store = stores[0]
    session_id = await _source_session(client)
    session = session_store.get(session_id)
    config = dict(session.portfolio_config)
    config["strategies"] = [{**config["strategies"][0], "entry_setup": "C > ma_70"}]
    # A guided save changes the config only; the stored text still says ma_30.
    session_store.update(session_id, SessionUpdate(portfolio_config=config))

    run = await _run(client, session_id)
    body = (await client.get(f"/api/runs/{run['id']}/source")).json()

    assert body["source_kind"] == "generated"
    assert "C > ma_70" in body["source_text"]
    assert "C > ma_30" not in body["source_text"]


@pytest.mark.asyncio
async def test_renaming_the_portfolio_keeps_the_source(client, stores):
    session_store = stores[0]
    session_id = await _source_session(client)
    session = session_store.get(session_id)
    session_store.update(
        session_id,
        SessionUpdate(name="Renamed", portfolio_config={**session.portfolio_config, "name": "Renamed"}),
    )
    run = await _run(client, session_id)
    body = (await client.get(f"/api/runs/{run['id']}/source")).json()
    assert body["source_kind"] == "session"
    assert body["source_text"] == PTS_A


@pytest.mark.asyncio
async def test_run_from_before_v5_shows_source_written_from_its_config(client, stores):
    session_store, run_store, _ = stores
    session = session_store.create(SessionCreate(name="Old", portfolio_config={
        "name": "Old", "data_source": "demo_etf", "initial_capital": 100000,
        "strategies": [{"name": "S", "side": "long", "entry_setup": "C > 1", "exit_rule": "C < 1",
                        "max_positions": 1, "qty_type": "percent", "quantity": 0.5}],
    }))
    run = run_store.create_run(session.id, session.portfolio_config, "demo_etf")  # no source

    body = (await client.get(f"/api/runs/{run.id}/source")).json()

    assert body["source_kind"] == "generated"
    assert body["source_format"] == "pts"
    assert "C > 1" in body["source_text"]


@pytest.mark.asyncio
async def test_source_diff_between_two_runs(client, stores):
    session_id = await _source_session(client)
    first = await _run(client, session_id)
    await client.put(f"/api/sessions/{session_id}/source", json={"source_text": PTS_B, "source_format": "pts"})
    second = await _run(client, session_id)

    resp = await client.get(f"/api/runs/{first['id']}/source-diff/{second['id']}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["added"] == 2 and body["removed"] == 2
    removed = [line["text"] for line in body["lines"] if line["op"] == "del"]
    added = [line["text"] for line in body["lines"] if line["op"] == "add"]
    assert "    EntrySetup: C > ma_30" in removed and "    EntrySetup: C > ma_50" in added
    keys = {change["key"] for change in body["config_changes"]}
    assert keys == {"strategies[Momentum].entry_setup", "strategies[Momentum].max_positions"}
    assert body["a"]["run_number"] == 1 and body["b"]["run_number"] == 2


@pytest.mark.asyncio
async def test_new_run_says_when_it_repeats_the_previous_config(client, stores):
    run_store = stores[1]
    session_id = await _source_session(client)
    first = await _run(client, session_id)
    assert first["repeats_run_number"] is None
    run_store.complete_run(first["id"], {"Sharpe": 1.0}, {"dates": [], "curves": {}}, [], 1)

    # A comment-only edit does not change the config: the run repeats #1.
    await client.put(f"/api/sessions/{session_id}/source",
                     json={"source_text": PTS_A + "# note\n", "source_format": "pts"})
    again = await _run(client, session_id)
    assert again["repeats_run_number"] == 1
    run_store.complete_run(again["id"], {"Sharpe": 1.0}, {"dates": [], "curves": {}}, [], 1)

    await client.put(f"/api/sessions/{session_id}/source", json={"source_text": PTS_B, "source_format": "pts"})
    changed = await _run(client, session_id)
    assert changed["repeats_run_number"] is None


@pytest.mark.asyncio
async def test_source_of_unknown_run_is_404(client, stores):
    assert (await client.get("/api/runs/nope/source")).status_code == 404
    assert (await client.get("/api/runs/nope/source-diff/nope2")).status_code == 404


def test_diff_lines_numbers_and_gaps():
    a = "\n".join(f"line {i}" for i in range(1, 21))
    b = a.replace("line 2\n", "line two\n").replace("line 18", "line eighteen")
    lines, added, removed = diff_lines(a, b)
    assert (added, removed) == (2, 2)
    assert {"op": "gap"} in lines  # far-apart changes are split
    deleted = next(line for line in lines if line["op"] == "del")
    assert deleted == {"op": "del", "a": 2, "text": "line 2"}
    assert diff_lines("same\n", "same\n") == ([], 0, 0)


@pytest.mark.asyncio
async def test_restore_brings_back_the_runs_script_and_config(client, stores):
    session_store = stores[0]
    session_id = await _source_session(client)
    first = await _run(client, session_id)
    await client.put(f"/api/sessions/{session_id}/source", json={"source_text": PTS_B, "source_format": "pts"})
    await client.put(f"/api/sessions/{session_id}", json={"name": "Loop Test v2"})

    resp = await client.post(f"/api/runs/{first['id']}/restore")
    assert resp.status_code == 200
    session = session_store.get(session_id)
    assert session.source_text == PTS_A
    assert session.source_sync_status == "synced"
    assert session.portfolio_config["strategies"][0]["entry_setup"] == "C > ma_30"
    assert session.portfolio_config["strategies"][0]["max_positions"] == 3
    assert session.name == "Loop Test v2"  # the portfolio keeps its current name

    # The restored version runs as the same config again.
    third = await _run(client, session_id)
    diff = (await client.get(f"/api/runs/{first['id']}/source-diff/{third['id']}")).json()
    assert diff["lines"] == []
    assert [c["key"] for c in diff["config_changes"]] == ["name"]  # only the rename


@pytest.mark.asyncio
async def test_run_summary_lists_metrics_for_the_history_list(client, stores):
    session_store, run_store, _ = stores
    session_id = await _source_session(client)
    run = await _run(client, session_id)
    run_store.complete_run(
        run["id"], {"Sharpe": 1.5, "CAGR": 0.12, "MaxDD": -0.08, "Trades": 44},
        {"dates": [], "curves": {}}, [], 10,
    )
    item = (await client.get(f"/api/sessions/{session_id}/runs")).json()[0]
    assert (item["sharpe"], item["cagr"], item["max_dd"], item["trades"]) == (1.5, 0.12, -0.08, 44)


@pytest.mark.asyncio
async def test_saved_comparisons_round_trip(client, stores):
    session_id = await _source_session(client)
    state = {
        "runs": [{"sessionId": session_id, "runId": "r1"}, {"sessionId": session_id, "runId": "r2"}],
        "baselineRunId": "r1", "hidden": [], "splitDate": "2023-01-01",
        "columns": ["NetProfit", "Sharpe"], "period": "oos", "valueMode": "delta",
    }
    resp = await client.post("/api/comparisons", json={"name": "ma sweep", "session_id": session_id, "state": state})
    assert resp.status_code == 201
    saved = resp.json()
    assert saved["state"] == state

    global_one = await client.post("/api/comparisons", json={"name": "all books", "state": {"runs": []}})
    assert global_one.json()["session_id"] is None
    assert [c["name"] for c in (await client.get("/api/comparisons", params={"session_id": session_id})).json()] == ["ma sweep"]
    assert len((await client.get("/api/comparisons")).json()) == 2

    renamed = await client.put(f"/api/comparisons/{saved['id']}", json={"name": "ma 30 vs 50"})
    assert renamed.json()["name"] == "ma 30 vs 50" and renamed.json()["state"] == state

    assert (await client.delete(f"/api/comparisons/{saved['id']}")).status_code == 204
    assert (await client.delete(f"/api/comparisons/{saved['id']}")).status_code == 404
    assert (await client.put("/api/comparisons/nope", json={"name": "x"})).status_code == 404


@pytest.mark.asyncio
async def test_saved_comparison_validation(client, stores):
    assert (await client.post("/api/comparisons", json={"name": "x", "state": {}})).status_code == 422
    assert (await client.post("/api/comparisons", json={"name": "", "state": {"runs": []}})).status_code == 422
    big = {"runs": [], "blob": "x" * 70_000}
    assert (await client.post("/api/comparisons", json={"name": "x", "state": big})).status_code == 422
    missing = await client.post("/api/comparisons", json={"name": "x", "session_id": "nope", "state": {"runs": []}})
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_deleting_a_portfolio_deletes_its_saved_comparisons(client, stores):
    session_id = await _source_session(client)
    await client.post("/api/comparisons", json={"name": "c", "session_id": session_id, "state": {"runs": []}})
    await client.delete(f"/api/sessions/{session_id}")
    assert (await client.get("/api/comparisons")).json() == []
