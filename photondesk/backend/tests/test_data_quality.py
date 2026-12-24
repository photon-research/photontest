"""The Data page's quality check: ``pt.data_check`` for files inside the data folders."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import init_db, get_connection
from photondesk.services.session_store import SessionStore

# Ensure canonical app-services imports resolve from the source tree when
# photontest is not installed editable in the backend environment.
_PHOTONTEST_ROOT = str(Path(__file__).parents[3])  # .../photontest/photondesk/backend/tests -> .../photontest
if _PHOTONTEST_ROOT not in sys.path:
    sys.path.insert(0, _PHOTONTEST_ROOT)


@pytest.fixture()
def data_dir(tmp_path):
    """A temp dir registered as a catalog data directory, holding a sample CSV."""
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(
        "Date,Open,High,Low,Close,Volume,Symbol\n"
        "2024-01-01,100,105,99,104,1000000,AAPL\n"
        "2024-01-02,104,108,103,107,1200000,AAPL\n"
        "2024-01-01,200,210,195,,500000,MSFT\n"
        "2024-01-02,205,215,200,212,600000,MSFT\n"
    )
    return tmp_path


@pytest.fixture()
def sample_csv(data_dir):
    return str(data_dir / "test.csv")


@pytest.fixture
async def client(data_dir):
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        # Restrict the catalog to data_dir so the path-traversal guard allows it.
        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)
        data_route_module._catalog = None
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)


@pytest.mark.asyncio
async def test_route_command_python_and_agent_tool_give_the_same_report(client, sample_csv, data_dir, capsys):
    import json

    import photontest as pt
    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest.cli import main as command
    from photontest_mcp.server import PhotonTestMCPServer

    expected = pt.data_check(sample_csv, calendar="NYSE")
    assert [(f["title"], [row["name"] for row in f["rows"]]) for f in expected["findings"]] == [("Impossible bars", ["MSFT"])]
    route = await client.post("/api/data/quality", json={"path": sample_csv, "calendar": "NYSE"})
    assert route.status_code == 200 and route.json() == expected
    assert command(["data", "check", sample_csv, "--calendar", "NYSE", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(data_dir)])
    agent = server.handle_tool_call("data_check", {"source": sample_csv, "calendar": "NYSE"})
    assert agent["success"] and agent["result"] == expected
    outside = server.handle_tool_call("data_check", {"source": __file__})
    assert outside["success"] is False


@pytest.mark.asyncio
async def test_a_file_without_prices_says_why(client, data_dir):
    (data_dir / "notes.csv").write_text("date,symbol,text\n2024-01-02,AAPL,hello\n")
    resp = await client.post("/api/data/quality", json={"path": str(data_dir / "notes.csv")})
    assert resp.status_code == 400 and "O" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_a_file_too_large_for_the_app_names_the_command(client, sample_csv, monkeypatch):
    import photondesk.routes.data as data_route_module

    monkeypatch.setattr(data_route_module, "MAX_CHECK_BYTES", 10)
    resp = await client.post("/api/data/quality", json={"path": sample_csv})
    assert resp.status_code == 413 and "photontest data check" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_quality_check_404_for_missing_file(client, data_dir):
    # Missing file INSIDE the allowed dir -> 404: it passes the allowlist (403)
    # check, then fails the existence (404) check. The allowlist runs first now
    # (FF4), but an in-allowlist path can't be 403, so this remains a 404.
    resp = await client.post(
        "/api/data/quality", json={"path": str(data_dir / "nonexistent.csv")}
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Path-traversal / arbitrary-file-read security tests (F2)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_quality_outside_allowed_dir_returns_403(data_dir):
    """A real file outside all catalog data dirs is rejected with 403."""
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    with tempfile.TemporaryDirectory() as db_tmp, tempfile.TemporaryDirectory() as outside_tmp:
        # A legit-looking CSV in a completely separate temp dir (not data_dir).
        outside_file = Path(outside_tmp) / "secrets.csv"
        outside_file.write_text("secret,value\npassword,hunter2\n")

        db_path = Path(db_tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)
        data_route_module._catalog = None
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post("/api/data/quality", json={"path": str(outside_file)})

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)

    assert resp.status_code == 403
    detail = resp.json()["detail"].lower()
    assert "denied" in detail or "outside" in detail


@pytest.mark.asyncio
async def test_quality_missing_file_outside_allowed_dir_returns_403(data_dir):
    """A MISSING path outside the allowlist returns 403, not 404 (FF4).

    The allowlist (403) check now runs BEFORE the existence (404) check, so a
    crafted out-of-tree path can no longer be used as a file-existence oracle:
    both existing and missing out-of-tree paths return the same 403.
    """
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    with tempfile.TemporaryDirectory() as db_tmp, tempfile.TemporaryDirectory() as outside_tmp:
        # A path that does NOT exist, in a dir the catalog doesn't allow.
        missing_outside = Path(outside_tmp) / "does_not_exist.csv"

        db_path = Path(db_tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)
        data_route_module._catalog = None
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post("/api/data/quality", json={"path": str(missing_outside)})

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)

    assert resp.status_code == 403
    detail = resp.json()["detail"].lower()
    assert "denied" in detail or "outside" in detail
