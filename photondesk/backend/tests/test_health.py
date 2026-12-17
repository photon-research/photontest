"""Test health endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_health(client):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body


@pytest.mark.asyncio
async def test_health_reports_source_version_not_stale_install(client):
    """B18: a source checkout reports the repo pyproject version, not the venv metadata."""
    import tomllib
    from pathlib import Path

    import photontest

    pyproject = Path(photontest.__file__).resolve().parent.parent / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    resp = await client.get("/api/health")
    assert resp.json()["version"] == expected


@pytest.mark.asyncio
async def test_health_reports_engine_warmup(client):
    body = (await client.get("/api/health")).json()
    assert set(body["engine_warmup"]) == {"state", "seconds", "detail", "background"}


@pytest.mark.asyncio
async def test_health_says_whether_live_routes_are_mounted(client):
    # The shell skips its live daemon probe (no 404 per focus) when this is false.
    import photondesk.main as main

    mounted = any(getattr(route, "path", "").startswith("/api/live/")
                  and getattr(route, "endpoint", None) is not main.live_not_installed for route in app.routes)
    body = (await client.get("/api/health")).json()
    assert body["live_routes"] is mounted is (bool(main._capability) and main.live_router is not None)


@pytest.mark.asyncio
async def test_free_copy_live_requests_say_pro_is_not_installed():
    # The free PhotonTest has no live backend; its 404 names the missing product.
    import photondesk.main as main

    response = await main.live_not_installed("daemons")
    assert response.status_code == 404
    assert response.body.decode().startswith("PhotonLive Pro is not installed.")
    fallback = [route for route in app.routes if getattr(route, "endpoint", None) is main.live_not_installed]
    assert bool(fallback) is (main.live_router is None)
