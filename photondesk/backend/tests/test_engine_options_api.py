"""Engine-options schema endpoint used by the session popover."""

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.main import app
from photondesk.routes.engine_options import HIDDEN_KEYS
from photontest.app_services.services.engine_options_schema import ENGINE_OPTIONS_SCHEMA


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _options(client) -> dict[str, dict]:
    resp = await client.get("/api/engine-options/schema")
    assert resp.status_code == 200
    return {o["key"]: o for o in resp.json()["options"]}


@pytest.mark.asyncio
async def test_shape_and_schema_order(client):
    resp = await client.get("/api/engine-options/schema")
    rows = resp.json()["options"]
    for row in rows:
        assert set(row) == {"key", "control", "default", "options", "description", "section"}
        assert row["key"] in ENGINE_OPTIONS_SCHEMA
        assert row["section"] in ("common", "advanced")
    schema_order = [k for k in ENGINE_OPTIONS_SCHEMA if k in {r["key"] for r in rows}]
    assert [r["key"] for r in rows] == schema_order


@pytest.mark.asyncio
async def test_control_mapping(client):
    opts = await _options(client)
    assert opts["shared_cash"]["control"] == "toggle"
    assert opts["shared_cash"]["default"] is True
    assert opts["time_index_guard"]["control"] == "select"
    assert opts["time_index_guard"]["options"] == ["off", "warn", "strict"]
    assert opts["trading_days_per_year"]["control"] == "number"
    assert opts["max_workers"]["control"] == "number"
    assert opts["max_workers"]["default"] is None
    assert opts["flexdata_kwargs"]["control"] == "json"
    assert opts["symbols_include"]["control"] == "json"
    assert opts["timeframe"]["control"] == "text"
    assert None not in opts["corporate_action_policy"]["options"]


@pytest.mark.asyncio
async def test_hidden_and_reserved_keys_absent(client):
    opts = await _options(client)
    for key in HIDDEN_KEYS:
        assert key not in opts
    for key, spec in ENGINE_OPTIONS_SCHEMA.items():
        if spec.reserved:
            assert key not in opts
    assert "return_portfolio" in HIDDEN_KEYS
    # Dataset binding provenance (StoreValue, Prices:) set by the RTS import: never an editable control.
    assert {"dataset_columns", "dataset_prices"} <= HIDDEN_KEYS


@pytest.mark.asyncio
async def test_engine_lists_public_engines_only(client):
    opts = await _options(client)
    assert opts["engine"]["control"] == "select"
    assert opts["engine"]["section"] == "common"
    assert "portfolio_deprecated" not in opts["engine"]["options"]
    assert opts["engine"]["options"] == ["photon", "advanced_fast"]


@pytest.mark.asyncio
async def test_common_section(client):
    opts = await _options(client)
    common = [k for k, o in opts.items() if o["section"] == "common"]
    assert common == [
        "engine", "allocator_mode", "shared_cash", "price_on_market", "use_prev_bar_for_entries",
        "analysis_start", "timeframe", "market", "symbols_include", "symbols_exclude",
    ]
