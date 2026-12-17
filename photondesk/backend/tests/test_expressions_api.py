# backend/tests/test_expressions_api.py
"""Tests for expression reference/validation endpoints."""
import tempfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import init_db, get_connection
from photondesk.services.session_store import SessionStore


@pytest.fixture
async def client():
    """Create test client with temp database."""
    import photondesk.main as main_module

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
        conn.close()
        main_module._session_store = None


@pytest.mark.asyncio
async def test_expression_reference_returns_data(client):
    resp = await client.get("/api/expressions/reference")
    assert resp.status_code == 200
    data = resp.json()
    assert "variables" in data
    assert "functions" in data
    assert "indicators" in data
    assert "operators" in data


@pytest.mark.asyncio
async def test_expression_reference_has_ohlcv(client):
    resp = await client.get("/api/expressions/reference")
    data = resp.json()
    names = [v["name"] for v in data["variables"]]
    assert "C" in names
    assert "O" in names
    assert "H" in names
    assert "L" in names
    assert "V" in names


@pytest.mark.asyncio
async def test_expression_validate_valid(client):
    resp = await client.post("/api/expressions/validate", json={"expression": "RSI(14) < 30"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True


@pytest.mark.asyncio
async def test_expression_validate_empty(client):
    resp = await client.post("/api/expressions/validate", json={"expression": ""})
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True


@pytest.mark.asyncio
async def test_expression_validate_unbalanced_parens(client):
    resp = await client.post("/api/expressions/validate", json={"expression": "RSI(14"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is False
    assert len(data["errors"]) > 0


@pytest.mark.asyncio
async def test_expression_validate_forwards_suggestion_fields(client):
    """When photontest validator provides position/suggestion, they should be forwarded."""
    from unittest.mock import patch, MagicMock

    mock_result = MagicMock()
    mock_result.valid = False
    mock_error = MagicMock()
    mock_error.message = "Unknown identifier foo"
    mock_error.severity = MagicMock()
    mock_error.severity.value = "error"
    mock_error.start = 0
    mock_error.end = 3
    mock_error.suggestion = "Did you mean C?"
    mock_result.errors = [mock_error]
    mock_result.warnings = []

    mock_validator = MagicMock()
    mock_validator.validate.return_value = mock_result

    with patch("photondesk.routes.expressions.ExpressionValidator", return_value=mock_validator):
        resp = await client.post("/api/expressions/validate", json={"expression": "foo > 0"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["valid"] is False
    assert body["errors"][0]["message"] == "Unknown identifier foo"
    assert body["errors"][0]["start"] == 0
    assert body["errors"][0]["end"] == 3
    assert body["errors"][0]["suggestion"] == "Did you mean C?"


@pytest.mark.asyncio
async def test_expression_validate_omits_missing_fields(client):
    """When validator doesn't provide position/suggestion, those fields should be absent."""
    from unittest.mock import patch, MagicMock

    mock_result = MagicMock()
    mock_result.valid = False
    mock_error = MagicMock()
    mock_error.message = "Unmatched paren"
    mock_error.severity = MagicMock()
    mock_error.severity.value = "error"
    mock_error.start = None
    mock_error.end = None
    mock_error.suggestion = None
    mock_result.errors = [mock_error]
    mock_result.warnings = []

    mock_validator = MagicMock()
    mock_validator.validate.return_value = mock_result

    with patch("photondesk.routes.expressions.ExpressionValidator", return_value=mock_validator):
        resp = await client.post("/api/expressions/validate", json={"expression": "RSI(14"})
    body = resp.json()
    assert resp.status_code == 200
    assert "start" not in body["errors"][0] or body["errors"][0]["start"] is None


@pytest.mark.asyncio
async def test_completions_no_prefix(client):
    resp = await client.get("/api/expressions/completions")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) > 0
    assert all("label" in c for c in data)
    assert all("detail" in c for c in data)
    assert all("kind" in c for c in data)


@pytest.mark.asyncio
async def test_completions_with_prefix(client):
    resp = await client.get("/api/expressions/completions?prefix=MA")
    assert resp.status_code == 200
    data = resp.json()
    assert any(c["label"] == "MA" for c in data)
