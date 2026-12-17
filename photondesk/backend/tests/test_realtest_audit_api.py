"""Tests for PhotonDesk RealTest audit endpoint."""

import tempfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import get_connection, init_db
from photondesk.services.session_store import SessionStore


@pytest.fixture
async def client():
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
async def test_realtest_audit_endpoint_returns_structured_report(client):
    script_text = (
        "Import:\n"
        "    DataFile: prices.csv\n"
        "    AdjustmentMode: SplitOnly\n"
        "\n"
        "Strategy: Test\n"
        "    Side: Long\n"
        "    EntrySetup: Shares = 0 and Ref(C, 1) > MA(C, 20)\n"
        "    ExitRule: C < O\n"
        "    QtyType: Percent\n"
        "    Quantity: 10\n"
        "    Pyramiding: 2\n"
        "\n"
        "Orders:\n"
        "    Output: Tomorrow\n"
    )

    resp = await client.post(
        "/api/realtest/audit",
        json={"script_text": script_text, "source_name": "desk-sample.rts"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["source_path"] == "desk-sample.rts"
    # C9: DataFile is execution-affecting and unmappable here, so the audit must surface it.
    assert body["summary"]["unsupported"] == 2
    assert any(
        finding["compatibility_class"] == "unsupported"
        and finding["path"] == "_portfolio.import.DataFile"
        for finding in body["findings"]
    )
    assert body["summary"]["recipe-required"] >= 2
    assert any(
        finding["compatibility_class"] == "unsupported"
        and finding["path"] == "_portfolio.import.AdjustmentMode"
        and finding["suggested_alternative"]
        for finding in body["findings"]
    )
    assert body["source_sha256"]
    assert body["report_sha256"]
    assert any(
        finding["compatibility_class"] == "recipe-required"
        and finding["construct"] == "Pyramiding"
        and "blended-position" in finding["suggested_alternative"]
        for finding in body["findings"]
    )
    assert any(
        finding["compatibility_class"] == "recipe-required"
        and finding["construct"] == "Orders"
        for finding in body["findings"]
    )


@pytest.mark.asyncio
async def test_realtest_audit_blocks_authored_date_context_once(client):
    response = await client.post(
        "/api/realtest/audit",
        json={
            "script_text": (
                # Daily BarDate is a settled causal value (711b3bcc); weekly
                # period dates are still unproved and must be blocked.
                "Settings:\n"
                "    BarSize: Weekly\n"
                "\n"
                "Strategy: DateContext\n"
                "    EntrySetup: BarDate = 20240101\n"
                "    ExitRule: BarsHeld >= 1\n"
            ),
            "source_name": "date-context.rts",
        },
    )

    assert response.status_code == 200
    body = response.json()
    findings = [
        finding for finding in body["findings"]
        if finding["path"] == "_portfolio.date_context"
    ]
    assert len(findings) == 1
    assert findings[0]["compatibility_class"] == "unsupported"
    assert "weekly/monthly period dates" in findings[0]["message"]
