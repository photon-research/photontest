from __future__ import annotations

from io import BytesIO
import json
import zipfile

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from photondesk.routes.support import router


@pytest.mark.asyncio
async def test_support_bundle_endpoint_returns_redacted_manifest_zip() -> None:
    app = FastAPI()
    app.include_router(router)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/support/bundle")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "photontest-support-" in response.headers["content-disposition"]
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        assert archive.namelist() == ["support_manifest.json"]
        manifest = json.loads(archive.read("support_manifest.json"))
    assert manifest["privacy"]["upload"] == "none"
    assert manifest["capability_state"]["surface"] == "photondesk"
    assert manifest["capability_state"]["native_realtest_evidence"] == "not_collected"
