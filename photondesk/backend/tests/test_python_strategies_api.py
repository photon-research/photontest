from fastapi.testclient import TestClient

from photondesk.main import app


def test_python_strategy_catalog_is_explicit_and_trusted_local() -> None:
    with TestClient(app) as client:
        response = client.get("/api/python-strategies")

    assert response.status_code == 200
    body = response.json()
    assert body["execution_boundary"] == "trusted_local_unsandboxed"
    assert body["remote_source_execution"] == "unsupported"
    assert body["live_support"] == "unsupported_until_separately_certified"
    example = next(
        row for row in body["strategies"]
        if row["strategy_id"] == "photontest.example.moving_average"
    )
    assert example["content_sha256"]
    assert example["parameter_schema"]["lookback"]["minimum"] == 2
