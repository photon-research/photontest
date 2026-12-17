from fastapi import FastAPI
from fastapi.testclient import TestClient

from examples.strategy_library import PRODUCT_STARTERS
from photondesk.routes.data import router
from photontest.examples import example_catalog


def test_photondesk_examples_api_uses_canonical_catalog():
    app = FastAPI()
    app.include_router(router)

    response = TestClient(app).get("/api/data/examples")

    assert response.status_code == 200
    assert response.json() == example_catalog()


def test_installed_examples_and_starters_share_source_configs():
    catalog = {entry["id"]: entry for entry in example_catalog()}
    for starter_id, source_entry in PRODUCT_STARTERS.items():
        entry = catalog[starter_id]
        source_config = source_entry["portfolio_config"]
        assert entry["source_example"] == source_entry["source_example"]
        assert entry["portfolio_config"] == source_config
        assert entry["data_source"] == source_config["data_source"]
        assert entry["expected_identity"]["synthetic"] is source_config["data_source"].startswith("demo_")


def test_intraday_installed_example_uses_supported_session_options():
    entry = next(item for item in example_catalog() if item["id"] == "intraday_equity_sessions_dsl")
    assert entry["engine_options"]["timeframe"] == "5m"
    assert entry["engine_options"]["asset_class"] == "equity"
    assert entry["engine_options"]["timezone"] == "America/New_York"
    assert "session_policy" not in entry["engine_options"]
    assert "bar_completion_policy" not in entry["engine_options"]
