"""Canonical metadata for the installed public example bundle."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any


def example_resource(name: str) -> Path:
    resource = files("photontest.examples").joinpath("data", name)
    path = Path(str(resource))
    if not path.is_file():
        raise KeyError(f"unknown installed example resource: {name}")
    return path


def example_catalog() -> list[dict[str, Any]]:
    catalog = [
        {
            "id": "byo_pit_membership",
            "title": "Structurally auditable BYO-PIT membership",
            "kind": "data_recipe",
            "dataset": "pit_membership.csv",
            "sidecar": "pit_membership.pit.json",
            "expected_identity": {
                "quality_label": "structurally_auditable_not_vendor_certified",
                "adjustment_policy": "adjusted_no_separate_actions",
                "performance_claim": "none",
            },
        },
        {
            "id": "realtest_audit_recipe",
            "title": "RealTest support and recipe audit",
            "kind": "audit_recipe",
            "source": "realtest_audit_example.rts",
            "expected_identity": {
                "executes_realtest": False,
                "contains_supported_and_recipe_constructs": True,
                "performance_claim": "none",
            },
        },
    ]
    shared_catalog = example_resource("strategy_library_presets.json").read_text(encoding="utf-8")
    shared_starters = json.loads(shared_catalog)["starters"]
    for starter_id, entry in shared_starters.items():
        config = entry["portfolio_config"]
        frontend = entry["frontend"]
        synthetic = str(config.get("data_source", "")).startswith("demo_")
        expected_identity = {
            "provider": "photontest_public_demo" if synthetic else "user_data_provider",
            "synthetic": synthetic,
            "performance_claim": "none",
        }
        if starter_id == "intraday-rth-demo":
            expected_identity.update({"session_kind": "equity_rth", "timezone": "America/New_York"})
        catalog.append(
            {
                "id": starter_id,
                "title": frontend["title"],
                "kind": "runnable_strategy",
                "data_source": config.get("data_source", "demo_etf"),
                "engine_options": config.get("engine_options", {}),
                "portfolio_config": config,
                "strategy": config["strategies"][0],
                "source_example": entry["source_example"],
                "expected_identity": expected_identity,
            }
        )
    by_id = {entry["id"]: entry for entry in catalog}
    for alias_id, starter_id in {
        "daily_multi_symbol_dsl": "momentum-demo",
        "intraday_equity_sessions_dsl": "intraday-rth-demo",
    }.items():
        alias = dict(by_id[starter_id])
        alias.update({"id": alias_id, "alias_of": starter_id})
        catalog.append(alias)
    return catalog
