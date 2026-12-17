from __future__ import annotations

from photontest.reconciliation_manifest import (
    build_run_input_manifest,
    compare_input_manifests,
    manifest_sha256,
)


def _identity() -> dict:
    return {
        "provider": "flexdata",
        "provider_version": "1.2.3",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 20,
        "symbols": ["ES.n.0"],
        "columns": ["O", "H", "L", "C", "V", "contract"],
        "coverage": {"first": "2024-01-01", "last": "2024-01-31"},
        "cache_policy": {"sync": False, "realtime": False},
    }


def test_run_manifest_contains_one_honest_data_and_economics_contract():
    manifest = build_run_input_manifest(
        manifest_id="run",
        engine="photon",
        requested_start_date="2024-01-01",
        requested_end_date="2024-01-31",
        loaded_data_identity=_identity(),
        timezone="America/Chicago",
        calendar="CME",
        session="globex",
        timeframe="1d",
        adjustment_policy="difference_back_adjusted",
        data_contract={
            "symbol_lifecycle_policy": "continuous_contract_with_observed_identity",
            "dividend_policy": "not_applicable",
            "split_policy": "not_applicable",
            "selection_method": "declared_contract_universe",
            "membership_state": "known",
            "instrument_economics": {
                "status": "bound",
                "point_value": {"ES.n.0": "50"},
                "tick_size": {"ES.n.0": "0.25"},
                "currency": {"ES.n.0": "USD"},
                "contract_identity": "observed_per_bar",
            },
        },
    )

    contract = manifest["data_contract"]
    assert contract["symbol_lifecycle_policy"] == "continuous_contract_with_observed_identity"
    assert contract["timezone"] == "America/Chicago"
    assert contract["calendar"] == "CME"
    assert contract["session"] == "globex"
    assert contract["frequency"] == "1d"
    assert contract["price_basis"] == "difference_back_adjusted"
    assert contract["source"]["provider"] == "flexdata"
    assert contract["span"] == _identity()["coverage"]
    assert contract["realtime"] is False
    assert contract["membership_state"] == "known"
    assert contract["strategy_quality_eligible"] is True
    assert contract["instrument_economics"]["point_value"]["ES.n.0"] == "50"
    assert manifest["manifest_sha256"] == manifest_sha256(manifest)


def test_unknown_membership_is_visible_and_refuses_strategy_quality_claims():
    manifest = build_run_input_manifest(
        manifest_id="run",
        engine="photon",
        requested_start_date="2024-01-01",
        requested_end_date="2024-01-31",
        loaded_data_identity=_identity(),
    )

    contract = manifest["data_contract"]
    assert contract["membership_state"] == "unknown"
    assert contract["strategy_quality_eligible"] is False
    assert "membership_unknown" in contract["findings"]
    assert (
        contract["instrument_economics"]["contract_identity"]
        == "present_in_run_data"
    )


def test_invalid_membership_state_is_refused():
    import pytest

    with pytest.raises(ValueError, match="membership_state"):
        build_run_input_manifest(
            manifest_id="run",
            engine="photon",
            requested_start_date="2024-01-01",
            requested_end_date="2024-01-31",
            loaded_data_identity=_identity(),
            data_contract={"membership_state": "probably"},
        )


def test_membership_contract_participates_in_reconciliation():
    common = dict(
        manifest_id="run",
        engine="photon",
        requested_start_date="2024-01-01",
        requested_end_date="2024-01-31",
        loaded_data_identity=_identity(),
    )
    known = build_run_input_manifest(
        **common, data_contract={"membership_state": "known"}
    )
    unknown = build_run_input_manifest(**common)

    comparison = compare_input_manifests(known, unknown)
    assert not comparison.compatible
    assert {item["field"] for item in comparison.mismatches} == {"data_contract"}
