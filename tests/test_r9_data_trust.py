"""R9: the run identity artifact states its data-trust level, and never overstates it.

The typed `data_not_point_in_time` finding had zero code occurrences while the spec promised
it. It is emitted whenever point-in-time proof is *unavailable* — including on a PASSING
structural validation, because `pit_contract.py` certifies structure, provenance and
membership, never provider historical truth or survivorship freedom (its own docstring). A
passing validation upgrades `pit_status`; it must never clear the finding, or the manifest
would manufacture confidence in exactly the place the research rules forbid it.
"""
from __future__ import annotations

import pytest

from photontest.reconciliation_manifest import (
    DATA_NOT_POINT_IN_TIME,
    align_semantic_provenance,
    build_data_trust,
    build_run_input_manifest,
    manifest_sha256,
)


def _identity() -> dict:
    return {
        "provider": "csv",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 100,
        "symbols": ["AAA"],
        "columns": ["O", "H", "L", "C", "V"],
        "coverage": {"first": "2020-01-01", "last": "2020-12-31"},
    }


def _manifest(**kwargs) -> dict:
    return build_run_input_manifest(
        manifest_id="run-1",
        engine="photon",
        requested_start_date="2020-01-01",
        requested_end_date="2020-12-31",
        loaded_data_identity=_identity(),
        **kwargs,
    )


def test_the_finding_is_present_even_on_a_passing_structural_validation() -> None:
    validated = build_data_trust(
        {
            "quality_label": "validated_pit_membership",
            "pit_claim_status": "validated_pit_membership",
            "dataset_sha256": "c" * 64,
        }
    )
    assert validated["pit_status"] == "structurally_validated_membership"
    assert DATA_NOT_POINT_IN_TIME in validated["findings"], (
        "a passing structural validation cleared the finding — that upgrades the dataset to "
        "a truth level the validator explicitly cannot certify"
    )
    assert "structural" in validated["pit_status"] or "structur" in validated["statement"].lower()


def test_the_three_trust_levels_are_distinct_and_all_carry_the_finding() -> None:
    unvalidated = build_data_trust(None)
    provenance_only = build_data_trust({"loaded_data": {"provider": "csv"}})
    validated = build_data_trust({"quality_label": "validated_pit_membership"})

    statuses = {
        unvalidated["pit_status"],
        provenance_only["pit_status"],
        validated["pit_status"],
    }
    assert statuses == {
        "unvalidated",
        "provenance_only",
        "structurally_validated_membership",
    }
    for block in (unvalidated, provenance_only, validated):
        assert block["findings"] == [DATA_NOT_POINT_IN_TIME]


def test_every_manifest_carries_the_block_inside_the_digest() -> None:
    """Digest-gated: editing the trust claim must break the manifest seal."""
    plain = _manifest()
    claimed = _manifest(data_provenance={"quality_label": "validated_pit_membership"})

    assert plain["data_trust"]["pit_status"] == "unvalidated"
    assert claimed["data_trust"]["pit_status"] == "structurally_validated_membership"
    assert plain["manifest_sha256"] != claimed["manifest_sha256"], (
        "different trust claims, same digest — the block is not sealed"
    )

    tampered = dict(claimed)
    tampered["data_trust"] = dict(claimed["data_trust"], pit_status="point_in_time")
    assert manifest_sha256(tampered) != tampered["manifest_sha256"]


def test_legacy_manifests_pair_without_a_false_trust_mismatch() -> None:
    """A pre-R9 manifest has no data_trust; alignment fills the honest unvalidated reading
    and drops the stale digest — the same additive-field treatment provenance got (Bug 30)."""
    fresh = _manifest()
    legacy = _manifest()
    legacy.pop("data_trust")
    legacy["manifest_sha256"] = manifest_sha256(legacy)

    left, right = align_semantic_provenance(legacy, fresh)
    assert left["data_trust"]["pit_status"] == "unvalidated"
    assert "manifest_sha256" not in left and "manifest_sha256" not in right
    assert left == right


def test_the_receipt_formats_the_manifest_rather_than_reinventing_it() -> None:
    """R9's second half: photontest.run-receipt.v1 is a formatter over the core manifest."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    # Load the module by file path rather than through the package system: in a full suite
    # an earlier test can leave a differently-rooted `photondesk` cached in sys.modules, and
    # this test then failed order-dependently with ModuleNotFoundError (final gate run).
    receipt_path = (
        Path(__file__).resolve().parent.parent
        / "photondesk" / "backend" / "photondesk" / "services" / "run_receipt.py"
    )
    if not receipt_path.is_file():
        pytest.skip("PhotonDesk backend not present")
    spec = importlib.util.spec_from_file_location("_r9_run_receipt", receipt_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    build_run_receipt = module.build_run_receipt

    manifest = _manifest(
        timezone="UTC",
        session="globex",
        timeframe="1h",
        declared_semantic_fields=("timezone", "session", "timeframe"),
    )
    spec = SimpleNamespace(
        engine_options={"timezone": "America/New_York"},  # deliberately disagrees
        data_provenance={"input_manifest": manifest},
        start_date="1999-01-01",  # deliberately disagrees
        end_date="1999-12-31",
        initial_capital=1.0,
    )
    result = SimpleNamespace(
        portfolio_metrics={}, equity_dates=[], equity_curves={}, trades=[],
        input_manifest=manifest,
    )
    receipt = build_run_receipt("r1", {"name": "x"}, spec, result)

    assert receipt["timing"]["source"] == "input_manifest"
    assert receipt["timing"]["timezone"] == "UTC", (
        "the receipt re-derived timing from options instead of formatting the manifest"
    )
    assert receipt["timing"]["session"] == "globex"
    assert receipt["timing"]["timeframe"] == "1h"
    assert receipt["data_trust"]["pit_status"] == "unvalidated"
    assert receipt["data_trust"]["findings"] == [DATA_NOT_POINT_IN_TIME]
