"""Bug 30: adding provenance must not make old and new manifests report a data mismatch.

R14 added `semantic_field_provenance` to the run input manifest and deliberately did not bump the
schema version, on the reasoning that the field is additive and `load_input_manifest` recomputes
the digest over the payload as read. That reasoning was sound for loading and incomplete for
comparing: the reconciliation packet's R1 level compares manifests as whole mappings and rejects
unequal key sets outright, so a stored pre-R14 artifact paired with a fresh one mismatched on the
key set alone.

That is a false finding of the worst kind -- it says the *data* disagrees when only the record
format moved. Absence of the annotation is not disagreement about the annotation, so the key is
dropped from both sides when either lacks it.
"""
from __future__ import annotations

from photontest.reconciliation_manifest import (
    align_semantic_provenance,
    build_run_input_manifest,
    manifest_sha256,
)


def _identity() -> dict:
    return {
        "provider": "csv",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 10,
        "symbols": ["AAA"],
        "columns": ["O", "H", "L", "C", "V"],
        "coverage": {"first": "2020-01-01", "last": "2020-01-10"},
    }


def _manifest() -> dict:
    return build_run_input_manifest(
        manifest_id="run-1",
        engine="photon_v3",
        requested_start_date="2020-01-01",
        requested_end_date="2020-01-10",
        loaded_data_identity=_identity(),
    )


def _legacy() -> dict:
    """A manifest that could actually exist before R14.

    The first version of this popped the provenance key and kept the *fresh* digest, which no
    real artifact ever had -- a legacy digest was computed over a payload without provenance.
    That impossible fixture is what let a broken alignment pass: it hid that `manifest_sha256`
    still differed after normalising, so R1 still mismatched.
    """
    stale = _manifest()
    stale.pop("semantic_field_provenance")
    stale["manifest_sha256"] = manifest_sha256(stale)
    return stale


def test_a_legacy_manifest_pairs_with_a_fresh_one() -> None:
    left, right = align_semantic_provenance(_legacy(), _manifest())

    assert set(left) == set(right), (
        "key sets still differ, so a whole-mapping comparison would report a data mismatch "
        "caused purely by the new annotation"
    )
    assert left == right, (
        "aligned manifests still differ, so R1's whole-mapping comparison would report a data "
        "mismatch caused purely by the new annotation"
    )
    assert left["semantic_field_provenance"] == {
        f: "unavailable" for f in left["semantic_field_provenance"]
    }, "the legacy side must read as unavailable, not inherit the fresh side's claims"


def test_the_digest_cannot_reintroduce_the_mismatch() -> None:
    """`manifest_sha256` seals the payload as written, so it survives no normalisation."""
    left, right = align_semantic_provenance(_legacy(), _manifest())

    assert "manifest_sha256" not in left and "manifest_sha256" not in right


def test_two_fresh_manifests_keep_their_provenance() -> None:
    """Dropping it unconditionally would throw away what R14 exists to record."""
    left, right = align_semantic_provenance(_manifest(), _manifest())

    assert "semantic_field_provenance" in left
    assert "semantic_field_provenance" in right


def test_differing_provenance_between_two_fresh_manifests_still_differs() -> None:
    """The alignment must not launder a genuine disagreement.

    Same values on both sides, but one declared and one assumed, is a real difference in what
    the two runs actually knew -- and it must survive.
    """
    declared = build_run_input_manifest(
        manifest_id="run-2",
        engine="photon_v3",
        requested_start_date="2020-01-01",
        requested_end_date="2020-01-10",
        loaded_data_identity=_identity(),
        declared_semantic_fields=("timezone",),
    )
    left, right = align_semantic_provenance(declared, _manifest())

    assert left["semantic_field_provenance"] != right["semantic_field_provenance"]


def test_two_legacy_manifests_are_untouched() -> None:
    left, right = align_semantic_provenance(_legacy(), _legacy())

    assert "semantic_field_provenance" not in left
    assert "semantic_field_provenance" not in right
