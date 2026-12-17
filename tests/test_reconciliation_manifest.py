from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from photontest.reconciliation_manifest import (
    attach_manifest_status,
    build_input_manifest,
    build_matrix_data_identity,
    build_run_input_manifest,
    build_manifest_status,
    compare_input_manifests,
    load_input_manifest,
)


ROOT = Path(__file__).parents[1]
FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "reconciliation_manifest"


def test_chunked_matrix_identity_matches_dense_without_materializing() -> None:
    dense = np.array([[1.0, np.nan], [1.0, np.nan], [2.0, 3.0]], dtype=np.float64)

    class ChunkedRows:
        shape = dense.shape
        dtype = dense.dtype

        def __array__(self, *_args, **_kwargs):
            raise AssertionError("identity hashing must not materialize compact rows")

        def iter_dense_chunks(self):
            yield dense[:1]
            yield dense[1:]

    kwargs = {"dates": ["a", "b", "c"], "symbols": ["X", "Y"]}
    expected = build_matrix_data_identity(matrices={"clock": dense}, **kwargs)
    actual = build_matrix_data_identity(matrices={"clock": ChunkedRows()}, **kwargs)
    assert actual == expected


def _manifest(**overrides):
    params = {
        "manifest_id": "case",
        "engine": "realtest",
        "symbols": ["AAA", "BBB"],
        "start_date": "2024-01-02",
        "end_date": "2024-01-04",
        "source_files": {"ohlcv": FIXTURE_ROOT / "adjusted_daily_equity.csv"},
        "base_dir": ROOT,
    }
    params.update(overrides)
    return build_input_manifest(**params)


def test_build_input_manifest_hashes_sources_and_redacts_to_relative_paths() -> None:
    manifest = _manifest()

    assert manifest["schema_version"] == "photontest.reconciliation.input-manifest.v1"
    assert manifest["source_files"]["ohlcv"]["path"] == (
        "tests/fixtures/reconciliation_manifest/adjusted_daily_equity.csv"
    )
    assert manifest["source_files"]["ohlcv"]["sha256"]
    assert manifest["manifest_sha256"] == _manifest()["manifest_sha256"]
    assert "C:\\" not in json.dumps(manifest)


def test_compare_manifests_allows_engine_and_manifest_id_differences() -> None:
    realtest = _manifest(manifest_id="rt", engine="realtest")
    photon = _manifest(manifest_id="pt", engine="photon")

    comparison = compare_input_manifests(realtest, photon)

    assert comparison.compatible
    assert comparison.to_dict() == {
        "status": "compatible",
        "mismatch_count": 0,
        "mismatches": [],
    }


def test_compare_manifests_refuses_material_input_mismatches() -> None:
    realtest = _manifest()
    photon = _manifest(
        symbols=["AAA"],
        end_date="2024-01-03",
        calendar="24x7",
        snapshot_policy="decision_time_latest",
        source_files={"ohlcv": FIXTURE_ROOT / "missing_symbol_day.csv"},
    )

    comparison = compare_input_manifests(realtest, photon)
    fields = {item["field"]: item["bucket"] for item in comparison.mismatches}

    assert comparison.status == "incompatible"
    assert fields == {
        "symbols": "symbol_universe_mismatch",
        "end_date": "date_range_mismatch",
        "calendar": "calendar_session_mismatch",
        "snapshot_policy": "snapshot_policy_mismatch",
        "source_files": "data_identity_mismatch",
    }


def test_compare_manifests_includes_existing_provenance_fields() -> None:
    identity = {
        "provider": "csv",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 2,
        "symbols": ["AAA"],
        "columns": ["O", "H", "L", "C", "V"],
        "coverage": {"first": "2024-01-02", "last": "2024-01-03"},
    }

    def run_manifest(**kwargs):
        return build_run_input_manifest(
            manifest_id="run",
            engine="photon",
            requested_start_date="2024-01-02",
            requested_end_date="2024-01-03",
            loaded_data_identity=identity,
            **kwargs,
        )

    unvalidated = run_manifest()
    validated = run_manifest(
        data_provenance={"quality_label": "validated_pit_membership"},
        declared_semantic_fields=("timezone",),
    )

    fields = {item["field"] for item in compare_input_manifests(unvalidated, validated).mismatches}
    assert {"data_trust", "semantic_field_provenance"}.issubset(fields)


def test_public_manifest_fixtures_cover_declared_edge_cases() -> None:
    expected = {
        "adjusted_daily_equity.csv",
        "missing_symbol_day.csv",
        "threshold_flip.csv",
        "rank_cutoff_tie.csv",
        "short_date_slice.csv",
    }

    assert {path.name for path in FIXTURE_ROOT.glob("*.csv")} == expected
    for fixture in expected:
        manifest = _manifest(
            manifest_id=fixture.removesuffix(".csv"),
            source_files={"ohlcv": FIXTURE_ROOT / fixture},
        )
        assert manifest["source_files"]["ohlcv"]["size_bytes"] > 0
        assert manifest["source_files"]["ohlcv"]["sha256"]


def test_manifest_refuses_named_pit_edge_policy_mismatches() -> None:
    realtest = _manifest()
    cases = [
        (
            "threshold_flip.csv",
            {"snapshot_policy": "decision_time_latest"},
            "snapshot_policy_mismatch",
        ),
        (
            "rank_cutoff_tie.csv",
            {"rank_tie_policy": "input_order"},
            "ranking_policy_mismatch",
        ),
        (
            "short_date_slice.csv",
            {"date_slice_policy": "inclusive_start_exclusive_end"},
            "date_slice_policy_mismatch",
        ),
        (
            "missing_symbol_day.csv",
            {"missing_data_policy": "drop_missing_rows"},
            "data_identity_mismatch",
        ),
        (
            "adjusted_daily_equity.csv",
            {"lookback_warmup_policy": "truncate_to_available_cache"},
            "warmup_policy_mismatch",
        ),
    ]

    for fixture, overrides, expected_bucket in cases:
        photon = _manifest(
            source_files={"ohlcv": FIXTURE_ROOT / fixture},
            **overrides,
        )
        comparison = compare_input_manifests(realtest, photon)
        buckets = {item["bucket"] for item in comparison.mismatches}
        assert expected_bucket in buckets


def test_manifest_status_and_packet_attachment_refuse_incompatible_claims() -> None:
    realtest = _manifest()
    photon = _manifest(snapshot_policy="decision_time_latest")
    packet = {
        "status": "matched",
        "mismatch_buckets": {"data_profile_mismatch": 0},
        "mismatches": [],
    }

    status = build_manifest_status(realtest_manifest=realtest, photon_manifest=photon)
    attached = attach_manifest_status(
        packet,
        realtest_manifest=realtest,
        photon_manifest=photon,
    )

    assert status["status"] == "refused"
    assert attached["status"] == "blocked"
    assert attached["mismatch_buckets"]["data_profile_mismatch"] == 1
    assert attached["mismatches"][0]["field"] == "input_manifest.snapshot_policy"


def test_load_input_manifest_rejects_wrong_schema(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": "old"}), encoding="utf-8")

    try:
        load_input_manifest(path)
    except ValueError as exc:
        assert "schema_version" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_load_input_manifest_rejects_tampered_payload(tmp_path: Path) -> None:
    payload = _manifest()
    payload["symbols"] = ["TAMPERED"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    try:
        load_input_manifest(path)
    except ValueError as exc:
        assert "manifest_sha256" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected tampered manifest to fail closed")


def test_run_input_manifest_binds_loaded_content_query_and_semantics() -> None:
    loaded_data = {
        "schema": "photontest.loaded-data-provenance.v1",
        "provider": "flexdata",
        "provider_version": "1.2.3",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 4,
        "columns": ["open", "high", "low", "close", "volume"],
        "symbols": ["AAPL", "MSFT"],
        "symbol_mapping": None,
        "coverage": {
            "first": "2024-01-02T14:30:00+00:00",
            "last": "2024-01-02T15:30:00+00:00",
        },
        "cache_policy": {"sync": False, "realtime": False},
    }

    manifest = build_run_input_manifest(
        manifest_id="run-1",
        engine="photon",
        requested_start_date="2024-01-02",
        requested_end_date="2024-01-02",
        loaded_data_identity=loaded_data,
        timezone="America/New_York",
        calendar="XNYS",
        session="rth",
        timeframe="60m",
        bar_label="start",
        adjustment_policy="split_adjusted",
        missing_data_policy="explicit_nan_grid",
        snapshot_policy="finalized_close",
        date_slice_policy="inclusive_start_inclusive_end",
        lookback_warmup_policy="full_required_history_or_refuse",
        continuous_futures_policy="not_applicable",
    )

    assert manifest["schema_version"] == "photontest.run-input-manifest.v2"
    assert manifest["data_identity"]["content_sha256"] == "b" * 64
    assert manifest["data_identity"]["query_sha256"] == "a" * 64
    assert manifest["symbols"] == ["AAPL", "MSFT"]
    assert manifest["timeframe"] == "60m"
    assert manifest["bar_label"] == "start"
    assert len(manifest["manifest_sha256"]) == 64


def test_run_input_manifest_refuses_unresolved_or_empty_loaded_data() -> None:
    base = {
        "provider": "flexdata",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 1,
        "symbols": ["AAPL"],
        "coverage": {"first": "2024-01-02", "last": "2024-01-02"},
    }

    for mutation, expected in (
        ({"content_sha256": None}, "content_sha256"),
        ({"query_sha256": None}, "query_sha256"),
        ({"row_count": 0}, "row_count"),
        ({"symbols": []}, "symbols"),
        ({"coverage": {"first": None, "last": None}}, "coverage"),
    ):
        loaded_data = {**base, **mutation}
        try:
            build_run_input_manifest(
                manifest_id="run-1",
                engine="photon",
                requested_start_date="2024-01-02",
                requested_end_date="2024-01-02",
                loaded_data_identity=loaded_data,
            )
        except ValueError as exc:
            assert expected in str(exc)
        else:  # pragma: no cover
            raise AssertionError(f"expected unresolved {expected} to fail closed")


def test_matrix_identity_is_the_same_on_any_number_of_threads_and_sees_one_changed_value():
    import numpy as np
    from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
    from photontest.reconciliation_manifest import build_matrix_data_identity

    rng = np.random.default_rng(3)
    matrices = {name: rng.normal(size=(50, 4)) for name in ("C", "H", "L", "O", "V")}
    matrices["flag"] = np.asfortranarray(rng.random((50, 4)) > 0.5)  # not C-contiguous
    arguments = dict(dates=[f"2026-01-{day:02d}" for day in range(1, 51)], symbols=["A", "B", "C", "D"])
    serial = build_matrix_data_identity(matrices=matrices, **arguments)
    with use_scheduler(SetupScheduler(4)):
        threaded = build_matrix_data_identity(matrices=matrices, **arguments)
    assert serial == threaded and serial["schema"] == "photontest.loaded-data-provenance.v2"
    changed = dict(matrices, C=matrices["C"].copy())
    changed["C"][49, 3] = np.nextafter(changed["C"][49, 3], np.inf)
    assert build_matrix_data_identity(matrices=changed, **arguments)["content_sha256"] != serial["content_sha256"]
