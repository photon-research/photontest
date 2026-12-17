from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from photontest.app_services.domain.models import RunSpec, RunStatus
from photontest.app_services.services.run_manager import RunManager
from photontest.app_services.services.result_store import (
    IdempotencyConflictError,
    ResultStore,
)
from photontest_mcp.server import PhotonTestMCPServer, TOOL_DEFINITIONS


def _payload_hash(spec: RunSpec) -> str:
    return spec.payload_sha256()


def test_run_spec_payload_hash_is_canonical_for_nested_mapping_order():
    first = RunSpec(
        "P",
        "flexdata",
        "2024-01-01",
        "2024-02-01",
        engine_options={
            "flexdata_kwargs": {"provider": "norgate", "adjustment": "total_return"},
            "flexdata_universe_kwargs": {"index": "SP500", "point_in_time": True},
        },
    )
    reordered = RunSpec(
        "P",
        "flexdata",
        "2024-01-01",
        "2024-02-01",
        engine_options={
            "flexdata_universe_kwargs": {"point_in_time": True, "index": "SP500"},
            "flexdata_kwargs": {"adjustment": "total_return", "provider": "norgate"},
        },
    )
    changed = reordered.clone(engine_options={
        **reordered.engine_options,
        "flexdata_kwargs": {"adjustment": "split", "provider": "norgate"},
    })

    assert first.payload_sha256() == reordered.payload_sha256()
    assert first.payload_sha256() != changed.payload_sha256()


def test_concurrent_duplicate_and_restart_retry_return_one_durable_run(tmp_path):
    store = ResultStore(tmp_path)
    spec = RunSpec("P", "demo", "2024-01-01", "2024-02-01")
    payload_hash = _payload_hash(spec)

    def claim():
        return store.create_run_idempotent(
            spec,
            scope="workspace-a",
            idempotency_key="request-123",
            payload_sha256=payload_hash,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: claim(), range(8)))

    run_ids = {record.run_id for record, _created in outcomes}
    assert len(run_ids) == 1
    assert sum(created for _record, created in outcomes) == 1
    assert len(store.list_runs()) == 1

    reopened = ResultStore(tmp_path)
    restarted_record, created = reopened.create_run_idempotent(
        spec,
        scope="workspace-a",
        idempotency_key="request-123",
        payload_sha256=payload_hash,
    )
    assert restarted_record.run_id == next(iter(run_ids))
    assert created is False


def test_idempotency_key_conflicts_only_within_its_scope(tmp_path):
    store = ResultStore(tmp_path)
    original = RunSpec("P", "demo", "2024-01-01", "2024-02-01")
    changed = RunSpec("P", "demo", "2024-01-01", "2024-03-01")
    original_record, _ = store.create_run_idempotent(
        original,
        scope="workspace-a",
        idempotency_key="same-key",
        payload_sha256=_payload_hash(original),
    )

    with pytest.raises(IdempotencyConflictError):
        store.create_run_idempotent(
            changed,
            scope="workspace-a",
            idempotency_key="same-key",
            payload_sha256=_payload_hash(changed),
        )

    other, created = store.create_run_idempotent(
        changed,
        scope="workspace-b",
        idempotency_key="same-key",
        payload_sha256=_payload_hash(changed),
    )
    assert created is True
    assert other.run_id != original_record.run_id


def test_restart_retry_dispatches_a_durable_pending_claim_once(tmp_path, monkeypatch):
    store = ResultStore(tmp_path)
    spec = RunSpec("P", "demo", "2024-01-01", "2024-02-01")
    payload_hash = _payload_hash(spec)
    pending, created = store.create_run_idempotent(
        spec,
        scope="workspace-a",
        idempotency_key="crash-before-launch",
        payload_sha256=payload_hash,
    )
    assert created is True
    assert pending.status == RunStatus.PENDING

    launches = []
    monkeypatch.setenv("PHOTONTEST_PERSISTENT_WORKER", "0")  # count fresh worker launches
    monkeypatch.setattr(RunManager, "_read_output", lambda *_args: None)
    monkeypatch.setattr(
        "photontest.app_services.services.run_manager.subprocess.Popen",
        lambda *args, **kwargs: launches.append((args, kwargs)) or SimpleNamespace(pid=1234),
    )
    manager = RunManager(ResultStore(tmp_path))
    recovered, created = manager.start_run_idempotent(
        spec,
        scope="workspace-a",
        idempotency_key="crash-before-launch",
        payload_sha256=payload_hash,
    )

    assert created is False
    assert recovered.run_id == pending.run_id
    assert recovered.status == RunStatus.RUNNING
    assert len(launches) == 1


def test_concurrent_pending_recovery_has_one_dispatcher(tmp_path, monkeypatch):
    store = ResultStore(tmp_path)
    spec = RunSpec("P", "demo", "2024-01-01", "2024-02-01")
    payload_hash = _payload_hash(spec)
    store.create_run_idempotent(
        spec,
        scope="workspace-a",
        idempotency_key="concurrent-recovery",
        payload_sha256=payload_hash,
    )

    launches = []
    monkeypatch.setenv("PHOTONTEST_PERSISTENT_WORKER", "0")  # count fresh worker launches
    monkeypatch.setattr(RunManager, "_read_output", lambda *_args: None)
    monkeypatch.setattr(
        "photontest.app_services.services.run_manager.subprocess.Popen",
        lambda *args, **kwargs: launches.append((args, kwargs)) or SimpleNamespace(pid=1234),
    )

    def retry():
        return RunManager(ResultStore(tmp_path)).start_run_idempotent(
            spec,
            scope="workspace-a",
            idempotency_key="concurrent-recovery",
            payload_sha256=payload_hash,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: retry(), range(4)))

    assert len({record.run_id for record, _created in outcomes}) == 1
    assert all(record.status == RunStatus.RUNNING for record, _created in outcomes)
    assert len(launches) == 1


def test_run_creating_mcp_tools_accept_a_caller_idempotency_key():
    definitions = {tool["name"]: tool for tool in TOOL_DEFINITIONS}
    for name in ("start_run", "run_backtest"):
        schema = definitions[name]["parameters"]["properties"]["idempotency_key"]
        assert schema["minLength"] == 1
        assert schema["maxLength"] == 128


def test_idempotency_conflict_is_non_retryable():
    server = PhotonTestMCPServer(idempotency_scope="test-workspace")

    def conflict(**_kwargs):
        raise IdempotencyConflictError("different normalized run")

    server.session.start_run = conflict
    response = server.handle_tool_call(
        "start_run",
        {
            "portfolio_name": "P",
            "data_source": "demo",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "idempotency_key": "request-123",
        },
    )

    assert response["success"] is False
    assert response["error_category"] == "ConflictError"
    assert response["diagnostic"]["code"] == "MCP_IDEMPOTENCY_CONFLICT"
    assert response["diagnostic"]["retryable"] is False


def test_generic_runtime_failures_are_not_advertised_as_retryable():
    server = PhotonTestMCPServer()

    def fail(**_kwargs):
        raise RuntimeError("worker unavailable")

    server.session.start_run = fail
    response = server.handle_tool_call(
        "start_run",
        {
            "portfolio_name": "P",
            "data_source": "demo",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
        },
    )
    assert response["diagnostic"]["retryable"] is False
