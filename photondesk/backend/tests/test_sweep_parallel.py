"""Parallel-sweep execution: canonical worker path uses >1 worker and matches serial.

These tests exercise the real canonical ProcessPoolExecutor path used by
`SweepService._execute_via_canonical_optimizer` but swap the heavy real combo compute
(`run_combo`, which boots the engine per subprocess) for a lightweight picklable
fake (tests/_sweep_fake_workers.py) so they stay fast and deterministic.
"""

from __future__ import annotations

import pytest

import photondesk.services.sweep_service as sweep_service_mod
from photondesk.db import get_connection, init_db
from photondesk.models import SweepSpec, SweepParam
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.run_manager import RunManager
from photondesk.services.sweep_store import SweepStore
from photondesk.services.sweep_service import (
    SweepService, generate_combinations, _resolve_worker_count,
)

from tests._sweep_fake_workers import pid_worker, deterministic_worker


BASE_CONFIG = {
    "name": "P",
    "strategies": [{"name": "RSI2", "side": "long", "entry_setup": "RSI(2) < 15",
                    "exit_rule": "RSI(2) > 50", "max_positions": 5,
                    "qty_type": "percent", "quantity": 0.2}],
    "initial_capital": 100000,
    "data_source": "demo_etf",
    "start_date": "2020-01-01",
    "end_date": "2024-01-01",
    "engine_options": {"commission": 0.001},
}


def _make_service(tmp_path, max_workers):
    db_path = tmp_path / "t.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    sweep_store = SweepStore(conn)
    service = SweepService(sweep_store, run_store, run_manager, max_workers=max_workers)
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(
        name="T", portfolio_config=BASE_CONFIG, data_source="demo_etf",
        start_date="2020-01-01", end_date="2024-01-01",
    ))
    return service, sweep_store, run_store, session.id, conn


SPEC = SweepSpec(params=[SweepParam(path="strategies.0.max_positions", values=[2, 4, 6, 8])])


# --- worker-count resolution (pure) ---

def test_resolve_worker_count_serial_for_single_combo():
    assert _resolve_worker_count(1, override=8) == 1


def test_resolve_worker_count_disabled_when_cap_le_1():
    assert _resolve_worker_count(10, override=1) == 1


def test_resolve_worker_count_capped():
    # cap=2 dominates even with many combos / many cpus.
    assert _resolve_worker_count(50, override=2) == 2


# --- parallel path uses real subprocesses ---

@pytest.mark.asyncio
async def test_parallel_sweep_runs_combos_in_worker_process(tmp_path, monkeypatch):
    """A multi-combo sweep with workers>1 runs combo compute outside the parent."""
    # Swap the heavy real compute for a fast PID-tagging fake (picklable/importable).
    monkeypatch.setattr(sweep_service_mod, "run_combo", pid_worker)

    service, sweep_store, run_store, session_id, conn = _make_service(tmp_path, max_workers=4)
    try:
        sweep = service.create_sweep(session_id, BASE_CONFIG, SPEC)
        await service.execute_sweep(sweep.id, session_id, BASE_CONFIG, SPEC)

        detail = service.get_sweep_detail(sweep.id, session_id)
        assert detail is not None
        assert len(detail.runs) == 4
        # All combos completed.
        assert all(r.status == "completed" for r in detail.runs)
        # A worker PID distinct from the parent proves compute crossed the
        # ProcessPoolExecutor boundary. Very short tasks are not guaranteed to
        # be spread across multiple children on every platform.
        pids = {r.metrics["pid"] for r in detail.runs if r.metrics and "pid" in r.metrics}
        assert pids
        import os
        assert os.getpid() not in pids
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_parallel_results_identical_to_serial(tmp_path, monkeypatch):
    """Same combos -> identical recorded results whether run serial or parallel."""
    monkeypatch.setattr(sweep_service_mod, "run_combo", deterministic_worker)

    # Serial (workers forced to 1).
    s_service, _, _, s_sid, s_conn = _make_service(tmp_path / "serial", max_workers=1)
    try:
        s_sweep = s_service.create_sweep(s_sid, BASE_CONFIG, SPEC)
        await s_service.execute_sweep(s_sweep.id, s_sid, BASE_CONFIG, SPEC)
        s_detail = s_service.get_sweep_detail(s_sweep.id, s_sid)
        serial_metrics = sorted(r.metrics["Sharpe"] for r in s_detail.runs)
    finally:
        s_conn.close()

    # Parallel (workers>1).
    p_service, _, _, p_sid, p_conn = _make_service(tmp_path / "par", max_workers=4)
    try:
        p_sweep = p_service.create_sweep(p_sid, BASE_CONFIG, SPEC)
        await p_service.execute_sweep(p_sweep.id, p_sid, BASE_CONFIG, SPEC)
        p_detail = p_service.get_sweep_detail(p_sweep.id, p_sid)
        parallel_metrics = sorted(r.metrics["Sharpe"] for r in p_detail.runs)
    finally:
        p_conn.close()

    assert parallel_metrics == serial_metrics
    # The best run is the one maximizing Sharpe (max_positions=8 -> 8*1.5=12.0).
    assert max(parallel_metrics) == pytest.approx(12.0)


@pytest.mark.asyncio
async def test_parallel_sweep_emits_progress_events(tmp_path, monkeypatch):
    """Streaming events (sweep_started / run_started / run_completed / sweep_completed)
    are preserved on the parallel path."""
    monkeypatch.setattr(sweep_service_mod, "run_combo", deterministic_worker)

    service, sweep_store, run_store, session_id, conn = _make_service(tmp_path, max_workers=4)
    try:
        sweep = service.create_sweep(session_id, BASE_CONFIG, SPEC)
        q = sweep_service_mod.subscribe_sweep(sweep.id)
        await service.execute_sweep(sweep.id, session_id, BASE_CONFIG, SPEC)

        events = []
        while not q.empty():
            events.append(q.get_nowait())
        types = [e["type"] for e in events]
        assert "sweep_started" in types
        assert types.count("run_started") == 4
        assert types.count("run_completed") == 4
        assert "sweep_completed" in types
        # Final event reports completed status.
        completed = [e for e in events if e["type"] == "sweep_completed"][0]
        assert completed["status"] == "completed"
    finally:
        conn.close()
