"""Research-integrity regression tests for the retained Â§2.4 behavior.

Each test maps 1:1 to a Â§2.4 row from HARDENING_AND_PRODUCTIZATION_SPEC.md and
asserts the CORRECTED behavior. These bugs corrupt which strategy a sweep reports
as best, or 100×-misreport headline KPIs, on the ACTIVE GUI surface — so they are
P0-adjacent for the sellable wedge.

Run in the main photontest environment:

    .venv/bin/python -m pytest \
        photondesk/backend/tests/test_research_integrity_bugs.py -q

(The bare photondesk backend venv intentionally ships without photontest;
``run_manager``/``sweep_service`` hard-import a couple of core symbols at module
load — see tests/test_sweep_optimizer_parity.py. 2.4.f stubs that symbol; the
sweep-integration tests use the real RunManager, hence the main venv.)

Shipping-path note (Â§2.4 Supersession): the sweep tab still routes through
``SweepService.execute_sweep`` (routes/sweeps.py:50) — Task 2b did NOT re-point it
at ``OptimizationService``. So 2.4.a/b/e are PROVEN on the SweepService path that
actually ships. 2.4.c/f live in metrics_calculator/run_manager and are fixed in
place. The old 2.4.d parameter-suggestion heuristic was deleted with the embedded
agent tool/proposal loop; the retained copilot is read-only explanatory chat.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types

import pytest


# ===========================================================================
# Shared sweep harness (real stores + RunManager; faked combo compute).
# ===========================================================================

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
    """One SweepService wired to a fresh temp SQLite DB (mirrors test_sweep_parallel)."""
    from photondesk.db import get_connection, init_db
    from photondesk.models import SessionCreate
    from photondesk.services.run_store import RunStore
    from photondesk.services.session_store import SessionStore
    from photondesk.services.run_manager import RunManager
    from photondesk.services.sweep_store import SweepStore
    from photondesk.services.sweep_service import SweepService

    db_path = tmp_path / "t.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    sweep_store = SweepStore(conn)
    service = SweepService(sweep_store, run_store, run_manager, max_workers=max_workers)
    session = session_store.create(SessionCreate(
        name="T", portfolio_config=BASE_CONFIG, data_source="demo_etf",
        start_date="2020-01-01", end_date="2024-01-01",
    ))
    return service, sweep_store, run_store, session.id, conn


def _spec(values):
    from photondesk.models import SweepSpec, SweepParam
    return SweepSpec(params=[SweepParam(path="strategies.0.max_positions", values=values)])


# ===========================================================================
# 2.4.a — concurrent sweeps must NOT share the per-execution best.
# ===========================================================================

@pytest.mark.asyncio
async def test_concurrent_sweeps_do_not_share_best(tmp_path, monkeypatch):
    """Two sweeps with DISJOINT objective ranges, run concurrently on the SHARED
    singleton SweepService, must each report their OWN best — no cross-contamination
    from a shared ``self._best`` singleton."""
    import photondesk.services.sweep_service as sweep_service_mod
    from tests._sweep_fake_workers import objective_eq_max_positions_worker

    # Serial path (workers=1) keeps both sweeps interleaving on the event loop via
    # the worker's small sleep, which is exactly where a shared instance-level
    # ``_best`` would corrupt one sweep with the other's value.
    monkeypatch.setattr(sweep_service_mod, "run_combo", objective_eq_max_positions_worker)

    service, sweep_store, run_store, session_id, conn = _make_service(tmp_path, max_workers=1)
    try:
        # A's objectives peak at 3.0; B's peak at 9.0 — disjoint.
        spec_a = _spec([1, 2, 3])
        spec_b = _spec([7, 8, 9])
        sweep_a = service.create_sweep(session_id, BASE_CONFIG, spec_a)
        sweep_b = service.create_sweep(session_id, BASE_CONFIG, spec_b)

        await asyncio.gather(
            service.execute_sweep(sweep_a.id, session_id, BASE_CONFIG, spec_a),
            service.execute_sweep(sweep_b.id, session_id, BASE_CONFIG, spec_b),
        )

        best_a_id = sweep_store.get(sweep_a.id).best_run_id
        best_b_id = sweep_store.get(sweep_b.id).best_run_id
        assert best_a_id is not None and best_b_id is not None
        best_a = run_store.get(best_a_id)
        best_b = run_store.get(best_b_id)
        # A's best is its 3.0 peak (NOT overwritten by B's 9.0); B's is its 9.0.
        assert best_a.metrics["Sharpe"] == pytest.approx(3.0)
        assert best_b.metrics["Sharpe"] == pytest.approx(9.0)
    finally:
        conn.close()


# ===========================================================================
# 2.4.b — failed/missing-metric runs must sort to the BOTTOM, never selected.
# ===========================================================================

def test_failed_runs_never_selected_as_best():
    """The best-selection ranking must push failed/missing/NaN-metric runs to the
    BOTTOM even when maximizing, so an errored run is never the reported best."""
    from photondesk.models import SweepRunResult
    from photondesk.services.sweep_service import rank_run_results

    def _r(run_id, obj, status):
        metrics = None if obj is None else {"Sharpe": obj}
        return SweepRunResult(
            run_id=run_id, run_number=1, status=status, params={},
            metrics=metrics, duration_ms=1,
        )

    trials = [
        _r("ok-hi", 1.0, "completed"),
        _r("nan", float("nan"), "failed"),
        _r("missing", None, "failed"),
        _r("ok-lo", 0.5, "completed"),
    ]
    ranked = rank_run_results(trials, sort_by="Sharpe", ascending=False)  # maximizing
    # Best (first) is the real 1.0 run, not the NaN/missing run.
    assert ranked[0].run_id == "ok-hi"
    assert ranked[0].metrics["Sharpe"] == 1.0
    # Failed/missing-metric runs are at the BOTTOM, never floated to the top.
    assert {ranked[-1].run_id, ranked[-2].run_id} == {"nan", "missing"}


# ===========================================================================
# 2.4.c — extended metrics: recovery factor uses canonical units.
# ===========================================================================

def test_extended_metrics_recovery_factor_uses_decimal_drawdown():
    """Recovery factor aligns the equity return with MaxDD converted to a fraction."""
    from photondesk.services.metrics_calculator import compute_extended_metrics

    # Engine wire units: MaxDD percent (-10.0), equity return decimal (0.185).
    metrics = {"CAGR": 0.185, "MaxDD": -10.0, "PctWins": 0.62}
    equity_series = {"curves": {"Portfolio": [100000.0, 118500.0]}}
    m = compute_extended_metrics(metrics, equity_series, trades=[])

    assert m["recovery_factor"] == pytest.approx(1.85, abs=1e-2)


def test_extended_metrics_zero_drawdown_degrades_safely():
    """Division-by-zero (MaxDD == 0) must degrade to 0, never NaN/inf."""
    from photondesk.services.metrics_calculator import compute_extended_metrics

    m = compute_extended_metrics(
        {"CAGR": 0.10, "MaxDD": 0.0, "PctWins": 0.5},
        {"curves": {"Portfolio": [100000.0, 110000.0]}},
        trades=[],
    )
    assert m["recovery_factor"] == 0.0


# ===========================================================================
# 2.4.e — cancelling a sweep cascades to children (no orphaned 'pending').
# ===========================================================================

@pytest.mark.asyncio
async def test_cancel_cascades_to_children(tmp_path, monkeypatch):
    """Cancel a sweep with non-terminal children and assert NO child run is left
    'pending' — cancel must cascade to all non-terminal children.

    Drives the PARALLEL path (workers>1), which creates ALL child runs up-front
    before any compute starts; cancellation must not leave unrecorded children
    'pending' forever. The cascade lives in ``cancel_sweep`` so it is robust
    regardless of which execution path a sweep took.
    """
    import photondesk.services.sweep_service as sweep_service_mod
    from tests._sweep_fake_workers import cancel_probe_worker

    # Slow worker so children sit 'pending' (created up-front) while we cancel.
    monkeypatch.setattr(sweep_service_mod, "run_combo", cancel_probe_worker)

    service, sweep_store, run_store, session_id, conn = _make_service(tmp_path, max_workers=4)
    try:
        spec = _spec([1, 2, 3, 4, 5, 6])
        sweep = service.create_sweep(session_id, BASE_CONFIG, spec)

        async def _cancel_soon():
            # Cancel after the runs are created but before they all finish.
            await asyncio.sleep(0.05)
            service.cancel_sweep(sweep.id)

        await asyncio.gather(
            service.execute_sweep(sweep.id, session_id, BASE_CONFIG, spec),
            _cancel_soon(),
        )

        children = run_store.list_runs_for_sweep(sweep.id)
        assert children, "sweep produced no child runs"
        assert all(c.status != "pending" for c in children), (
            "cancel left orphaned 'pending' children: "
            + str([(c.id, c.status) for c in children])
        )
    finally:
        conn.close()


# ===========================================================================
# 2.4.f — pub/sub dicts must be mutated under a lock + iterated over a snapshot.
# ===========================================================================

def _install_run_manager_stub(monkeypatch):
    """Stub the canonical engine-options module in the lean backend environment."""
    if "photondesk.services.run_manager" in sys.modules:
        return
    try:
        import photontest.app_services.services.engine_options_schema  # noqa: F401
        return
    except Exception:
        pass
    root = sys.modules.get("photontest") or types.ModuleType("photontest")
    root.__path__ = []
    app_services = types.ModuleType("photontest.app_services")
    app_services.__path__ = []
    services = types.ModuleType("photontest.app_services.services")
    services.__path__ = []
    schema = types.ModuleType("photontest.app_services.services.engine_options_schema")
    schema.DEFAULT_ENGINE = "photon_v3"
    root.app_services = app_services
    app_services.services = services
    services.engine_options_schema = schema
    monkeypatch.setitem(sys.modules, "photontest", root)
    monkeypatch.setitem(sys.modules, "photontest.app_services", app_services)
    monkeypatch.setitem(sys.modules, "photontest.app_services.services", services)
    monkeypatch.setitem(sys.modules, "photontest.app_services.services.engine_options_schema", schema)


class _TripwireDict(dict):
    """A dict that records the MAX number of threads accessing it concurrently.

    The 2.4.f fix is a ``threading.Lock`` that serializes EVERY touch of the
    shared pub/sub registries. We instrument the *data structure itself* (not the
    lock), so the test catches the bug even if a regression simply STOPS taking
    the lock — a meter wrapped around ``_pubsub_lock`` cannot see code that no
    longer enters the lock, but a tripwire on the dict sees every access.

    Every structural / lookup / iteration op bumps an in-flight counter, yields
    (``time.sleep(0)`` widens the window so a real overlap is observed
    deterministically), then decrements. If two threads are ever inside at once
    the access was NOT serialized by ``_pubsub_lock`` and ``max_concurrent`` rises
    above 1.

    Why not assert on ``RuntimeError: ... changed size during iteration``? CPython
    raises that for dict/set iteration but NEVER for the list-valued
    ``_run_subscribers``, and the production outer-dict iterations are single-shot
    (``next(iter(...))``) and effectively atomic under the GIL — so a crash-based
    assertion would let an unlocked regression slip through silently (the exact
    blind spot the prior version of this test had).
    """

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self._inflight = 0
        self.max_concurrent = 0
        self._meter = threading.Lock()

    def _enter(self) -> None:
        with self._meter:
            self._inflight += 1
            if self._inflight > self.max_concurrent:
                self.max_concurrent = self._inflight
        time.sleep(0)

    def _exit(self) -> None:
        with self._meter:
            self._inflight -= 1

    def __setitem__(self, key, value):
        self._enter()
        try:
            return super().__setitem__(key, value)
        finally:
            self._exit()

    def __getitem__(self, key):
        self._enter()
        try:
            return super().__getitem__(key)
        finally:
            self._exit()

    def __delitem__(self, key):
        self._enter()
        try:
            return super().__delitem__(key)
        finally:
            self._exit()

    def __iter__(self):
        self._enter()
        try:
            # Materialize the keys while "inside" so the iteration overlaps any
            # concurrent unguarded access, mirroring the production next(iter(...)).
            return iter(list(super().keys()))
        finally:
            self._exit()

    def __len__(self):
        self._enter()
        try:
            return super().__len__()
        finally:
            self._exit()

    def get(self, *a, **k):
        self._enter()
        try:
            return super().get(*a, **k)
        finally:
            self._exit()

    def pop(self, *a, **k):
        self._enter()
        try:
            return super().pop(*a, **k)
        finally:
            self._exit()


def test_pubsub_threadsafe_snapshot_under_concurrency(monkeypatch):
    """Hammer publish / subscribe / unsubscribe / replay-read from many threads
    and assert the pub/sub registries are only ever touched under the lock.

    Two independent guarantees are checked:

    1. **No exception escapes** — the engine ``emit`` callback drives
       ``_publish_run_event`` from ``asyncio.to_thread`` worker threads while WS
       routes subscribe/unsubscribe on the loop. Nothing should ever raise.

    2. **Serialized access (the discriminating check)** — the shared
       ``_run_replay`` dict is swapped for a tripwire that records concurrent
       access. With the lock, every touch serializes, so ``max_concurrent == 1``.
       If a future change moves any registry mutation or iteration out from under
       ``_pubsub_lock`` (e.g. dropping the snapshot in ``_publish_run_event`` or
       the lock in ``_add_subscriber``), two threads touch the dict at once and
       this assertion fails. This catches the stripped-lock / no-snapshot
       regression that a crash-based assertion misses entirely.
    """
    _install_run_manager_stub(monkeypatch)
    from photondesk.services import run_manager

    # Swap the shared dicts for tripwires BEFORE any churn. Patching the module
    # globals is enough: the production code reads them by global name.
    replay_tripwire = _TripwireDict()
    monkeypatch.setattr(run_manager, "_run_replay", replay_tripwire)
    monkeypatch.setattr(run_manager, "_run_subscribers", {})

    # Pre-seed a real subscriber on THIS loop so _publish has something to iterate.
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_subscribe_on(run_manager, loop))

        errors: list[Exception] = []
        # Churn across MANY run_ids (not a single one) so the outer ``_run_replay``
        # dict structurally mutates — inserts beyond ``_REPLAY_MAX_RUNS`` fire the
        # eviction loop that iterates+pops the outer dict, exactly what the lock
        # must serialize against concurrent reads.
        span = run_manager._REPLAY_MAX_RUNS + 50

        def churn(worker: int) -> None:
            try:
                # 300 iterations per worker covers the full 306-run eviction
                # span while keeping Sleep(0)-instrumented contention bounded
                # on Windows, where 12,000 loop turns can take tens of minutes.
                iterations = 300
                for i in range(iterations):
                    run_id = f"r{(worker * iterations + i) % span}"
                    q: asyncio.Queue = asyncio.Queue(
                        maxsize=run_manager._RUN_QUEUE_MAXSIZE
                    )
                    run_manager._add_subscriber(run_id, q, loop)
                    run_manager._publish_run_event(run_id, {"type": "progress", "x": 1})
                    run_manager.get_replay_events(run_id)
                    run_manager.unsubscribe_run(run_id, q)
                    run_manager.clear_replay(run_id)
            except Exception as e:  # noqa: BLE001 — we WANT to catch any race here
                errors.append(e)

        threads = [threading.Thread(target=churn, args=(w,)) for w in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"pub/sub race raised: {errors[:3]}"
        # The discriminating assertion: the shared dict was only ever touched by
        # one thread at a time, i.e. every access went through _pubsub_lock.
        assert replay_tripwire.max_concurrent == 1, (
            "pub/sub registry _run_replay was accessed concurrently outside the "
            f"lock (max_concurrent={replay_tripwire.max_concurrent}); a mutation/"
            "iteration is no longer guarded by _pubsub_lock"
        )
    finally:
        loop.close()


async def _subscribe_on(run_manager, loop):
    return run_manager.subscribe_run("r1")
