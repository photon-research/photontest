import threading

import pytest
from photondesk.db import get_connection, init_db
from photondesk.services.optimization_store import OptimizationStore


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    conn = get_connection(db)
    # Seed sessions for the FK (get_connection enables PRAGMA foreign_keys=ON),
    # matching every other store test fixture (e.g. test_run_store, test_sweep_store).
    for sid in ("s1", "s2"):
        conn.execute(
            "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (sid, "Test", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
        )
    conn.commit()
    return OptimizationStore(conn)


def test_create_and_get(store):
    opt = store.create(session_id="s1", spec={"method": "grid"}, total_trials=12)
    assert opt.status == "pending"
    assert opt.total_trials == 12
    got = store.get(opt.id)
    assert got.id == opt.id and got.session_id == "s1"


def test_status_and_trial_summaries_roundtrip(store):
    opt = store.create(session_id="s1", spec={"method": "grid"}, total_trials=2)
    store.update_status(opt.id, "running")
    store.set_trial_summaries(opt.id, [{"trial_id": 0, "config": {"engine.max_positions": 5},
                                        "objective": 1.3, "status": "ok"}])
    store.set_overfit(opt.id, {"dsr": 0.91, "pbo": 0.08, "verdict": "robust"})
    store.set_best_run(opt.id, "run123")
    store.update_status(opt.id, "completed")
    got = store.get(opt.id)
    assert got.status == "completed"
    assert got.best_run_id == "run123"
    assert got.trial_summaries[0]["objective"] == 1.3
    assert got.overfit["verdict"] == "robust"


def test_list_for_session(store):
    store.create(session_id="s1", spec={}, total_trials=2)
    store.create(session_id="s1", spec={}, total_trials=2)
    store.create(session_id="s2", spec={}, total_trials=2)
    assert len(store.list_for_session("s1")) == 2


def test_concurrent_writes_no_commit_race(store):
    """Regression (Task 3 shipping-path data race): in ``main.py`` the synchronous
    ``DELETE /optimizations/{id}`` cancel handler and the background ``execute`` task share ONE
    ``OptimizationStore`` connection (``check_same_thread=False``, so cross-thread commits are
    allowed but NOT serialized). Hammering the store's write+commit methods from multiple threads
    must NOT raise ``sqlite3`` transaction-state errors ("cannot commit - no transaction is active"
    / "cannot start a transaction within a transaction" / cursor InterfaceError). The store must
    serialize its own commits."""
    opt = store.create(session_id="s1", spec={}, total_trials=4)
    errors: list[Exception] = []

    def writer() -> None:
        # 4 threads x 25 rounds caught the race 10 of 10 times with the store lock removed (2026-12-18),
        # in about 8 s; 300 rounds took 60-97 s in the full lane and set the PhotonDesk stage's wall time.
        for _ in range(25):
            try:
                store.update_status(opt.id, "running")
                store.increment_completed(opt.id)
            except Exception as exc:  # noqa: BLE001 — any sqlite txn-state error fails the test
                errors.append(exc)
                return

    threads = [threading.Thread(target=writer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent store writes raced: {errors[:3]}"


def test_managed_connection_uses_core_journal_and_recovers_running(store):
    from photontest.research.optimization_identity import build_optimization_run_identity
    from photontest.research.optimizer import freeze_optimization_plan

    opt = store.create(session_id="s1", spec={"method": "grid"}, total_trials=1)
    identity = build_optimization_run_identity(
        implementation_identity="release:test",
        implementation_dirty=False,
        base_strategy_identity="portfolio:test",
        data_identity="data:test",
        sample_descriptor={"role": "in_sample"},
        method="grid",
        parameter_space={"x": [1]},
        seed=0,
        n_iter=1,
        max_trials=1,
        objective="sharpe",
        objective_identity=None,
        direction="max",
        initial_capital=100_000,
        engine_options={},
        capture_returns=False,
    )
    plan = freeze_optimization_plan({"x": [1]}, method="grid", max_trials=1)
    journal = store.optimization_journal()
    journal.create_or_open(opt.id, identity, plan)
    journal.start(opt.id)
    store.update_status(opt.id, "running")
    assert store.recover_interrupted_optimizations() == 1
    assert store.get(opt.id).status == "interrupted"
    assert journal.status(opt.id) == "interrupted"


def test_absolute_trial_counts_are_idempotent(store):
    opt = store.create(session_id="s1", spec={}, total_trials=3)
    store.set_trial_counts(opt.id, completed=2, failed=1)
    store.set_trial_counts(opt.id, completed=2, failed=1)
    got = store.get(opt.id)
    assert (got.completed_trials, got.failed_trials) == (2, 1)
