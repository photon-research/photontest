from __future__ import annotations

import sqlite3

import pytest

from photontest.research.optimization_identity import build_optimization_run_identity
from photontest.research.optimization_journal import (
    OptimizationJournal,
    OptimizationJournalCorruption,
    OptimizationJournalMismatch,
    OptimizationJournalStateError,
)
from photontest.research.optimizer import Trial, freeze_optimization_plan


def _identity(**overrides):
    values = {
        "implementation_identity": "commit:abc",
        "implementation_dirty": False,
        "base_strategy_identity": "portfolio:1",
        "data_identity": "data:1",
        "sample_descriptor": {"role": "in_sample", "start": "2020-01-01"},
        "method": "grid",
        "parameter_space": {"value": [1, 2, 3]},
        "seed": 9,
        "n_iter": 20,
        "max_trials": 100,
        "objective": "sharpe",
        "objective_identity": None,
        "direction": "max",
        "initial_capital": 100_000.0,
        "engine_options": {},
        "capture_returns": True,
        "cost_model": {"kind": "bps", "value": 2.0},
    }
    values.update(overrides)
    return build_optimization_run_identity(**values)


@pytest.fixture
def journal(tmp_path):
    value = OptimizationJournal.open_path(
        tmp_path / "optimization.sqlite3", batch_size=1
    )
    yield value
    value.close()


def _plan():
    return freeze_optimization_plan(
        {"value": [1, 2, 3]}, method="grid", seed=9, max_trials=100
    )


def _trial(ordinal: int, *, status: str = "ok") -> Trial:
    return Trial(
        ordinal,
        {"value": ordinal + 1},
        float(ordinal) if status == "ok" else None,
        {"Sharpe": float(ordinal)} if status == "ok" else {},
        status,
        error="boom" if status == "error" else None,
        returns=[0.01, 0.02] if status == "ok" else [],
        final_equity=101.0 + ordinal if status == "ok" else None,
        trades=[],
        candidate_id=f"candidate:{ordinal}",
        executed_run_identity=f"run:{ordinal}",
        sample_descriptor={"role": "in_sample"},
        runtime_seconds=1.0,
    )


def test_create_reopen_and_exact_plan_validation(journal) -> None:
    journal.create_or_open("opt-1", _identity(), _plan())
    reopened = journal.create_or_open("opt-1", _identity(), _plan())
    assert reopened.status == "pending"
    with pytest.raises(OptimizationJournalMismatch) as exc:
        journal.create_or_open("opt-1", _identity(seed=10), _plan())
    assert exc.value.fields == ("seed",)
    changed_plan = freeze_optimization_plan(
        {"value": [1, 2]}, method="grid", seed=9, max_trials=100
    )
    with pytest.raises(OptimizationJournalMismatch) as exc:
        journal.create_or_open("opt-1", _identity(), changed_plan)
    assert exc.value.fields == ("plan",)


def test_terminal_receipts_are_atomic_immutable_and_ordered(journal) -> None:
    plan = _plan()
    journal.create_or_open("opt-1", _identity(), plan)
    assert journal.record_trial("opt-1", _trial(1)) is True
    assert journal.record_trial("opt-1", _trial(1)) is False
    with pytest.raises(OptimizationJournalCorruption, match="conflicting terminal"):
        journal.record_trial("opt-1", _trial(1, status="error"))
    assert journal.record_trial("opt-1", _trial(0, status="error")) is True
    loaded = journal.load_trials("opt-1")
    assert [trial.trial_id for trial in loaded] == [0, 1]
    assert [trial.status for trial in loaded] == ["error", "ok"]
    assert [item.ordinal for item in journal.missing_work_items("opt-1")] == [2]


def test_receipt_validation_rejects_wrong_config_incomplete_and_missing_evidence(journal) -> None:
    journal.create_or_open("opt-1", _identity(), _plan())
    wrong = _trial(0)
    wrong.config = {"value": 99}
    with pytest.raises(OptimizationJournalCorruption, match="frozen plan"):
        journal.record_trial("opt-1", wrong)
    with pytest.raises(OptimizationJournalCorruption, match="terminal status"):
        journal.record_trial("opt-1", _trial(0, status="running"))
    missing_returns = _trial(0)
    missing_returns.returns = None
    with pytest.raises(OptimizationJournalCorruption, match="captured returns"):
        journal.record_trial("opt-1", missing_returns)


def test_running_recovery_cancel_guard_and_idempotent_finalization(journal) -> None:
    journal.create_or_open("opt-1", _identity(), _plan())
    journal.start("opt-1")
    assert journal.status("opt-1") == "running"
    assert journal.recover_interrupted() == 1
    assert journal.status("opt-1") == "interrupted"
    journal.start("opt-1", resume=True)
    journal.set_status("opt-1", "cancelled")
    with pytest.raises(OptimizationJournalStateError, match="cancelled"):
        journal.start("opt-1", resume=True)
    with pytest.raises(OptimizationJournalStateError, match="planned trials are missing"):
        journal.finalize("opt-1", version=1)

    journal.create_or_open("opt-2", _identity(), _plan())
    journal.start("opt-2")
    for ordinal in range(3):
        journal.record_trial("opt-2", _trial(ordinal))
    journal.set_status("opt-2", "failed")
    assert journal.finalize("opt-2", version=1) is True
    assert journal.finalize("opt-2", version=1) is False
    with pytest.raises(OptimizationJournalStateError, match="version"):
        journal.finalize("opt-2", version=2)


def test_corrupt_json_refuses_partial_reuse(journal) -> None:
    journal.create_or_open("opt-1", _identity(), _plan())
    journal.connection.execute(
        "UPDATE optimization_journal_runs SET identity_json = '{' WHERE optimization_id = ?",
        ("opt-1",),
    )
    journal.connection.commit()
    with pytest.raises(OptimizationJournalCorruption, match="identity JSON"):
        journal.create_or_open("opt-1", _identity(), _plan())


def test_semantically_incomplete_receipt_refuses_reuse(journal) -> None:
    from photontest.research.provenance import identity

    journal.create_or_open("opt-1", _identity(), _plan())
    journal.record_trial("opt-1", _trial(0))
    row = journal.connection.execute(
        "SELECT receipt_json FROM optimization_journal_trials "
        "WHERE optimization_id = ? AND trial_id = 0",
        ("opt-1",),
    ).fetchone()
    import json

    receipt = json.loads(row["receipt_json"])
    receipt["returns"] = None
    receipt_json = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    journal.connection.execute(
        "UPDATE optimization_journal_trials SET receipt_json = ?, receipt_digest = ? "
        "WHERE optimization_id = ? AND trial_id = 0",
        (receipt_json, identity(receipt), "opt-1"),
    )
    journal.connection.commit()
    with pytest.raises(OptimizationJournalCorruption, match="captured returns"):
        journal.load_trials("opt-1")


def test_external_connection_uses_the_same_schema_and_does_not_take_ownership(tmp_path) -> None:
    conn = sqlite3.connect(tmp_path / "desk.sqlite3")
    conn.row_factory = sqlite3.Row
    journal = OptimizationJournal(conn)
    journal.create_or_open("desk-1", _identity(), _plan())
    journal.close()
    assert conn.execute(
        "SELECT status FROM optimization_journal_runs WHERE optimization_id = 'desk-1'"
    ).fetchone()["status"] == "pending"
    conn.close()


def test_unflushed_tail_is_missing_and_rerunnable_after_process_loss(tmp_path) -> None:
    path = tmp_path / "unflushed.sqlite3"
    first = OptimizationJournal.open_path(
        path, batch_size=8, flush_interval_seconds=60.0
    )
    first.create_or_open("opt-1", _identity(), _plan())
    first.record_trial("opt-1", _trial(0))
    # Simulate abrupt process loss: no journal.close()/flush() hook runs.
    first.connection.close()

    reopened = OptimizationJournal.open_path(path, batch_size=1)
    reopened.create_or_open("opt-1", _identity(), _plan())
    assert [item.ordinal for item in reopened.missing_work_items("opt-1")] == [0, 1, 2]
    assert reopened.record_trial("opt-1", _trial(0)) is True
    reopened.close()


def test_completed_status_refuses_missing_planned_trials(journal) -> None:
    journal.create_or_open("opt-1", _identity(), _plan())
    with pytest.raises(OptimizationJournalStateError, match="planned trials are missing"):
        journal.set_status("opt-1", "completed")


def _wfo_plan():
    return [
        {"window_index": 1, "is_idx": [0, 9], "oos_idx": [10, 14]},
        {"window_index": 2, "is_idx": [0, 14], "oos_idx": [15, 19]},
    ]


def _wfo_receipt(index: int) -> dict:
    offset = 10 + (index - 1) * 5
    return {
        "window_index": index,
        "status": "ok",
        "is_date_range": ["2024-01-01", f"2024-01-{offset:02d}"],
        "oos_date_range": [f"2024-01-{offset + 1:02d}", f"2024-01-{offset + 5:02d}"],
        "best_config": {"q": 0.5},
        "is_objective": 1.2,
        "n_is_trials": 2,
        "oos_equity": [100.0, 101.0],
        "oos_opening_equity": 99.0,
        "oos_dates": [f"2024-01-{offset + 1:02d}", f"2024-01-{offset + 2:02d}"],
        "oos_return": 0.01,
        "is_metrics": {"Sharpe": 1.2},
        "oos_metrics": {"Sharpe": 0.8},
        "wfe": 2 / 3,
        "training_sample": {"role": "training", "index": index},
        "oos_sample": {"role": "out_of_sample", "index": index},
    }


def test_wfo_journal_accepts_only_complete_contiguous_immutable_receipts(journal) -> None:
    identity_doc = {"schema": "wfo.v1", "method": "grid", "warmup_bars": 60}
    journal.create_or_open_wfo("wfo-1", identity_doc, _wfo_plan())
    journal.start_wfo("wfo-1")
    missing_opening = _wfo_receipt(1)
    missing_opening.pop("oos_opening_equity")
    with pytest.raises(OptimizationJournalCorruption, match="OOS evidence is incomplete"):
        journal.record_wfo_window("wfo-1", missing_opening)
    with pytest.raises(OptimizationJournalCorruption, match="contiguous prefix"):
        journal.record_wfo_window("wfo-1", _wfo_receipt(2))
    assert journal.record_wfo_window("wfo-1", _wfo_receipt(1)) is True
    assert journal.record_wfo_window("wfo-1", _wfo_receipt(1)) is False
    conflicting = _wfo_receipt(1)
    conflicting["wfe"] = 0.5
    with pytest.raises(OptimizationJournalCorruption, match="conflicting"):
        journal.record_wfo_window("wfo-1", conflicting)
    assert [item["window_index"] for item in journal.load_wfo_windows("wfo-1")] == [1]
    assert journal.missing_wfo_windows("wfo-1") == (2,)


def test_wfo_journal_identity_completion_and_idempotent_finalization(journal) -> None:
    identity_doc = {"schema": "wfo.v1", "method": "random", "seed": 7}
    journal.create_or_open_wfo("wfo-1", identity_doc, _wfo_plan())
    with pytest.raises(OptimizationJournalMismatch, match="identity"):
        journal.create_or_open_wfo("wfo-1", {**identity_doc, "seed": 8}, _wfo_plan())
    journal.start_wfo("wfo-1")
    journal.record_wfo_window("wfo-1", _wfo_receipt(1))
    with pytest.raises(OptimizationJournalStateError, match="windows are missing"):
        journal.finalize_wfo("wfo-1")
    journal.record_wfo_window("wfo-1", _wfo_receipt(2))
    assert journal.finalize_wfo("wfo-1") is True
    assert journal.finalize_wfo("wfo-1") is False
    journal.set_wfo_status("wfo-1", "completed")
    journal.start_wfo("wfo-1", resume=True)
    assert journal._wfo_status("wfo-1") == "completed"


def test_targeted_wfo_recovery_does_not_interrupt_other_runs(journal) -> None:
    identity_doc = {"schema": "wfo.v1", "method": "grid"}
    for run_id in ("wfo-1", "wfo-2"):
        journal.create_or_open_wfo(run_id, identity_doc, _wfo_plan())
        journal.start_wfo(run_id)

    assert journal.recover_wfo_interrupted("wfo-1") is True
    assert journal._wfo_status("wfo-1") == "interrupted"
    assert journal._wfo_status("wfo-2") == "running"
