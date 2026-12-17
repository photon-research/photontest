"""Tests for ExperimentStore — the SQLite-backed cross-run experiment registry.

The store backs the core ``experiment_registry`` store interface (``upsert``/``all``/``get``); these
tests drive it THROUGH the real core ``record_experiment``/``leaderboard`` so the persisted row shape
is exercised end-to-end (content-addressed dedupe + IS/OOS-grouped leaderboard), not asserted against
a mock. Skips cleanly where the research core is not importable (photontest optional in the backend
venv, see photondesk/CLAUDE.md).
"""

import importlib.util as iu

import pytest


def _research_core_present() -> bool:
    try:
        return iu.find_spec("photontest.research") is not None
    except ModuleNotFoundError:
        return False


pytestmark = pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)


def test_upsert_idempotent_and_leaderboard(tmp_path):
    from photondesk.db import get_connection, init_db
    from photondesk.services.experiment_store import ExperimentStore
    from photontest.research.experiment_registry import record_experiment, leaderboard
    init_db(tmp_path / "t.db")
    store = ExperimentStore(get_connection(tmp_path / "t.db"))
    record_experiment(store, strategy_hash="h", config={"x": 1}, is_metrics={"sharpe": 1.0},
                      oos_metrics={"sharpe": 0.8}, data_fingerprint="d", dsr=0.9, pbo=0.1)
    record_experiment(store, strategy_hash="h", config={"x": 1}, is_metrics={"sharpe": 1.0},
                      oos_metrics={"sharpe": 0.8}, data_fingerprint="d", dsr=0.9, pbo=0.1)
    rows = store.all()
    assert len(rows) == 1                       # dedupe persisted
    lb = leaderboard(store, sort_by="dsr")
    assert lb[0]["dsr"] == 0.9


def test_workflow_identity_unifies_types_trials_and_promotion_notes(tmp_path):
    from photondesk.db import get_connection, init_db
    from photondesk.services.experiment_store import ExperimentStore
    from photontest.research.experiment_registry import leaderboard

    init_db(tmp_path / "workflow.db")
    store = ExperimentStore(get_connection(tmp_path / "workflow.db"))
    trial = {
        "trial_id": "trial-1",
        "run_id": "run-1",
        "config_sha256": "a" * 64,
        "data_sha256": "b" * 64,
        "code_sha256": "c" * 64,
    }
    experiment_id = store.record_workflow(
        experiment_type="wfo",
        workflow_id="wfo-1",
        config={"windows": 3},
        trial_runs=[trial],
        strategy_hash="strategy-hash",
        data_fingerprint="data-hash",
        code_identity="code-hash",
        is_metrics={"sharpe": 1.0},
        oos_metrics={"sharpe": 0.7},
    )
    store.set_promotion_notes(experiment_id, "Candidate after review")
    row = leaderboard(store, filters={"experiment_type": "wfo"})[0]
    assert row["workflow_id"] == "wfo-1"
    assert row["trial_runs"] == [trial]
    assert row["metrics"]["sharpe"] == {"full": None, "is": 1.0, "oos": 0.7}
    assert row["promotion_notes"] == "Candidate after review"


def test_plain_optimize_persists_full_metrics_without_oos_relabeling(tmp_path):
    from photondesk.db import get_connection, init_db
    from photondesk.services.experiment_store import ExperimentStore
    from photontest.research.experiment_registry import leaderboard

    init_db(tmp_path / "full.db")
    store = ExperimentStore(get_connection(tmp_path / "full.db"))
    trial = {
        "trial_id": "trial-1", "run_id": "run-1",
        "config_sha256": "a" * 64, "data_sha256": "b" * 64,
        "code_sha256": "c" * 64,
    }
    store.record_workflow(
        experiment_type="optimize", workflow_id="opt-1", config={}, trial_runs=[trial],
        strategy_hash="strategy", data_fingerprint="data", code_identity="code",
        full_metrics={"Sharpe": 1.25}, objective="sharpe",
    )

    metric = leaderboard(store, filters={"experiment_type": "optimize"})[0]["metrics"]["Sharpe"]
    assert metric == {"full": 1.25, "is": None, "oos": None}


def test_workflow_identity_rejects_trials_without_immutable_links(tmp_path):
    from photondesk.db import get_connection, init_db
    from photondesk.services.experiment_store import ExperimentStore

    init_db(tmp_path / "invalid.db")
    store = ExperimentStore(get_connection(tmp_path / "invalid.db"))
    with pytest.raises(ValueError, match="every trial"):
        store.record_workflow(
            experiment_type="sweep",
            workflow_id="sweep-1",
            config={},
            trial_runs=[{"trial_id": "trial-1", "run_id": "run-1"}],
            strategy_hash="strategy",
            data_fingerprint="data",
            code_identity="code",
        )
