"""Durable, cross-session trial-count registry keyed by (strategy_hash, param_space_hash,
objective, data_fingerprint). Honest N survives a fresh process/handle."""
from __future__ import annotations

import sqlite3

import pytest

from photontest.research.trial_registry import (
    TRIAL_REGISTRY_SCHEMA_VERSION,
    TrialRegistry,
    registry_key,
)


def _key():
    return registry_key(strategy_hash="sH", param_space_hash="pH",
                        objective="car_mdd", data_fingerprint="dF")


def test_trial_count_starts_at_zero(tmp_path):
    reg = TrialRegistry(tmp_path / "exp.sqlite")
    assert reg.trial_count(_key()) == 0


def test_record_accumulates_and_dedupes(tmp_path):
    reg = TrialRegistry(tmp_path / "exp.sqlite")
    reg.record_trials(_key(), config_hashes=["c1", "c2", "c3"])
    assert reg.trial_count(_key()) == 3
    reg.record_trials(_key(), config_hashes=["c2", "c3", "c4"])  # c2,c3 already seen
    assert reg.trial_count(_key()) == 4                          # only c4 is new (idempotent)


def test_count_is_durable_across_handles(tmp_path):
    path = tmp_path / "exp.sqlite"
    TrialRegistry(path).record_trials(_key(), config_hashes=["a", "b"])
    # NEW handle = simulates a fresh session/process; the count must persist (NOT reset).
    assert TrialRegistry(path).trial_count(_key()) == 2


def test_keys_cross_count_only_on_strategy_and_data(tmp_path):
    # RES-06: another param space or objective on the same strategy and data shares N;
    # another strategy or data identity does not.
    reg = TrialRegistry(tmp_path / "exp.sqlite")
    reg.record_trials(_key(), config_hashes=["a", "b"])
    widened = registry_key(strategy_hash="sH", param_space_hash="OTHER",
                           objective="sharpe", data_fingerprint="dF")
    assert reg.trial_count(widened) == 2
    for other in (
        registry_key(strategy_hash="sOTHER", param_space_hash="pH",
                     objective="car_mdd", data_fingerprint="dF"),
        registry_key(strategy_hash="sH", param_space_hash="pH",
                     objective="car_mdd", data_fingerprint="dOTHER"),
    ):
        assert reg.trial_count(other) == 0


def _create_legacy_registry(path, *, rows=("a", "b")):
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE trials ("
            "key TEXT NOT NULL, config_hash TEXT NOT NULL, created_at TEXT NOT NULL, "
            "PRIMARY KEY(key, config_hash))"
        )
        connection.executemany(
            "INSERT INTO trials(key, config_hash, created_at) VALUES (?, ?, ?)",
            [(_key(), config_hash, "2026-07-25T00:00:00+00:00") for config_hash in rows],
        )


def test_legacy_trial_registry_migrates_with_backup_and_idempotent_reopen(tmp_path):
    path = tmp_path / "legacy.sqlite"
    _create_legacy_registry(path)

    registry = TrialRegistry(path)
    assert registry.trial_count(_key()) == 2
    registry.close()
    backups = list(tmp_path.glob("legacy.sqlite.v0.*.bak"))
    assert len(backups) == 1
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone() == (str(TRIAL_REGISTRY_SCHEMA_VERSION),)

    reopened = TrialRegistry(path)
    assert reopened.trial_count(_key()) == 2
    reopened.close()
    assert list(tmp_path.glob("legacy.sqlite.v0.*.bak")) == backups


def test_future_trial_registry_schema_rejects_before_mutation(tmp_path):
    path = tmp_path / "future.sqlite"
    registry = TrialRegistry(path)
    registry.record_trials(_key(), ["a"])
    registry.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE meta SET value=? WHERE key='schema_version'",
            (str(TRIAL_REGISTRY_SCHEMA_VERSION + 1),),
        )
    before = path.read_bytes()

    with pytest.raises(RuntimeError, match="requires a newer PhotonTest"):
        TrialRegistry(path)

    assert path.read_bytes() == before


@pytest.mark.parametrize("raw_version", ["0", "01", "invalid"])
def test_malformed_or_explicit_unsupported_trial_schema_rejects_before_mutation(
    tmp_path, raw_version
):
    path = tmp_path / f"invalid-{raw_version}.sqlite"
    registry = TrialRegistry(path)
    registry.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE meta SET value=? WHERE key='schema_version'",
            (raw_version,),
        )
    before = path.read_bytes()

    with pytest.raises(RuntimeError, match="schema version|too old"):
        TrialRegistry(path)

    assert path.read_bytes() == before


def test_failed_trial_registry_migration_restores_honest_count(
    tmp_path, monkeypatch
):
    path = tmp_path / "legacy.sqlite"
    _create_legacy_registry(path)

    def fail_migration(self, connection, existing_version):
        connection.execute("DELETE FROM trials")
        raise RuntimeError("injected trial migration failure")

    monkeypatch.setattr(TrialRegistry, "_migrate_schema", fail_migration)
    with pytest.raises(RuntimeError, match="injected trial migration failure"):
        TrialRegistry(path)
    monkeypatch.undo()

    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM trials").fetchone() == (2,)
        assert "meta" not in {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    reopened = TrialRegistry(path)
    assert reopened.trial_count(_key()) == 2
    reopened.close()


# --- P2: sealed holdout openings (schema v3) --------------------------------------------------

def _create_v2_registry(path):
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE trials (key TEXT NOT NULL, config_hash TEXT NOT NULL, "
            "created_at TEXT NOT NULL, PRIMARY KEY(key, config_hash))"
        )
        connection.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute(
            "CREATE TABLE completed_trials (config_digest TEXT NOT NULL, cell_digest TEXT NOT NULL, "
            "result_json TEXT NOT NULL, created_at TEXT NOT NULL, "
            "PRIMARY KEY(config_digest, cell_digest))"
        )
        connection.execute("INSERT INTO meta(key, value) VALUES('schema_version', '2')")
        connection.executemany(
            "INSERT INTO trials(key, config_hash, created_at) VALUES (?, ?, ?)",
            [(_key(), name, "2026-11-01T00:00:00+00:00") for name in ("a", "b")],
        )


def test_v2_registry_migrates_to_v3_with_holdout_table(tmp_path):
    assert TRIAL_REGISTRY_SCHEMA_VERSION == 3
    path = tmp_path / "v2.sqlite"
    _create_v2_registry(path)

    registry = TrialRegistry(path)
    assert registry.trial_count(_key()) == 2
    assert registry.holdout_opens("family") == []
    registry.close()
    assert len(list(tmp_path.glob("v2.sqlite.v2.*.bak"))) == 1
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone() == ("3",)


def test_holdout_openings_are_recorded_per_key_and_start(tmp_path):
    registry = TrialRegistry(tmp_path / "exp.sqlite")
    registry.record_holdout_open("family", holdout_start="2025-01-01", data_end="2025-06-30",
                                 config_hash="c1", reason="final check")
    registry.record_holdout_open("family", holdout_start="2025-01-01", data_end="2025-06-30",
                                 config_hash="c2", reason="second look")
    registry.record_holdout_open("other", holdout_start="2025-01-01", data_end="2025-06-30",
                                 config_hash="c1", reason="x")
    opens = registry.holdout_opens("family", holdout_start="2025-01-01")
    assert [row["reason"] for row in opens] == ["final check", "second look"]
    assert set(opens[0]) == {"key", "opened_at", "holdout_start", "data_end", "config_hash", "reason"}
    assert registry.holdout_opens("family", holdout_start="2026-01-01") == []
    assert len(registry.holdout_opens("family")) == 2
    registry.close()
    assert len(TrialRegistry(tmp_path / "exp.sqlite").holdout_opens("family")) == 2


def test_open_holdout_check_and_insert_is_atomic_across_connections(tmp_path):
    # Another process holds the write lock with an uncommitted opening. A non-atomic
    # "read, then insert" sees no opening, waits for the lock and inserts a second unlocked look.
    import threading

    path = tmp_path / "exp.sqlite"
    TrialRegistry(path).close()
    ready, go, outcome = threading.Event(), threading.Event(), {}

    def second_opening():
        registry = TrialRegistry(path)  # sqlite connections stay on their own thread
        ready.set()
        go.wait(10)
        try:
            outcome["count"] = registry.open_holdout(
                "family", holdout_start="2025-01-01", data_end="2025-06-30",
                config_hash="c1", reason="second", reopen=False)
        except ValueError as exc:
            outcome["error"] = str(exc)
        finally:
            registry.close()

    worker = threading.Thread(target=second_opening)
    worker.start()
    assert ready.wait(10)
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    other.execute(
        "INSERT INTO holdout_opens(key, opened_at, holdout_start, data_end, config_hash, reason) "
        "VALUES ('family', '2026-11-07T00:00:00+00:00', '2025-01-01', '2025-06-30', 'c0', 'first')"
    )
    go.set()
    worker.join(0.5)
    other.execute("COMMIT")
    other.close()
    worker.join(10)
    assert "already opened" in outcome.get("error", ""), outcome
    assert "first" in outcome["error"]
    registry = TrialRegistry(path)
    assert [row["reason"] for row in registry.holdout_opens("family")] == ["first"]
    assert registry.open_holdout("family", holdout_start="2025-01-01", data_end="2025-06-30",
                                 config_hash="c1", reason="second", reopen=True) == 2
    assert [row["reason"] for row in registry.holdout_opens("family")] == ["first", "second"]
    registry.close()
