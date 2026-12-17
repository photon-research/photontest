"""Durable cross-session trial-count registry for honest DSR N (Core P0, §4.f slice).

The overfitting gate's Deflated Sharpe Ratio penalizes selection bias by the number of trials N.
An in-session dict undercounts after a restart or across related sweeps, making DSR too optimistic
(a safety bug). This module is the MINIMAL durable slice: a file-backed SQLite store, content-
addressed so re-inserting the same config is idempotent. Honest N therefore survives a fresh
process/handle.

This is the honest-N TRIAL registry (`TrialRegistry`), keyed by
``strategy_hash | param_space_hash | objective | data_fingerprint``; the honest N counts distinct
configs across every key with the same strategy and data. Schema v3 adds ``holdout_opens``: one
row per deliberate look at a sealed holdout, keyed by a stable experiment-family key (not the
trial key, so ordinary tuning cannot reset it). It is DELIBERATELY a separate
module from the PhotonDesk EXPERIMENT/leaderboard registry (`experiment_registry.ExperimentRegistry`,
owned by the PhotonDesk plan). There is no shared `registry.py`. Leaderboard/diff (§4.f full) stay P1.

Headless (no GUI import) so it stays a pure kernel; stdlib `sqlite3` only (dependency-light).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Union


TRIAL_REGISTRY_SCHEMA_VERSION = 3
MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION = 0


def _probe_schema_version(path: Path) -> int | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "meta" not in tables:
            if "trials" not in tables:
                raise RuntimeError("Unsupported unversioned trial-registry shape")
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(trials)")
            }
            required = {"key", "config_hash", "created_at"}
            if not required.issubset(columns):
                raise RuntimeError("Unsupported unversioned trial-registry shape")
            return MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION
        row = connection.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        if row is None:
            raise RuntimeError("Trial-registry schema_version is missing")
        raw = row[0]
        try:
            version = int(raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid trial-registry schema version {raw!r}"
            ) from exc
        if str(version) != str(raw).strip():
            raise RuntimeError(f"Invalid trial-registry schema version {raw!r}")
        if version > TRIAL_REGISTRY_SCHEMA_VERSION:
            raise RuntimeError(
                f"Trial-registry schema v{version} requires a newer PhotonTest "
                f"(this build supports v{TRIAL_REGISTRY_SCHEMA_VERSION})"
            )
        if version == MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION:
            raise RuntimeError(
                "Explicit trial-registry schema version v0 is unsupported; "
                "only the validated unversioned legacy shape maps to that migration"
            )
        if version < MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION:
            raise RuntimeError(
                f"Trial-registry schema v{version} is too old to migrate directly"
            )
        return version
    finally:
        connection.close()


def _backup_database(path: Path, version: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = path.with_name(f"{path.name}.v{version}.{stamp}.bak")
    source: sqlite3.Connection | None = None
    backup: sqlite3.Connection | None = None
    completed = False
    try:
        source = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        backup = sqlite3.connect(destination)
        source.backup(backup)
        backup.commit()
        backup.close()
        backup = None
        source.close()
        source = None
        os.chmod(destination, 0o600)
        completed = True
        return destination
    finally:
        if backup is not None:
            backup.close()
        if source is not None:
            source.close()
        if not completed:
            destination.unlink(missing_ok=True)


def _restore_database(path: Path, backup_path: Path) -> None:
    source = sqlite3.connect(
        f"{backup_path.resolve().as_uri()}?mode=ro", uri=True
    )
    destination = sqlite3.connect(path)
    try:
        if source.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError(
                f"Trial-registry backup failed integrity check: {backup_path}"
            )
        source.backup(destination)
        destination.commit()
    finally:
        destination.close()
        source.close()


def _sha256(obj: Any) -> str:
    """sha256 over a canonical JSON encoding (sorted keys). Mirrors RunSpec.fingerprint semantics."""
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def strategy_hash(strategy: Any) -> str:
    """Stable hash of a strategy/portfolio definition (canonical inputs)."""
    return _sha256(strategy)


def param_space_hash(param_space: Any) -> str:
    """Stable hash of a parameter-search space (canonical inputs)."""
    return _sha256(param_space)


def data_fingerprint(data: Any) -> str:
    """Stable hash of the data identity.

    Reuses RunSpec.fingerprint() semantics when given a RunSpec-like object that exposes
    ``fingerprint()``; otherwise falls back to a canonical-JSON sha256 of the inputs.
    """
    fp = getattr(data, "fingerprint", None)
    if callable(fp):
        return str(fp())
    return _sha256(data)


def registry_key(
    *,
    strategy_hash: str,
    param_space_hash: str,
    objective: str,
    data_fingerprint: str,
) -> str:
    """Stable composite key for a (strategy, param-space, objective, data) experiment."""
    return "|".join((strategy_hash, param_space_hash, objective, data_fingerprint))


class TrialRegistry:
    """File-backed, content-addressed trial-count store (durable across sessions).

    The ``PRIMARY KEY(key, config_hash)`` makes re-inserts idempotent (dedupe for free), so the
    trial count reflects DISTINCT configs tried for an experiment key, even across processes.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing_version = _probe_schema_version(self.path)
        backup_path: Path | None = None
        if (
            existing_version is not None
            and existing_version < TRIAL_REGISTRY_SCHEMA_VERSION
        ):
            backup_path = _backup_database(self.path, existing_version)
        try:
            self._initialize_database(existing_version)
        except Exception:
            if backup_path is not None:
                _restore_database(self.path, backup_path)
            raise
        self._conn = sqlite3.connect(str(self.path))

    def _initialize_database(self, existing_version: int | None) -> None:
        connection = sqlite3.connect(str(self.path))
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS trials ("
                "key TEXT NOT NULL, "
                "config_hash TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "PRIMARY KEY(key, config_hash))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS meta ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS completed_trials ("
                "config_digest TEXT NOT NULL, "
                "cell_digest TEXT NOT NULL, "
                "result_json TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "PRIMARY KEY(config_digest, cell_digest))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS holdout_opens ("
                "key TEXT NOT NULL, "
                "opened_at TEXT NOT NULL, "
                "holdout_start TEXT NOT NULL, "
                "data_end TEXT NOT NULL, "
                "config_hash TEXT NOT NULL, "
                "reason TEXT NOT NULL)"
            )
            self._migrate_schema(connection, existing_version)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _migrate_schema(
        self, connection: sqlite3.Connection, existing_version: int | None
    ) -> None:
        version = (
            TRIAL_REGISTRY_SCHEMA_VERSION
            if existing_version is None
            else int(existing_version)
        )
        if version < TRIAL_REGISTRY_SCHEMA_VERSION:
            version = TRIAL_REGISTRY_SCHEMA_VERSION
        connection.execute(
            "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(version),),
        )

    def record_trials(self, key: str, config_hashes: Iterable[str]) -> None:
        """Record each config tried under ``key``. Re-inserting a seen config is a no-op (idempotent)."""
        now = datetime.now(timezone.utc).isoformat()
        rows = [(key, str(ch), now) for ch in config_hashes]
        self._conn.executemany(
            "INSERT OR IGNORE INTO trials(key, config_hash, created_at) VALUES (?, ?, ?)",
            rows,
        )
        self._conn.commit()

    def trial_count(self, key: str) -> int:
        """Honest N: number of DISTINCT configs ever recorded for ``key``'s strategy and data,
        whatever the param space or objective of the sweep that tried them (RES-06): widening a
        grid or switching objective after a bad result must not forget the earlier trials."""
        parts = str(key).split("|")
        if len(parts) < 4:
            cur = self._conn.execute(
                "SELECT COUNT(DISTINCT config_hash) FROM trials WHERE key = ?", (key,)
            )
        else:
            # hashes are hex, so the strategy and data ends of the key hold no LIKE wildcards
            cur = self._conn.execute(
                "SELECT COUNT(DISTINCT config_hash) FROM trials WHERE key LIKE ?",
                (f"{parts[0]}|%|{parts[-1]}",),
            )
        return int(cur.fetchone()[0])

    def family_sharpes(self, key: str) -> list[float]:
        """Per-period Sharpe of each completed configuration in ``key``'s family (B19).

        Script trial logs store one ``completed_trials`` row per configuration: ``config_digest`` is
        the registry key it ran under and ``cell_digest`` its ``config_hash`` in ``trials``. The
        family is the same strategy-and-data rule as :meth:`trial_count`; a configuration logged
        under several keys or several times counts once, with its latest finite Sharpe."""
        parts = str(key).split("|")
        if len(parts) < 4:
            where, value = "config_digest = ?", str(key)
        else:
            where, value = "config_digest LIKE ?", f"{parts[0]}|%|{parts[-1]}"
        rows = self._conn.execute(
            f"SELECT cell_digest, result_json FROM completed_trials WHERE {where} "
            "ORDER BY created_at, rowid",
            (value,),
        ).fetchall()
        latest: dict[str, float] = {}
        for cell, payload in rows:
            result = json.loads(str(payload))
            sharpe = result.get("sharpe") if isinstance(result, dict) else None
            if isinstance(sharpe, (int, float)) and not isinstance(sharpe, bool) and math.isfinite(sharpe):
                latest[str(cell)] = float(sharpe)
        return list(latest.values())

    def get_completed_trial(self, config_digest: str, cell_digest: str) -> dict[str, Any] | None:
        """Return one completed CLI cell, or None when it still needs evaluation."""
        row = self._conn.execute(
            "SELECT result_json FROM completed_trials WHERE config_digest = ? AND cell_digest = ?",
            (str(config_digest), str(cell_digest)),
        ).fetchone()
        if row is None:
            return None
        value = json.loads(str(row[0]))
        if not isinstance(value, dict):
            raise RuntimeError("completed trial registry row is not a JSON object")
        return value

    def record_completed_trial(
        self, config_digest: str, cell_digest: str, result: dict[str, Any]
    ) -> None:
        """Persist one finished cell for an interruptible, idempotent CLI sweep."""
        if not isinstance(result, dict):
            raise TypeError("completed trial result must be a dict")
        payload = json.dumps(
            result, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR REPLACE INTO completed_trials "
            "(config_digest, cell_digest, result_json, created_at) VALUES (?, ?, ?, ?)",
            (str(config_digest), str(cell_digest), payload, now),
        )
        self._conn.commit()

    def record_holdout_open(
        self, key: str, *, holdout_start: str, data_end: str, config_hash: str, reason: str,
    ) -> None:
        """Log one deliberate look at the holdout that starts at ``holdout_start``."""
        self._conn.execute(
            "INSERT INTO holdout_opens"
            "(key, opened_at, holdout_start, data_end, config_hash, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (str(key), datetime.now(timezone.utc).isoformat(), str(holdout_start),
             str(data_end), str(config_hash), str(reason)),
        )
        self._conn.commit()

    def open_holdout(
        self, key: str, *, holdout_start: str, data_end: str, config_hash: str, reason: str,
        reopen: bool = False,
    ) -> int:
        """Log a look at the holdout unless it was already opened and ``reopen`` is false.

        The check and the insert share one ``BEGIN IMMEDIATE`` transaction, so two concurrent
        openings cannot both see "no earlier opening". Returns this opening's number (1 = first).
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            earlier = self.holdout_opens(key, holdout_start=holdout_start)
            if earlier and not reopen:
                listed = "; ".join(f"{row['opened_at']} ({row['reason']})" for row in earlier)
                raise ValueError(
                    f"holdout {key!r} from {holdout_start} was already opened: {listed}. "
                    "Pass --reopen (reopen=True) to look again; that opening is logged too."
                )
            self.record_holdout_open(key, holdout_start=holdout_start, data_end=data_end,
                                     config_hash=config_hash, reason=reason)
        except BaseException:
            self._conn.rollback()
            raise
        return len(earlier) + 1

    def holdout_opens(self, key: str, holdout_start: str | None = None) -> list[dict[str, str]]:
        """Earlier openings for ``key`` (optionally one holdout start), oldest first."""
        columns = ("key", "opened_at", "holdout_start", "data_end", "config_hash", "reason")
        sql = f"SELECT {', '.join(columns)} FROM holdout_opens WHERE key = ?"
        params: list[str] = [str(key)]
        if holdout_start is not None:
            sql += " AND holdout_start = ?"
            params.append(str(holdout_start))
        rows = self._conn.execute(sql + " ORDER BY opened_at, rowid", params).fetchall()
        return [dict(zip(columns, row)) for row in rows]

    def close(self) -> None:
        self._conn.close()


__all__ = [
    "MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION",
    "TRIAL_REGISTRY_SCHEMA_VERSION",
    "TrialRegistry",
    "data_fingerprint",
    "param_space_hash",
    "registry_key",
    "strategy_hash",
]
