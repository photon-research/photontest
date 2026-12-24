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
from bisect import bisect_left, bisect_right
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Union, Sequence


TRIAL_REGISTRY_SCHEMA_VERSION = 3
MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION = 0


def default_registry_path() -> Path | None:
    """The one registry of this computer, or None when the variable that names it says ``off``: then no file is kept."""
    explicit = os.environ.get("PHOTONDESK_TRIAL_REGISTRY_PATH") or os.environ.get("PHOTONTEST_TRIAL_REGISTRY_PATH")
    if explicit:
        return None if explicit.strip().casefold() == "off" else Path(explicit).expanduser().resolve()
    data_dir = Path(os.environ.get("PHOTONDESK_DATA_DIR", str(Path.home() / ".local" / "share" / "photondesk")))
    return (data_dir.expanduser() / "trial_registry.db").resolve()


COUNT_NOTE = ("PhotonTest counts the tests of each script on this computer, in {path}: a code for the rules, numbers "
              "and file name, the Sharpe and the dates, never the script or the prices. Nothing leaves the computer. "
              "To switch it off, set PHOTONTEST_TRIAL_REGISTRY_PATH=off.")


#: Seconds a writer that may wait (setting days aside, a finished sweep) waits for a busy file.
PATIENCE = 5.0


def read_project(connection: sqlite3.Connection, keys: Iterable[str]) -> dict[str, Any]:
    """The research project of a script, by its ``keys`` (the rules of the whole book first, then its path): the one they
    are linked to, one with days set aside first. ``start`` is the first of those days, ``rules`` the family they were set
    aside for, ``seen`` the last day any run of the project showed and ``opened`` when and why the days were opened."""
    def meta(key):
        return (connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone() or (None,))[0]

    keys = [key for key in keys if key]
    linked = [found for key in keys if (found := meta(f"project:{key}"))] or keys[:1]
    project = next((item for item in linked if meta(f"holdout:{item}")), linked[0])
    start, rules = (meta(f"holdout:{project}") or " ").split(" ")
    opens = connection.execute("SELECT opened_at, reason, data_end, holdout_start FROM holdout_opens WHERE key = ?",
                               (project,)).fetchall() if start else []
    seen = max([meta(f"seen:{project}") or "", *(row[2][:10] for row in opens)])
    return {"project": project, "start": start or None, "rules": rules, "seen": seen or None,
            "opened": [f"{when} ({why})" for when, why, _, since in opens if since == start]}


def _probe_schema_version(path: Path, timeout: float = 5.0) -> int | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=timeout)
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

    def __init__(self, path: Union[str, Path, None], *, quick: bool = False) -> None:
        """``path`` None keeps the counts in memory, for this object alone. ``quick`` never makes a run wait: it gives up on a busy file after 10 ms and leaves the disk flush to the
        system (a power cut can lose the last rows, a crashed program cannot)."""
        self.path = None if path is None else Path(path)
        self._quick = quick
        self._timeout = 0.01 if quick else PATIENCE
        if self.path is None:
            self._conn = self._connect()  # the memory lasts as long as this connection
            self._initialize_database(None)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing_version = _probe_schema_version(self.path, self._timeout)
        backup_path: Path | None = None
        if (
            existing_version is not None
            and existing_version < TRIAL_REGISTRY_SCHEMA_VERSION
        ):
            backup_path = _backup_database(self.path, existing_version)
        if existing_version != TRIAL_REGISTRY_SCHEMA_VERSION:
            try:
                self._initialize_database(existing_version)
            except Exception:
                if backup_path is not None:
                    _restore_database(self.path, backup_path)
                raise
        self._conn = self._connect()

    def _connect(self) -> sqlite3.Connection:
        memory = self.path is None
        connection = sqlite3.connect(f"file:trials-{id(self)}?mode=memory&cache=shared" if memory else str(self.path),
                                     uri=memory, timeout=self._timeout)
        if self._quick:
            connection.execute("PRAGMA synchronous=OFF")
        return connection

    def _initialize_database(self, existing_version: int | None) -> None:
        connection = self._connect()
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

    def set_aside(self, keys: Iterable[str], start: str | None, new_project: bool = False) -> dict[str, Any]:
        """Set the days from ``start`` on aside for the project of ``keys``, or start a new project, and return it
        (``read_project``). The date is read and written in one transaction, so a second program finds the first one's:
        it stays until a run has shown those days and the new date lies after all of them."""
        keys = [key for key in keys if key]
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            found = read_project(self._conn, keys)
            old, seen, project = found["start"], found["seen"], found["project"]
            if new_project:
                if old and keys[0] in (project, found["rules"]):
                    raise ValueError(f"the days from {old} on were set aside for these very rules, so this is no new project")
                old, project = None, keys[0]
            if start and old and start != old and not (seen and seen >= old and start > seen):
                raise ValueError(f"this script's days are already set aside from {old} on, and that date stays: open them "
                                 "once, then set a date after the last day seen")
            self._conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", [
                *((f"project:{key}", project) for key in keys),
                *([(f"holdout:{project}", f"{start} {keys[0]}")] if start and start != old else [])])
            return read_project(self._conn, keys)

    def saw(self, keys: Iterable[str], last_day: str) -> None:
        """Link a script's ``keys`` to its project and remember the last day a run of it showed."""
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            project = read_project(self._conn, keys)["project"]
            self._conn.executemany("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                                   [(f"project:{key}", project) for key in keys if key])
            self._conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE "
                               "SET value = MAX(value, excluded.value)", (f"seen:{project}", last_day or ""))

    def log_family(self, family: str, tried: list[str], finished: dict[str, dict], days: Sequence[str] = ()
                   ) -> tuple[dict[str, Any], str | None]:
        """One write for a run's setups: ``tried`` and ``finished`` (setup: its Sharpe, first and last day). Returns the
        family's counts and, the first time this file counts a script's test, the note that says so. ``n_comparable`` are the
        finished setups that cover at least half of ``days``, this run's trading days (ISO dates, in order)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.executemany("INSERT OR IGNORE INTO trials(key, config_hash, created_at) VALUES (?, ?, ?)",
                                   [(family, setup, now) for setup in dict.fromkeys([*tried, *finished])])
            self._conn.executemany(
                "INSERT OR REPLACE INTO completed_trials(config_digest, cell_digest, result_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                [(family, setup, json.dumps(result, sort_keys=True), now) for setup, result in finished.items()])
            first = self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('counts_scripts', ?)", (now,)).rowcount
        one = lambda sql, *values: self._conn.execute(sql, values).fetchone()
        # Rows written before one identity named a script's family: their scripts cannot be told apart any more.
        older = one("SELECT 1 FROM trials WHERE key NOT LIKE 'v2:%' LIMIT 1")
        counts = {"n_trials": one("SELECT COUNT(*) FROM trials WHERE key = ?", family)[0],
                  "n_sharpes": one("SELECT COUNT(*) FROM completed_trials WHERE config_digest = ?", family)[0],
                  "history": "unknown" if older else "recorded"}
        if len(days):
            spans = self._conn.execute(
                "SELECT json_extract(result_json, '$.first_day'), json_extract(result_json, '$.last_day'), COUNT(*) FROM "
                "completed_trials WHERE config_digest = ? GROUP BY 1, 2", (family,)).fetchall()
            counts["n_comparable"] = sum(setups for start, end, setups in spans if start and end and 2 * (
                bisect_right(days, end) - bisect_left(days, start)) >= len(days))
        return counts, COUNT_NOTE.format(path=self.path) if first else None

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
                    "They are shown again only when that is asked for; that opening is logged too."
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
