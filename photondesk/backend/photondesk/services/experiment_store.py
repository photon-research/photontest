"""SQLite-backed cross-run experiment registry (§4.f).

Backs the core ``experiment_registry`` store interface (``upsert(key, row)`` / ``all()`` /
``get(eid)``) so ``record_experiment`` / ``leaderboard`` / ``diff_experiments`` persist into the
PhotonDesk ``experiments`` table. Content-addressed: the row's ``id`` IS the dedupe key, so
``upsert`` is idempotent (``ON CONFLICT(dedupe_key) DO NOTHING``) — re-recording the same
``(strategy_hash, config, data_fingerprint)`` keeps a single row.

``all()`` / ``get()`` re-hydrate the JSON metric/config/provenance blobs back into dicts and surface
``param_space_hash`` / ``objective`` so the leaderboard groups + filters per spec §422.
"""

import json
import hashlib
import sqlite3
import threading
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(val) -> str | None:
    return json.dumps(val) if val is not None else None


def _json_loads(val: str | None):
    return json.loads(val) if val is not None else None


class ExperimentStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()

    def upsert(self, key: str, row: dict) -> None:
        """Idempotently persist one experiment row keyed by its content-addressed ``key``.

        ``key`` is both the experiment id and the dedupe key, so re-recording the same content is a
        no-op (``ON CONFLICT(dedupe_key) DO NOTHING``). ``config_json`` is stored verbatim from the
        core (canonical JSON); the structured ``config`` / metric / provenance dicts are stored as
        their own JSON blobs so ``all()`` / ``get()`` can re-hydrate them.
        """
        with self._lock:
            self._conn.execute(
                """INSERT INTO experiments
                   (id, dedupe_key, strategy_hash, config_json, param_space_hash,
                    objective, data_fingerprint, full_metrics_json, is_metrics_json, oos_metrics_json,
                    dsr, pbo, n_trials, provenance_json, created_at,
                    experiment_type, workflow_id, trial_runs_json, promotion_notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(dedupe_key) DO NOTHING""",
                (
                    key,
                    key,
                    row.get("strategy_hash"),
                    _json_dumps(row.get("config")),
                    row.get("param_space_hash"),
                    row.get("objective"),
                    row.get("data_fingerprint"),
                    _json_dumps(row.get("full_metrics")),
                    _json_dumps(row.get("is_metrics")),
                    _json_dumps(row.get("oos_metrics")),
                    row.get("dsr"),
                    row.get("pbo"),
                    row.get("n_trials"),
                    _json_dumps(row.get("provenance")),
                    _now_iso(),
                    row.get("experiment_type") or "optimize",
                    row.get("workflow_id"),
                    _json_dumps(row.get("trial_runs") or []),
                    row.get("promotion_notes"),
                ),
            )
            self._conn.commit()

    def record_workflow(
        self,
        *,
        experiment_type: str,
        workflow_id: str,
        config: dict,
        trial_runs: list[dict],
        strategy_hash: str,
        data_fingerprint: str,
        code_identity: str,
        full_metrics: dict | None = None,
        is_metrics: dict | None = None,
        oos_metrics: dict | None = None,
        promotion_notes: str | None = None,
        param_space_hash: str | None = None,
        objective: str | None = None,
        dsr: float | None = None,
        pbo: float | None = None,
        n_trials: int | None = None,
        provenance: dict | None = None,
    ) -> str:
        """Persist one workflow using immutable trial/run identity references."""
        if experiment_type not in {"sweep", "optimize", "wfo", "monte_carlo"}:
            raise ValueError("unsupported experiment_type")
        if not all(str(value or "").strip() for value in (workflow_id, strategy_hash, data_fingerprint, code_identity)):
            raise ValueError("workflow, strategy, data, and code identities are required")
        for trial in trial_runs:
            if not isinstance(trial, dict) or not all(
                str(trial.get(key) or "").strip()
                for key in ("trial_id", "run_id", "config_sha256", "data_sha256", "code_sha256")
            ):
                raise ValueError("every trial must reference immutable trial/run/config/data/code identities")
        identity = {
            "experiment_type": experiment_type,
            "workflow_id": workflow_id,
            "config": config,
            "trial_runs": trial_runs,
            "strategy_hash": strategy_hash,
            "data_fingerprint": data_fingerprint,
            "code_identity": code_identity,
        }
        key = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.upsert(
            key,
            {
                "strategy_hash": strategy_hash,
                "config": config,
                "data_fingerprint": data_fingerprint,
                "full_metrics": full_metrics or {},
                "is_metrics": is_metrics or {},
                "oos_metrics": oos_metrics or {},
                "param_space_hash": param_space_hash,
                "objective": objective,
                "dsr": dsr,
                "pbo": pbo,
                "n_trials": n_trials if n_trials is not None else len(trial_runs),
                "provenance": {"code_identity": code_identity, **dict(provenance or {})},
                "experiment_type": experiment_type,
                "workflow_id": workflow_id,
                "trial_runs": trial_runs,
                "promotion_notes": promotion_notes,
            },
        )
        return key

    def set_promotion_notes(self, experiment_id: str, notes: str) -> None:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE experiments SET promotion_notes = ? WHERE id = ?",
                (str(notes), experiment_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(experiment_id)
            self._conn.commit()

    @staticmethod
    def trial_reference(run, *, trial_id: str) -> dict:
        receipt = dict(getattr(run, "receipt", None) or {})
        strategy = dict(receipt.get("strategy") or {})
        data = dict(receipt.get("data") or {})
        config = dict(getattr(run, "portfolio_config", None) or {})
        source_hash = str(strategy.get("source_sha256") or "")
        if not source_hash:
            raise ValueError("completed run receipt lacks strategy code identity")
        data_hash = str(data.get("dataset_sha256") or data.get("content_sha256") or "")
        if not data_hash:
            data_hash = hashlib.sha256(
                json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        config_hash = hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "trial_id": str(trial_id),
            "run_id": str(run.id),
            "config_sha256": config_hash,
            "data_sha256": data_hash,
            "code_sha256": source_hash,
        }

    def record_analysis(
        self,
        *,
        experiment_type: str,
        workflow_id: str,
        run,
        config: dict,
        result: dict,
    ) -> str | None:
        # An RTS Test run has no receipt, so no code identity to record; the analysis
        # itself is still valid and must not fail on the leaderboard entry.
        if not getattr(run, "receipt", None):
            return None
        trial = self.trial_reference(run, trial_id=workflow_id)
        return self.record_workflow(
            experiment_type=experiment_type,
            workflow_id=workflow_id,
            config=config,
            trial_runs=[trial],
            strategy_hash=trial["code_sha256"],
            data_fingerprint=trial["data_sha256"],
            code_identity=trial["code_sha256"],
            oos_metrics=dict(result.get("metrics") or result.get("original_metrics") or {}),
        )

    def all(self) -> list[dict]:
        """Every experiment row, shaped for the core ``leaderboard`` (newest first)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get(self, eid: str) -> dict | None:
        """Fetch one experiment by id, shaped for ``diff_experiments``; None if absent."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (eid,)
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        """Re-hydrate a stored row into the dict shape the core leaderboard/diff consume."""
        return {
            "id": row["id"],
            "strategy_hash": row["strategy_hash"],
            "config": _json_loads(row["config_json"]) or {},
            "param_space_hash": row["param_space_hash"],
            "objective": row["objective"],
            "data_fingerprint": row["data_fingerprint"],
            "full_metrics": _json_loads(row["full_metrics_json"]) or {},
            "is_metrics": _json_loads(row["is_metrics_json"]) or {},
            "oos_metrics": _json_loads(row["oos_metrics_json"]) or {},
            "dsr": row["dsr"],
            "pbo": row["pbo"],
            "n_trials": row["n_trials"],
            "provenance": _json_loads(row["provenance_json"]),
            "created_at": row["created_at"],
            "experiment_type": row["experiment_type"] or "optimize",
            "workflow_id": row["workflow_id"],
            "trial_runs": _json_loads(row["trial_runs_json"]) or [],
            "promotion_notes": row["promotion_notes"],
        }
