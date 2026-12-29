"""Core domain models for persisted GUI runs and results.

High-level invariants:
- `ResultModel` is the canonical serialized result contract shared by the GUI,
    local persistence, and MCP readback flows.
- New result fields must remain optional so older stored artifacts continue to
    deserialize cleanly.

Gotchas:
- Keep payload fields JSON-serializable; callers persist these models directly.
- Prefer additive schema evolution over renaming existing keys.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict, fields
from datetime import datetime, date, timezone
from enum import Enum
from typing import Any, Optional
import json, uuid

from photontest.result_contract import (
    MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
    RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
)


RESULT_MODEL_PERSISTED_PAYLOAD_TYPE = "photontest_gui_result"

class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProvenanceType(str, Enum):
    """How a run was created."""
    MANUAL = "manual"         # Created directly
    CLONED = "cloned"         # Cloned from another run's config
    RERUN = "rerun"           # Re-run of same config
    BATCH = "batch"           # Part of a batch/sweep
    IMPORTED = "imported"     # Imported from external source


@dataclass
class RunProvenance:
    """Tracks how a run was created for auditability."""
    type: ProvenanceType = ProvenanceType.MANUAL
    source_run_id: Optional[str] = None   # For cloned/rerun
    batch_id: Optional[str] = None        # For batch runs
    notes: str = ""
    
    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "source_run_id": self.source_run_id,
            "batch_id": self.batch_id,
            "notes": self.notes,
        }
    
    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["RunProvenance"]:
        if not d:
            return None
        return cls(
            type=ProvenanceType(d.get("type", "manual")),
            source_run_id=d.get("source_run_id"),
            batch_id=d.get("batch_id"),
            notes=d.get("notes", ""),
        )

@dataclass
class RunSpec:
    """Immutable specification for a backtest run."""
    portfolio_name: str
    data_source: str  # path or identifier
    start_date: str   # ISO format YYYY-MM-DD
    end_date: str
    initial_capital: float = 100_000.0
    engine_options: dict = field(default_factory=dict)
    # Extensible metadata
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    data_provenance: Optional[dict[str, Any]] = None
    #: Semantic option keys filled from schema defaults rather than supplied by the caller.
    #: Downstream a filled default and a stated value are byte-identical, so without this
    #: the run manifest reports an injected `timeframe="1d"` as user configuration. Only
    #: the builder can tell them apart.
    injected_option_keys: tuple[str, ...] = ()
    
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    def payload_sha256(self) -> str:
        """Hash the complete normalized spec independent of mapping insertion order."""
        import hashlib
        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    
    @classmethod
    def from_json(cls, s: str) -> RunSpec:
        d = json.loads(s)
        # Backward/forward compat: ignore unknown keys and allow missing optional keys.
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in d.items() if k in field_names}
        return cls(**filtered)
    
    def fingerprint(self) -> str:
        """Stable hash for deduplication (excludes tags/notes)."""
        import hashlib
        core = {k: v for k, v in asdict(self).items() if k not in ("tags", "notes")}
        return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def clone(self, **changes: Any) -> "RunSpec":
        """Deep-copy this spec while changing named fields.

        Centralizing reconstruction prevents additive audit fields such as data
        provenance from being dropped by batch/rerun code.
        """
        payload = asdict(self)
        unknown = set(changes).difference(payload)
        if unknown:
            raise TypeError(f"Unknown RunSpec field(s): {', '.join(sorted(unknown))}")
        payload.update(changes)
        return RunSpec(**payload)

@dataclass
class RunRecord:
    """Metadata for a persisted run (stored in sqlite)."""
    run_id: str
    spec: RunSpec
    status: RunStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    duration_secs: Optional[float] = None
    artifact_path: Optional[str] = None
    error_message: Optional[str] = None
    progress_pct: float = 0.0
    progress_phase: str = ""
    provenance: Optional[RunProvenance] = None  # How this run was created
    
    @classmethod
    def create(cls, spec: RunSpec, provenance: Optional[RunProvenance] = None) -> RunRecord:
        return cls(
            run_id=uuid.uuid4().hex[:12],
            spec=spec,
            status=RunStatus.PENDING,
            created_at=datetime.now(timezone.utc),
            provenance=provenance,
        )
    
    def to_row(self) -> dict:
        """Convert to sqlite row dict."""
        return {
            "run_id": self.run_id,
            "spec_json": self.spec.to_json(),
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_secs": self.duration_secs,
            "artifact_path": self.artifact_path,
            "error_message": self.error_message,
            "progress_pct": self.progress_pct,
            "progress_phase": self.progress_phase,
            "provenance_json": json.dumps(self.provenance.to_dict()) if self.provenance else None,
        }
    
    @classmethod
    def from_row(cls, row: dict) -> RunRecord:
        prov_json = row.get("provenance_json")
        provenance = None
        if prov_json:
            try:
                provenance = RunProvenance.from_dict(json.loads(prov_json))
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        return cls(
            run_id=row["run_id"],
            spec=RunSpec.from_json(row["spec_json"]),
            status=RunStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
            finished_at=datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None,
            duration_secs=row["duration_secs"],
            artifact_path=row["artifact_path"],
            error_message=row["error_message"],
            progress_pct=row.get("progress_pct", 0.0),
            progress_phase=row.get("progress_phase", ""),
            provenance=provenance,
        )

@dataclass 
class ResultModel:
    """Canonical result structure consumed by UI, persistence, and MCP."""
    run_id: str
    portfolio_metrics: dict[str, Any]  # CAGR, Sharpe, MaxDD, etc.
    strategy_metrics: list[dict[str, Any]]  # per-strategy rows
    equity_curves: dict[str, list[float]]  # Combined + per-strategy
    equity_dates: list[str]  # ISO dates aligned with curves
    drawdowns: dict[str, list[float]]
    trades: list[dict[str, Any]]  # flat trade records
    positions_count: Optional[dict[str, list[int]]] = None
    exposure: Optional[dict[str, list[float]]] = None
    # Optional: event log of order create/fill/cancel actions (advanced engines)
    order_history: Optional[list[dict[str, Any]]] = None
    # Optional compact selector summaries routed from canonical engine results.
    selector_summaries: Optional[list[dict[str, Any]]] = None
    # Exact normalized input/provider/query/semantics identity for reproducibility.
    input_manifest: Optional[dict[str, Any]] = None
    # Exact requested/executed portfolio identity selected before data or engine work.
    resolved_portfolio: Optional[dict[str, Any]] = None
    # Canonical run identity before and after binding the loaded-data manifest.
    run_identity: Optional[dict[str, Any]] = None
    benchmark_metrics: Optional[dict[str, Any]] = None
    equity_reconciliation: Optional[dict[str, Any]] = None
    metric_definitions_version: Optional[str] = None
    account_model: Optional[str] = None
    result_schema_version: Optional[str] = None
    account_summary: Optional[dict[str, Any]] = None
    temporal_contract: Optional[dict[str, Any]] = None
    session_labels: Optional[list[int]] = None
    session_policy: Optional[dict[str, Any]] = None
    metric_states: Optional[dict[str, dict[str, str]]] = None
    strategy_metric_states: Optional[list[dict[str, Any]]] = None
    entry_signal_matches: Optional[int] = None
    # The engine that produced the result ("python" or "rust") and, after a Rust fallback, why.
    core_path: Optional[str] = None
    core_fallback: Optional[dict[str, Any]] = None
    symbol_data_endings: Optional[list[dict[str, Any]]] = None
    engine_warnings: Optional[list[str]] = None
    engine_warning_details: Optional[list[dict[str, Any]]] = None
    build_warnings: Optional[list[str]] = None
    build_warning_details: Optional[list[dict[str, Any]]] = None
    # Additive target-position planning/fill/episode result surface.
    target: Optional[dict[str, Any]] = None
    # Engine-owned per-bar P&L attribution and compact allocator refusals.
    pnl_attribution: Optional[dict[str, Any]] = None
    refused_entries: Optional[list[dict[str, Any]]] = None
    # RealTest accounting of an RTS Test (metrics.calculator.REALTEST_ACCOUNTING_KEYS), so a stored run's
    # windows use the testlist's metric definitions (Wave D2).
    realtest_accounting: Optional[dict[str, Any]] = None
    # The result["learn"] block of a run with Learn items (photontest.learn.report): forecast skill and notes.
    # Left out of the payload when None, so a run without Learn keeps its exact keys.
    learn: Optional[dict[str, Any]] = None
    # The results after tax of a run with Settings TaxRates (photontest.metrics.after_tax). Left out when None.
    after_tax: Optional[dict[str, Any]] = None
    # The money the account counts in and each symbol's currency, of a run with Settings Currency. Left out when None.
    currency: Optional[dict[str, Any]] = None
    # The simulated days of a run with Import LongHistory (photontest.long_history). Left out when None.
    simulated_history: Optional[dict[str, Any]] = None
    # The account's money that no strategy owns, per bar. Left out of the payload when None.
    leftover_cash: Optional[list[float]] = None
    # Per strategy curve key what its percentages are measured on (metrics.calculator PERCENT_KEYS and a script
    # run's REALTEST_ACCOUNTING_KEYS). None: an older run, measured on an equal share of the account.
    strategy_percent: Optional[dict[str, dict[str, Any]]] = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("learn", "after_tax", "currency", "simulated_history", "leftover_cash", "strategy_percent"):
            if payload[key] is None:
                del payload[key]
        return payload

    def to_persisted_dict(self) -> dict[str, Any]:
        return {
            "payload_type": RESULT_MODEL_PERSISTED_PAYLOAD_TYPE,
            "payload_version": RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
            "payload": self.to_dict(),
        }
    
    # Compact: results hold long curves; indentation tripled the encode time and added ~45% size.
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), default=str, allow_nan=False)

    def to_persisted_json(self) -> str:
        return json.dumps(self.to_persisted_dict(), separators=(",", ":"), default=str, allow_nan=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResultModel":
        # Backward/forward compat: ignore unknown keys and allow missing optional keys.
        try:
            field_names = {f.name for f in fields(cls)}
        except Exception:
            field_names = set(payload.keys())
        filtered = {k: v for k, v in payload.items() if k in field_names}
        return cls(**filtered)
    
    @classmethod
    def from_json(cls, s: str) -> ResultModel:
        return cls.from_dict(json.loads(s))

    @classmethod
    def from_persisted_json(cls, s: str) -> "ResultModel":
        raw = json.loads(s)
        if not isinstance(raw, dict):
            raise ValueError("Persisted result payload must be a JSON object")
        payload = raw.get("payload")
        version = raw.get("payload_version")
        if version is not None:
            if raw.get("payload_type") != RESULT_MODEL_PERSISTED_PAYLOAD_TYPE:
                raise ValueError("Unsupported persisted result payload type; export or migrate the artifact")
            if (
                isinstance(version, bool)
                or not isinstance(version, int)
                or not (
                    MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION
                    <= version
                    <= RESULT_MODEL_PERSISTED_PAYLOAD_VERSION
                )
            ):
                raise ValueError(
                    f"Unsupported persisted result payload version {version!r}; migrate with a supported PhotonTest release"
                )
            if not isinstance(payload, dict):
                raise ValueError("Persisted result payload must contain an object payload")
            return cls.from_dict(payload)
        return cls.from_dict(raw)
