"""Selector snapshot artifact contracts.

High-level summary:
- Same-session frozen selector outputs and cross-session carried outputs are
    intentionally separate surfaces.
- Artifacts explain why selector state is authoritative or fail-closed; callers
    should not infer carry semantics from a missing matrix alone.

Gotchas:
- ``summary_dict()`` is metadata-first and intentionally omits large matrices.
- Carry fields default empty so existing same-session selector builds keep
    working until carry projection is implemented.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class SelectorArtifactRow:
    session_date: str
    symbol: str
    selector_scope: str
    candidate_in_universe: bool
    eligible_pre_freeze: bool
    selection_score: float | None
    selection_rank: int | None
    selected_today: bool
    freeze_timestamp: str | None
    candidate_universe_identity: dict[str, Any]
    feature_provider_identity: dict[str, Any] | None
    partial_input_policy: str
    exclusion_reason: str | None = None
    snapshot_features: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SelectorCarryArtifactRow:
    source_session_date: str | None
    target_session_date: str
    symbol: str
    selector_scope: str
    source_selection_hash: str | None
    source_freeze_timestamp: str | None
    selected_prev_session: bool
    eligible_prev_session: bool
    selection_rank_prev_session: int | None
    selection_score_prev_session: float | None
    carry_status: str
    carry_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SelectorSnapshotResult:
    scope_id: str
    scope_kind: str
    freeze_time: str
    top_n: int
    feature_names: tuple[str, ...]
    feature_matrices: dict[str, np.ndarray]
    frozen_output_matrices: dict[str, np.ndarray]
    artifacts: list[SelectorArtifactRow]
    metadata: dict[str, Any]
    carry_output_matrices: dict[str, np.ndarray] = field(default_factory=dict)
    carry_artifacts: list[SelectorCarryArtifactRow] = field(default_factory=list)

    def artifact_dicts(self) -> list[dict[str, Any]]:
        return [artifact.to_dict() for artifact in self.artifacts]

    def carry_artifact_dicts(self) -> list[dict[str, Any]]:
        return [artifact.to_dict() for artifact in self.carry_artifacts]

    def summary_dict(self) -> dict[str, Any]:
        summary = dict(self.metadata)
        summary["artifacts"] = self.artifact_dicts()
        if self.carry_artifacts:
            summary["carry_artifacts"] = self.carry_artifact_dicts()
        if self.carry_output_matrices:
            summary["carry_output_keys"] = sorted(self.carry_output_matrices)
        return summary