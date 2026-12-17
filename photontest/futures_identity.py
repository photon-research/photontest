"""Provider-neutral continuous-futures contract and roll identities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from typing import Any, Literal

import numpy as np
import pandas as pd


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _required(value: object, field: str, *, upper: bool = False) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field} is required")
    return text.upper() if upper else text


def _decimal(value: object | None, field: str) -> Decimal | None:
    if value is None:
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} must be a finite positive decimal") from exc
    if not result.is_finite() or result <= 0:
        raise ValueError(f"{field} must be a finite positive decimal")
    return result


def _decimal_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _array_identity(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value, dtype=np.dtype("<f8"))
    nan_mask = np.isnan(array)
    if np.any(nan_mask):
        array = array.copy()
        array[nan_mask] = np.nan
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {"schema": "float64_matrix_v1", "shape": list(array.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(b"\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _string_array_identity(value: np.ndarray) -> str:
    array = np.asarray(value, dtype=object)
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {"schema": "string_matrix_v1", "shape": list(array.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(b"\0")
    for item in array.ravel(order="C"):
        if not isinstance(item, str):
            raise ValueError("prepared roll event-id matrix must contain strings")
        encoded = item.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def contract_mapping_identity(
    *,
    root_symbol: str,
    contract_symbol: str,
    effective_at: datetime,
    source: str,
    snapshot_identity: str,
) -> str:
    """Identify one portable observed root-to-contract mapping."""
    return _hash(
        {
            "schema": "contract_mapping_v1",
            "root_symbol": _required(root_symbol, "root_symbol", upper=True),
            "contract_symbol": _required(contract_symbol, "contract_symbol", upper=True),
            "effective_at": _utc(effective_at, "effective_at").isoformat(),
            "source": _required(source, "source"),
            "snapshot_identity": _required(snapshot_identity, "snapshot_identity"),
        }
    )


def roll_transition_identity(
    *,
    root_symbol: str,
    from_contract: str,
    to_contract: str,
    from_mapping_identity: str,
    to_mapping_identity: str,
    effective_at: datetime,
) -> str:
    """Identify a live-observed contract transition without authorizing a roll."""
    prior = _required(from_contract, "from_contract", upper=True)
    current = _required(to_contract, "to_contract", upper=True)
    if prior == current:
        raise ValueError("roll transition contracts must differ")
    return _hash(
        {
            "schema": "live_roll_transition_v1",
            "root_symbol": _required(root_symbol, "root_symbol", upper=True),
            "from_contract": prior,
            "to_contract": current,
            "from_mapping_identity": _required(
                from_mapping_identity, "from_mapping_identity"
            ),
            "to_mapping_identity": _required(to_mapping_identity, "to_mapping_identity"),
            "effective_at": _utc(effective_at, "effective_at").isoformat(),
        }
    )


@dataclass(frozen=True)
class ContractObservation:
    root_symbol: str
    contract_symbol: str
    effective_at: datetime
    observed_at: datetime
    source: str
    provider_version: str
    dataset_revision: str
    instrument_id: str | None = None
    multiplier: object | None = None
    price_increment: object | None = None
    currency: str | None = None
    provenance: tuple[tuple[str, str], ...] = ()
    session_identity: str = "provider_default"
    calendar_identity: str = "provider_default"
    continuous_construction_method: str = "provider_managed_continuous"
    adjustment_policy: str = "provider_declared_unknown"
    analytical_prices_back_adjusted: bool | None = None
    mapping_status: str = "observed"
    confidence_status: str = "provider_observed"
    source_row_identity: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_symbol", _required(self.root_symbol, "root_symbol", upper=True))
        object.__setattr__(self, "contract_symbol", _required(self.contract_symbol, "contract_symbol", upper=True))
        object.__setattr__(self, "source", _required(self.source, "source"))
        object.__setattr__(self, "provider_version", _required(self.provider_version, "provider_version"))
        object.__setattr__(self, "dataset_revision", _required(self.dataset_revision, "dataset_revision"))
        for field in (
            "session_identity", "calendar_identity", "continuous_construction_method",
            "adjustment_policy", "mapping_status", "confidence_status",
        ):
            object.__setattr__(self, field, _required(getattr(self, field), field))
        if self.mapping_status != "observed":
            raise ValueError("contract observations must have mapping_status='observed'")
        effective = _utc(self.effective_at, "effective_at")
        observed = _utc(self.observed_at, "observed_at")
        if observed < effective:
            raise ValueError("observed_at cannot precede effective_at")
        object.__setattr__(self, "effective_at", effective)
        object.__setattr__(self, "observed_at", observed)
        object.__setattr__(self, "multiplier", _decimal(self.multiplier, "multiplier"))
        object.__setattr__(self, "price_increment", _decimal(self.price_increment, "price_increment"))
        if self.instrument_id is not None:
            object.__setattr__(self, "instrument_id", _required(self.instrument_id, "instrument_id"))
        if self.currency is not None:
            object.__setattr__(self, "currency", _required(self.currency, "currency", upper=True))
        if self.source_row_identity is not None:
            object.__setattr__(
                self, "source_row_identity", _required(self.source_row_identity, "source_row_identity")
            )
        canonical_provenance = tuple(sorted((str(key), str(value)) for key, value in self.provenance))
        if any(not key or not value for key, value in canonical_provenance):
            raise ValueError("provenance keys and values must be non-empty")
        object.__setattr__(self, "provenance", canonical_provenance)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "contract_symbol": self.contract_symbol,
            "currency": self.currency,
            "dataset_revision": self.dataset_revision,
            "effective_at": self.effective_at.isoformat(),
            "instrument_id": self.instrument_id,
            "multiplier": _decimal_text(self.multiplier),
            "observed_at": self.observed_at.isoformat(),
            "price_increment": _decimal_text(self.price_increment),
            "provenance": dict(self.provenance),
            "provider_version": self.provider_version,
            "root_symbol": self.root_symbol,
            "source": self.source,
            "session_identity": self.session_identity,
            "calendar_identity": self.calendar_identity,
            "continuous_construction_method": self.continuous_construction_method,
            "adjustment_policy": self.adjustment_policy,
            "analytical_prices_back_adjusted": self.analytical_prices_back_adjusted,
            "mapping_status": self.mapping_status,
            "confidence_status": self.confidence_status,
            "source_row_identity": self.source_row_identity,
        }

    @property
    def identity_hash(self) -> str:
        return _hash(self.canonical_dict())


@dataclass(frozen=True)
class TransitionEvidencePacket:
    source: str
    revision: str
    transitions: tuple[tuple[str, str, str, datetime], ...]

    def __post_init__(self) -> None:
        source = _required(self.source, "evidence source")
        revision = _required(self.revision, "evidence revision")
        transitions = tuple(
            sorted(
                {
                    (
                        _required(root, "root_symbol", upper=True),
                        _required(prior, "from_contract", upper=True),
                        _required(current, "to_contract", upper=True),
                        _utc(effective, "transition_effective_at"),
                    )
                    for root, prior, current, effective in self.transitions
                }
            )
        )
        if not transitions:
            raise ValueError("transition evidence packet requires transitions")
        if any(prior == current for _, prior, current, _ in transitions):
            raise ValueError("transition evidence contracts must differ")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "transitions", transitions)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "photontest.complete-transition-evidence.v1",
            "source": self.source,
            "revision": self.revision,
            "transitions": [
                [root, prior, current, effective.isoformat()]
                for root, prior, current, effective in self.transitions
            ],
        }

    @property
    def identity(self) -> str:
        return _hash(self.canonical_dict())

    def portable_dict(self) -> dict[str, Any]:
        return {**self.canonical_dict(), "evidence_identity": self.identity}


@dataclass(frozen=True)
class FuturesRollEvent:
    event_id: str
    root_symbol: str
    from_contract: str
    to_contract: str
    effective_at: datetime
    observed_at: datetime
    dataset_identity: str
    source: str
    reason_code: str = "observed_contract_change"
    from_multiplier: Decimal | None = None
    to_multiplier: Decimal | None = None
    from_price_increment: Decimal | None = None
    to_price_increment: Decimal | None = None
    from_currency: str | None = None
    to_currency: str | None = None
    session_identity: str = "provider_default"
    calendar_identity: str = "provider_default"
    continuous_construction_method: str = "provider_managed_continuous"
    adjustment_policy: str = "provider_declared_unknown"
    analytical_prices_back_adjusted: bool | None = None
    evidence_status: str = "interval_unvalidated"
    evidence_packet: TransitionEvidencePacket | None = None
    confidence_status: str = "provider_observed"
    source_row_identity: str | None = None

    def __post_init__(self) -> None:
        event_id = _required(self.event_id, "event_id").lower()
        dataset_identity = _required(self.dataset_identity, "dataset_identity").lower()
        if len(event_id) != 64 or any(char not in "0123456789abcdef" for char in event_id):
            raise ValueError("event_id must be a SHA-256 hex digest")
        if len(dataset_identity) != 64 or any(
            char not in "0123456789abcdef" for char in dataset_identity
        ):
            raise ValueError("dataset_identity must be a SHA-256 hex digest")
        object.__setattr__(self, "event_id", event_id)
        object.__setattr__(self, "dataset_identity", dataset_identity)
        object.__setattr__(self, "root_symbol", _required(self.root_symbol, "root_symbol", upper=True))
        object.__setattr__(self, "from_contract", _required(self.from_contract, "from_contract", upper=True))
        object.__setattr__(self, "to_contract", _required(self.to_contract, "to_contract", upper=True))
        if self.from_contract == self.to_contract:
            raise ValueError("roll event contracts must differ")
        effective = _utc(self.effective_at, "effective_at")
        observed = _utc(self.observed_at, "observed_at")
        if observed < effective:
            raise ValueError("observed_at cannot precede effective_at")
        object.__setattr__(self, "effective_at", effective)
        object.__setattr__(self, "observed_at", observed)
        object.__setattr__(self, "source", _required(self.source, "source"))
        object.__setattr__(self, "reason_code", _required(self.reason_code, "reason_code"))
        for field in (
            "session_identity", "calendar_identity", "continuous_construction_method",
            "adjustment_policy", "evidence_status", "confidence_status",
        ):
            object.__setattr__(self, field, _required(getattr(self, field), field))
        if self.evidence_status not in {
            "observed_complete", "sparse_transition", "interval_unvalidated"
        }:
            raise ValueError("unsupported roll evidence_status")
        if self.evidence_status == "observed_complete" and self.evidence_packet is None:
            raise ValueError("observed_complete roll events require evidence packet")
        if self.evidence_status != "observed_complete" and self.evidence_packet is not None:
            raise ValueError("only observed_complete roll events may carry evidence packet")
        if self.evidence_packet is not None and (
            self.root_symbol,
            self.from_contract,
            self.to_contract,
            self.effective_at,
        ) not in self.evidence_packet.transitions:
            raise ValueError("roll evidence packet does not contain this transition")
        if self.source_row_identity is not None:
            object.__setattr__(
                self, "source_row_identity", _required(self.source_row_identity, "source_row_identity")
            )
        for field in ("from_multiplier", "to_multiplier", "from_price_increment", "to_price_increment"):
            object.__setattr__(self, field, _decimal(getattr(self, field), field))
        for field in ("from_currency", "to_currency"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _required(value, field, upper=True))
        expected_event_id = _hash(
            {
                "dataset_identity": self.dataset_identity,
                "effective_at": self.effective_at.isoformat(),
                "evidence_status": self.evidence_status,
                "evidence_identity": self.evidence_identity,
                "from_contract": self.from_contract,
                "reason_code": self.reason_code,
                "root_symbol": self.root_symbol,
                "to_contract": self.to_contract,
            }
        )
        if self.event_id != expected_event_id:
            raise ValueError("event_id does not match canonical roll transition identity")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "dataset_identity": self.dataset_identity,
            "effective_at": self.effective_at.isoformat(),
            "event_id": self.event_id,
            "from_contract": self.from_contract,
            "observed_at": self.observed_at.isoformat(),
            "reason_code": self.reason_code,
            "root_symbol": self.root_symbol,
            "source": self.source,
            "to_contract": self.to_contract,
            "from_multiplier": _decimal_text(self.from_multiplier),
            "to_multiplier": _decimal_text(self.to_multiplier),
            "from_price_increment": _decimal_text(self.from_price_increment),
            "to_price_increment": _decimal_text(self.to_price_increment),
            "from_currency": self.from_currency,
            "to_currency": self.to_currency,
            "session_identity": self.session_identity,
            "calendar_identity": self.calendar_identity,
            "continuous_construction_method": self.continuous_construction_method,
            "adjustment_policy": self.adjustment_policy,
            "analytical_prices_back_adjusted": self.analytical_prices_back_adjusted,
            "evidence_status": self.evidence_status,
            "evidence_packet": (
                self.evidence_packet.portable_dict()
                if self.evidence_packet is not None else None
            ),
            "confidence_status": self.confidence_status,
            "source_row_identity": self.source_row_identity,
        }

    @property
    def evidence_identity(self) -> str | None:
        return self.evidence_packet.identity if self.evidence_packet is not None else None


def build_roll_events(
    observations: tuple[ContractObservation, ...],
    *,
    max_observation_gap: timedelta | None = None,
    complete_transition_evidence: frozenset[
        tuple[str, str, str, datetime]
    ] | None = None,
    complete_transition_evidence_source: str | None = None,
    complete_transition_evidence_revision: str | None = None,
) -> tuple[FuturesRollEvent, ...]:
    """Build deterministic observed transitions; never infer a missing contract."""
    canonical = sorted(
        observations,
        key=lambda item: (
            item.root_symbol,
            item.effective_at,
            item.observed_at,
            item.contract_symbol,
            item.identity_hash,
        ),
    )
    unique: list[ContractObservation] = []
    by_slot: dict[tuple[str, datetime], ContractObservation] = {}
    for observation in canonical:
        key = (observation.root_symbol, observation.effective_at)
        prior = by_slot.get(key)
        if prior is not None:
            if prior.identity_hash != observation.identity_hash:
                raise ValueError("conflicting contract observations at the same effective time")
            continue
        by_slot[key] = observation
        unique.append(observation)
    dataset_identity = _hash([item.canonical_dict() for item in unique])
    proven_transitions = {
        (
            _required(root, "root_symbol", upper=True),
            _required(prior_contract, "from_contract", upper=True),
            _required(next_contract, "to_contract", upper=True),
            _utc(effective_at, "transition_effective_at"),
        )
        for root, prior_contract, next_contract, effective_at
        in (complete_transition_evidence or frozenset())
    }
    evidence_packet: TransitionEvidencePacket | None = None
    if proven_transitions:
        evidence_packet = TransitionEvidencePacket(
            source=_required(
                complete_transition_evidence_source,
                "complete_transition_evidence_source",
            ),
            revision=_required(
                complete_transition_evidence_revision,
                "complete_transition_evidence_revision",
            ),
            transitions=tuple(proven_transitions),
        )
    elif (
        complete_transition_evidence_source is not None
        or complete_transition_evidence_revision is not None
    ):
        raise ValueError("transition evidence source/revision require transition evidence")
    events: list[FuturesRollEvent] = []
    prior_by_root: dict[str, ContractObservation] = {}
    for observation in unique:
        prior = prior_by_root.get(observation.root_symbol)
        prior_by_root[observation.root_symbol] = observation
        if prior is None or prior.contract_symbol == observation.contract_symbol:
            continue
        observation_gap = observation.effective_at - prior.effective_at
        transition_key = (
            observation.root_symbol,
            prior.contract_symbol,
            observation.contract_symbol,
            observation.effective_at,
        )
        if max_observation_gap is not None and observation_gap > max_observation_gap:
            evidence_status = "sparse_transition"
        elif transition_key in proven_transitions:
            evidence_status = "observed_complete"
        else:
            evidence_status = "interval_unvalidated"
        reason_code = (
            "observed_contract_change"
            if evidence_status == "observed_complete"
            else "observed_contract_change_after_gap"
            if evidence_status == "sparse_transition"
            else "observed_contract_change_interval_unvalidated"
        )
        event_evidence_packet = (
            evidence_packet if evidence_status == "observed_complete" else None
        )
        identity = {
            "dataset_identity": dataset_identity,
            "effective_at": observation.effective_at.isoformat(),
            "evidence_status": evidence_status,
            "evidence_identity": (
                event_evidence_packet.identity
                if event_evidence_packet is not None else None
            ),
            "from_contract": prior.contract_symbol,
            "reason_code": reason_code,
            "root_symbol": observation.root_symbol,
            "to_contract": observation.contract_symbol,
        }
        events.append(
            FuturesRollEvent(
                event_id=_hash(identity),
                root_symbol=observation.root_symbol,
                from_contract=prior.contract_symbol,
                to_contract=observation.contract_symbol,
                effective_at=observation.effective_at,
                observed_at=observation.observed_at,
                dataset_identity=dataset_identity,
                source=observation.source,
                reason_code=reason_code,
                from_multiplier=prior.multiplier,
                to_multiplier=observation.multiplier,
                from_price_increment=prior.price_increment,
                to_price_increment=observation.price_increment,
                from_currency=prior.currency,
                to_currency=observation.currency,
                session_identity=observation.session_identity,
                calendar_identity=observation.calendar_identity,
                continuous_construction_method=observation.continuous_construction_method,
                adjustment_policy=observation.adjustment_policy,
                analytical_prices_back_adjusted=observation.analytical_prices_back_adjusted,
                evidence_status=evidence_status,
                evidence_packet=event_evidence_packet,
                confidence_status=observation.confidence_status,
                source_row_identity=observation.source_row_identity,
            )
        )
    return tuple(events)


def observations_from_contract_frame(
    frame: pd.DataFrame,
    *,
    observed_at: datetime,
    source: str,
    provider_version: str,
    dataset_revision: str,
    contract_column: str = "contract",
    session_identity: str = "provider_default",
    calendar_identity: str = "provider_default",
    continuous_construction_method: str = "provider_managed_continuous",
    adjustment_policy: str = "provider_declared_unknown",
    analytical_prices_back_adjusted: bool | None = None,
    expected_slots: tuple[tuple[datetime, str], ...] | None = None,
) -> tuple[ContractObservation, ...]:
    """Normalize a public stacked contract column without provider internals."""
    if not isinstance(frame.index, pd.MultiIndex) or "symbol" not in frame.index.names:
        raise ValueError("contract identity frame requires a MultiIndex with symbol")
    time_level = "time" if "time" in frame.index.names else "date" if "date" in frame.index.names else None
    if time_level is None:
        raise ValueError("contract identity frame requires a time/date index level")
    if contract_column not in frame.columns:
        raise ValueError(f"contract identity frame requires {contract_column!r} contract column")
    observed_utc = _utc(observed_at, "observed_at")
    observations: list[ContractObservation] = []
    observed_slots: set[tuple[datetime, str]] = set()
    for index, raw_contract in frame[contract_column].items():
        if pd.isna(raw_contract) or not str(raw_contract).strip():
            raise ValueError("contract identity frame contains a missing contract span")
        values = dict(zip(frame.index.names, index))
        effective = pd.Timestamp(values[time_level]).to_pydatetime()
        if effective.tzinfo is None or effective.utcoffset() is None:
            effective = effective.replace(tzinfo=timezone.utc)
        effective = effective.astimezone(timezone.utc)
        root_symbol = str(values["symbol"]).strip().upper()
        observed_slots.add((effective, root_symbol))
        row_identity = _hash(
            {
                "root_symbol": root_symbol,
                "effective_at": effective.isoformat(),
                "contract_symbol": str(raw_contract).strip().upper(),
                "dataset_revision": dataset_revision,
            }
        )
        observations.append(
            ContractObservation(
                root_symbol=str(values["symbol"]),
                contract_symbol=str(raw_contract),
                effective_at=effective,
                observed_at=observed_utc,
                source=source,
                provider_version=provider_version,
                dataset_revision=dataset_revision,
                session_identity=session_identity,
                calendar_identity=calendar_identity,
                continuous_construction_method=continuous_construction_method,
                adjustment_policy=adjustment_policy,
                analytical_prices_back_adjusted=analytical_prices_back_adjusted,
                source_row_identity=row_identity,
            )
        )
    if expected_slots is not None:
        expected = {
            (_utc(effective_at, "expected_effective_time"), _required(symbol, "symbol", upper=True))
            for effective_at, symbol in expected_slots
        }
        missing = expected - observed_slots
        if missing:
            raise ValueError("contract identity frame is missing expected effective times")
    return tuple(observations)


def validate_terminal_mapping_freshness(
    observations: tuple[ContractObservation, ...],
    *,
    as_of: datetime,
    max_terminal_age: timedelta,
) -> None:
    """Fail closed when any root lacks a recent terminal mapping."""
    if max_terminal_age <= timedelta(0):
        raise ValueError("max_terminal_age must be positive")
    as_of_utc = _utc(as_of, "as_of")
    terminal_by_root: dict[str, datetime] = {}
    for observation in observations:
        terminal_by_root[observation.root_symbol] = max(
            terminal_by_root.get(observation.root_symbol, observation.effective_at),
            observation.effective_at,
        )
    if not terminal_by_root:
        raise ValueError("terminal mapping freshness requires observations")
    stale = [
        root for root, effective_at in terminal_by_root.items()
        if effective_at > as_of_utc or as_of_utc - effective_at > max_terminal_age
    ]
    if stale:
        raise ValueError("stale or future terminal contract mapping: " + ",".join(sorted(stale)))


@dataclass(frozen=True)
class RollCostPolicy:
    mode: str = "off"
    cost_bps: float = 0.0
    timing: str = "current_open"
    supplied_matrix_policy: str = "reject_conflict"
    policy_id: str = "observed_roll_notional_bps_v1"


def _roll_point_values(value, symbol_count: int) -> float | tuple[float, ...]:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim > 1 or (values.ndim == 1 and values.shape != (symbol_count,)):
        raise ValueError("roll engine_point_value must be scalar or aligned to the symbol axis")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("roll engine_point_value must be finite and positive")
    if values.ndim == 0:
        return float(values)
    if len(values) and np.all(values == values[0]):
        return float(values[0])
    return tuple(float(value) for value in values)


@dataclass(frozen=True)
class PreparedRollCosts:
    matrix: np.ndarray
    event_id_matrix: np.ndarray
    event_ids: tuple[str, ...]
    dataset_identities: tuple[str, ...]
    policy_id: str
    timing: str
    cost_basis: Literal["legacy_directional_gap", "absolute_notional_v1"]
    policy_mode: Literal["off", "synthetic_notional_bps"] = "off"
    cost_source: Literal["none", "supplied", "detected"] = "supplied"
    cost_bps: float = 0.0
    engine_point_value: float | tuple[float, ...] = 1.0
    supplied_matrix_policy: str = "legacy_direct"
    reference_price_basis: str | None = None
    reference_prices_identity: str | None = None
    matrix_identity: str | None = None
    event_id_matrix_identity: str | None = None
    event_evidence: tuple[tuple[str, str, str | None], ...] = ()
    evidence_packets: tuple[TransitionEvidencePacket, ...] = ()
    source_dates: tuple[str, ...] = ()
    source_symbols: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        policy_id = _required(self.policy_id, "prepared roll policy_id")
        if self.timing != "current_open":
            raise ValueError("unsupported prepared roll timing")
        if self.cost_basis not in {"legacy_directional_gap", "absolute_notional_v1"}:
            raise ValueError("unsupported prepared roll cost_basis")
        if self.policy_mode not in {"off", "synthetic_notional_bps"}:
            raise ValueError("unsupported prepared roll policy_mode")
        if self.cost_source not in {"none", "supplied", "detected"}:
            raise ValueError("unsupported prepared roll cost_source")
        if self.supplied_matrix_policy not in {
            "legacy_direct", "reject_conflict", "supplied_precedence"
        }:
            raise ValueError("unsupported prepared supplied_matrix_policy")
        bps = float(self.cost_bps)
        if not np.isfinite(bps) or bps < 0.0:
            raise ValueError("prepared roll cost_bps must be finite and non-negative")
        matrix = np.array(self.matrix, dtype=np.float64, order="C", copy=True)
        event_matrix = np.array(self.event_id_matrix, dtype=object, order="C", copy=True)
        if matrix.ndim != 2:
            raise ValueError("prepared roll matrix must have date and symbol axes")
        point_value = _roll_point_values(self.engine_point_value, matrix.shape[1])
        if matrix.shape != event_matrix.shape:
            raise ValueError("prepared roll matrix and event-id matrix shapes must match")
        if self.source_dates or self.source_symbols:
            if (len(self.source_dates), len(self.source_symbols)) != matrix.shape:
                raise ValueError("prepared roll source axes must match matrix shape")
            if len(set(self.source_dates)) != len(self.source_dates) or len(set(self.source_symbols)) != len(self.source_symbols):
                raise ValueError("prepared roll source axes must be unique")
            object.__setattr__(self, "source_dates", tuple(self.source_dates))
            object.__setattr__(self, "source_symbols", tuple(self.source_symbols))
        if not np.all(np.isfinite(matrix)):
            raise ValueError("prepared roll matrix must contain only finite values")
        expected_matrix_identity = _array_identity(matrix)
        if self.matrix_identity is not None and self.matrix_identity != expected_matrix_identity:
            raise ValueError("prepared roll matrix_identity does not match matrix")
        expected_event_matrix_identity = _string_array_identity(event_matrix)
        if (
            self.event_id_matrix_identity is not None
            and self.event_id_matrix_identity != expected_event_matrix_identity
        ):
            raise ValueError("prepared roll event_id_matrix_identity does not match matrix")
        matrix.setflags(write=False)
        event_matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "event_id_matrix", event_matrix)
        object.__setattr__(self, "matrix_identity", expected_matrix_identity)
        object.__setattr__(
            self, "event_id_matrix_identity", expected_event_matrix_identity
        )
        object.__setattr__(self, "policy_id", policy_id)
        object.__setattr__(self, "cost_bps", bps)
        object.__setattr__(self, "engine_point_value", point_value)
        if self.reference_price_basis is not None:
            object.__setattr__(
                self, "reference_price_basis",
                _required(self.reference_price_basis, "reference_price_basis"),
            )
        if self.reference_prices_identity is not None:
            identity = _required(
                self.reference_prices_identity, "reference_prices_identity"
            ).lower()
            if len(identity) != 64 or any(char not in "0123456789abcdef" for char in identity):
                raise ValueError("reference_prices_identity must be a SHA-256 hex digest")
            object.__setattr__(self, "reference_prices_identity", identity)
        raw_event_ids = tuple(
            _required(value, "event_id").lower() for value in self.event_ids
        )
        raw_dataset_ids = tuple(
            _required(value, "dataset_identity").lower()
            for value in self.dataset_identities
        )
        if len(set(raw_event_ids)) != len(raw_event_ids):
            raise ValueError("prepared roll event IDs must be unique")
        if len(set(raw_dataset_ids)) != len(raw_dataset_ids):
            raise ValueError("prepared roll dataset identities must be unique")
        event_ids = tuple(sorted(raw_event_ids))
        dataset_ids = tuple(sorted(raw_dataset_ids))
        for label, identities in (("event_id", event_ids), ("dataset_identity", dataset_ids)):
            if any(
                len(identity) != 64
                or any(char not in "0123456789abcdef" for char in identity)
                for identity in identities
            ):
                raise ValueError(f"prepared roll {label} must be a SHA-256 hex digest")
        object.__setattr__(self, "event_ids", event_ids)
        object.__setattr__(self, "dataset_identities", dataset_ids)
        evidence = tuple(
            sorted(
                (
                    _required(event_id, "evidence event_id").lower(),
                    _required(status, "evidence_status"),
                    None if evidence_identity is None else _required(
                        evidence_identity, "evidence_identity"
                    ).lower(),
                )
                for event_id, status, evidence_identity in self.event_evidence
            )
        )
        if len({event_id for event_id, _, _ in evidence}) != len(evidence):
            raise ValueError("prepared roll event_evidence contains duplicate event IDs")
        for event_id, status, evidence_identity in evidence:
            if event_id not in self.event_ids:
                raise ValueError("prepared roll event_evidence must reference prepared event IDs")
            if status not in {"observed_complete", "sparse_transition", "interval_unvalidated"}:
                raise ValueError("unsupported prepared roll event evidence status")
            if status == "observed_complete" and evidence_identity is None:
                raise ValueError("complete prepared roll evidence requires evidence identity")
            if evidence_identity is not None and (
                len(evidence_identity) != 64
                or any(char not in "0123456789abcdef" for char in evidence_identity)
            ):
                raise ValueError("prepared roll evidence_identity must be a SHA-256 hex digest")
        object.__setattr__(self, "event_evidence", evidence)
        if any(
            not isinstance(packet, TransitionEvidencePacket)
            for packet in self.evidence_packets
        ):
            raise ValueError("prepared roll evidence packets must be TransitionEvidencePacket")
        packets = tuple(sorted(self.evidence_packets, key=lambda item: item.identity))
        if len({packet.identity for packet in packets}) != len(packets):
            raise ValueError("prepared roll evidence packets contain duplicate identities")
        object.__setattr__(self, "evidence_packets", packets)

        matrix_event_ids = [
            value for value in event_matrix.ravel(order="C") if value
        ]
        if self.cost_source == "detected":
            if self.policy_mode != "synthetic_notional_bps":
                raise ValueError("detected roll costs require synthetic_notional_bps mode")
            if self.cost_basis != "absolute_notional_v1":
                raise ValueError("detected roll costs require absolute_notional_v1 basis")
            if not event_ids or not dataset_ids:
                raise ValueError("detected roll costs require event and dataset identities")
            if sorted(matrix_event_ids) != list(event_ids):
                raise ValueError("detected roll event-id matrix must contain each event exactly once")
            if {event_id for event_id, _, _ in evidence} != set(event_ids):
                raise ValueError("detected roll evidence must cover each event exactly once")
            if any(status != "observed_complete" for _, status, _ in evidence):
                raise ValueError("detected roll costs require observed_complete evidence")
            evidence_ids = {identity for _, _, identity in evidence}
            packet_ids = {packet.identity for packet in packets}
            if None in evidence_ids or evidence_ids != packet_ids:
                raise ValueError("detected roll evidence packets must match event evidence")
            if self.reference_price_basis is None or self.reference_prices_identity is None:
                raise ValueError("detected roll costs require reference-price provenance")
        else:
            if self.cost_basis != "legacy_directional_gap":
                raise ValueError("non-detected roll costs require legacy directional basis")
            if event_ids or dataset_ids or evidence or packets or matrix_event_ids:
                raise ValueError("non-detected roll costs cannot claim detected identities")
            if self.reference_price_basis is not None or self.reference_prices_identity is not None:
                raise ValueError("non-detected roll costs cannot claim reference-price provenance")
            if self.cost_source == "none" and np.any(matrix != 0.0):
                raise ValueError("no-source prepared roll matrix must be zero")


def prepare_roll_cost_matrix(
    *,
    events: tuple[FuturesRollEvent, ...],
    dates: tuple[datetime, ...],
    symbols: tuple[str, ...],
    reference_prices: np.ndarray,
    policy: RollCostPolicy,
    engine_point_value: float | np.ndarray = 1.0,
    reference_price_basis: str = "next_contract_current_open",
    supplied_matrix: np.ndarray | None = None,
    actual_contract_execution_costs: bool = False,
) -> PreparedRollCosts:
    """Prepare one per-contract matrix charge for each observed roll event."""
    if policy.mode not in {"off", "synthetic_notional_bps"}:
        raise ValueError("unsupported roll cost policy mode")
    if policy.timing != "current_open":
        raise ValueError("unsupported roll cost timing")
    if policy.supplied_matrix_policy not in {"reject_conflict", "supplied_precedence"}:
        raise ValueError("unsupported supplied roll matrix policy")
    bps = float(policy.cost_bps)
    point_value = _roll_point_values(engine_point_value, len(symbols))
    reference_basis = _required(reference_price_basis, "reference_price_basis")
    if not np.isfinite(bps) or bps < 0.0:
        raise ValueError("roll cost basis requires finite non-negative bps and positive point value")
    shape = (len(dates), len(symbols))
    prices = np.asarray(reference_prices, dtype=np.float64)
    if prices.shape != shape:
        raise ValueError("reference_prices shape must match dates and symbols")
    supplied = None if supplied_matrix is None else np.asarray(supplied_matrix, dtype=np.float64)
    if supplied is not None and supplied.shape != shape:
        raise ValueError("supplied roll matrix shape must match dates and symbols")
    if supplied is not None and not np.all(np.isfinite(supplied)):
        raise ValueError("supplied roll matrix must contain only finite values")
    if policy.mode == "off":
        matrix = np.zeros(shape, dtype=np.float64) if supplied is None else supplied.copy()
        return PreparedRollCosts(
            matrix=matrix,
            event_id_matrix=np.full(shape, "", dtype=object),
            event_ids=(),
            dataset_identities=(),
            policy_id=policy.policy_id,
            timing=policy.timing,
            cost_basis="legacy_directional_gap",
            policy_mode=policy.mode,
            cost_source="none" if supplied is None else "supplied",
            cost_bps=bps,
            engine_point_value=point_value,
            supplied_matrix_policy=policy.supplied_matrix_policy,
        )
    if actual_contract_execution_costs:
        raise ValueError("synthetic roll costs and actual contract execution costs are mutually exclusive")
    if supplied is not None:
        if events and policy.supplied_matrix_policy == "reject_conflict":
            raise ValueError("supplied and detected roll costs conflict")
        return PreparedRollCosts(
            matrix=supplied.copy(),
            event_id_matrix=np.full(shape, "", dtype=object),
            event_ids=(),
            dataset_identities=(),
            policy_id=policy.policy_id,
            timing=policy.timing,
            cost_basis="legacy_directional_gap",
            policy_mode=policy.mode,
            cost_source="supplied",
            cost_bps=bps,
            engine_point_value=point_value,
            supplied_matrix_policy=policy.supplied_matrix_policy,
        )

    if not events:
        return PreparedRollCosts(
            matrix=np.zeros(shape, dtype=np.float64),
            event_id_matrix=np.full(shape, "", dtype=object),
            event_ids=(),
            dataset_identities=(),
            policy_id=policy.policy_id,
            timing=policy.timing,
            cost_basis="legacy_directional_gap",
            policy_mode=policy.mode,
            cost_source="none",
            cost_bps=bps,
            engine_point_value=point_value,
            supplied_matrix_policy=policy.supplied_matrix_policy,
        )

    matrix = np.zeros(shape, dtype=np.float64)
    event_id_matrix = np.full(shape, "", dtype=object)
    normalized_dates = tuple(_utc(value, "date") for value in dates)
    normalized_symbols = tuple(_required(value, "symbol", upper=True) for value in symbols)
    if len(set(normalized_dates)) != len(normalized_dates):
        raise ValueError("prepared roll dates must be unique")
    if len(set(normalized_symbols)) != len(normalized_symbols):
        raise ValueError("prepared roll symbols must be unique after normalization")
    date_index = {value: index for index, value in enumerate(normalized_dates)}
    symbol_index = {value: index for index, value in enumerate(normalized_symbols)}
    seen: set[str] = set()
    for event in sorted(events, key=lambda item: (item.effective_at, item.root_symbol, item.event_id)):
        if event.event_id in seen:
            raise ValueError("duplicate roll event_id")
        seen.add(event.event_id)
        if event.evidence_status != "observed_complete":
            raise ValueError(
                "roll cost requires observed_complete contract interval evidence"
            )
        row = date_index.get(event.effective_at.astimezone(timezone.utc))
        column = symbol_index.get(event.root_symbol)
        if row is None or column is None:
            raise ValueError("roll event is outside the prepared date/symbol domain")
        if event_id_matrix[row, column]:
            raise ValueError("multiple roll events occupy the same date/symbol slot")
        price = float(prices[row, column])
        if not np.isfinite(price) or price <= 0.0:
            raise ValueError("roll event requires a finite positive next-contract reference price")
        if event.from_currency and event.to_currency and event.from_currency != event.to_currency:
            raise ValueError("cross-currency roll cost requires an explicit FX policy")
        symbol_point_value = point_value[column] if isinstance(point_value, tuple) else point_value
        multiplier = float(event.to_multiplier or Decimal(str(symbol_point_value)))
        per_contract_cash = price * multiplier * (bps / 10_000.0)
        matrix[row, column] += per_contract_cash / symbol_point_value
        event_id_matrix[row, column] = event.event_id

    dataset_identities = tuple(sorted({event.dataset_identity for event in events}))
    evidence_packets = tuple(
        sorted(
            {
                event.evidence_packet.identity: event.evidence_packet
                for event in events
                if event.evidence_packet is not None
            }.values(),
            key=lambda item: item.identity,
        )
    )
    return PreparedRollCosts(
        matrix=matrix,
        event_id_matrix=event_id_matrix,
        event_ids=tuple(sorted(seen)),
        dataset_identities=dataset_identities,
        policy_id=policy.policy_id,
        timing=policy.timing,
        cost_basis="absolute_notional_v1",
        policy_mode=policy.mode,
        cost_source="detected",
        cost_bps=bps,
        engine_point_value=point_value,
        supplied_matrix_policy=policy.supplied_matrix_policy,
        reference_price_basis=reference_basis,
        reference_prices_identity=_array_identity(prices),
        event_evidence=tuple(
            sorted(
                (event.event_id, event.evidence_status, event.evidence_identity)
                for event in events
            )
        ),
        evidence_packets=evidence_packets,
        source_dates=tuple(value.isoformat() for value in normalized_dates),
        source_symbols=normalized_symbols,
    )


def attach_prepared_roll_costs(
    matrices: dict[str, object],
    prepared: PreparedRollCosts,
) -> dict[str, object]:
    """Attach prepared costs once without mutating the caller's matrices."""
    if _array_identity(prepared.matrix) != prepared.matrix_identity:
        raise ValueError("prepared roll matrix identity drift")
    if _string_array_identity(prepared.event_id_matrix) != prepared.event_id_matrix_identity:
        raise ValueError("prepared roll event-id matrix identity drift")
    if (
        "futures_roll_cost" in matrices
        or "FuturesRollCost" in matrices
        or "roll_cost_policy" in matrices
        or "roll_cost_source" in matrices
    ):
        raise ValueError("prepared roll costs conflict with an existing supplied matrix")
    result = dict(matrices)
    cost_matrix = prepared.matrix.copy()
    event_matrix = prepared.event_id_matrix.copy()
    cost_matrix.setflags(write=False)
    event_matrix.setflags(write=False)
    result["futures_roll_cost"] = cost_matrix
    result["futures_roll_event_id"] = event_matrix
    result["futures_roll_cost_basis"] = prepared.cost_basis
    result["roll_cost_policy"] = "apply"
    result["roll_cost_source"] = prepared.cost_source
    provenance = {
        "schema_version": "photontest.futures-roll-provenance.v3",
        "dataset_identities": list(prepared.dataset_identities),
        "event_ids": list(prepared.event_ids),
        "event_evidence": [
            {
                "event_id": event_id,
                "evidence_status": status,
                "evidence_identity": evidence_identity,
            }
            for event_id, status, evidence_identity in prepared.event_evidence
        ],
        "evidence_packets": [
            packet.portable_dict() for packet in prepared.evidence_packets
        ],
        "policy_id": prepared.policy_id,
        "policy_mode": prepared.policy_mode,
        "cost_source": prepared.cost_source,
        "cost_bps": prepared.cost_bps,
        "engine_point_value": (list(prepared.engine_point_value) if isinstance(prepared.engine_point_value, tuple)
                               else prepared.engine_point_value),
        "supplied_matrix_policy": prepared.supplied_matrix_policy,
        "timing": prepared.timing,
        "cost_basis": prepared.cost_basis,
        "roll_cost_policy": "apply",
        "reference_price_basis": prepared.reference_price_basis,
        "reference_prices_identity": prepared.reference_prices_identity,
        "matrix_identity": prepared.matrix_identity,
        "event_id_matrix_identity": prepared.event_id_matrix_identity,
    }
    if prepared.source_dates:
        provenance.update(source_dates=list(prepared.source_dates), source_symbols=list(prepared.source_symbols))
        provenance["axis_identity"] = _hash({"dates": provenance["source_dates"], "symbols": provenance["source_symbols"]})
        if isinstance(prepared.engine_point_value, tuple):
            provenance["engine_point_value_symbols"] = list(prepared.source_symbols)
    provenance["provenance_identity"] = _hash(provenance)
    result["futures_roll_provenance"] = provenance
    return result


def validate_attached_roll_cost_provenance(matrices: dict[str, object], *, dates=None, symbols=None) -> None:
    """Fail closed when an attached v2 money-path artifact drifted before execution."""
    raw_provenance = matrices.get("futures_roll_provenance")
    if raw_provenance is None:
        return
    if not isinstance(raw_provenance, dict):
        raise ValueError("futures roll provenance must be a dictionary")
    provenance = dict(raw_provenance)
    if provenance.get("schema_version") not in {
        "photontest.futures-roll-provenance.v2",
        "photontest.futures-roll-provenance.v3",
    }:
        raise ValueError("unsupported futures roll provenance schema")
    claimed_provenance_identity = provenance.pop("provenance_identity", None)
    if claimed_provenance_identity != _hash(provenance):
        raise ValueError("futures roll provenance identity drift")
    cost_matrix = matrices.get("futures_roll_cost")
    event_matrix = matrices.get("futures_roll_event_id")
    if cost_matrix is None or event_matrix is None:
        raise ValueError("v2 futures roll provenance requires cost and event-id matrices")
    if _array_identity(np.asarray(cost_matrix)) != provenance.get("matrix_identity"):
        raise ValueError("futures roll cost matrix identity drift")
    if _string_array_identity(np.asarray(event_matrix, dtype=object)) != provenance.get(
        "event_id_matrix_identity"
    ):
        raise ValueError("futures roll event-id matrix identity drift")
    if matrices.get("futures_roll_cost_basis") != provenance.get("cost_basis"):
        raise ValueError("futures roll cost basis/provenance mismatch")
    if "axis_identity" in provenance:
        axis_dates, axis_symbols = provenance.get("source_dates"), provenance.get("source_symbols")
        if not isinstance(axis_dates, list) or not isinstance(axis_symbols, list):
            raise ValueError("futures roll provenance requires source axes")
        if _hash({"dates": axis_dates, "symbols": axis_symbols}) != provenance["axis_identity"]:
            raise ValueError("futures roll source axis identity drift")
        if (len(axis_dates), len(axis_symbols)) != np.asarray(cost_matrix).shape:
            raise ValueError("futures roll source axis shape mismatch")
        if dates is not None and _roll_axis_dates(dates) != axis_dates:
            raise ValueError("futures roll source date axis mismatch")
        if symbols is not None and [_required(value, "symbol", upper=True) for value in symbols] != axis_symbols:
            raise ValueError("futures roll source symbol axis mismatch")


ROLL_COST_METADATA_KEYS = ("futures_roll_cost_basis", "futures_roll_provenance", "roll_cost_policy", "roll_cost_source")


def _roll_axis_dates(dates) -> list[str]:
    return [pd.Timestamp(value).tz_localize("UTC").isoformat() if pd.Timestamp(value).tzinfo is None
            else pd.Timestamp(value).tz_convert("UTC").isoformat() for value in dates]


def attached_roll_costs_from_frame(frame: pd.DataFrame) -> dict[str, object]:
    """Validate raw frame evidence before cache encoding or a supported filter."""
    dates = pd.Index(frame.index.get_level_values("date").unique()).sort_values()
    symbols = pd.Index(frame.index.get_level_values("symbol").unique())
    matrices = {key: frame.attrs[key] for key in ROLL_COST_METADATA_KEYS if key in frame.attrs}
    for key, fill, dtype in (("futures_roll_cost", 0.0, np.float64), ("FuturesRollCost", 0.0, np.float64),
                             ("futures_roll_event_id", "", object)):
        if key in frame:
            matrices[key] = frame[key].unstack("symbol").reindex(index=dates, columns=symbols).fillna(fill).to_numpy(dtype=dtype)
    provenance = matrices.get("futures_roll_provenance")
    if not isinstance(provenance, dict) or "axis_identity" not in provenance:
        validate_attached_roll_cost_provenance(matrices)
        return matrices
    if any(key not in matrices for key in ("futures_roll_cost", "futures_roll_event_id")):
        validate_attached_roll_cost_provenance(matrices)
    current_dates, current_symbols = _roll_axis_dates(dates), [_required(value, "symbol", upper=True) for value in symbols]
    date_rows = {value: index for index, value in enumerate(current_dates)}
    symbol_columns = {value: index for index, value in enumerate(current_symbols)}
    try:
        rows = np.asarray([date_rows[value] for value in provenance["source_dates"]], dtype=np.int64)
        columns = np.asarray([symbol_columns[value] for value in provenance["source_symbols"]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError("futures roll frame has stale source axes; filter only after validating original evidence") from exc
    original = {**matrices, **{key: np.asarray(matrices[key])[np.ix_(rows, columns)]
                              for key in ("futures_roll_cost", "futures_roll_event_id")}}
    validate_attached_roll_cost_provenance(original)
    outside_rows = np.flatnonzero(~np.isin(np.arange(len(current_dates)), rows))
    outside_columns = np.flatnonzero(~np.isin(np.arange(len(current_symbols)), columns))
    for key, empty in (("futures_roll_cost", 0.0), ("FuturesRollCost", 0.0), ("futures_roll_event_id", "")):
        if key not in matrices:
            continue
        values = np.asarray(matrices[key])
        if np.any(values[outside_rows] != empty) or np.any(values[:, outside_columns] != empty):
            raise ValueError("futures roll frame has nonempty values outside its proven source axes")
    return remap_attached_roll_costs(original, dates=dates, symbols=symbols,
                                    old_to_new_rows=rows, old_to_new_columns=columns)


def remap_attached_roll_costs(matrices: dict[str, object], *, dates, symbols, old_to_new_rows, old_to_new_columns) -> dict[str, object]:
    """Reseal only a label-preserving remap of an already validated artifact."""
    validate_attached_roll_cost_provenance(matrices)
    provenance = dict(matrices["futures_roll_provenance"])
    old_cost = np.asarray(matrices["futures_roll_cost"], dtype=np.float64)
    old_events = np.asarray(matrices["futures_roll_event_id"], dtype=object)
    rows, columns = np.asarray(old_to_new_rows, dtype=np.int64), np.asarray(old_to_new_columns, dtype=np.int64)
    new_dates, new_symbols = _roll_axis_dates(dates), [_required(value, "symbol", upper=True) for value in symbols]
    if rows.shape != (old_cost.shape[0],) or columns.shape != (old_cost.shape[1],):
        raise ValueError("futures roll remap must cover the original axes")
    for mapping, size in ((rows, len(new_dates)), (columns, len(new_symbols))):
        selected = mapping[mapping >= 0]
        if np.any(mapping < -1) or np.any(selected >= size) or len(set(selected.tolist())) != len(selected):
            raise ValueError("futures roll remap must be a unique in-bounds mapping")
    if "axis_identity" in provenance:
        for old_labels, new_labels, mapping in ((provenance["source_dates"], new_dates, rows),
                                                (provenance["source_symbols"], new_symbols, columns)):
            if any(new_index >= 0 and old_labels[index] != new_labels[new_index] for index, new_index in enumerate(mapping)):
                raise ValueError("futures roll remap must preserve source axis labels")
        for row, column in zip(*np.nonzero(old_events)):
            if (provenance["source_dates"][row] in new_dates
                    and provenance["source_symbols"][column] in new_symbols
                    and (rows[row] < 0 or columns[column] < 0)):
                raise ValueError("futures roll remap cannot drop a retained event binding")
        provenance.update(source_dates=new_dates, source_symbols=new_symbols)
        provenance["axis_identity"] = _hash({"dates": new_dates, "symbols": new_symbols})
    cost, events = np.zeros((len(new_dates), len(new_symbols))), np.full((len(new_dates), len(new_symbols)), "", dtype=object)
    kept_rows, kept_columns = np.flatnonzero(rows >= 0), np.flatnonzero(columns >= 0)
    cost[np.ix_(rows[kept_rows], columns[kept_columns])] = old_cost[np.ix_(kept_rows, kept_columns)]
    events[np.ix_(rows[kept_rows], columns[kept_columns])] = old_events[np.ix_(kept_rows, kept_columns)]
    cost.setflags(write=False)
    events.setflags(write=False)
    provenance.update(matrix_identity=_array_identity(cost), event_id_matrix_identity=_string_array_identity(events))
    provenance.pop("provenance_identity", None)
    provenance["provenance_identity"] = _hash(provenance)
    return {**matrices, "futures_roll_cost": cost, "futures_roll_event_id": events, "futures_roll_provenance": provenance}



def preserve_roll_costs_on_frame_filter(source: pd.DataFrame, filtered: pd.DataFrame, *, authored: bool = False) -> None:
    """Carry a validated artifact through an engine-owned date/symbol filter."""
    if "futures_roll_provenance" not in source.attrs:
        if authored:
            validate_authored_roll_events({})
        return
    original = attached_roll_costs_from_frame(source)
    old_dates = pd.Index(source.index.get_level_values("date").unique()).sort_values()
    old_symbols = pd.Index(source.index.get_level_values("symbol").unique())
    if authored:
        validate_authored_roll_events(original, dates=old_dates, symbols=old_symbols)
    dates = pd.Index(filtered.index.get_level_values("date").unique()).sort_values()
    symbols = pd.Index(filtered.index.get_level_values("symbol").unique())
    remapped = remap_attached_roll_costs(original, dates=dates, symbols=symbols,
        old_to_new_rows=dates.get_indexer(old_dates), old_to_new_columns=symbols.get_indexer(old_symbols))
    filtered.attrs.update({key: remapped[key] for key in ROLL_COST_METADATA_KEYS if key in remapped})


def validate_authored_roll_events(matrices: dict[str, object], *, dates=None, symbols=None) -> None:
    """An authored dollar formula needs complete prepared events, never inferred gaps."""
    validate_attached_roll_cost_provenance(matrices, dates=dates, symbols=symbols)
    provenance = matrices.get("futures_roll_provenance")
    if not isinstance(provenance, dict) or provenance.get("cost_source") != "detected" or not provenance.get("axis_identity"):
        raise ValueError("RollCost requires observed_complete prepared event evidence with bound source axes")
    if any(np.any(np.asarray(matrices[key]) != 0) for key in ("futures_roll_cost", "FuturesRollCost") if key in matrices):
        raise ValueError("RollCost conflicts with a nonzero supplied monetary roll cost")
    evidence = provenance.get("event_evidence", [])
    ids = provenance.get("event_ids", [])
    if not ids or len(set(ids)) != len(ids) or {item.get("event_id") for item in evidence} != set(ids) or len(evidence) != len(ids):
        raise ValueError("RollCost requires observed_complete evidence for each prepared event")
    packets = provenance.get("evidence_packets", [])
    packet_ids = set()
    proven_bindings = {}
    for packet in packets:
        payload = dict(packet)
        identity = payload.pop("evidence_identity", None)
        if payload.get("schema_version") != "photontest.complete-transition-evidence.v1" or _hash(payload) != identity:
            raise ValueError("RollCost transition evidence packet identity drift")
        packet_ids.add(identity)
        for transition in payload.get("transitions", []):
            if not isinstance(transition, (list, tuple)) or len(transition) != 4:
                raise ValueError("RollCost transition evidence requires root, contracts and effective date")
            root, prior, current, effective = transition
            for dataset_identity in provenance.get("dataset_identities", []):
                event_id = _hash({
                    "dataset_identity": dataset_identity,
                    "effective_at": effective,
                    "evidence_status": "observed_complete",
                    "evidence_identity": identity,
                    "from_contract": prior,
                    "reason_code": "observed_contract_change",
                    "root_symbol": root,
                    "to_contract": current,
                })
                proven_bindings[(event_id, identity)] = (root, effective)
    if any(item.get("evidence_status") != "observed_complete" or item.get("evidence_identity") not in packet_ids for item in evidence):
        raise ValueError("RollCost requires observed_complete transition evidence packets")
    bindings = {}
    for item in evidence:
        binding = proven_bindings.get((item["event_id"], item["evidence_identity"]))
        if binding is None:
            raise ValueError("RollCost event identity does not match its complete transition evidence")
        bindings[item["event_id"]] = binding
    event_matrix = np.asarray(matrices["futures_roll_event_id"], dtype=object)
    event_ids = [value for value in event_matrix.ravel() if value]
    if len(set(event_ids)) != len(event_ids) or not set(event_ids).issubset(set(ids)):
        raise ValueError("RollCost event matrix must contain unique proven events")
    source_dates, source_symbols = provenance["source_dates"], provenance["source_symbols"]
    for event_id, (root, effective) in bindings.items():
        if effective in source_dates and root in source_symbols:
            if event_matrix[source_dates.index(effective), source_symbols.index(root)] != event_id:
                raise ValueError("RollCost retained event binding is missing from its prepared source axes")
    for row, column in zip(*np.nonzero(event_matrix)):
        root, effective = bindings[event_matrix[row, column]]
        if source_dates[row] != effective or source_symbols[column] != root:
            raise ValueError("RollCost event binding does not match its prepared source axes")


def validate_roll_cost_contract(
    matrices: dict[str, object],
    *,
    continuous_futures_policy: object = "not_applicable",
    declared_policy: object | None = None,
    expected_shape: tuple[int, int] | None = None,
) -> str | None:
    """Validate the explicit futures roll-cost policy before simulation."""
    roll_annotation_keys = {
        "futures_roll_event_id",
    }
    roll_cost_data_keys = {
        "futures_roll_cost",
        "FuturesRollCost",
        "futures_roll_cost_basis",
        "futures_roll_provenance",
        "roll_cost_source",
    }
    present_roll_annotations = sorted(
        key for key in roll_annotation_keys if key in matrices
    )
    present_roll_cost_data = sorted(
        key for key in roll_cost_data_keys if key in matrices
    )
    futures_policy = str(continuous_futures_policy or "not_applicable").strip().lower()
    is_futures = (
        bool(present_roll_annotations)
        or bool(present_roll_cost_data)
        or futures_policy not in {
            "",
            "none",
            "not_applicable",
        }
    )
    matrix_policy = matrices.get("roll_cost_policy")
    if (
        matrix_policy is not None
        and declared_policy is not None
        and str(matrix_policy).strip().lower() != str(declared_policy).strip().lower()
    ):
        raise ValueError("roll_cost_policy input and matrix declarations conflict")
    raw_policy = matrix_policy if matrix_policy is not None else declared_policy
    policy = str(raw_policy).strip().lower() if raw_policy is not None else None
    if policy not in {None, "apply", "none"}:
        raise ValueError("roll_cost_policy must be 'apply' or 'none'")
    if is_futures and policy is None:
        raise ValueError("futures runs require explicit roll_cost_policy='apply' or 'none'")
    if policy == "apply" and not (
        "futures_roll_cost" in matrices or "FuturesRollCost" in matrices
    ):
        raise ValueError("roll_cost_policy='apply' requires a futures_roll_cost matrix")
    if policy == "none" and present_roll_cost_data:
        raise ValueError("roll_cost_policy='none' conflicts with present roll-cost data")
    if policy == "apply":
        raw_costs = matrices.get("futures_roll_cost")
        if raw_costs is None:
            raw_costs = matrices.get("FuturesRollCost")
        try:
            cost_matrix = np.asarray(raw_costs, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("futures_roll_cost matrix must be numeric and rectangular") from exc
        if expected_shape is not None and cost_matrix.shape != expected_shape:
            raise ValueError(
                f"futures_roll_cost matrix shape {cost_matrix.shape} "
                f"!= (d, n) {expected_shape}"
            )
        validate_attached_roll_cost_provenance(matrices)
        provenance = matrices.get("futures_roll_provenance")
        provenance_source = (
            str(provenance.get("cost_source") or "").strip()
            if isinstance(provenance, dict)
            else ""
        )
        declared_source = str(matrices.get("roll_cost_source") or "").strip()
        source = provenance_source or declared_source
        if not source:
            raise ValueError("roll_cost_policy='apply' requires roll_cost_source provenance")
        if provenance_source and declared_source and provenance_source != declared_source:
            raise ValueError("futures roll provenance roll_cost_source mismatch")
        if (
            isinstance(provenance, dict)
            and provenance.get("schema_version") == "photontest.futures-roll-provenance.v3"
            and provenance.get("roll_cost_policy") != "apply"
        ):
            raise ValueError("futures roll provenance roll_cost_policy mismatch")
    return policy
