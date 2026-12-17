"""Immutable instrument facts and pure order normalization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import hashlib
import json
import math
from typing import Any, Literal


DecimalLike = str | int | float | Decimal
RoundingMode = Literal["nearest_half_away", "up", "down"]
FieldAction = Literal["unchanged", "rounded", "clipped", "rejected"]


def _decimal(value: DecimalLike | None, *, field: str) -> Decimal | None:
    if value is None:
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} must be a finite decimal") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be a finite decimal")
    return result


def _positive(value: Decimal | None, *, field: str) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{field} must be greater than zero when known")


def _utc(value: datetime, *, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _canonical_decimal(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


@dataclass(frozen=True)
class InstrumentMetadata:
    symbol: str
    venue: str
    revision: str
    effective_at: datetime
    source: str
    price_increment: DecimalLike | None = None
    quantity_increment: DecimalLike | None = None
    minimum_quantity: DecimalLike | None = None
    minimum_notional: DecimalLike | None = None
    point_value: DecimalLike = "1"
    price_currency: str | None = None
    quantity_currency: str | None = None
    expires_at: datetime | None = None
    fact_provenance: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for field in ("symbol", "venue", "revision", "source"):
            if not str(getattr(self, field)).strip():
                raise ValueError(f"{field} is required")
        for field in (
            "price_increment", "quantity_increment", "minimum_quantity",
            "minimum_notional", "point_value",
        ):
            value = _decimal(getattr(self, field), field=field)
            _positive(value, field=field)
            object.__setattr__(self, field, value)
        effective = _utc(self.effective_at, field="effective_at")
        object.__setattr__(self, "effective_at", effective)
        if self.expires_at is not None:
            expires = _utc(self.expires_at, field="expires_at")
            if expires <= effective:
                raise ValueError("expires_at must be after effective_at")
            object.__setattr__(self, "expires_at", expires)
        provenance = tuple(sorted((str(key), str(value)) for key, value in self.fact_provenance))
        if any(not key or not value for key, value in provenance):
            raise ValueError("fact_provenance keys and values must be non-empty")
        object.__setattr__(self, "fact_provenance", provenance)

    def assert_current(self, at: datetime) -> None:
        when = _utc(at, field="at")
        if when < self.effective_at:
            raise ValueError("metadata_not_yet_effective")
        if self.expires_at is not None and when >= self.expires_at:
            raise ValueError("metadata_stale")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "effective_at": self.effective_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "fact_provenance": dict(self.fact_provenance),
            "minimum_notional": _canonical_decimal(self.minimum_notional),
            "minimum_quantity": _canonical_decimal(self.minimum_quantity),
            "point_value": _canonical_decimal(self.point_value),
            "price_currency": self.price_currency,
            "price_increment": _canonical_decimal(self.price_increment),
            "quantity_currency": self.quantity_currency,
            "quantity_increment": _canonical_decimal(self.quantity_increment),
            "revision": self.revision,
            "source": self.source,
            "symbol": self.symbol,
            "venue": self.venue,
        }

    @classmethod
    def from_canonical_dict(cls, value: dict[str, Any]) -> InstrumentMetadata:
        """Hydrate the public JSON form at persistence/configuration seams."""
        if not isinstance(value, dict):
            raise ValueError("instrument metadata must be an object")
        required = {"symbol", "venue", "revision", "effective_at", "source"}
        missing = sorted(required - set(value))
        if missing:
            raise ValueError(
                "instrument metadata missing required fields: " + ", ".join(missing)
            )
        allowed = set(cls.__dataclass_fields__)
        extra = sorted(set(value) - allowed)
        if extra:
            raise ValueError(
                "instrument metadata contains unknown fields: " + ", ".join(extra)
            )
        payload = dict(value)
        for field in ("effective_at", "expires_at"):
            raw = payload.get(field)
            if isinstance(raw, str):
                try:
                    payload[field] = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise ValueError(f"{field} must be an ISO timestamp") from exc
        provenance = payload.get("fact_provenance", ())
        if isinstance(provenance, dict):
            payload["fact_provenance"] = tuple(provenance.items())
        elif isinstance(provenance, list):
            payload["fact_provenance"] = tuple(tuple(item) for item in provenance)
        return cls(**payload)

    @property
    def identity_hash(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def hydrate_instrument_metadata_map(
    value: dict[str, InstrumentMetadata | dict[str, Any]],
) -> dict[str, InstrumentMetadata]:
    """Validate and hydrate a symbol-keyed persisted metadata mapping."""
    if not isinstance(value, dict):
        raise ValueError("instrument_metadata_by_symbol must be a dict")
    result: dict[str, InstrumentMetadata] = {}
    for symbol, raw in value.items():
        key = str(symbol).strip()
        if not key:
            raise ValueError("instrument metadata symbol key must be non-empty")
        metadata = (
            raw
            if isinstance(raw, InstrumentMetadata)
            else InstrumentMetadata.from_canonical_dict(raw)
        )
        if metadata.symbol != key:
            raise ValueError(
                f"instrument metadata symbol mismatch: key={key!r}, value={metadata.symbol!r}"
            )
        result[key] = metadata
    return result


@dataclass(frozen=True)
class OrderNormalizationPolicy:
    policy_id: str = "conservative_order_v1"
    quantity_mode: RoundingMode = "down"
    nearest_mode: RoundingMode = "nearest_half_away"

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("policy_id is required")
        valid = {"nearest_half_away", "up", "down"}
        if self.quantity_mode not in valid or self.nearest_mode not in valid:
            raise ValueError("unsupported rounding mode")


@dataclass(frozen=True)
class NormalizationFieldResult:
    requested: Decimal | None
    normalized: Decimal | None
    action: FieldAction


@dataclass(frozen=True)
class OrderNormalizationResult:
    quantity: NormalizationFieldResult
    limit_price: NormalizationFieldResult
    stop_price: NormalizationFieldResult
    metadata_hash: str
    metadata_revision: str
    metadata_source: str
    policy_id: str
    reason_codes: tuple[str, ...] = ()

    @property
    def rejected(self) -> bool:
        return any(x.action == "rejected" for x in (self.quantity, self.limit_price, self.stop_price))

    def canonical_dict(self) -> dict[str, Any]:
        def field(value: NormalizationFieldResult) -> dict[str, str | None]:
            return {
                "action": value.action,
                "normalized": _canonical_decimal(value.normalized),
                "requested": _canonical_decimal(value.requested),
            }
        return {
            "limit_price": field(self.limit_price),
            "metadata_hash": self.metadata_hash,
            "metadata_revision": self.metadata_revision,
            "metadata_source": self.metadata_source,
            "policy_id": self.policy_id,
            "quantity": field(self.quantity),
            "reason_codes": list(self.reason_codes),
            "stop_price": field(self.stop_price),
        }

    @property
    def evidence_hash(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def round_to_increment(value: DecimalLike, increment: DecimalLike, mode: RoundingMode) -> Decimal:
    number = _decimal(value, field="value")
    step = _decimal(increment, field="increment")
    assert number is not None and step is not None
    _positive(step, field="increment")
    rounding = {
        "nearest_half_away": ROUND_HALF_UP,
        "up": ROUND_CEILING,
        "down": ROUND_FLOOR,
    }.get(mode)
    if rounding is None:
        raise ValueError("unsupported rounding mode")
    return (number / step).to_integral_value(rounding=rounding) * step


def _field(value: Decimal | None, step: Decimal | None, mode: RoundingMode) -> NormalizationFieldResult:
    if value is None or step is None:
        return NormalizationFieldResult(value, value, "unchanged")
    normalized = round_to_increment(value, step, mode)
    return NormalizationFieldResult(value, normalized, "unchanged" if normalized == value else "rounded")


def _price_mode(*, side: str, order_type: str, field: str, policy: OrderNormalizationPolicy) -> RoundingMode:
    if order_type not in {"limit", "stop", "stop_limit", "loc"}:
        return policy.nearest_mode
    if field == "limit":
        return "down" if side == "buy" else "up"
    return "up" if side == "buy" else "down"


def normalize_order(
    *,
    metadata: InstrumentMetadata,
    policy: OrderNormalizationPolicy,
    side: Literal["buy", "sell"],
    order_type: Literal["market", "limit", "stop", "stop_limit", "next_open", "moc", "loc"],
    quantity: DecimalLike,
    limit_price: DecimalLike | None = None,
    stop_price: DecimalLike | None = None,
    reference_price: DecimalLike | None = None,
    metadata_at: datetime | None = None,
) -> OrderNormalizationResult:
    if side not in {"buy", "sell"}:
        raise ValueError("side must be buy or sell")
    if order_type not in {"market", "limit", "stop", "stop_limit", "next_open", "moc", "loc"}:
        raise ValueError("unsupported order_type")
    metadata.assert_current(metadata_at or datetime.now(timezone.utc))
    qty = _decimal(quantity, field="quantity")
    limit = _decimal(limit_price, field="limit_price")
    stop = _decimal(stop_price, field="stop_price")
    ref = _decimal(reference_price, field="reference_price")
    assert qty is not None
    if qty <= 0:
        raise ValueError("quantity must be greater than zero")
    if order_type in {"limit", "loc"} and limit is None:
        raise ValueError("limit_price is required for limit orders")
    if order_type == "stop" and stop is None:
        raise ValueError("stop_price is required for stop orders")
    if order_type == "stop_limit" and (limit is None or stop is None):
        raise ValueError("limit_price and stop_price are required for stop_limit orders")

    qty_result = _field(qty, metadata.quantity_increment, policy.quantity_mode)
    limit_result = _field(limit, metadata.price_increment, _price_mode(side=side, order_type=order_type, field="limit", policy=policy))
    stop_result = _field(stop, metadata.price_increment, _price_mode(side=side, order_type=order_type, field="stop", policy=policy))
    reasons: list[str] = []

    normalized_qty = qty_result.normalized
    assert normalized_qty is not None
    if normalized_qty <= 0:
        qty_result = NormalizationFieldResult(qty, normalized_qty, "rejected")
        reasons.append("quantity_rounded_to_zero")
    if metadata.minimum_quantity is not None and normalized_qty < metadata.minimum_quantity:
        qty_result = NormalizationFieldResult(qty, normalized_qty, "rejected")
        reasons.append("below_minimum_quantity")

    evaluation_price = limit_result.normalized or stop_result.normalized or ref
    if metadata.minimum_notional is not None:
        if evaluation_price is None:
            qty_result = NormalizationFieldResult(qty, normalized_qty, "rejected")
            reasons.append("minimum_notional_reference_price_missing")
        elif normalized_qty * evaluation_price * metadata.point_value < metadata.minimum_notional:
            qty_result = NormalizationFieldResult(qty, normalized_qty, "rejected")
            reasons.append("below_minimum_notional")

    if order_type == "stop_limit" and limit_result.normalized is not None and stop_result.normalized is not None:
        requested_valid = (
            side == "buy" and limit is not None and stop is not None and limit >= stop
        ) or (
            side == "sell" and limit is not None and stop is not None and limit <= stop
        )
        normalized_invalid = (
            side == "buy" and limit_result.normalized < stop_result.normalized
        ) or (
            side == "sell" and limit_result.normalized > stop_result.normalized
        )
        if requested_valid and normalized_invalid:
            limit_result = NormalizationFieldResult(limit, limit_result.normalized, "rejected")
            stop_result = NormalizationFieldResult(stop, stop_result.normalized, "rejected")
            reasons.append("stop_limit_relationship_invalid_after_rounding")

    return OrderNormalizationResult(
        quantity=qty_result,
        limit_price=limit_result,
        stop_price=stop_result,
        metadata_hash=metadata.identity_hash,
        metadata_revision=metadata.revision,
        metadata_source=metadata.source,
        policy_id=policy.policy_id,
        reason_codes=tuple(reasons),
    )


def result_float(value: Decimal | None) -> float | None:
    """Convert an optional normalized decimal at an adapter boundary."""
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):  # defensive; Decimal input was already finite
        raise ValueError("normalized value cannot be represented as a finite float")
    return result
