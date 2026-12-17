"""Executable boundaries for the account models PhotonTest actually supports."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any, Mapping


ACCOUNT_MODEL_SCHEMA = "photontest.account-model-registry.v1"


class AccountModelError(ValueError):
    """A run or deployment requests unsupported financial semantics."""


@dataclass(frozen=True)
class AccountModel:
    model_id: str
    settlement_currency: str
    asset_classes: tuple[str, ...]
    requires_point_value: bool
    requires_margin_snapshot_live: bool
    supports_shorting: bool
    supports_leverage: bool
    exclusions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "settlement_currency": self.settlement_currency,
            "asset_classes": list(self.asset_classes),
            "requires_point_value": self.requires_point_value,
            "requires_margin_snapshot_live": self.requires_margin_snapshot_live,
            "supports_shorting": self.supports_shorting,
            "supports_leverage": self.supports_leverage,
            "exclusions": list(self.exclusions),
        }


@dataclass(frozen=True)
class AccountCapabilityRequest:
    """Complete financial semantics requested by one run or live boundary."""

    model_id: str
    asset_class: str
    instrument_metadata: Mapping[str, Mapping[str, Any]] | None = None
    required_symbols: tuple[str, ...] = ()
    declared_sides: tuple[str, ...] = ()
    requested_leverage: float = 1.0
    live: bool = False
    margin_snapshot: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class AccountCapabilityPolicy:
    """Validated account policy reused at economic mutation boundaries."""

    model: AccountModel
    allowed_symbols: frozenset[str]
    requested_leverage: float

    def require_position_change(
        self,
        *,
        symbol: str,
        current_quantity: float,
        proposed_quantity: float,
    ) -> None:
        normalized_symbol = str(symbol).strip()
        if not normalized_symbol or normalized_symbol not in self.allowed_symbols:
            raise AccountModelError(
                f"instrument '{symbol}' is outside the validated symbol set for "
                f"account_model '{self.model.model_id}'"
            )
        try:
            current = float(current_quantity)
            proposed = float(proposed_quantity)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AccountModelError("position quantities must be finite") from exc
        if not (math.isfinite(current) and math.isfinite(proposed)):
            raise AccountModelError("position quantities must be finite")

        is_same_side_reduction = (
            proposed == 0.0
            or current == proposed
            or (
                current * proposed > 0.0
                and abs(proposed) <= abs(current)
            )
        )
        if is_same_side_reduction:
            return
        if proposed < 0.0 and not self.model.supports_shorting:
            raise AccountModelError(
                f"account_model '{self.model.model_id}' does not support short exposure"
            )


_COMMON_EXCLUSIONS = (
    "multicurrency_cash_and_fx_conversion",
    "tax_lot_accounting",
    "universal_broker_liquidation_simulation",
)


ACCOUNT_MODELS: dict[str, AccountModel] = {
    "usd_cash_equities": AccountModel(
        "usd_cash_equities", "USD", ("equity",), False, False, True, False,
        _COMMON_EXCLUSIONS + ("margin_borrowing",),
    ),
    "usd_margin_equities": AccountModel(
        "usd_margin_equities", "USD", ("equity",), False, True, True, True,
        _COMMON_EXCLUSIONS + ("broker_specific_liquidation_parity",),
    ),
    "usd_futures_margin": AccountModel(
        "usd_futures_margin", "USD", ("futures",), True, True, True, True,
        _COMMON_EXCLUSIONS + ("contract_level_roll_fill_simulation",),
    ),
    "usdt_crypto_spot": AccountModel(
        "usdt_crypto_spot", "USDT", ("crypto_spot",), False, False, False, False,
        _COMMON_EXCLUSIONS + ("margin", "derivatives_funding"),
    ),
    "usdt_crypto_linear_perp": AccountModel(
        "usdt_crypto_linear_perp", "USDT", ("crypto_linear_perp",), True, True, True, True,
        _COMMON_EXCLUSIONS + ("cross_margin", "inverse_or_coin_margined_contracts"),
    ),
}


def get_account_model(model_id: str) -> AccountModel:
    try:
        return ACCOUNT_MODELS[str(model_id).strip()]
    except KeyError as exc:
        raise AccountModelError(f"Unsupported account_model '{model_id}'") from exc


def validate_account_model(
    model_id: str,
    *,
    asset_class: str,
    instrument_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    live: bool = False,
    margin_snapshot: Mapping[str, Any] | None = None,
    required_symbols: tuple[str, ...] | list[str] | None = None,
    declared_sides: tuple[str, ...] | list[str] | None = None,
    requested_leverage: float = 1.0,
) -> AccountModel:
    return resolve_account_capabilities(
        AccountCapabilityRequest(
            model_id=model_id,
            asset_class=asset_class,
            instrument_metadata=instrument_metadata,
            required_symbols=tuple(required_symbols or ()),
            declared_sides=tuple(declared_sides or ()),
            requested_leverage=requested_leverage,
            live=live,
            margin_snapshot=margin_snapshot,
        )
    ).model


def resolve_account_capabilities(
    request: AccountCapabilityRequest,
) -> AccountCapabilityPolicy:
    """Validate one complete request and return its reusable mutation policy."""
    model = get_account_model(request.model_id)
    normalized_asset = str(request.asset_class).strip().lower()
    if normalized_asset not in model.asset_classes:
        raise AccountModelError(
            f"account_model '{model.model_id}' does not support asset_class "
            f"'{request.asset_class}'"
        )
    if request.instrument_metadata is not None and not isinstance(
        request.instrument_metadata, Mapping
    ):
        raise AccountModelError("instrument metadata must be an object")
    metadata = dict(request.instrument_metadata or {})
    required = tuple(
        dict.fromkeys(str(symbol).strip() for symbol in request.required_symbols)
    )
    if any(not symbol for symbol in required):
        raise AccountModelError("required instrument symbols must be non-empty")
    missing_symbols = sorted(set(required) - set(metadata))
    if missing_symbols:
        raise AccountModelError(
            "account_model validation requires metadata for realized symbol(s): "
            + ", ".join(missing_symbols)
        )
    if required and not metadata:
        raise AccountModelError("account_model validation requires instrument metadata")
    for symbol, raw in metadata.items():
        if not isinstance(raw, Mapping):
            raise AccountModelError(f"instrument metadata for '{symbol}' must be an object")
        currency = str(
            raw.get("settlement_currency")
            or raw.get("price_currency")
            or raw.get("currency")
            or ""
        ).upper()
        if not currency:
            raise AccountModelError(f"instrument '{symbol}' has no settlement currency")
        if currency != model.settlement_currency:
            raise AccountModelError(
                f"instrument '{symbol}' settles in {currency}; account_model "
                f"'{model.model_id}' requires {model.settlement_currency}"
            )
        raw_value = raw.get("point_value", raw.get("multiplier"))
        if model.requires_point_value or raw_value is not None:
            try:
                point_value = float(raw_value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise AccountModelError(
                    f"instrument '{symbol}' requires a finite positive point value"
                ) from exc
            if not (point_value > 0.0 and point_value < float("inf")):
                raise AccountModelError(
                    f"instrument '{symbol}' requires a finite positive point value"
                )
    normalized_sides = tuple(
        dict.fromkeys(str(side).strip().lower() for side in request.declared_sides)
    )
    invalid_sides = sorted(set(normalized_sides) - {"long", "short"})
    if invalid_sides:
        raise AccountModelError(
            "declared position sides must be 'long' or 'short': "
            + ", ".join(invalid_sides)
        )
    if "short" in normalized_sides and not model.supports_shorting:
        raise AccountModelError(
            f"account_model '{model.model_id}' does not support short exposure"
        )
    try:
        leverage = float(request.requested_leverage)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AccountModelError("requested leverage must be finite and positive") from exc
    if not math.isfinite(leverage) or leverage <= 0.0:
        raise AccountModelError("requested leverage must be finite and positive")
    if leverage > 1.0 and not model.supports_leverage:
        raise AccountModelError(
            f"account_model '{model.model_id}' does not support leverage"
        )
    if request.live and model.requires_margin_snapshot_live:
        snapshot = dict(request.margin_snapshot or {})
        snapshot_identity = str(snapshot.get("identity") or "").strip()
        if not snapshot or not snapshot_identity or snapshot.get("available") is None:
            raise AccountModelError(
                f"live account_model '{model.model_id}' requires an identified broker margin snapshot"
            )
        try:
            available = float(snapshot["available"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise AccountModelError("margin snapshot available value must be finite") from exc
        if available < 0.0 or available == float("inf") or available != available:
            raise AccountModelError("margin snapshot available value must be finite and non-negative")
    return AccountCapabilityPolicy(
        model=model,
        allowed_symbols=frozenset(required or metadata),
        requested_leverage=leverage,
    )


def instrument_metadata_identity(
    instrument_metadata: Mapping[str, Mapping[str, Any]],
) -> str:
    """Return the strict identity bound into run manifests after validation."""
    try:
        payload = json.dumps(
            instrument_metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
    except (TypeError, ValueError) as exc:
        raise AccountModelError(f"instrument metadata is not canonicalizable: {exc}") from exc
    return sha256(payload.encode("utf-8")).hexdigest()


def account_model_registry() -> dict[str, Any]:
    return {
        "schema": ACCOUNT_MODEL_SCHEMA,
        "models": [ACCOUNT_MODELS[key].to_dict() for key in sorted(ACCOUNT_MODELS)],
    }
