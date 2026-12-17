from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping

SELECTOR_CONTRACT_VERSION = "selector_contract_v1"
SELECTOR_INTERNAL_PREFIX = "__selector__"
SELECTOR_INTERNAL_PORTFOLIO_KEY = "_normalized_selectors"
SELECTOR_INTERNAL_STRATEGY_KEY = "_selector_contract"
SELECTOR_EXPRESSION_KEYS = ("universe", "eligible", "score")
SUPPORTED_SELECTOR_PARTIAL_INPUT_POLICIES = frozenset(
    {
        "exclude_symbol_with_artifact",
        "fail_closed_run",
    }
)
SELECTOR_PUBLIC_KEYS = frozenset(
    {
        "freeze_time",
        "universe",
        "eligible",
        "score",
        "top_n",
        "partial_input_policy",
    }
)

_SCOPE_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")
_FREEZE_TIME_RE = re.compile(r"^(?P<hour>\d{2}):(?P<minute>\d{2})$")


class SelectorContractError(ValueError):
    def __init__(self, path: str, message: str) -> None:
        super().__init__(message)
        self.path = path
        self.message = message


@dataclass(frozen=True)
class NormalizedSelectorSpec:
    scope_id: str
    scope_kind: str
    freeze_time: str
    score: str
    top_n: int
    universe: str = "is_in_universe"
    eligible: str | None = None
    partial_input_policy: str = "exclude_symbol_with_artifact"
    selector_ref: str | None = None
    contract_version: str = SELECTOR_CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitize_scope_token(raw: str) -> str:
    token = _SCOPE_SANITIZE_RE.sub("_", str(raw).strip().lower()).strip("_")
    return token or "selector"


def build_shared_selector_scope_id(selector_name: str) -> str:
    return f"shared::{_sanitize_scope_token(selector_name)}"


def build_strategy_selector_scope_id(strategy_name: str, strategy_index: int) -> str:
    return f"strategy::{_sanitize_scope_token(strategy_name)}__{int(strategy_index)}"


def _normalize_freeze_time(raw: Any, *, path: str) -> str:
    value = str(raw or "").strip()
    match = _FREEZE_TIME_RE.match(value)
    if match is None:
        raise SelectorContractError(path, "freeze_time must be a HH:MM string")
    hour = int(match.group("hour"))
    minute = int(match.group("minute"))
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise SelectorContractError(path, "freeze_time must be a valid HH:MM time")
    return value


def _normalize_required_expr(raw: Any, *, path: str, field_name: str) -> str:
    value = str(raw or "").strip()
    if not value:
        raise SelectorContractError(path, f"{field_name} requires a non-empty expression")
    return value


def _normalize_top_n(raw: Any, *, path: str) -> int:
    try:
        top_n = int(raw)
    except Exception as exc:
        raise SelectorContractError(path, "top_n must be a positive integer") from exc
    if top_n < 1:
        raise SelectorContractError(path, "top_n must be >= 1")
    return top_n


def _normalize_optional_expr(raw: Any) -> str | None:
    value = str(raw or "").strip()
    return value or None


def _normalize_partial_input_policy(raw: Any) -> str:
    value = str(raw or "exclude_symbol_with_artifact").strip().lower()
    if value not in SUPPORTED_SELECTOR_PARTIAL_INPUT_POLICIES:
        supported = ", ".join(sorted(SUPPORTED_SELECTOR_PARTIAL_INPUT_POLICIES))
        raise SelectorContractError(
            "",
            f"partial_input_policy must be one of: {supported}",
        )
    return value


def normalize_selector_spec(
    raw: Mapping[str, Any],
    *,
    scope_id: str,
    scope_kind: str,
    path: str,
    selector_ref: str | None = None,
) -> NormalizedSelectorSpec:
    policy_path = f"{path}.partial_input_policy"
    try:
        partial_input_policy = _normalize_partial_input_policy(raw.get("partial_input_policy"))
    except SelectorContractError as exc:
        raise SelectorContractError(policy_path, exc.message) from exc

    universe = str(raw.get("universe") or "is_in_universe").strip() or "is_in_universe"
    return NormalizedSelectorSpec(
        scope_id=scope_id,
        scope_kind=scope_kind,
        freeze_time=_normalize_freeze_time(raw.get("freeze_time"), path=f"{path}.freeze_time"),
        universe=universe,
        eligible=_normalize_optional_expr(raw.get("eligible")),
        score=_normalize_required_expr(raw.get("score"), path=f"{path}.score", field_name="score"),
        top_n=_normalize_top_n(raw.get("top_n"), path=f"{path}.top_n"),
        partial_input_policy=partial_input_policy,
        selector_ref=selector_ref,
    )


def selector_public_dict(spec: NormalizedSelectorSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "freeze_time": spec.freeze_time,
        "universe": spec.universe,
        "score": spec.score,
        "top_n": spec.top_n,
        "partial_input_policy": spec.partial_input_policy,
    }
    if spec.eligible:
        out["eligible"] = spec.eligible
    return out
