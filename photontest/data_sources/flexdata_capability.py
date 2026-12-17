"""Explicit optional-capability probe for the sibling FlexData package."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import import_module, metadata, util
import inspect
import json
from pathlib import Path
import sys


class FlexDataCapabilityError(RuntimeError):
    pass


@dataclass(frozen=True)
class FlexDataCapability:
    available: bool
    compatible: bool
    installation_mode: str
    distribution_version: str | None
    supports_offline_read: bool
    supports_realtime_control: bool
    supports_contract_identity: bool
    diagnostic_code: str
    guidance: str

    def portable_dict(self) -> dict:
        payload = asdict(self)
        payload["capability_state"] = {
            "installed": self.installation_mode != "unavailable",
            "licensed": "not_reported",
            "configured": bool(self.available and self.supports_offline_read),
            "usable": bool(self.available and self.compatible),
        }
        return payload


def probe_flexdata_capability() -> FlexDataCapability:
    loaded_module = sys.modules.get("photondata")
    try:
        spec = util.find_spec("photondata")
    except (ImportError, ValueError):
        spec = getattr(loaded_module, "__spec__", None)
    if spec is None and loaded_module is not None:
        supports_contract_identity = _supports_contract_identity(loaded_module)
        return FlexDataCapability(
            available=True,
            compatible=callable(getattr(loaded_module, "get", None)),
            installation_mode="installed_distribution",
            distribution_version=None,
            supports_offline_read=True,
            supports_realtime_control=True,
            supports_contract_identity=supports_contract_identity,
            diagnostic_code=(
                "ready"
                if callable(getattr(loaded_module, "get", None))
                else "incompatible_surface"
            ),
            guidance=_guidance(supports_contract_identity),
        )
    if spec is None:
        return FlexDataCapability(
            available=False,
            compatible=False,
            installation_mode="unavailable",
            distribution_version=None,
            supports_offline_read=False,
            supports_realtime_control=False,
            supports_contract_identity=False,
            diagnostic_code="not_installed",
            guidance=(
                "Use a CSV, Parquet, or Yahoo Finance data source. "
                "If you have access to PhotonData, install it using its distribution instructions."
            ),
        )
    try:
        version = metadata.version("photondata")
    except metadata.PackageNotFoundError:
        version = None
    origin = Path(spec.origin).resolve() if getattr(spec, "origin", None) else None
    mode = "installed_distribution"
    try:
        direct_url = metadata.distribution("photondata").read_text("direct_url.json")
        direct_url_payload = json.loads(direct_url) if direct_url else {}
        if direct_url_payload.get("dir_info", {}).get("editable") is True:
            mode = "workspace_editable"
    except (metadata.PackageNotFoundError, json.JSONDecodeError, OSError, TypeError):
        # Older editable installs may not carry PEP 610 metadata. Only classify
        # direct source paths outside virtual environments as workspace edits.
        if origin is not None and not any(part in {".venv", "site-packages"} for part in origin.parts):
            mode = "workspace_editable"
    module = loaded_module
    if module is None:
        try:
            module = import_module("photondata")
        except Exception:
            return FlexDataCapability(
                available=False,
                compatible=False,
                installation_mode="broken_installation",
                distribution_version=version,
                supports_offline_read=False,
                supports_realtime_control=False,
                supports_contract_identity=False,
                diagnostic_code="import_failed",
                guidance=(
                    "The installed FlexData provider could not be imported. Reinstall the "
                    "supported distribution or remove the malformed provider."
                ),
            )
    compatible = callable(getattr(module, "get", None))
    supports_offline_read, supports_realtime_control = _supports_read_controls(module)
    supports_contract_identity = _supports_contract_identity(module)
    return FlexDataCapability(
        available=True,
        compatible=compatible and supports_offline_read and supports_realtime_control,
        installation_mode=mode,
        distribution_version=version,
        supports_offline_read=supports_offline_read,
        supports_realtime_control=supports_realtime_control,
        supports_contract_identity=supports_contract_identity,
        diagnostic_code=(
            "ready"
            if compatible and supports_offline_read and supports_realtime_control
            else "incompatible_surface"
        ),
        guidance=(
            _guidance(supports_contract_identity)
            if compatible and supports_offline_read and supports_realtime_control
            else "The installed FlexData get() surface must support sync and realtime controls; upgrade the supported distribution."
        ),
    )


def _supports_read_controls(module: object | None) -> tuple[bool, bool]:
    getter = getattr(module, "get", None)
    if not callable(getter):
        return False, False
    try:
        parameters = inspect.signature(getter).parameters
    except (TypeError, ValueError):
        return False, False
    supports_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    return (
        "sync" in parameters or supports_kwargs,
        "realtime" in parameters or supports_kwargs,
    )


def _supports_contract_identity(module: object | None) -> bool:
    getter = getattr(module, "get", None)
    if not callable(getter):
        return False
    try:
        parameters = inspect.signature(getter).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "include_contract"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _guidance(supports_contract_identity: bool) -> str:
    base = "Use sync=False and realtime=False for deterministic reads."
    if supports_contract_identity:
        return base
    return (
        base
        + " The installed FlexData get() surface does not expose include_contract; "
        "upgrade FlexData before requesting futures contract identity."
    )


def require_flexdata_capability() -> FlexDataCapability:
    capability = probe_flexdata_capability()
    if not capability.available or not capability.compatible:
        raise FlexDataCapabilityError(
            f"FlexData capability unavailable. {capability.guidance}"
        )
    return capability


def require_flexdata_contract_identity() -> FlexDataCapability:
    capability = require_flexdata_capability()
    if not capability.supports_contract_identity:
        raise FlexDataCapabilityError(
            "FlexData futures contract identity unavailable. " + capability.guidance
        )
    return capability
