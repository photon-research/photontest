"""Blind, portable request and return contracts for a native Windows RealTest run.

The request carries identities and a comparison contract, never script source or a
PhotonTest answer. The return manifest inventories native artifacts and verifies their
hashes; comparison remains a separate Linux-side operation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any, Mapping


REQUEST_SCHEMA_VERSION = "photontest.realtest-windows-request.v1"
RETURN_SCHEMA_VERSION = "photontest.realtest-windows-return.v1"

RIGHTS_CLASSES = {
    "owner_authored",
    "licensed_private",
    "redistributable_public",
    "rights_unresolved",
}
COMPARISON_MODES = {"independent_input", "oracle_aligned_diagnostic"}
INPUT_KINDS = {"data", "settings", "other"}
INSTALL_PROFILES = {"wheel", "source_checkout"}
RUN_MODES = {"test", "scan", "orders", "optimize"}
RETURN_STATUSES = {"complete", "partial", "failed"}
REQUESTED_OUTPUTS = {
    "parse_batchlog",
    "run_batchlog",
    "errorlog_delta",
    "trades",
    "stats",
    "testlist",
    "history",
    "positions",
    "scan",
    "environment",
    "manual_steps",
}
TOLERANCE_KINDS = {"exact", "absolute", "relative"}
TOLERANCE_UNITS = {
    "account_currency",
    "price",
    "quantity",
    "ratio",
    "percent",
    "bars",
}

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$")
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_KEYS = {
    "expected",
    "expected_trades",
    "expected_results",
    "photontest_output",
    "photontest_results",
    "comparison_output",
    "source",
    "source_text",
    "script_path",
    "rts_source",
    "rts_content",
}


class RealTestWindowsPacketError(ValueError):
    """The request or return packet violates the blind-oracle contract."""


def _object(value: Any, name: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RealTestWindowsPacketError(f"{name} must be an object")
    result = dict(value)
    unknown = set(result) - keys
    missing = keys - set(result)
    if unknown:
        raise RealTestWindowsPacketError(
            f"{name} has unknown fields: {sorted(unknown)}"
        )
    if missing:
        raise RealTestWindowsPacketError(f"{name} is missing fields: {sorted(missing)}")
    return result


def _safe_id(value: Any, name: str) -> str:
    text = str(value)
    if not _SAFE_ID.fullmatch(text):
        raise RealTestWindowsPacketError(f"{name} must be a short portable identifier")
    return text


def _digest(value: Any, name: str, pattern: re.Pattern[str]) -> str:
    text = str(value).lower()
    if not pattern.fullmatch(text):
        raise RealTestWindowsPacketError(f"{name} is not a valid lowercase digest")
    return text


def _choice(value: Any, name: str, choices: set[str]) -> str:
    text = str(value)
    if text not in choices:
        raise RealTestWindowsPacketError(f"{name} must be one of {sorted(choices)}")
    return text


def _reject_forbidden_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in _FORBIDDEN_KEYS:
                raise RealTestWindowsPacketError(
                    f"request contains forbidden answer/source field {key!r}"
                )
            _reject_forbidden_keys(item)
    elif isinstance(value, list):
        for item in value:
            _reject_forbidden_keys(item)


def validate_request_packet(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a blind Windows request packet."""
    _reject_forbidden_keys(payload)
    root = _object(
        payload,
        "request",
        {
            "schema_version",
            "request_id",
            "photon",
            "realtest_script",
            "inputs",
            "comparison",
            "requested_outputs",
        },
    )
    if root["schema_version"] != REQUEST_SCHEMA_VERSION:
        raise RealTestWindowsPacketError("unsupported request schema_version")
    request_id = _safe_id(root["request_id"], "request_id")

    photon = _object(
        root["photon"],
        "photon",
        {"commit_sha", "python_version", "os_profile", "install_profile"},
    )
    photon_out = {
        "commit_sha": _digest(photon["commit_sha"], "commit_sha", _SHA40),
        "python_version": _safe_version(photon["python_version"], "python_version"),
        "os_profile": _choice(photon["os_profile"], "os_profile", {"windows"}),
        "install_profile": _choice(
            photon["install_profile"], "install_profile", INSTALL_PROFILES
        ),
    }

    script = _object(
        root["realtest_script"],
        "realtest_script",
        {"sha256", "rights_class"},
    )
    script_out = {
        "sha256": _digest(script["sha256"], "realtest_script.sha256", _SHA256),
        "rights_class": _choice(script["rights_class"], "rights_class", RIGHTS_CLASSES),
    }

    if not isinstance(root["inputs"], list) or not root["inputs"]:
        raise RealTestWindowsPacketError("inputs must be a non-empty list")
    inputs: list[dict[str, str]] = []
    labels: set[str] = set()
    for index, raw in enumerate(root["inputs"]):
        item = _object(raw, f"inputs[{index}]", {"label", "kind", "sha256"})
        label = _safe_id(item["label"], f"inputs[{index}].label")
        if label in labels:
            raise RealTestWindowsPacketError(f"duplicate input label {label!r}")
        labels.add(label)
        inputs.append(
            {
                "label": label,
                "kind": _choice(item["kind"], "input kind", INPUT_KINDS),
                "sha256": _digest(item["sha256"], "input sha256", _SHA256),
            }
        )
    kinds = {item["kind"] for item in inputs}
    for required_kind in ("data", "settings"):
        if required_kind not in kinds:
            raise RealTestWindowsPacketError(
                f"request requires at least one {required_kind} input hash"
            )

    comparison = _object(
        root["comparison"],
        "comparison",
        {"mode", "input_transformations", "fields"},
    )
    transformations = comparison["input_transformations"]
    if not isinstance(transformations, list) or not transformations:
        raise RealTestWindowsPacketError(
            "comparison.input_transformations must explicitly contain 'none' or named transformations"
        )
    transformation_out = [
        _safe_id(value, "input transformation") for value in transformations
    ]
    if "none" in transformation_out and len(transformation_out) != 1:
        raise RealTestWindowsPacketError(
            "'none' cannot be combined with transformations"
        )

    raw_fields = comparison["fields"]
    if not isinstance(raw_fields, list) or not raw_fields:
        raise RealTestWindowsPacketError(
            "comparison requires at least one frozen field"
        )
    fields: list[dict[str, Any]] = []
    field_names: set[str] = set()
    for index, raw in enumerate(raw_fields):
        field = _object(raw, f"comparison.fields[{index}]", {"name", "tolerance"})
        name = _safe_id(field["name"], "comparison field name")
        if name in field_names:
            raise RealTestWindowsPacketError(f"duplicate comparison field {name!r}")
        field_names.add(name)
        tolerance_raw = field["tolerance"]
        if not isinstance(tolerance_raw, Mapping):
            raise RealTestWindowsPacketError("comparison tolerance must be an object")
        kind = _choice(tolerance_raw.get("kind"), "tolerance kind", TOLERANCE_KINDS)
        if kind == "exact":
            tolerance = _object(tolerance_raw, "exact tolerance", {"kind"})
            tolerance_out: dict[str, Any] = {"kind": tolerance["kind"]}
        else:
            tolerance = _object(
                tolerance_raw, f"{kind} tolerance", {"kind", "value", "unit"}
            )
            try:
                numeric = float(tolerance["value"])
            except (TypeError, ValueError) as exc:
                raise RealTestWindowsPacketError(
                    "tolerance value must be numeric"
                ) from exc
            if not math.isfinite(numeric) or numeric < 0:
                raise RealTestWindowsPacketError(
                    "tolerance value must be finite and non-negative"
                )
            tolerance_out = {
                "kind": kind,
                "value": numeric,
                "unit": _choice(tolerance["unit"], "tolerance unit", TOLERANCE_UNITS),
            }
        fields.append({"name": name, "tolerance": tolerance_out})

    raw_outputs = root["requested_outputs"]
    if not isinstance(raw_outputs, list) or not raw_outputs:
        raise RealTestWindowsPacketError("requested_outputs must be a non-empty list")
    outputs = [
        _choice(value, "requested output", REQUESTED_OUTPUTS) for value in raw_outputs
    ]
    if len(set(outputs)) != len(outputs):
        raise RealTestWindowsPacketError("requested_outputs must be unique")

    return {
        "schema_version": REQUEST_SCHEMA_VERSION,
        "request_id": request_id,
        "photon": photon_out,
        "realtest_script": script_out,
        "inputs": inputs,
        "comparison": {
            "mode": _choice(comparison["mode"], "comparison mode", COMPARISON_MODES),
            "input_transformations": transformation_out,
            "fields": fields,
        },
        "requested_outputs": outputs,
    }


def _safe_version(value: Any, name: str) -> str:
    text = str(value)
    if not _VERSION.fullmatch(text):
        raise RealTestWindowsPacketError(f"{name} must be a short version token")
    return text


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def request_sha256(payload: Mapping[str, Any]) -> str:
    normalized = validate_request_packet(payload)
    return hashlib.sha256(_canonical_bytes(normalized)).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def write_request_packet(
    path: str | Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    normalized = validate_request_packet(payload)
    target = Path(path).resolve()
    _write_json(target, normalized)
    return {
        "path": str(target),
        "request_id": normalized["request_id"],
        "sha256": request_sha256(normalized),
        "schema_version": REQUEST_SCHEMA_VERSION,
    }


def load_request_packet(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RealTestWindowsPacketError(
            f"unable to read request packet: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise RealTestWindowsPacketError("request packet must be a JSON object")
    return validate_request_packet(payload)


def _relative_artifact(root: Path, relative: Any) -> tuple[str, Path]:
    text = str(relative).replace("\\", "/")
    pure = PurePosixPath(text)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise RealTestWindowsPacketError(
            "artifact path must be relative to bundle root"
        )
    resolved = (root / Path(*pure.parts)).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise RealTestWindowsPacketError("artifact escapes bundle root") from exc
    if not resolved.is_file():
        raise RealTestWindowsPacketError(f"artifact is missing: {text}")
    return pure.as_posix(), resolved


def build_return_manifest(
    request: Mapping[str, Any],
    *,
    bundle_root: str | Path,
    realtest_version: str,
    run_mode: str,
    status: str,
    outputs: Mapping[str, str | Path],
    manual_steps_recorded: bool,
) -> dict[str, Any]:
    normalized_request = validate_request_packet(request)
    root = Path(bundle_root).resolve()
    requested = set(normalized_request["requested_outputs"])
    unknown = set(outputs) - requested
    if unknown:
        raise RealTestWindowsPacketError(
            f"return contains outputs not requested: {sorted(unknown)}"
        )
    normalized_status = _choice(status, "return status", RETURN_STATUSES)
    if normalized_status == "complete" and set(outputs) != requested:
        missing = sorted(requested - set(outputs))
        raise RealTestWindowsPacketError(
            f"complete return is missing requested outputs: {missing}"
        )
    if normalized_status == "complete" and not manual_steps_recorded:
        raise RealTestWindowsPacketError(
            "complete return requires recorded manual steps"
        )
    records: list[dict[str, Any]] = []
    for name in normalized_request["requested_outputs"]:
        if name not in outputs:
            continue
        relative, resolved = _relative_artifact(root, outputs[name])
        records.append(
            {
                "name": name,
                "relative_path": relative,
                "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
                "byte_size": resolved.stat().st_size,
            }
        )
    return {
        "schema_version": RETURN_SCHEMA_VERSION,
        "request_id": normalized_request["request_id"],
        "request_sha256": request_sha256(normalized_request),
        "realtest_version": _safe_version(realtest_version, "realtest_version"),
        "run_mode": _choice(run_mode, "run_mode", RUN_MODES),
        "status": normalized_status,
        "manual_steps_recorded": bool(manual_steps_recorded),
        "outputs": records,
        "missing_requested_outputs": sorted(requested - set(outputs)),
    }


def verify_return_manifest(
    manifest: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    bundle_root: str | Path,
) -> dict[str, Any]:
    normalized_request = validate_request_packet(request)
    root = _object(
        manifest,
        "return manifest",
        {
            "schema_version",
            "request_id",
            "request_sha256",
            "realtest_version",
            "run_mode",
            "status",
            "manual_steps_recorded",
            "outputs",
            "missing_requested_outputs",
        },
    )
    if root["schema_version"] != RETURN_SCHEMA_VERSION:
        raise RealTestWindowsPacketError("unsupported return schema_version")
    if root["request_id"] != normalized_request["request_id"]:
        raise RealTestWindowsPacketError("return request_id does not match request")
    if root["request_sha256"] != request_sha256(normalized_request):
        raise RealTestWindowsPacketError("return request hash does not match request")
    _safe_version(root["realtest_version"], "realtest_version")
    _choice(root["run_mode"], "run_mode", RUN_MODES)
    status = _choice(root["status"], "return status", RETURN_STATUSES)
    if not isinstance(root["manual_steps_recorded"], bool):
        raise RealTestWindowsPacketError("manual_steps_recorded must be boolean")
    if not isinstance(root["outputs"], list):
        raise RealTestWindowsPacketError("return outputs must be a list")
    requested = set(normalized_request["requested_outputs"])
    seen: set[str] = set()
    bundle = Path(bundle_root).resolve()
    for index, raw in enumerate(root["outputs"]):
        record = _object(
            raw,
            f"outputs[{index}]",
            {"name", "relative_path", "sha256", "byte_size"},
        )
        name = _choice(record["name"], "output name", requested)
        if name in seen:
            raise RealTestWindowsPacketError(f"duplicate output {name!r}")
        seen.add(name)
        _, path = _relative_artifact(bundle, record["relative_path"])
        digest = _digest(record["sha256"], "output sha256", _SHA256)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RealTestWindowsPacketError(f"output hash mismatch: {name}")
        if record["byte_size"] != path.stat().st_size:
            raise RealTestWindowsPacketError(f"output byte_size mismatch: {name}")
    missing = sorted(requested - seen)
    if root["missing_requested_outputs"] != missing:
        raise RealTestWindowsPacketError("missing_requested_outputs is inconsistent")
    if status == "complete" and missing:
        raise RealTestWindowsPacketError("complete return is missing requested outputs")
    if status == "complete" and not root["manual_steps_recorded"]:
        raise RealTestWindowsPacketError(
            "complete return requires recorded manual steps"
        )
    return {
        "verified": True,
        "request_id": normalized_request["request_id"],
        "status": status,
        "output_count": len(seen),
        "missing_requested_outputs": missing,
    }


def write_return_manifest(
    path: str | Path,
    manifest: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    bundle_root: str | Path,
) -> dict[str, Any]:
    """Verify the explicit native artifact inventory, then write it atomically."""
    verification = verify_return_manifest(manifest, request, bundle_root=bundle_root)
    target = Path(path).resolve()
    _write_json(target, dict(manifest))
    return {"path": str(target), **verification}


__all__ = [
    "REQUEST_SCHEMA_VERSION",
    "RETURN_SCHEMA_VERSION",
    "RealTestWindowsPacketError",
    "build_return_manifest",
    "load_request_packet",
    "request_sha256",
    "validate_request_packet",
    "verify_return_manifest",
    "write_request_packet",
    "write_return_manifest",
]
