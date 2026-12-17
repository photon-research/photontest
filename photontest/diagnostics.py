"""Stable, redacted diagnostics shared by local product surfaces."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass


DIAGNOSTIC_SCHEMA_VERSION = "photontest.diagnostic.v1"
_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_/])(?:[A-Za-z]:\\|/)(?:[^\s:'\"]+[\\/])+[^\s:'\"]+"
)
_SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (?P<prefix>
        (?:\\?["']?)?
        (?:
            api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|
            password|authorization|cookie|
            account(?:[_-]?(?:id|ref))?|broker[_-]?ref
        )
        (?:\\?["']?)?\s*(?::|=)\s*
    )
    (?P<quote>\\?["']?)
    (?:(?:bearer|basic)\s+)?
    [^,\s;&}\]"']+
    """
)
_COOKIE_HEADER_RE = re.compile(r"(?im)(\bcookie\s*:\s*)[^\r\n]+")
_BEARER_RE = re.compile(
    r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"
)


def _inside(path: str, roots: tuple[str, ...]) -> bool:
    from pathlib import Path

    try:
        candidate = Path(path).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(candidate.is_relative_to(Path(root).expanduser().resolve()) for root in roots)


def redact_diagnostic_text(
    value: object, *, limit: int = 2_000, keep_roots: tuple[str, ...] = ()
) -> str:
    """Redact secrets and local paths; paths inside ``keep_roots`` stay readable."""
    text = str(value or "")
    text = _COOKIE_HEADER_RE.sub(lambda match: f"{match.group(1)}[redacted]", text)
    text = _SENSITIVE_ASSIGNMENT_RE.sub(
        lambda match: f"{match.group('prefix')}{match.group('quote')}[redacted]",
        text,
    )
    text = _BEARER_RE.sub("[redacted-authorization]", text)
    text = _LOCAL_PATH_RE.sub(
        lambda match: match.group(0) if keep_roots and _inside(match.group(0), keep_roots) else "[local-path]",
        text,
    )
    if len(text) > limit:
        return text[:limit] + "..."
    return text


@dataclass(frozen=True)
class DiagnosticEnvelope:
    code: str
    explanation: str
    surface: str
    field: str | None
    cohort: str | None
    state_changed: bool | None
    retryable: bool
    remedy: str
    correlation_id: str
    run_id: str | None = None
    deployment_id: str | None = None
    schema_version: str = DIAGNOSTIC_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_diagnostic(
    *,
    code: str,
    explanation: object,
    surface: str,
    field: str | None = None,
    cohort: str | None = None,
    state_changed: bool | None = False,
    retryable: bool = False,
    remedy: object = "Review the diagnostic and retry only after correcting its cause.",
    correlation_id: str | None = None,
    run_id: str | None = None,
    deployment_id: str | None = None,
    keep_roots: tuple[str, ...] = (),
) -> dict[str, object]:
    normalized_code = str(code or "").strip()
    normalized_surface = str(surface or "").strip()
    if not normalized_code or not normalized_surface:
        raise ValueError("diagnostic code and surface must be non-empty")
    correlation = str(correlation_id or uuid.uuid4().hex).strip()
    if not correlation:
        raise ValueError("diagnostic correlation_id must be non-empty")
    return DiagnosticEnvelope(
        code=normalized_code,
        explanation=redact_diagnostic_text(explanation, keep_roots=keep_roots),
        surface=normalized_surface,
        field=str(field).strip() if field else None,
        cohort=str(cohort).strip() if cohort else None,
        state_changed=None if state_changed is None else bool(state_changed),
        retryable=bool(retryable),
        remedy=redact_diagnostic_text(remedy, keep_roots=keep_roots),
        correlation_id=correlation,
        run_id=str(run_id).strip() if run_id else None,
        deployment_id=str(deployment_id).strip() if deployment_id else None,
    ).to_dict()


__all__ = [
    "DIAGNOSTIC_SCHEMA_VERSION",
    "DiagnosticEnvelope",
    "build_diagnostic",
    "redact_diagnostic_text",
]
