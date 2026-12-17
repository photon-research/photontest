"""Small shared policy for local HTTP capabilities and filesystem roots."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class LocalCapabilityPolicy:
    """Authenticate one local service and constrain browser request metadata."""

    capability: str
    allowed_hosts: frozenset[str]
    allowed_origins: frozenset[str]

    def __init__(
        self,
        *,
        capability: str,
        allowed_hosts: Iterable[str],
        allowed_origins: Iterable[str] = (),
    ) -> None:
        capability = capability.strip()
        hosts = frozenset(item.strip() for item in allowed_hosts if item.strip())
        origins = frozenset(item.strip() for item in allowed_origins if item.strip())
        if not capability:
            raise ValueError("a non-empty local capability is required")
        if not hosts:
            raise ValueError("at least one allowed Host is required")
        object.__setattr__(self, "capability", capability)
        object.__setattr__(self, "allowed_hosts", hosts)
        object.__setattr__(self, "allowed_origins", origins)

    def allows(
        self,
        *,
        supplied_capability: str | None,
        host: str | None,
        origin: str | None,
        require_origin: bool = False,
    ) -> bool:
        if not supplied_capability or not hmac.compare_digest(
            supplied_capability, self.capability
        ):
            return False
        return self.allows_request_metadata(
            host=host,
            origin=origin,
            require_origin=require_origin,
        )

    def allows_request_metadata(
        self,
        *,
        host: str | None,
        origin: str | None,
        require_origin: bool = False,
    ) -> bool:
        if host not in self.allowed_hosts:
            return False
        if require_origin and origin is None:
            return False
        return origin is None or origin in self.allowed_origins


def resolve_within_roots(path: str | Path, roots: Iterable[str | Path]) -> Path:
    """Resolve ``path`` and refuse traversal or symlink escape from configured roots."""

    resolved = Path(path).expanduser().resolve()
    resolved_roots = tuple(Path(root).expanduser().resolve() for root in roots)
    if not resolved_roots or not any(
        resolved == root or root in resolved.parents for root in resolved_roots
    ):
        raise ValueError(f"Path is outside configured roots: {path}")
    return resolved


__all__ = ["LocalCapabilityPolicy", "resolve_within_roots"]
