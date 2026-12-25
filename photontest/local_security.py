"""Small shared policy for local HTTP capabilities and filesystem roots."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import ipaddress
import logging
from pathlib import Path
import socket
from typing import Iterable
from urllib.parse import urlsplit

import platformdirs

_warned_addresses: set[str] = set()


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


def is_this_computer(host: str | None) -> bool:
    """``localhost`` or a loopback address, by its text alone (no other name counts)."""
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return host == "localhost"
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def check_token_route(url: str, token: str) -> bool:
    """The one rule before a call with an access token goes to ``url``; returns whether it may use a proxy.

    This computer: never through a proxy. Plain http to a public address is refused, as everybody on the way
    could read the token. On a private network (home, office, Tailscale) it goes on, with one warning per
    address and start. A name counts as private when one of its addresses is: a home computer often has a
    public IPv6 address as well."""
    parts = urlsplit(url)
    if is_this_computer(parts.hostname):
        return False
    if not token or parts.scheme != "http":
        return True
    try:
        addresses = [ipaddress.ip_address(row[4][0]) for row in socket.getaddrinfo(parts.hostname, None)]
    except OSError:
        return True  # the call itself reports a name nobody knows
    if all(address.is_global for address in addresses):
        raise ValueError(f"access token not sent: http://{parts.hostname} is a public address and plain http is "
                         "readable on the way; use https or an SSH tunnel to 127.0.0.1")
    if parts.hostname not in _warned_addresses:
        _warned_addresses.add(parts.hostname)
        logging.getLogger(__name__).warning(
            "the access token goes to %s over plain http: readable on that private network; https avoids it",
            parts.hostname)
    return True


def live_settings_path() -> Path:
    return Path(platformdirs.user_config_dir("photontest", appauthor=False)) / "live.env"


def live_settings() -> dict[str, str]:
    """What ``photontest-live setup`` saved: ``NAME='value'`` lines. They stand in for variables that are not set, never
    for a set one. No file, or a home folder a service may not read: nothing saved."""
    try:
        lines = live_settings_path().read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    pairs = (line.partition("=") for line in lines if "=" in line and not line.startswith("#"))
    return {name.strip(): value.strip().strip("'\"") for name, _, value in pairs}


def resolve_within_roots(path: str | Path, roots: Iterable[str | Path]) -> Path:
    """Resolve ``path`` and refuse traversal or symlink escape from configured roots."""

    resolved = Path(path).expanduser().resolve()
    resolved_roots = tuple(Path(root).expanduser().resolve() for root in roots)
    if not resolved_roots or not any(
        resolved == root or root in resolved.parents for root in resolved_roots
    ):
        raise ValueError(f"Path is outside configured roots: {path}. Allowed folders: "
                         f"{', '.join(map(str, resolved_roots)) or 'none'}")
    return resolved


__all__ = ["LocalCapabilityPolicy", "check_token_route", "is_this_computer", "live_settings", "live_settings_path",
           "resolve_within_roots"]
