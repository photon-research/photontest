"""Same-origin, loopback-only capability protection for the installed app."""

from __future__ import annotations

import hmac
from http.cookies import SimpleCookie
from typing import Iterable

from fastapi import WebSocket, WebSocketException, status
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from photontest.local_security import LocalCapabilityPolicy


COOKIE_NAME = "photondesk_capability"


def _cookie_capability(headers: Headers) -> str | None:
    cookie = SimpleCookie()
    cookie.load(headers.get("cookie", ""))
    morsel = cookie.get(COOKIE_NAME)
    return morsel.value if morsel else None


def _has_capability(headers: Headers, expected: str) -> bool:
    supplied = headers.get("x-photondesk-capability") or _cookie_capability(headers)
    return bool(supplied) and hmac.compare_digest(supplied, expected)


class LocalCapabilityMiddleware:
    """Protect API and WebSocket scopes without introducing user accounts."""

    def __init__(
        self,
        app,
        *,
        capability: str,
        allowed_hosts: Iterable[str],
        allowed_origins: Iterable[str],
    ) -> None:
        self.app = app
        self.policy = LocalCapabilityPolicy(
            capability=capability,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        is_websocket = scope["type"] == "websocket"
        is_mutation = scope["type"] == "http" and scope.get("method") not in {
            "GET",
            "HEAD",
            "OPTIONS",
        }
        protected = is_websocket or scope.get("path", "").startswith(
            "/api/"
        )
        supplied = headers.get("x-photondesk-capability") or _cookie_capability(headers)
        if protected:
            allowed = self.policy.allows(
                supplied_capability=supplied,
                host=headers.get("host"),
                origin=origin,
                require_origin=is_websocket or is_mutation,
            )
        else:
            allowed = self.policy.allows_request_metadata(
                host=headers.get("host"),
                # The private start page is a file, so its request has the origin "null". Its code is the proof.
                origin=None if scope.get("path") == "/start" else origin,
                require_origin=is_mutation and scope.get("path") != "/start",
            )
        if allowed:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send(
                {
                    "type": "websocket.close",
                    "code": status.WS_1008_POLICY_VIOLATION,
                    "reason": "invalid host, origin, or launch capability",
                }
            )
        else:
            response = JSONResponse({"detail": "forbidden local application request"}, 403)
            await response(scope, receive, send)


async def require_ws_capability(websocket: WebSocket, capability: str) -> None:
    """Small reusable guard for independently constructed WebSocket apps/tests."""
    headers = websocket.headers
    if not _has_capability(headers, capability):
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION)


__all__ = [
    "COOKIE_NAME",
    "LocalCapabilityMiddleware",
    "LocalCapabilityPolicy",
    "require_ws_capability",
]
