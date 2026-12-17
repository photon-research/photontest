"""P2.13 — HTTP MCP server must fail-CLOSED on missing auth for write tools.

The HTTP JSON-RPC fallback (`run_server_http`) exposes the same tool surface as
the stdio server. Serving a write-capable tier over a network listener without
an auth token is fail-open and must be refused.

Invariant (fail-CLOSED): whenever HTTP is enabled and `PHOTONTEST_MCP_TOKEN`
is unset, `run_server_http` MUST NOT bind a network listener — it raises before any socket
is created. Read-only permissions (no live order tools) may serve without a token.
"""
from __future__ import annotations

from http.client import HTTPConnection
from http.server import HTTPServer as RealHTTPServer
import threading

import pytest

from photontest_mcp import server as mcp_server


def _fail_if_bound(*args, **kwargs):  # pragma: no cover - guard
    raise AssertionError("HTTPServer must not be constructed when auth is missing")


def test_http_refuses_to_bind_without_token_for_write_safe(monkeypatch):
    """write_safe enables live order tools => no token => refuse to start the listener."""
    monkeypatch.delenv("PHOTONTEST_MCP_TOKEN", raising=False)
    # If the listener is ever constructed, the test must fail loudly.
    monkeypatch.setattr(mcp_server, "HTTPServer", _fail_if_bound, raising=False)
    with pytest.raises(RuntimeError) as exc:
        mcp_server.run_server_http(permissions="write_safe")
    assert "PHOTONTEST_MCP_TOKEN" in str(exc.value)


def test_http_refuses_to_bind_without_token_for_destructive(monkeypatch):
    """destructive likewise exposes live order tools and must require a token."""
    monkeypatch.delenv("PHOTONTEST_MCP_TOKEN", raising=False)
    monkeypatch.setattr(mcp_server, "HTTPServer", _fail_if_bound, raising=False)
    with pytest.raises(RuntimeError):
        mcp_server.run_server_http(permissions="destructive")


def test_http_refuses_blank_token_for_write_safe(monkeypatch):
    """A whitespace-only token is treated as no token (fail-CLOSED)."""
    monkeypatch.setenv("PHOTONTEST_MCP_TOKEN", "   ")
    monkeypatch.setattr(mcp_server, "HTTPServer", _fail_if_bound, raising=False)
    with pytest.raises(RuntimeError):
        mcp_server.run_server_http(permissions="write_safe")


def test_read_only_refuses_to_serve_without_token(monkeypatch):
    """Loopback and read-only are capability limits, not authentication."""
    monkeypatch.delenv("PHOTONTEST_MCP_TOKEN", raising=False)
    monkeypatch.setattr(mcp_server, "HTTPServer", _fail_if_bound, raising=False)
    with pytest.raises(RuntimeError, match="requires authentication"):
        mcp_server.run_server_http(permissions="read_only")


def test_non_loopback_read_only_requires_token(monkeypatch):
    monkeypatch.delenv("PHOTONTEST_MCP_TOKEN", raising=False)
    monkeypatch.setattr(mcp_server, "HTTPServer", _fail_if_bound, raising=False)

    with pytest.raises(RuntimeError, match="requires authentication"):
        mcp_server.run_server_http(host="0.0.0.0", permissions="read_only")


def test_non_loopback_read_only_with_token_is_explicitly_allowed(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_MCP_TOKEN", "explicit-token")
    monkeypatch.setattr(mcp_server, "create_server", lambda **_kwargs: object())
    started = {}

    class _FakeHTTPD:
        def __init__(self, addr, handler):
            started["addr"] = addr

        def serve_forever(self):
            started["served"] = True

    monkeypatch.setattr(mcp_server, "HTTPServer", _FakeHTTPD, raising=False)
    mcp_server.run_server_http(host="0.0.0.0", permissions="read_only")

    assert started == {"addr": ("0.0.0.0", 8766), "served": True}


def test_write_safe_with_token_starts_listener(monkeypatch):
    """With a valid token, write_safe is allowed to bind and serve."""
    monkeypatch.setenv("PHOTONTEST_MCP_TOKEN", "s3cret")
    monkeypatch.setattr(mcp_server, "create_server", lambda **_kwargs: object())

    started = {}

    class _FakeHTTPD:
        def __init__(self, addr, handler):
            started["addr"] = addr

        def serve_forever(self):
            started["served"] = True

    monkeypatch.setattr(mcp_server, "HTTPServer", _FakeHTTPD, raising=False)
    mcp_server.run_server_http(permissions="write_safe")
    assert started.get("served") is True


def test_real_socket_requires_good_credentials_host_origin_and_content_type(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_MCP_TOKEN", "s3cret")
    monkeypatch.setenv("PHOTONTEST_MCP_ALLOWED_ORIGINS", "http://127.0.0.1:3201")

    class _ToolServer:
        def get_tool_definitions(self):
            return []

    monkeypatch.setattr(mcp_server, "create_server", lambda **_kwargs: _ToolServer())
    observed = []

    class _SocketProbe:
        server_address = ("127.0.0.1", 8765)

        def __init__(self, _addr, handler):
            self.handler = handler

        def serve_forever(self):
            real = RealHTTPServer(("127.0.0.1", 0), self.handler)
            port = real.server_address[1]
            cases = [
                ({}, 401),
                ({"Authorization": "Bearer wrong"}, 401),
                ({"Authorization": "Bearer s3cret", "Host": "evil.invalid"}, 401),
                (
                    {
                        "Authorization": "Bearer s3cret",
                        "Host": "127.0.0.1:8765",
                        "Origin": "http://evil.invalid",
                    },
                    401,
                ),
                (
                    {
                        "Authorization": "Bearer s3cret",
                        "Host": "127.0.0.1:8765",
                        "Content-Type": "text/plain",
                    },
                    415,
                ),
                (
                    {
                        "Authorization": "Bearer s3cret",
                        "Host": "127.0.0.1:8765",
                        "Origin": "http://127.0.0.1:3201",
                        "Content-Type": "application/json",
                    },
                    200,
                ),
            ]
            try:
                for headers, expected in cases:
                    thread = threading.Thread(target=real.handle_request)
                    thread.start()
                    conn = HTTPConnection("127.0.0.1", port, timeout=2)
                    conn.request("POST", "/", body='{"method":"tools/list"}', headers=headers)
                    response = conn.getresponse()
                    response.read()
                    observed.append((response.status, expected))
                    conn.close()
                    thread.join(timeout=2)
            finally:
                real.server_close()

    monkeypatch.setattr(mcp_server, "HTTPServer", _SocketProbe)
    mcp_server.run_server_http(permissions="read_only")

    assert observed == [(expected, expected) for _, expected in observed]
