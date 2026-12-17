"""Small authenticated client for PhotonTest's local MCP HTTP transport."""

from __future__ import annotations

import json
from typing import Any
import urllib.error
import urllib.request

from photontest_mcp.identity import MCPIdentityMismatch, validate_capability_identity


class PhotonTestMCPHTTPClient:
    """Call the local MCP HTTP fallback after verifying service identity."""

    def __init__(self, url: str, *, token: str | None = None, timeout: float = 10):
        self.url = url
        self.token = (token or "").strip() or None
        self.timeout = timeout
        self._identity_verified = False

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def verify_identity(self) -> dict[str, Any]:
        """Verify this endpoint before any ordinary tool or discovery request."""
        try:
            response = self._post(
                {
                    "method": "tools/call",
                    "params": {"name": "get_capabilities", "arguments": {}},
                }
            )
        except (urllib.error.HTTPError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise MCPIdentityMismatch(
                "PhotonTest MCP identity mismatch: the endpoint did not speak the "
                "PhotonTest MCP HTTP protocol. Check the configured host and port."
            ) from exc
        if not response.get("success") or not isinstance(response.get("result"), dict):
            raise MCPIdentityMismatch(
                "PhotonTest MCP identity mismatch: get_capabilities did not return "
                "a successful capability document."
            )
        capabilities = response["result"]
        validate_capability_identity(capabilities)
        self._identity_verified = True
        return capabilities

    def _ensure_identity(self) -> None:
        if not self._identity_verified:
            self.verify_identity()

    def list_tools(self) -> list[dict[str, Any]]:
        self._ensure_identity()
        response = self._post({"method": "tools/list"})
        return response.get("tools", [])

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if name == "get_capabilities":
            capabilities = self.verify_identity()
            return {"success": True, "result": capabilities}
        self._ensure_identity()
        return self._post(
            {
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
