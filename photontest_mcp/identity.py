"""Stable PhotonTest MCP service identity and client-side validation."""

from __future__ import annotations

from typing import Any, Mapping

from photontest import __version__


MCP_PRODUCT = "photontest-mcp"
MCP_PROTOCOL_MAJOR = 1


class MCPIdentityMismatch(RuntimeError):
    """The contacted service is not a compatible PhotonTest MCP endpoint."""


def capability_identity(*, transport: str) -> dict[str, Any]:
    """Return the stable identity fields included in ``get_capabilities``."""
    return {
        "product": MCP_PRODUCT,
        "package_version": __version__,
        "protocol_major": MCP_PROTOCOL_MAJOR,
        "transport": transport,
    }


def validate_capability_identity(capabilities: Mapping[str, Any]) -> None:
    """Reject missing, wrong, or protocol-incompatible MCP capabilities."""
    product = capabilities.get("product")
    if product != MCP_PRODUCT:
        observed = "missing" if product is None else repr(product)
        raise MCPIdentityMismatch(
            f"PhotonTest MCP identity mismatch: expected product {MCP_PRODUCT!r}, "
            f"received {observed}. Check the configured host and port."
        )

    protocol_major = capabilities.get("protocol_major")
    if protocol_major != MCP_PROTOCOL_MAJOR:
        observed = "missing" if protocol_major is None else repr(protocol_major)
        raise MCPIdentityMismatch(
            "PhotonTest MCP protocol mismatch: expected major "
            f"{MCP_PROTOCOL_MAJOR}, received {observed}."
        )
