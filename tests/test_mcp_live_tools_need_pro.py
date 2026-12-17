"""The MCP server's live tools exist only with PhotonLive Pro's live client installed."""

from photontest_mcp import server as mcp


def _names(server):
    return {tool["name"] for tool in server.get_tool_definitions()}


def test_free_copy_hides_and_refuses_the_live_tools(monkeypatch):
    monkeypatch.setattr(mcp, "_LIVE_CLIENT_INSTALLED", False)
    server = mcp.PhotonTestMCPServer(permissions="destructive", live_mutations_enabled=True)

    assert not {name for name in _names(server) if name.startswith("live_")}
    assert "run_quickstart" in _names(server)
    response = server.handle_tool_call("live_list_deployments", {})
    assert response["success"] is False
    assert "PhotonLive Pro is not installed" in str(response)
    capabilities = server.handle_tool_call("get_capabilities", {})["result"]
    assert capabilities["live_mutations_enabled"] is False


def test_with_the_live_client_the_live_tools_are_listed(monkeypatch):
    monkeypatch.setattr(mcp, "_LIVE_CLIENT_INSTALLED", True)
    server = mcp.PhotonTestMCPServer(permissions="destructive", live_mutations_enabled=True)

    assert {"live_daemon_health", "live_list_deployments", "live_enable_deployment"} <= _names(server)
    assert server.handle_tool_call("get_capabilities", {})["result"]["live_mutations_enabled"] is True
