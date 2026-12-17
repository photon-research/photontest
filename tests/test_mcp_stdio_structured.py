import json

import pytest


def test_mcp_stdio_result_is_one_compact_json_text_block():
    pytest.importorskip("mcp")
    from mcp import types
    from photontest_mcp.server import PhotonTestMCPServer, build_mcp_call_tool_result, build_mcp_tools

    server = PhotonTestMCPServer()
    tools = build_mcp_tools(server.get_tool_definitions())
    assert all(isinstance(t, types.Tool) and t.outputSchema is None for t in tools)

    resp = server.handle_tool_call("list_datasets", {"pattern": "*"})
    res = build_mcp_call_tool_result(resp)
    assert isinstance(res, types.CallToolResult)
    # The answer is sent once, as compact JSON text; no second structured copy.
    assert res.structuredContent is None
    [block] = res.content
    assert block.text == json.dumps(resp, separators=(",", ":"), default=str)
