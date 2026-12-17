import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.anyio
async def test_mcp_stdio_server_list_tools_and_call_tool(tmp_path):
    pytest.importorskip("mcp")
    import mcp
    from mcp import types
    from mcp.client.stdio import stdio_client, StdioServerParameters
    from photontest_mcp.server import _LIVE_CLIENT_INSTALLED

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "photontest_mcp.server", "--permissions", "read_only"],
        env={"PHOTONTEST_GUI_DATA_DIR": str(tmp_path)},
    )
    async with stdio_client(params) as (read, write):
        async with mcp.ClientSession(read, write) as session:
            session_info = await session.initialize()
            tools = await session.list_tools()
            assert any(t.name == "get_expression_reference" for t in tools.tools)
            # The live tools are listed only where PhotonLive Pro's live client is installed.
            assert any(t.name == "live_get_deployment" for t in tools.tools) is _LIVE_CLIENT_INSTALLED
            assert not any(t.name == "live_get_runtime_cohorts" for t in tools.tools)
            ref = await session.call_tool("get_expression_reference", {"mode": "compact"})
            assert isinstance(ref, types.CallToolResult)
            assert ref.isError is False
            answer = json.loads(ref.content[0].text)
            assert answer.get("success") is True
            assert "result" in answer
            assert session_info.instructions and "check_script" in session_info.instructions


@pytest.mark.anyio
async def test_photontest_mcp_subcommand_starts_the_same_stdio_server(tmp_path):
    """`photontest mcp` is the command MCP registry clients run (uvx photontest mcp, see server.json)."""
    pytest.importorskip("mcp")
    import mcp
    from mcp.client.stdio import stdio_client, StdioServerParameters
    import photontest

    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "import sys; from photontest.cli import main; sys.exit(main())", "mcp", "--profile", "rts"],
        env={"PHOTONTEST_GUI_DATA_DIR": str(tmp_path)},
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    async with stdio_client(params) as (read, write):
        async with mcp.ClientSession(read, write) as session:
            info = await session.initialize()
            assert info.serverInfo.version == photontest.__version__  # PhotonTest's version, not the MCP SDK's
            tools = await session.list_tools()
            assert any(t.name == "check_script" for t in tools.tools)


def test_missing_stdio_dependency_emits_one_protocol_error_and_never_starts_http():
    root = Path(__file__).resolve().parents[1]
    script = r'''
import builtins
from photontest_mcp import server
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "mcp" or name.startswith("mcp."):
        raise ImportError("simulated missing mcp")
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
raise SystemExit(0 if server.run_server(permissions="read_only") else 1)
'''
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )

    stdout_lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    payload = json.loads(stdout_lines[0])
    assert payload["jsonrpc"] == "2.0"
    assert payload["error"]["code"] == -32603
    assert "dependency" in completed.stderr.lower()
    assert "http" not in completed.stdout.lower()
    assert completed.returncode == 1
