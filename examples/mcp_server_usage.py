#!/usr/bin/env python3
"""Example of calling the PhotonTest MCP server.

This shows how external applications (like Claude Desktop or other
MCP-compatible agents) can interact with PhotonTest.

To run the server:
    photontest-mcp --http --port 8766

Set PHOTONTEST_MCP_TOKEN to the same value in the protected environments of
both the server and client processes, then run this example. Do not store the
token in source control.
"""
import json
import urllib.error
import os

from photontest_mcp.http_client import PhotonTestMCPHTTPClient

MCP_SERVER_URL = "http://localhost:8766"

CLIENT = PhotonTestMCPHTTPClient(
    MCP_SERVER_URL,
    token=os.environ.get("PHOTONTEST_MCP_TOKEN"),
)

def call_tool(name: str, arguments: dict = None) -> dict:
    """Call an MCP tool after verifying the local service identity."""
    return CLIENT.call_tool(name, arguments)

def list_tools() -> list:
    """List tools after verifying the local service identity."""
    return CLIENT.list_tools()

def main():
    print("=== PhotonTest MCP Server Client ===\n")
    
    # List available tools
    print("Available tools:")
    try:
        tools = list_tools()
        for tool in tools:
            print(f"  - {tool['name']}: {tool['description'][:60]}...")
        print()
    except (urllib.error.URLError, ConnectionError):
        print("ERROR: Cannot connect to MCP server.")
        print("Start it with: photontest-mcp --http --port 8766")
        raise SystemExit(1)
    
    # Example: List datasets
    print("Calling list_datasets...")
    result = call_tool("list_datasets", {"pattern": "*.csv"})
    if result.get("success"):
        datasets = result.get("result", [])
        print(f"  Found {len(datasets)} datasets")
        for ds in datasets[:3]:
            print(f"    - {ds['name']}: {ds['size_mb']:.1f} MB")
    else:
        print(f"  Error: {result.get('error')}")
    print()
    
    # Example: List portfolios
    print("Calling list_portfolios...")
    result = call_tool("list_portfolios")
    if result.get("success"):
        portfolios = result.get("result", [])
        print(f"  Found {len(portfolios)} portfolios")
        for p in portfolios:
            print(f"    - {p['name']}")
    print()
    
    # Example: Validate a portfolio
    print("Calling validate_portfolio...")
    portfolio_json = json.dumps({
        "name": "TestFromMCP",
        "strategies": [{
            "name": "TestStrategy",
            "entry_setup": "C > ma_20",
            "exit_rule": "C < ma_10",
            "max_positions": 5,
            "indicators": ["ma"]
        }]
    })
    result = call_tool("validate_portfolio", {"portfolio_json": portfolio_json})
    if result.get("success"):
        validation = result.get("result", {})
        print(f"  Valid: {validation.get('valid')}")
        print(f"  Errors: {validation.get('errors', [])}")
    print()
    
    # Example: Run a backtest
    print("Calling run_backtest (this may take a moment)...")
    result = call_tool("run_backtest", {
        "portfolio_name": "MomentumDemo",
        "data_source": "demo_etf",
        "start_date": "2024-01-01",
        "end_date": "2024-03-01",
    })
    if result.get("success"):
        bt_result = result.get("result", {})
        print(f"  Status: {bt_result.get('status')}")
        if bt_result.get("key_metrics"):
            print(f"  Metrics: {bt_result['key_metrics']}")
    else:
        print(f"  Error: {result.get('error')}")

if __name__ == "__main__":
    main()
