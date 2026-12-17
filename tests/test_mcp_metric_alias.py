from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
def test_mcp_uses_canonical_metric_alias_source():
    # Behavioral: the resolver MCP actually uses must be the single canonical app_services object.
    import photontest_mcp.server as server
    from photontest.app_services.domain.settings import resolve_metric_key as canon
    assert server.resolve_metric_key is canon, "MCP must use the canonical app_services resolver"
    # And MCP must not re-declare its own alias map (ARCHITECTURE_AUDIT INC-2):
    src = (REPO / "photontest_mcp" / "server.py").read_text()
    assert "METRIC_ALIASES = {" not in src, "MCP must not redeclare the metric-alias map"
