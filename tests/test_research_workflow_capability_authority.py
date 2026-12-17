import ast
from pathlib import Path

from photontest_mcp.server import TOOL_DEFINITIONS


ROOT = Path(__file__).resolve().parents[1]


def _tool(name: str) -> dict:
    return next(tool for tool in TOOL_DEFINITIONS if tool["name"] == name)


def _literal_field_values(class_name: str, field_name: str) -> set[str]:
    source = ROOT / "photondesk/backend/photondesk/models.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    class_node = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    field = next(
        node for node in class_node.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == field_name
    )
    assert isinstance(field.annotation, ast.Subscript)
    values = field.annotation.slice.elts
    return {node.value for node in values if isinstance(node, ast.Constant)}


def test_public_mcp_methods_remain_bounded_while_desk_exposes_adaptive_methods():
    expected_mcp = {"grid", "random"}
    for name in ("run_optimize", "run_walk_forward_optimize"):
        assert set(_tool(name)["parameters"]["properties"]["method"]["enum"]) == expected_mcp

    expected_desk = {"grid", "random", "genetic", "bayesian"}
    assert _literal_field_values("OptimizeSpec", "method") == expected_desk
    assert _literal_field_values("WalkForwardOptimizeRequest", "method") == expected_desk


def test_mcp_result_ids_are_not_described_as_durable():
    optimize_gate = _tool("run_optimize")["parameters"]["properties"]["overfit_gate"]["description"].lower()
    gate = _tool("run_overfitting_gate")
    combined = " ".join(
        [gate["description"]]
        + [value.get("description", "") for value in gate["parameters"]["properties"].values()]
    ).lower()
    assert "volatile" in optimize_gate and "honest-n" in optimize_gate
    assert "volatile" in combined and "restart" in combined
    assert "durable optimization_id" not in optimize_gate


def test_fixed_parameter_oos_and_true_wfo_labels_stay_distinct():
    analysis = (ROOT / "photondesk/frontend/src/components/results/AnalysisTab.tsx").read_text(encoding="utf-8")
    assert 'options={["fixed", "reoptimize"] as WalkForwardMode[]}' in analysis
    assert '"Fixed parameters (rolling OOS)"' in analysis
    assert '"Re-optimize each window (WFO)"' in analysis
    assert "A true walk-forward re-fits the parameters on each in-sample window" in analysis
    rolling = _tool("run_rolling_oos_test")["description"].lower()
    true_wfo = _tool("run_walk_forward_optimize")["description"].lower()
    assert "does not re-optimize" in rolling
    assert "true walk-forward optimization" in true_wfo
    assert "fixed parameters" in true_wfo
