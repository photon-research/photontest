from photontest_agent import AgentSession
from photontest.app_services.services.expression_validator import get_expression_reference


def test_expression_reference_has_expected_keys_and_core_items():
    ref = get_expression_reference(include_patterns=True, mode="full")
    assert "functions" in ref
    assert "aggregate_functions" in ref
    assert "indicator_bases" in ref
    assert "position_identifiers" in ref
    assert "calendar_identifiers" in ref
    assert "ta_namespace" in ref
    assert "notes" in ref
    assert "MA" in ref["functions"]
    assert "RSI" in ref["functions"]
    assert "HHV" in ref["functions"]
    assert "#rank" in ref["aggregate_functions"]
    assert "ma_volume" in ref["indicator_bases"]
    assert "volume_ratio" in ref["indicator_bases"]
    assert "bars_held" in ref["position_identifiers"]
    assert "fill_price" in ref["position_identifiers"]
    assert ref["ta_namespace"]["support_status"] == "First-class public support"


def test_expression_reference_compact_is_smaller():
    full = get_expression_reference(mode="full")
    compact = get_expression_reference(mode="compact")
    assert "indicators" in full
    assert "column_aliases" in full
    assert "indicators" not in compact
    assert "column_aliases" not in compact


def test_expression_reference_exposes_ta_policy_contract():
    ref = get_expression_reference(mode="full")
    policies = ref["ta_namespace"]["policies"]
    assert "equivalence" in policies
    assert "timeframe_normalization" in policies
    assert "extern_legality" in policies
    assert "No exact numerical identity is promised" in policies["equivalence"]
    assert any(
        "not guaranteed to be numerically identical to RSI(14)" in note
        for note in ref["notes"]
    )


def test_agent_session_exposes_expression_reference():
    s = AgentSession()
    ref = s.get_expression_reference()
    assert "functions" in ref
    assert "MA" in ref["functions"]


