from examples.strategy_library._audit import build_guardrail_notes
from examples.strategy_library._audit import classify_oos_guardrail
from examples.strategy_library._audit import classify_sample_guardrail
from examples.strategy_library._audit import count_result_trades
from examples.strategy_library._audit import decision_grade
from examples.strategy_library._audit import select_audit_base_result


def test_select_audit_base_result_prefers_portfolio_row():
    strategy_a = {"strategy_name": "A", "trades": [{}, {}], "final_equity": 101000.0}
    strategy_b = {"strategy_name": "B", "trades": [{}], "final_equity": 99000.0}
    portfolio = {"strategy_name": "PORTFOLIO", "trades": [], "final_equity": 111000.0}

    assert select_audit_base_result([strategy_a, strategy_b, portfolio], 2) is portfolio
    assert count_result_trades([strategy_a, strategy_b, portfolio]) == 3


def test_guardrails_flag_thin_and_negative_oos_results():
    sample_guardrail = classify_sample_guardrail(12)
    oos_guardrail = classify_oos_guardrail(4, -2.5)

    assert sample_guardrail == "thin"
    assert oos_guardrail == "negative"
    assert decision_grade(sample_guardrail, oos_guardrail) == "research_only"
    assert build_guardrail_notes(sample_guardrail, oos_guardrail) == "full-sample trades < 20; out-of-sample return <= 0"


def test_guardrails_accept_adequate_positive_oos_results():
    sample_guardrail = classify_sample_guardrail(42)
    oos_guardrail = classify_oos_guardrail(8, 4.2)

    assert sample_guardrail == "ok"
    assert oos_guardrail == "ok"
    assert decision_grade(sample_guardrail, oos_guardrail) == "candidate"
    assert build_guardrail_notes(sample_guardrail, oos_guardrail) == ""