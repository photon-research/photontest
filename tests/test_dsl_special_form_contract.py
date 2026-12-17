from __future__ import annotations

from pathlib import Path

import pytest

from photontest.app_services.services.expression_validator import validate_expression
from photontest.dsl_special_forms import special_form_issues
from photontest.engine.compiler import compile_expression
from photontest.rt_audit import audit_rts_file


def test_cross_symbol_extern_audit_accepts_the_prepared_runtime_surface(tmp_path: Path) -> None:
    expression = "Extern(SPY, C) > 100"
    validation = validate_expression(expression, field_name="entry_setup")
    # Run preparation broadcasts the foreign series before scalar compilation.
    assert validation.valid

    path = tmp_path / "extern.rts"
    path.write_text(
        "Strategy: Demo\n    Side: Long\n"
        f"    EntrySetup: {expression}\n    ExitRule: False\n",
        encoding="utf-8",
    )
    report = audit_rts_file(path)
    assert not any(
        finding.compatibility_class == "unsupported"
        and finding.construct == "Extern"
        for finding in report.findings
    )
    # A raw scalar compile still requires that preparation step.
    with pytest.raises(ValueError, match="Extern"):
        compile_expression(expression, runtime_vars=set(), matrices={}, field_name="entry_setup")


def test_combined_selected_strategy_state_is_never_compiled_as_identity() -> None:
    issues = special_form_issues("Combined(S.M2M)", "exit_rule")
    assert [issue.code for issue in issues] == ["combined_not_executable"]
    with pytest.raises(ValueError, match=r"Combined\(\).*not executable"):
        compile_expression(
            "Combined(S.M2M)",
            runtime_vars={"StrategyM2M"},
            matrices={},
            field_name="exit_rule",
        )


def test_combined_portfolio_aggregate_guard_remains_supported() -> None:
    expression = "Combined(PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))"
    assert special_form_issues(expression, "setup_skip") == []


def test_stateful_helpers_are_limited_to_real_scalar_exit_shapes() -> None:
    wrong_field = special_form_issues("Top(C, 2, 20)", "entry_setup")
    assert any("only in exit_rule" in issue.message for issue in wrong_field)

    inline_condition = special_form_issues(
        "WhenTrue(C > MA(C, 20), C, 50)", "exit_rule"
    )
    assert any(
        "matrix-backed variable arguments" in issue.message
        for issue in inline_condition
    )

    assert special_form_issues("Top(C, 2, 20)", "exit_rule") == []


def test_flat_strategy_gate_remains_the_only_two_argument_strategy_extern() -> None:
    assert special_form_issues(
        "Extern(@Leader, Shares == 0)", "entry_setup"
    ) == []
    assert special_form_issues(
        "Extern(@Leader, S.M2M)", "entry_setup"
    )[0].code == "extern_not_executable"
