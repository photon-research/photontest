"""Executable support contract for context-sensitive public DSL forms.

This complements the runtime-identifier field contract.  It covers forms whose
meaning depends on more than ordinary function arity: ``Extern``, ``Combined``,
and stateful helpers that only have a bounded scalar exit evaluator.
"""
from __future__ import annotations

from typing import Iterable

from dataclasses import dataclass
import re

from photontest.dsl_field_contract import REALTEST_RUNTIME_NAMES, REALTEST_STATISTIC_SERIES_NAMES
from photontest.expr_ast import BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, String, UnaryOp, Variable, walk
from photontest.expr_parser import ExpressionSyntaxError, parse_expression


@dataclass(frozen=True, slots=True)
class DSLSpecialFormIssue:
    code: str
    form: str
    message: str


DEPENDENCY_EXTERN_FIELDS = frozenset(
    {"entry_setup", "setup_score", "setup_skip", "quantity_expr"}
)
STRATEGY_GATE_EXTERN_FIELDS = frozenset({"entry_setup"})
COMBINED_AGGREGATE_FIELDS = frozenset({"setup_skip", "quantity_expr", "max_setups", "entry_setup", "exit_rule"})
SCALAR_STATEFUL_HELPER_FIELDS = frozenset({"exit_rule", "exit_limit", "exit_stop"})
SCALAR_STATEFUL_HELPERS = frozenset(
    {"top", "whentrue", "sumsince", "untiltrue", "peak", "peakbars", "trough", "troughbars"}
)
_PORTFOLIO_AGGREGATES = frozenset({"positionsum", "ordersum", "setupsum"})


def _is_group_ref(node: Expr) -> bool:
    return isinstance(node, Variable) and str(node.name).startswith("@")


def _is_shares_zero_gate(node: Expr) -> bool:
    if not isinstance(node, Compare) or node.op != "==":
        return False
    pairs = ((node.left, node.right), (node.right, node.left))
    return any(
        isinstance(left, Variable)
        and str(left.name).lower() == "shares"
        and isinstance(right, Number)
        and float(right.value) == 0.0
        for left, right in pairs
    )


def _contains_portfolio_aggregate(node: Expr) -> bool:
    return any(
        isinstance(child, FuncCall)
        and str(child.name).lower() in _PORTFOLIO_AGGREGATES
        for child in walk(node)
    )


def _stateful_args_are_matrix_names(name: str, args: tuple[Expr, ...]) -> bool:
    if name in {"top", "peak", "peakbars", "trough", "troughbars", "untiltrue"}:
        return bool(args) and isinstance(args[0], Variable)
    if name in {"whentrue", "sumsince"}:
        return len(args) >= 2 and isinstance(args[0], Variable) and isinstance(args[1], Variable)
    return True


@dataclass(frozen=True, slots=True)
class ExternForm:
    kind: str
    timeframe: str | None = None
    error: str | None = None


def parse_special_form_expression(expr: str) -> Expr:
    try:
        return parse_expression(expr)
    except ExpressionSyntaxError:
        # The importer normalizes RealTest's single equality before compilation.
        return parse_expression(re.sub(r"(?<![<>=!])=(?!=)", "==", expr))


def _without_timeframe_externs(node: Expr) -> Expr:
    """Model bind_contexts lifting timeframe producers before symbol preparation."""
    if (isinstance(node, FuncCall) and node.name.lower() == "extern" and len(node.args) == 2
            and isinstance(node.args[0], UnaryOp) and node.args[0].op == "~"):
        return Variable("__extern_clock")
    if isinstance(node, (FuncCall, CrossAgg)):
        return type(node)(node.name if isinstance(node, FuncCall) else node.func,
                          tuple(_without_timeframe_externs(arg) for arg in node.args))
    if isinstance(node, (BinOp, Compare)):
        return type(node)(node.op, _without_timeframe_externs(node.left), _without_timeframe_externs(node.right))
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, _without_timeframe_externs(node.operand))
    if isinstance(node, Offset):
        return Offset(_without_timeframe_externs(node.expr), _without_timeframe_externs(node.n))
    return node


def classify_extern(node: FuncCall, *, source_timeframe: str | None = None) -> ExternForm:
    """Recognize Extern selectors using the runtime grammar and clock rules.

    Recognition is shared by research auditing and Desk's broader live surface;
    field-specific executable support remains with each caller's contract.
    """
    if len(node.args) == 1 and isinstance(node.args[0], Variable) and not _is_group_ref(node.args[0]):
        return ExternForm("dependency")
    if len(node.args) != 2:
        return ExternForm("unsupported", error="Extern() requires a dependency name or a selector and expression")
    selector, body = node.args
    if isinstance(selector, UnaryOp) and selector.op == "~":
        if not isinstance(selector.operand, Variable):
            return ExternForm("timeframe", error="timeframe Extern requires a named timeframe")
        # These are the same helpers used by expression_preparation.ensure_clock.
        from photontest.engine.strategy_clock import _normalize_timeframe_code, _validate_timeframe_step
        try:
            target = _normalize_timeframe_code(selector.operand.name, field_name="Data/Extern BarSize")
            if source_timeframe is not None:
                source = _normalize_timeframe_code(source_timeframe, field_name="source timeframe")
                _validate_timeframe_step(source, target, source_name="source", target_name="Data/Extern clock")
        except ValueError as exc:
            return ExternForm("timeframe", error=str(exc))
        return ExternForm("timeframe", timeframe=target)
    if _is_group_ref(selector):
        if _is_shares_zero_gate(body):
            return ExternForm("strategy_gate")
        runtime_names = {name.lower() for name in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES}
        variables = [child for child in walk(body) if isinstance(child, Variable)]
        if variables and all(child.name.lower() in runtime_names for child in variables):
            return ExternForm("strategy_statistics")
        return ExternForm("strategy_state")
    if isinstance(selector, (Variable, String)):
        from photontest.engine.expression_preparation import _symbol_from_node, _validate_inner
        try:
            _symbol_from_node(selector)
            inner = _without_timeframe_externs(body)
            if any(isinstance(child, FuncCall) and child.name.lower() == "extern" for child in walk(inner)):
                return ExternForm("unsupported", error="Nested symbol Extern() is unsupported")
            _validate_inner(inner)
        except ValueError as exc:
            return ExternForm("library_symbol", error=str(exc))
        return ExternForm("library_symbol")
    return ExternForm("unsupported", error="Unsupported Extern() selector")


def special_form_issues(
    expr: str | Expr, field_name: str | None, *, source_timeframe: str | None = None,
    prepared_externs: bool = False, strat_data_names: Iterable[str] = (),
) -> list[DSLSpecialFormIssue]:
    """Check scalar forms, or authored forms that run preparation will lower.

    ``strat_data_names`` are the run's StratData stored names: ``Extern(@Strategy, x)``
    reading only those (and strategy statistics) is executable StratData state.
    """
    stored = {str(name).lower() for name in strat_data_names}
    readable = stored | {name.lower() for name in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES}
    ast = parse_special_form_expression(expr) if isinstance(expr, str) else expr
    field = str(field_name or "").strip().lower()
    issues: list[DSLSpecialFormIssue] = []

    for node in walk(ast):
        if not isinstance(node, FuncCall):
            continue
        name = str(node.name).lower()
        if name == "extern":
            form = classify_extern(node, source_timeframe=source_timeframe)
            if form.error is None and (
                form.kind in {"timeframe", "strategy_statistics"}
                or (form.kind == "library_symbol" and prepared_externs)
                or (form.kind == "dependency" and field in DEPENDENCY_EXTERN_FIELDS)
                or (form.kind == "strategy_gate" and field in STRATEGY_GATE_EXTERN_FIELDS)
                or (form.kind == "strategy_state" and stored and all(
                    child.name.lower() in readable for child in walk(node.args[1]) if isinstance(child, Variable)))
                # Combined(aggregates) as the compiler binds it: Extern(@combined, ...) in the Combined fields
                or (form.kind == "strategy_state" and field in COMBINED_AGGREGATE_FIELDS
                    and str(getattr(node.args[0], "name", "")).lower() == "@combined"
                    and _contains_portfolio_aggregate(node.args[1]))
            ):
                continue
            issues.append(
                DSLSpecialFormIssue(
                    "extern_not_executable",
                    "Extern",
                    form.error or (
                        f"Extern() has no executable Photon semantics in {field or 'this context'}; "
                        "supported forms are timeframe selectors, dependency markers in entry fields, "
                        "the entry_setup flat-strategy gate and bounded strategy statistics"
                    ),
                )
            )
        elif name == "combined":
            if (
                len(node.args) == 1
                and field in COMBINED_AGGREGATE_FIELDS
                and _contains_portfolio_aggregate(node.args[0])
            ):
                continue
            issues.append(
                DSLSpecialFormIssue(
                    "combined_not_executable",
                    "Combined",
                    f"Combined() selected-strategy state is not executable in {field or 'this context'}; "
                    "it is only retained around supported portfolio aggregate guards",
                )
            )
        elif name in SCALAR_STATEFUL_HELPERS:
            if field not in SCALAR_STATEFUL_HELPER_FIELDS:
                from photontest.expr_eval import rust_core_only_message
                issues.append(
                    DSLSpecialFormIssue(
                        "stateful_helper_wrong_field",
                        str(node.name),
                        # W18: the Rust core runs WhenTrue and SumSince in every static formula
                        rust_core_only_message(name)
                        or f"{node.name}() is executable only in exit_rule, exit_limit, and exit_stop",
                    )
                )
            elif not _stateful_args_are_matrix_names(name, tuple(node.args)):
                issues.append(
                    DSLSpecialFormIssue(
                        "stateful_helper_argument_shape",
                        str(node.name),
                        f"{node.name}() currently requires matrix-backed variable arguments; inline condition/value expressions are unsupported",
                    )
                )
    return issues


def assert_special_form_contract(expr: str | Expr, field_name: str | None) -> None:
    issues = special_form_issues(expr, field_name)
    if issues:
        raise ValueError("; ".join(issue.message for issue in issues))


def get_special_form_reference() -> dict[str, object]:
    return {
        "extern_dependency_fields": sorted(DEPENDENCY_EXTERN_FIELDS),
        "extern_strategy_gate_fields": sorted(STRATEGY_GATE_EXTERN_FIELDS),
        "combined_aggregate_fields": sorted(COMBINED_AGGREGATE_FIELDS),
        "scalar_stateful_helper_fields": sorted(SCALAR_STATEFUL_HELPER_FIELDS),
        "scalar_stateful_helpers": sorted(SCALAR_STATEFUL_HELPERS),
    }


__all__ = [
    "DSLSpecialFormIssue",
    "classify_extern",
    "parse_special_form_expression",
    "assert_special_form_contract",
    "get_special_form_reference",
    "special_form_issues",
]
