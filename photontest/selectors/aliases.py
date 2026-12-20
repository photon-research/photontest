"""Selector alias binding and provenance helpers.

High-level summary:
- Public selector aliases are rewritten to reserved internal matrices per scope.
- Binding is intentionally scope-local so selector state cannot bleed across
    unrelated strategies or shared selector definitions.

Gotchas:
- Alias injection must stay demand-driven per scope; adding new public aliases
    cannot force every snapshot to materialize every selector output family.
- Carry aliases may exist before carry projection is implemented, so missing
    carry outputs should only error when a strategy actually requests them.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import re
from typing import Any, Mapping, Sequence

import numpy as np

from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, rewrite_target_events, target_event_formulas
from photontest.expr_ast import BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, String, UnaryOp, Variable, ast_to_string, walk
from photontest.expr_parser import parse_expression
from photontest.selectors.artifacts import SelectorSnapshotResult
from photontest.selectors.contracts import SELECTOR_INTERNAL_PREFIX

SELECTOR_FROZEN_ALIAS_TO_OUTPUT_KEY: dict[str, str] = {
    "EligibleToday": "eligible_today",
    "SelectionScore": "selection_score",
    "SelectionRank": "selection_rank",
    "SelectedToday": "selected_today",
}
SELECTOR_CARRY_ALIAS_TO_OUTPUT_KEY: dict[str, str] = {
    "EligiblePrevSession": "eligible_prev_session",
    "SelectionScorePrevSession": "selection_score_prev_session",
    "SelectionRankPrevSession": "selection_rank_prev_session",
    "SelectedPrevSession": "selected_prev_session",
}
SELECTOR_PUBLIC_ALIAS_TO_OUTPUT_KEY: dict[str, str] = {
    **SELECTOR_FROZEN_ALIAS_TO_OUTPUT_KEY,
    **SELECTOR_CARRY_ALIAS_TO_OUTPUT_KEY,
}
SELECTOR_PUBLIC_ALIAS_NAMES: tuple[str, ...] = tuple(SELECTOR_PUBLIC_ALIAS_TO_OUTPUT_KEY)
SELECTOR_CARRY_OUTPUT_KEYS: frozenset[str] = frozenset(SELECTOR_CARRY_ALIAS_TO_OUTPUT_KEY.values())
SELECTOR_SELECTED_SYMBOL_DAY_ALIAS_NAMES: tuple[str, ...] = ("SelectedToday", "SelectedPrevSession")

_SELECTOR_ALIAS_BY_LOWER = {
    alias.lower(): alias
    for alias in SELECTOR_PUBLIC_ALIAS_NAMES
}
_SELECTOR_INTERNAL_PREFIX_LOWER = SELECTOR_INTERNAL_PREFIX.lower()
_SELECTOR_SCOPE_TOKEN_RE = re.compile(r"[^a-z0-9_]+")
_SELECTOR_SELECTED_SYMBOL_DAY_GATE_FIELDS: tuple[str, ...] = (
    "entry_setup",
    "setup_skip",
    "entry_skip",
)


class SelectorAliasError(ValueError):
    pass


def _selector_scope_token(scope_id: str) -> str:
    token = _SELECTOR_SCOPE_TOKEN_RE.sub("_", str(scope_id).strip().lower()).strip("_")
    return token or "selector"


def build_selector_internal_matrix_name(scope_id: str, output_key: str) -> str:
    scope_text = str(scope_id).strip()
    scope_hash = hashlib.sha256(scope_text.encode("utf-8")).hexdigest()[:8]
    return f"{SELECTOR_INTERNAL_PREFIX}{_selector_scope_token(scope_text)}_{scope_hash}__{str(output_key).strip().lower()}"


def _normalize_selector_contract(contract: Any) -> dict[str, Any] | None:
    if hasattr(contract, "to_dict") and callable(contract.to_dict):
        contract = contract.to_dict()
    if not isinstance(contract, Mapping):
        return None
    return dict(contract)


def _is_numeric_text(expr: Any) -> bool:
    # qty_round/price_round accept any float() text (".01"), which the parser rejects.
    if not isinstance(expr, str):
        return False
    try:
        float(expr)
    except ValueError:
        return False
    return True


def _variable_names(expr: str | Expr | None) -> set[str]:
    if expr is None or (isinstance(expr, str) and not expr.strip()) or _is_numeric_text(expr):
        return set()
    ast = parse_expression(expr) if isinstance(expr, str) else expr
    return {
        str(node.name)
        for node in walk(ast)
        if isinstance(node, Variable)
    }


def _selector_alias_names_in_expr(expr: str | Expr | None) -> set[str]:
    names = _variable_names(expr)
    return {
        _SELECTOR_ALIAS_BY_LOWER[name.lower()]
        for name in names
        if name.lower() in _SELECTOR_ALIAS_BY_LOWER
    }


def _selector_internal_names_in_expr(expr: str | Expr | None) -> set[str]:
    return {
        name
        for name in _variable_names(expr)
        if name.lower().startswith(_SELECTOR_INTERNAL_PREFIX_LOWER)
    }


def _rewrite_selector_alias_ast(node: Expr, alias_map: Mapping[str, str]) -> Expr:
    match node:
        case Variable(name):
            mapped = alias_map.get(str(name).lower())
            if mapped is None:
                return node
            return Variable(mapped)
        case Offset(inner, n):
            return Offset(_rewrite_selector_alias_ast(inner, alias_map), _rewrite_selector_alias_ast(n, alias_map))
        case BinOp(op, left, right):
            return BinOp(op, _rewrite_selector_alias_ast(left, alias_map), _rewrite_selector_alias_ast(right, alias_map))
        case Compare(op, left, right):
            return Compare(op, _rewrite_selector_alias_ast(left, alias_map), _rewrite_selector_alias_ast(right, alias_map))
        case UnaryOp(op, operand):
            return UnaryOp(op, _rewrite_selector_alias_ast(operand, alias_map))
        case FuncCall(name, args):
            return FuncCall(str(name), tuple(_rewrite_selector_alias_ast(arg, alias_map) for arg in args))
        case CrossAgg(func, args):
            return CrossAgg(str(func), tuple(_rewrite_selector_alias_ast(arg, alias_map) for arg in args))
        case String() | Number():
            return node
    raise TypeError(f"Unexpected AST node: {node!r}")


def rewrite_selector_aliases(
    expr: str | Expr | None,
    alias_map: Mapping[str, str],
) -> tuple[str | Expr | None, bool]:
    if expr is None or (isinstance(expr, str) and not expr.strip()):
        return expr, False
    if isinstance(expr, (int, float, bool)) or _is_numeric_text(expr):
        # A numeric field value (e.g. StrategyScore given as a plain number rather than
        # an expression) has no identifiers, so nothing can be aliased. Return it
        # unchanged instead of walking it as an AST - the R-b `strategy_score: float`
        # field made this reachable and it crashed the whole selector-alias path.
        return expr, False
    ast = parse_expression(expr) if isinstance(expr, str) else expr
    lowered_map = {
        str(alias).lower(): str(target)
        for alias, target in alias_map.items()
    }
    rewritten = _rewrite_selector_alias_ast(ast, lowered_map)
    if rewritten == ast:
        return expr, False
    if isinstance(expr, str):
        return ast_to_string(rewritten), True
    return rewritten, True


def strategy_uses_selector_aliases(strategy: Any) -> set[str]:
    aliases: set[str] = set()
    for field_name in STRATEGY_EXPRESSION_FIELDS:
        aliases.update(_selector_alias_names_in_expr(getattr(strategy, field_name, None)))
    for _, text in target_event_formulas(strategy):
        aliases.update(_selector_alias_names_in_expr(text))
    return aliases


def strategy_selector_dependency_metadata(
    strategy: Any,
    *,
    selected_symbol_day_targets: Sequence[str] | None = None,
) -> dict[str, Any]:
    alias_fields: dict[str, tuple[str, ...]] = {}
    selected_symbol_day_gate_fields: list[str] = []
    selected_symbol_day_target_map = {
        str(name).strip().lower(): str(name).strip()
        for name in (selected_symbol_day_targets or SELECTOR_SELECTED_SYMBOL_DAY_ALIAS_NAMES)
        if str(name).strip()
    }
    selected_symbol_day_gate_targets: list[str] = []
    for field_name, field_value in [*((name, getattr(strategy, name, None)) for name in STRATEGY_EXPRESSION_FIELDS),
                                    *target_event_formulas(strategy)]:
        aliases = tuple(sorted(_selector_alias_names_in_expr(field_value)))
        if not aliases:
            aliases = ()
        else:
            alias_fields[field_name] = aliases
        if field_name not in _SELECTOR_SELECTED_SYMBOL_DAY_GATE_FIELDS:
            continue
        variable_names = {
            str(name).strip().lower()
            for name in _variable_names(field_value)
            if str(name).strip()
        }
        matched_targets = [selected_symbol_day_target_map[name] for name in sorted(variable_names & set(selected_symbol_day_target_map))]
        if matched_targets:
            selected_symbol_day_gate_fields.append(field_name)
            selected_symbol_day_gate_targets.extend(matched_targets)
    return {
        "uses_selector_aliases": bool(alias_fields),
        "alias_fields": alias_fields,
        "selected_symbol_day_gate_fields": tuple(selected_symbol_day_gate_fields),
        "selected_symbol_day_gate_targets": tuple(dict.fromkeys(selected_symbol_day_gate_targets)),
        "selected_symbol_day_gated": bool(selected_symbol_day_gate_fields),
    }


def selector_provenance_summary(strategies: Sequence[Any]) -> dict[str, Any]:
    scope_contracts: dict[str, dict[str, Any]] = {}
    strategy_bindings: list[dict[str, Any]] = []
    for strategy in strategies:
        contract = _normalize_selector_contract(getattr(strategy, "_selector_contract", None))
        if contract is None:
            continue
        scope_id = str(contract.get("scope_id") or "")
        if not scope_id:
            continue
        scope_contracts[scope_id] = {
            "scope_id": scope_id,
            "scope_kind": str(contract.get("scope_kind") or "strategy"),
            "selector_ref": contract.get("selector_ref"),
            "contract_version": str(contract.get("contract_version") or ""),
            "freeze_time": str(contract.get("freeze_time") or ""),
            "universe": str(contract.get("universe") or "is_in_universe"),
            "eligible": contract.get("eligible"),
            "score": str(contract.get("score") or ""),
            "top_n": int(contract.get("top_n") or 0),
            "partial_input_policy": str(contract.get("partial_input_policy") or "exclude_symbol_with_artifact"),
        }
        dependency = strategy_selector_dependency_metadata(strategy)
        alias_fields = {
            field_name: list(alias_names)
            for field_name, alias_names in sorted(dependency["alias_fields"].items())
        }
        strategy_bindings.append(
            {
                "strategy_name": str(getattr(strategy, "name", getattr(strategy, "strategy_name", "strategy"))),
                "scope_id": scope_id,
                "uses_selector_aliases": bool(dependency["uses_selector_aliases"]),
                "alias_fields": alias_fields,
                "selected_symbol_day_gate_fields": list(dependency["selected_symbol_day_gate_fields"]),
                "selected_symbol_day_gated": bool(dependency["selected_symbol_day_gated"]),
            }
        )
    if not scope_contracts:
        return {}
    return {
        "scope_contracts": [scope_contracts[key] for key in sorted(scope_contracts)],
        "strategy_bindings": sorted(strategy_bindings, key=lambda item: (item["strategy_name"], item["scope_id"])),
    }


def validate_selector_library_usage(library: Mapping[str, Any] | None) -> None:
    for key, value in (library or {}).items():
        key_str = str(key)
        key_low = key_str.lower()
        if key_low in _SELECTOR_ALIAS_BY_LOWER:
            alias_name = _SELECTOR_ALIAS_BY_LOWER[key_low]
            raise SelectorAliasError(
                f"library item {key_str!r} collides with strategy-local selector alias {alias_name!r}"
            )
        if key_low.startswith(_SELECTOR_INTERNAL_PREFIX_LOWER):
            raise SelectorAliasError(
                f"library item {key_str!r} uses reserved selector internal prefix {SELECTOR_INTERNAL_PREFIX!r}"
            )
        aliases = _selector_alias_names_in_expr(value)
        if aliases:
            alias_list = ", ".join(sorted(aliases))
            raise SelectorAliasError(
                f"library item {key_str!r} may not reference strategy-local selector aliases: {alias_list}"
            )
        internal_names = _selector_internal_names_in_expr(value)
        if internal_names:
            bad_name = sorted(internal_names)[0]
            raise SelectorAliasError(
                f"library item {key_str!r} may not reference reserved selector matrix {bad_name!r}"
            )


def _replace_strategy_fields(strategy: Any, updates: Mapping[str, Any]) -> Any:
    if not updates:
        return strategy
    if dataclasses.is_dataclass(strategy):
        return dataclasses.replace(strategy, **dict(updates))
    strategy_copy = copy.copy(strategy)
    for key, value in updates.items():
        setattr(strategy_copy, key, value)
    return strategy_copy


def _validate_existing_matrix_names(matrices: Mapping[str, np.ndarray]) -> None:
    for key in matrices:
        key_str = str(key)
        key_low = key_str.lower()
        if key_low in _SELECTOR_ALIAS_BY_LOWER:
            alias_name = _SELECTOR_ALIAS_BY_LOWER[key_low]
            raise SelectorAliasError(
                f"matrix {key_str!r} collides with selector alias name {alias_name!r}"
            )
        if key_low.startswith(_SELECTOR_INTERNAL_PREFIX_LOWER):
            raise SelectorAliasError(
                f"matrix {key_str!r} uses reserved selector internal prefix {SELECTOR_INTERNAL_PREFIX!r}"
            )


def _required_scope_aliases(strategies: Sequence[Any]) -> dict[str, set[str]]:
    required: dict[str, set[str]] = {}
    for strategy in strategies:
        aliases_used = strategy_uses_selector_aliases(strategy)
        if not aliases_used:
            continue
        strategy_name = str(getattr(strategy, "name", getattr(strategy, "strategy_name", "strategy")))
        contract = _normalize_selector_contract(getattr(strategy, "_selector_contract", None))
        if contract is None:
            alias_list = ", ".join(sorted(aliases_used))
            raise SelectorAliasError(
                f"strategy {strategy_name!r} uses selector aliases without a selector contract: {alias_list}"
            )
        scope_id = str(contract.get("scope_id") or "")
        if not scope_id:
            raise SelectorAliasError(
                f"strategy {strategy_name!r} uses selector aliases with an empty selector scope"
            )
        required.setdefault(scope_id, set()).update(aliases_used)
    return required


def _snapshot_matrix_for_output(snapshot: SelectorSnapshotResult, output_key: str) -> tuple[np.ndarray | None, str]:
    if output_key in SELECTOR_CARRY_OUTPUT_KEYS:
        return snapshot.carry_output_matrices.get(output_key), "carry"
    return snapshot.frozen_output_matrices.get(output_key), "frozen"


def bind_selector_aliases(
    strategies: Sequence[Any],
    matrices: Mapping[str, np.ndarray],
    selector_snapshots: Mapping[str, SelectorSnapshotResult],
    *,
    library: Mapping[str, Any] | None = None,
) -> tuple[list[Any], dict[str, np.ndarray], dict[str, dict[str, str]]]:
    strategies_list = list(strategies)
    snapshots = dict(selector_snapshots or {})
    if not snapshots:
        for strategy in strategies_list:
            aliases = strategy_uses_selector_aliases(strategy)
            if aliases:
                alias_list = ", ".join(sorted(aliases))
                strategy_name = str(getattr(strategy, "name", getattr(strategy, "strategy_name", "strategy")))
                raise SelectorAliasError(
                    f"strategy {strategy_name!r} uses selector aliases without a selector contract: {alias_list}"
                )
        return strategies_list, dict(matrices), {}

    validate_selector_library_usage(library)
    bound_matrices = dict(matrices)
    _validate_existing_matrix_names(bound_matrices)
    required_scope_aliases = _required_scope_aliases(strategies_list)
    existing_matrix_names_lower = {str(name).lower() for name in bound_matrices}

    scope_alias_matrices: dict[str, dict[str, str]] = {}
    for scope_id, snapshot in snapshots.items():
        required_aliases = required_scope_aliases.get(str(scope_id), set())
        if not required_aliases:
            continue
        alias_targets: dict[str, str] = {}
        for public_alias in sorted(required_aliases):
            output_key = SELECTOR_PUBLIC_ALIAS_TO_OUTPUT_KEY[public_alias]
            matrix, family = _snapshot_matrix_for_output(snapshot, output_key)
            if matrix is None:
                raise SelectorAliasError(
                    f"selector scope {scope_id!r} is missing {family} output matrix {output_key!r}"
                )
            internal_name = build_selector_internal_matrix_name(scope_id, output_key)
            if internal_name.lower() in existing_matrix_names_lower:
                raise SelectorAliasError(
                    f"selector scope {scope_id!r} internal matrix {internal_name!r} collides with an existing matrix name"
                )
            bound_matrices[internal_name] = matrix
            existing_matrix_names_lower.add(internal_name.lower())
            alias_targets[public_alias] = internal_name
        scope_alias_matrices[str(scope_id)] = alias_targets

    rewritten_strategies: list[Any] = []
    for strategy in strategies_list:
        aliases_used = strategy_uses_selector_aliases(strategy)
        if not aliases_used:
            rewritten_strategies.append(strategy)
            continue
        strategy_name = str(getattr(strategy, "name", getattr(strategy, "strategy_name", "strategy")))
        contract = _normalize_selector_contract(getattr(strategy, "_selector_contract", None))
        if contract is None:
            alias_list = ", ".join(sorted(aliases_used))
            raise SelectorAliasError(
                f"strategy {strategy_name!r} uses selector aliases without a selector contract: {alias_list}"
            )
        scope_id = str(contract.get("scope_id") or "")
        alias_map = scope_alias_matrices.get(scope_id)
        if alias_map is None:
            raise SelectorAliasError(
                f"strategy {strategy_name!r} references selector scope {scope_id!r}, but no selector snapshot was built"
            )
        updates: dict[str, Any] = {}
        for field_name in STRATEGY_EXPRESSION_FIELDS:
            rewritten_value, changed = rewrite_selector_aliases(getattr(strategy, field_name, None), alias_map)
            if changed:
                updates[field_name] = rewritten_value
        events = rewrite_target_events(strategy, lambda text: rewrite_selector_aliases(text, alias_map)[0])
        if events is not None and events != strategy.target_events:
            updates["target_events"] = events
        rewritten_strategies.append(_replace_strategy_fields(strategy, updates))

    return rewritten_strategies, bound_matrices, scope_alias_matrices


__all__ = [
    "SELECTOR_CARRY_ALIAS_TO_OUTPUT_KEY",
    "SELECTOR_CARRY_OUTPUT_KEYS",
    "SELECTOR_FROZEN_ALIAS_TO_OUTPUT_KEY",
    "SELECTOR_PUBLIC_ALIAS_NAMES",
    "SELECTOR_PUBLIC_ALIAS_TO_OUTPUT_KEY",
    "SELECTOR_SELECTED_SYMBOL_DAY_ALIAS_NAMES",
    "SelectorAliasError",
    "bind_selector_aliases",
    "build_selector_internal_matrix_name",
    "rewrite_selector_aliases",
    "selector_provenance_summary",
    "strategy_selector_dependency_metadata",
    "strategy_uses_selector_aliases",
    "validate_selector_library_usage",
]
