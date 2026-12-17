from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from photontest.vars_substitute import compiled_expression_texts
from photontest.engine.compiler import normalize_compile_ast
from photontest.expr_ast import Variable, walk
from photontest.expr_parser import ExpressionSyntaxError, parse_expression
from photontest.opening_session_features import (
    OPENING_SESSION_FEATURE_NAMES,
    build_opening_session_feature_pack,
)


def _opening_session_feature_names(expr: Any) -> set[str]:
    if not isinstance(expr, str) or not expr.strip():
        return set()
    try:
        ast = normalize_compile_ast(parse_expression(expr))
    except ExpressionSyntaxError:
        return set()
    return {
        str(node.name)
        for node in walk(ast)
        if isinstance(node, Variable) and str(node.name) in OPENING_SESSION_FEATURE_NAMES
    }


def inject_opening_session_feature_matrices(
    strategies: Sequence[Any],
    library: Mapping[str, Any],
    matrices: Mapping[str, Any],
    *,
    all_dates: Any,
    timeframe: str,
    market: str = "equity",
    bars_per_session: int | None = None,
    session_boundary_time: str | None = None,
) -> dict[str, np.ndarray]:
    expressions = [text for strategy in strategies for text in compiled_expression_texts(strategy)]
    expressions.extend((library or {}).values())
    # A name that an input matrix or library item already defines resolves to
    # that source, so only undefined references request the generated features.
    defined = {str(name).lower() for name in (*matrices, *(library or {}))}
    if not any(
        name not in defined
        for expr in expressions
        for name in _opening_session_feature_names(expr)
    ):
        return {}

    collisions = sorted(name for name in OPENING_SESSION_FEATURE_NAMES if name in matrices)
    if collisions:
        preview = ", ".join(collisions)
        raise ValueError(f"opening-session helper matrices collide with existing matrix names: {preview}")

    pack = build_opening_session_feature_pack(
        all_dates=all_dates,
        matrices=matrices,
        timeframe=timeframe,
        market=market,
        bars_per_session=bars_per_session,
        session_boundary_time=session_boundary_time,
    )
    return {
        name: np.asarray(pack.feature_matrices[name])
        for name in OPENING_SESSION_FEATURE_NAMES
    }


__all__ = ["inject_opening_session_feature_matrices"]
