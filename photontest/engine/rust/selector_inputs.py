"""Prepare completed-bar selector snapshots for the Rust execution path."""

import numpy as np
import pandas as pd

from photontest import expr_ast as ast
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.opening_session_features import OPENING_SESSION_FEATURE_NAMES
from photontest.premarket_features import PREMARKET_FEATURE_NAMES
from photontest.selectors import (
    SelectorAliasError, SelectorBuildError, bind_selector_aliases, build_selector_snapshots,
)
from photontest.selectors.build import opening_window_minutes
from photontest.selectors.contracts import SELECTOR_EXPRESSION_KEYS


def _check_inputs(contract, matrix_names):
    from photontest.engine.compiler import normalize_compile_ast
    from photontest.expr_parser import parse_expression

    known = {*opening_window_minutes(), *OPENING_SESSION_FEATURE_NAMES, *PREMARKET_FEATURE_NAMES, *matrix_names,
             "true", "false", "nan"}
    for key in SELECTOR_EXPRESSION_KEYS:
        if not (expression := contract.get(key)):
            continue
        for node in ast.walk(normalize_compile_ast(parse_expression(expression))):
            if isinstance(node, ast.Variable):
                if node.name.lower() not in known:
                    raise RustUnsupported(f"selector input {node.name.lower()!r} has no supported availability on the Rust path")
            elif not isinstance(node, (ast.Number, ast.Compare, ast.BinOp, ast.UnaryOp)):
                raise RustUnsupported(f"selector {key} requires a formula over completed snapshot inputs")


def prepare(source, strategies, options, library, base_minutes, *, has_other_clock, provider=None):
    """``provider``: spec._feature_provider_outputs' result; its outputs are matrices the selector reads, as run.py
    builds the snapshots from mats0 after the providers ran. A selector alias is a matrix read by any field on both
    cores (selectors.bind_selector_aliases rewrites every expression field)."""
    from photontest.engine.run import _base_matrices_from_cache, coerce_to_cache

    contracts = [st._selector_contract for st in strategies if getattr(st, "_selector_contract", None) is not None]
    if not contracts:
        return strategies, None, {}
    if (not base_minutes or str(options.get("market", "equity")).lower() != "equity"
            or str(options.get("bar_label", "")).lower() in {"start", "open"}):
        # [PY] refuses a non-intraday selector (SelectorBuildError) and raises a KeyError on other markets
        # (opening_session_features: no open_5m_return availability rows); its dating of start-labelled bars is not
        # traced
        raise RustUnsupported("selector snapshots require completed-bar labels on an intraday equity clock")
    if has_other_clock or options.get("data_definitions"):
        raise RustUnsupported("selector snapshots with other clocks or Data definitions are not supported yet")

    cache = coerce_to_cache(source, dict(options), strategies=strategies)
    dates = pd.DatetimeIndex(cache.all_dates)
    matrices = _base_matrices_from_cache(cache)
    if "is_in_universe" not in matrices:
        universe = getattr(cache, "is_in_universe", None)
        matrices["is_in_universe"] = universe if isinstance(universe, np.ndarray) else np.isfinite(matrices["C"])
    if provider is not None:
        matrices.update(provider["outputs"])
    matrix_names = {name.lower() for name in matrices}
    try:
        for raw in contracts:
            contract = raw.to_dict() if hasattr(raw, "to_dict") else raw
            _check_inputs(contract, matrix_names)
        # run.py's arguments
        snapshots = build_selector_snapshots(
            strategies, all_dates=dates, symbols=cache.symbols, matrices=matrices,
            timeframe=options["timeframe"], market=str(options.get("market", "equity") or "equity"),
            bars_per_session=options.get("bars_per_session"),
            session_boundary_time=options.get("session_boundary_time"),
            feature_provider_identity=provider["identity"] if provider is not None else None,
        )
        bound, matrices, aliases = bind_selector_aliases(strategies, matrices, snapshots, library=library)
    except (SelectorBuildError, SelectorAliasError, ValueError) as exc:
        raise RustUnsupported(f"selector snapshot: {exc}") from None
    columns = {name: matrices[name] for scope in aliases.values() for name in scope.values()}
    if dates.tz is not None:
        dates = dates.tz_convert(None)
    return bound, {"outputs": columns, "dates": dates, "symbols": list(cache.symbols)}, snapshots
