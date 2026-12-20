"""Stages A-E of the Rust core's normalized inputs (spec section 1.1): the pure steps of today's path, on copies.

Stages C (clocks) and D (date tokens) need the loaded frame; without one (the census) they are skipped and the
result says so. Nothing here builds a matrix.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Normalized:
    strategies: list[Any]
    library: dict[str, Any]
    options: dict[str, Any]
    skipped: tuple[str, ...] = ()
    notes: list[str] = field(default_factory=list)
    indicator_requests: dict[str, Any] = field(default_factory=dict)  # stage E's analysis (run.py's warm-up input)


def normalize(strategies: Any, options: Mapping[str, Any] | None, *, frame: Any = None) -> Normalized:  # noqa: ARG001
    from photontest.engine.analysis import analyze_portfolio
    from photontest.engine.run import _inline_strategy_parameter_scalars, coerce_strategies
    from photontest.engine.stratdata import prepare_stratdata
    from photontest.engine.trace_options import allocator_trace_expression_library
    from photontest.vars_substitute import apply_strategy_vars

    opts = copy.deepcopy(dict(options or {}))
    if frame is not None:
        from photontest.timeframe import resolve_timeframe_options

        opts = resolve_timeframe_options(opts, frame)
        # Physical source labels are resolved separately from the timeframe keys in [PY] source_clock.py:310.
        if not opts.get("bar_label") and getattr(frame, "attrs", {}).get("bar_label"):
            opts["bar_label"] = frame.attrs["bar_label"]
    strat_list, _ = coerce_strategies(copy.deepcopy(strategies))
    if opts.get("reduce") is not None:
        # C12 (W4.5): the reduce option replaces each strategy's Reduce, a Reduce formula included ([PY] driver.py
        # _reduce_raw: the values resized to the strategies, reduce_formulas None)
        import dataclasses

        import numpy as np

        values = np.resize(np.asarray(opts.pop("reduce"), dtype=object), len(strat_list))
        strat_list = [dataclasses.replace(st, reduce=value) for st, value in zip(strat_list, values.tolist())]
    # A. text: vars, then ordinary parameters
    strat_list = apply_strategy_vars(strat_list)
    from photontest.engine.strategy_numbers import resolve_strategy_numbers
    strat_list = resolve_strategy_numbers(strat_list, opts)
    if frame is not None:
        from photontest.engine.source_clock import drop_whole_day_sessions
        strat_list = drop_whole_day_sessions(strat_list, opts, frame)
    params = opts.get("parameters") if isinstance(opts.get("parameters"), Mapping) else None
    strat_list = _inline_strategy_parameter_scalars(strat_list, params)
    # B. StratData (mutates opts["library"]; opts is a copy)
    strat_list = prepare_stratdata(strat_list, opts)
    # C (clock normalization beyond strategy decision clocks) and D (date tokens) are not implemented yet; the
    # glue refuses runs that need them (spec.run).
    skipped: tuple[str, ...] = ("clocks", "date_tokens")
    # E. analysis and the library merge
    analysis = analyze_portfolio(strategies=list(strat_list), options=opts)
    library = dict(opts.get("library") or {})
    library.update(allocator_trace_expression_library(opts.get("allocator_trace_expressions")))
    library.update(analysis.synthetic_library)
    rewritten = list(analysis.strategies_rewritten)
    # [PY] run.py: the rewrites clone strategies without dynamic metadata; keep the live run-off restriction
    for source, strategy in zip(coerce_strategies(strategies)[0], rewritten):
        if bool(getattr(source, "_live_run_off", False)):
            strategy._live_run_off = True
    return Normalized(rewritten, library, opts, skipped, indicator_requests=dict(analysis.indicator_requests))
