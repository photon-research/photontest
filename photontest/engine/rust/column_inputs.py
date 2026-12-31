"""Indicators the Rust core has no function for: Python computes the whole column once (``SuperTrend(10, 3)``, ``#DenseRank Mom``)
and the core reads it as an input. Only the call is replaced; the formula around it stays on the core.

The values come from the Python engine's own steps for a Library item, so every price in them stands on the bars it stands on
there. A call that reads the position, the account or a name nobody knows stays as written, and the run goes to Python as before.
"""
from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from photontest import expr_ast as A
from photontest.engine.analysis import _ROLLING_HELPER_FIELDS, materialize_rolling_helpers
from photontest.engine.library import _GROUP_CROSS_AGGS
from photontest.engine.rust.daily_inputs import keep_authored
from photontest.engine.rust.dispatch import not_live
from photontest.engine.rust.lower import _PREPARED_ARITY, _PREPARED_FAMILIES, canonical_clock, lowered_fields, strategy_clock

#: Functions and words without any form on the core.
_WORDS = frozenset({"adl", "pvt", "athc", "rtweek"})
_FUNCTIONS = frozenset({
    "supertrend", "kctop", "kcbot", "sar", "crsi", "stochrsi", "tsi", "trix", "rt_hvol", "rma", "zlema", "esd", "chaikinvol",
    "chaikinosc", "obv", "eom", "vo", "product", "rt_product", "rank", "rt_rank", "volrank", "rankn", "rt_rankn",
    "rt_stderr", "kurtosis", "skewness", "rt_skewness", "spearman", "sigspike", "rt_sigspike"})
#: Closed in live: they count from the first day of the history, which is another day in live than in the test.
_NOT_LIVE = frozenset({"adl", "pvt", "athc"})
#: The # functions: #DenseRank, #ZScore, and #BySect #Rank Mom, any of them inside each sector, industry or group. #Rank runs on the core.
_ACROSS = frozenset({"denserank", "rtdenserank", "zscore", *_GROUP_CROSS_AGGS})
#: The core computes these of a price with one fixed length (``lower.prepared``); a formula or other numbers need the column.
_FORMS = frozenset({"rt_slope", "rt_linreg", "rsquared", "correl", "ker", "stderr"})
_CLOCK_READ = re.compile(r"~\s*(\w+)|\b(?:daily|hourly|weekly|tf)\s*\(", re.IGNORECASE)


def _replaced(node: Any, column: Any) -> Any:
    """``node`` with every outermost call that ``column`` names read from its column."""
    if isinstance(node, tuple):
        return tuple(_replaced(item, column) for item in node)
    if not is_dataclass(node):
        return node
    if name := column(node):
        return A.Variable(name)
    if isinstance(node, A.FuncCall) and node.name.lower() == "extern":  # its first argument is a symbol, and ADL is one
        return replace(node, args=(*node.args[:1], *_replaced(node.args[1:], column)))
    return replace(node, **{
        item.name: _replaced(getattr(node, item.name), column) for item in fields(node) if item.name != "span"})


def _column_word(node: Any) -> str | None:
    """The word of a call that needs a column, or None."""
    from photontest.engine.indicator_registry import ast_to_indicator_name

    if isinstance(node, A.Variable):
        return node.name.lower() if node.name.lower() in _WORDS else None
    if isinstance(node, A.CrossAgg):
        word = node.func.lower().lstrip("#")
        return word if word in _ACROSS or word in {"median", "std"} else None
    if not isinstance(node, A.FuncCall):
        return None
    word = node.name.lower()
    if word == "extern" and len(node.args) == 2 and isinstance(node.args[0], (A.String, A.Variable)):
        # Extern($SPY, C > SuperTrend(10, 3)): Python evaluates the whole read on that symbol alone
        return next(filter(None, map(_column_word, A.walk(node.args[1]))), None)
    if word in _FORMS:
        plain = word.removeprefix("rt_")
        on_core = (plain in _PREPARED_FAMILIES and len(node.args) in _PREPARED_ARITY.get(plain, {1, 2})
                   and ast_to_indicator_name(plain, list(node.args)) is not None)
        return None if on_core else word
    return word if word in _FUNCTIONS else None


def _one_clock(strategies: Sequence[Any], library: Mapping[str, Any], options: Mapping[str, Any], sessions: Any, base: str) -> bool:
    """Whether every strategy, Data item and Extern of the run reads the test's own bars. A column is computed on those: a weekly
    rule would read 20 days for 20 weeks. ``sessions.context`` is empty for a weekly rule on daily prices, so ask the clocks."""
    items = [item for item in dict(options.get("data_definitions") or {}).values() if isinstance(item, Mapping)]
    clocks = [strategy_clock(strategy) for strategy in strategies] + [item.get("bar_size") for item in items]
    owners = [vars(strategy) for strategy in strategies]
    texts = [text for row in (*owners, *items, library) for text in row.values() if isinstance(text, str)]
    clocks += [match[1] or "~" for text in texts for match in _CLOCK_READ.finditer(text)]
    return (sessions.context is None and not sessions.clock_ids
            and not any(row.get("session") or row.get("daily_setup") for row in (*owners, *items))
            and {canonical_clock(clock) for clock in clocks} <= {"", canonical_clock(base)})


def _operands(analysis: Any) -> list[str]:
    """The formulas inside the pairs that [PY]'s analysis took out of the strategies, such as Log(C) of Correl(Log(C), V, 20)."""
    return list(dict.fromkeys(value for kind in _ROLLING_HELPER_FIELDS for request in getattr(analysis, kind)
                              for key, value in vars(request).items() if key.endswith("_expr")))


def _evaluate(items: Mapping[str, Any], norm: Any, source: Any, available: bool) -> tuple[dict[str, Any], Any]:
    """[PY] run.py's steps for Library items: Extern reads, indicator matrices, formulas and those pairs. ``available``:
    UseAvailableBars where the calls stand."""
    from photontest.bar_context import calendar_matrices, run_calendar
    from photontest.engine.expression_preparation import clock_indicator_options, prepare_expressions
    from photontest.engine.indicators import build_in_column_blocks, compute_indicators, indicator_footprint
    from photontest.engine.library import preprocess_library, resolve_library
    from photontest.engine.options import validate_photon_options
    from photontest.engine.run import _base_matrices_from_cache, coerce_to_cache

    opts = {**validate_photon_options(dict(norm.options)), "rt_use_available_bars": available,
            "rt_library_use_available_bars": available}
    operands = {text: f"_operand_{k}" for k, text in enumerate(_operands(norm.analysis))}
    items = {**items, **{name: text for text, name in operands.items()}}
    cache = coerce_to_cache(source, {**norm.options, "_column_texts": list(items.values())}, strategies=norm.strategies)
    # an indicator goes on for a stock that has left the universe, as on the core; # functions count members only
    prices = replace(cache, extra_matrices={name: values for name, values in (cache.extra_matrices or {}).items() if name != "is_in_universe"})
    prepared = prepare_expressions([], items, prices, options=opts)
    matrices = {**_base_matrices_from_cache(cache), **prepared.generated_matrices}
    matrices.setdefault("is_in_universe", np.isfinite(cache.C))
    taken = {name.lower() for name in matrices}  # a data column with an indicator's name stays (L2)
    requests, parsed, classes = preprocess_library(dict(prepared.library), dict(opts.get("parameters") or {}))
    built = build_in_column_blocks(prices, partial(compute_indicators, requests=requests, **clock_indicator_options(opts)),
                                   matrices=indicator_footprint(requests, itemsize=4))
    built.update(calendar_matrices(run_calendar(cache.all_dates, opts, {"RTWeek"}, source), cache.C.shape))
    matrices.update({name: values for name, values in built.items() if name.lower() not in taken})
    matrices = resolve_library(
        dict(prepared.library), matrices, symbols=list(cache.symbols), rank_mode=str(opts.get("rt_rank_mode", "default")),
        parsed_asts=parsed, classifications=classes, use_available_bars=available,
        roc_use_available_bars=opts["_roc_use_available_bars"],
        rank_inputs_require_full_window=bool(opts.get("rt_rank_inputs_require_full_window", False)),
        realtest_nan_if_condition=bool(opts.get("rt_library_nan_if_condition", False)))
    materialize_rolling_helpers(norm.analysis, matrices, lambda text, _: np.asarray(matrices[operands[text]], dtype=np.float64))
    return matrices, cache


def prepare(program: Any, norm: Any, source: Any, sessions: Any, base: str) -> dict[str, Any] | None:
    """The columns of the calls that ``program`` cannot run, each of those calls in ``norm`` replaced by its column's name.
    None, with ``norm`` as it was: the core runs all of it, or a column would be wrong or cannot be computed."""
    from photontest.engine.library import preprocess_library
    from photontest.engine.options import resolve_library_data_block
    from photontest.engine.run import _runtime_library_keys
    from photontest.expr_parser import parse_expression

    options, rolling = norm.options, norm.analysis
    missing = {f"fn:{word}" for word in _FUNCTIONS} | {f"cross:{word}" for word in _ACROSS}
    if not program.refusals and not any(node.op in missing for node in program.nodes):
        return None
    if not _one_clock(norm.strategies, norm.library, options, sessions, base) or resolve_library_data_block(options):
        return None
    pairs = [request.name for kind in _ROLLING_HELPER_FIELDS for request in getattr(rolling, kind)]
    strategy_flag = bool(options.get("rt_use_available_bars", options.get("use_available_bars", True)))
    library_flag = bool(options.get("rt_library_use_available_bars", strategy_flag))
    calls: dict[tuple[bool, str], str] = {}  # (UseAvailableBars where it stands, the call) -> its column
    try:
        _, items, _ = preprocess_library(norm.library, dict(options.get("parameters") or {}))
        by_name = {str(name).lower(): name for name in norm.library}
        own = by_name.keys() | {str(name).lower() for name in (
            *(options.get("data_definitions") or {}), *getattr(source, "columns", ()), *(getattr(source, "extra_matrices", None) or {}))}
        runtime = {name.lower() for name in _runtime_library_keys(norm.library, items)}

        def column(node: Any, flag: bool) -> str | None:
            word = _column_word(node)
            if word is None or isinstance(node, A.Variable) and word in own or _runtime_library_keys({"_": ""}, {"_": node}) or any(
                    isinstance(item, A.Variable) and item.name.lower() in runtime for item in A.walk(node)):
                return None
            return calls.setdefault((flag, A.ast_to_string(node)), f"_{word.removeprefix('rt_')}_{len(calls)}")

        def written(text: Any, flag: bool) -> Any:
            before = parse_expression(text) if isinstance(text, str) and text.strip() else None
            after = _replaced(before, partial(column, flag=flag))
            return text if after == before else A.ast_to_string(after)

        library = {name: written(text, library_flag) for name, text in norm.library.items()}
        strategies = []
        for before in norm.strategies:
            after = copy.copy(before)
            for name in lowered_fields(before):
                setattr(after, name, written(getattr(before, name, None), strategy_flag))
            keep_authored(before, after)
            strategies.append(after)
        if not calls and not pairs:
            return None
        outputs, words = {}, set()
        for flag in {strategy_flag, library_flag}:
            wanted = {name: text for (at, text), name in calls.items() if at == flag}
            reads, queue = {}, [*wanted.values(), *_operands(rolling)]
            while queue:  # the items that the calls read
                for node in A.walk(parse_expression(queue.pop())):
                    words.add(str(getattr(node, "name", "")).lower())
                    name = by_name.get(node.name.lower()) if isinstance(node, A.Variable) else None
                    if name is not None and name not in reads:
                        reads[name] = norm.library[name]
                        queue += [reads[name]] if isinstance(reads[name], str) else []
            matrices, cache = _evaluate({**reads, **wanted}, norm, source, flag)
            outputs.update({name: matrices[name] for name in (*wanted, *(pairs if flag == strategy_flag else ()))})
    except Exception:  # noqa: BLE001 - the Python engine runs the formula, or says what is wrong with it
        return None
    if closed := sorted(_NOT_LIVE & words - own):
        not_live(", ".join(closed).upper())
    norm.strategies, norm.library = strategies, library
    return {"outputs": outputs, "dates": pd.DatetimeIndex(cache.all_dates), "symbols": [str(symbol) for symbol in cache.symbols]}
