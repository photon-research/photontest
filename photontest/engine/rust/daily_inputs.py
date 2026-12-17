"""Bind Daily(expr[, lag >= 1]) reads on the base intraday clock: [PY]'s resolve_mtf columns over completed
sessions."""

import re

import pandas as pd

from photontest import expr_ast as ast
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import _EXPR_FIELDS

_DAILY_CALL = re.compile(r"\bdaily\s*\(", re.IGNORECASE)


def prepare(source, strategies, library, options, *, intraday, has_other_clock, bar_label=None, timezone=None):
    from photontest.engine.expression_preparation import clock_indicator_options
    from photontest.engine.mtf import _TF_CALL_RE, resolve_mtf
    from photontest.engine.options import validate_photon_options
    from photontest.engine.run import coerce_to_cache

    texts = [getattr(st, field, None) for st in strategies for field in _EXPR_FIELDS] + list(library.values())
    calls = [text for text in texts if isinstance(text, str) and _TF_CALL_RE.search(text)]
    if not any(_DAILY_CALL.search(text) for text in calls):
        return strategies, library, None
    definitions = {str(name).lower(): value for name, value in library.items() if isinstance(value, str)}

    def reads_extern(node, seen=frozenset()):
        for item in ast.walk(node):
            if isinstance(item, ast.FuncCall) and item.name.lower() == "extern":
                return True
            if isinstance(item, ast.Variable):
                key = item.name.lower()
                if key in definitions and key not in seen and reads_extern(parse_expression(definitions[key]),
                                                                           seen | {key}):
                    return True
        return False

    for text in calls:
        for node in ast.walk(parse_expression(text)):
            if not isinstance(node, ast.FuncCall):
                continue
            if node.name.lower() in {"weekly", "hourly", "tf"}:
                raise RustUnsupported(f"{ast.ast_to_string(node)} is not supported yet (only Daily())")
            if node.name.lower() != "daily":
                continue
            if len(node.args) > 1 and not (isinstance(node.args[1], ast.Number) and float(node.args[1].value).is_integer()
                                           and node.args[1].value >= 1):
                # A lag of 0 is the forming session ([PY] tf_resolve._forming_bar), which the Rust core does not
                # build. A fractional or computed lag truncates (0.5 reads the forming session). Not reproduced.
                raise RustUnsupported(f"{ast.ast_to_string(node)}: only a whole-number lag of 1 or more is supported")
            if any(reads_extern(arg) for arg in node.args):
                # [PY] rewrites the inner Extern to a generated column the daily panel does not have
                raise RustUnsupported("Extern inside Daily() is not supported")
    if (not intraday or has_other_clock or options.get("tf_data") or options.get("data_definitions")
            or any(str(name).lower() == "c" for name in library)):
        raise RustUnsupported("Daily() requires an intraday base clock and daily bars derived from the input bars")

    def reads_timeframe(node, seen=frozenset()):
        for item in ast.walk(node):
            if isinstance(item, ast.FuncCall) and item.name.lower() in {"daily", "weekly", "hourly", "tf"}:
                return True
            if isinstance(item, ast.Variable):
                key = item.name.lower()
                if key in definitions and key not in seen and reads_timeframe(parse_expression(definitions[key]),
                                                                              seen | {key}):
                    return True
        return False

    for text in texts:
        if isinstance(text, str) and "extern" in text.lower():
            for node in ast.walk(parse_expression(text)):
                if isinstance(node, ast.FuncCall) and node.name.lower() == "extern" and any(
                        reads_timeframe(arg) for arg in node.args[1:]):
                    raise RustUnsupported("Daily() inside Extern is not supported")

    cache = coerce_to_cache(source, dict(options), strategies=strategies)
    # expression_preparation.prepare_expressions' call: the run's available-bar and indicator options
    opts = validate_photon_options(dict(options))
    try:
        strategies, library, columns, _ = resolve_mtf(
            strategies, library, cache, base_tf=opts["timeframe"], market=str(opts.get("market", "equity")),
            bars_per_session=opts.get("bars_per_session"), session_boundary_time=opts.get("session_boundary_time"),
            calendar=opts.get("calendar") or None,
            bar_label=bar_label,
            timezone=timezone or opts.get("timezone"),
            use_available_bars=bool(opts.get("rt_library_use_available_bars", opts.get("use_available_bars", False))),
            base_indicator_options=clock_indicator_options(opts),
        )
    except ValueError as exc:
        raise RustUnsupported(f"Daily() preparation: {exc}") from None
    dates = pd.DatetimeIndex(cache.all_dates)
    if dates.tz is not None:
        dates = dates.tz_convert(None)
    return strategies, library, {"outputs": columns, "dates": dates, "symbols": list(cache.symbols)}
