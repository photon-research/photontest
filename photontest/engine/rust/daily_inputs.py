"""Bind Daily()/Weekly()/Hourly()/TF() reads on an intraday base clock: [PY]'s resolve_mtf columns, one value per base
row (a completed period at lag >= 1, the forming period from the bars up to the row at lag 0), read by the core as
plain input columns."""

import re

import numpy as np
import pandas as pd

from photontest import expr_ast as ast
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import _EXPR_FIELDS

_TF_FORMS = frozenset({"daily", "weekly", "hourly", "tf"})
_DAILY_CALL = re.compile(r"\bdaily\s*\(", re.IGNORECASE)
# compiler.py lower_indicator_calls: these with a plain column and a number become prepared indicator names
_NAMED_WINDOWS = frozenset({"highest", "lowest", "hhv", "llv", "percentrank", "percentrankn"})
_COLUMN_BUDGET = 4 * 2**30  # bytes of float64 timeframe columns on one run


def _plain_daily_source(source, supplied):
    """W1b: the supplied source form the core takes: one Daily frame (no Session label) holding exactly the
    run's symbols. Daily-only symbols and every other supplied form keep the refusal."""
    daily = supplied.get("1d") if isinstance(supplied, dict) and set(supplied) == {"1d"} else None
    if not isinstance(daily, pd.DataFrame) or daily.attrs.get("session") or daily.index.nlevels != 2:
        return False
    frame_symbols = (source.index.get_level_values(1) if isinstance(source, pd.DataFrame)
                     else getattr(source, "symbols", None))
    if frame_symbols is None:
        return False
    return set(map(str, daily.index.get_level_values(1).unique())) == set(map(str, pd.unique(np.asarray(frame_symbols))))


def keep_authored(before, after):
    """run.py: the fill-time availability checks (a same-bar entry, PriceRound, Slippage, a fill-bar quantity) read the
    authored formula; a prepared column's name no longer says it reads the bar's own close (or the forming period)."""
    from photontest.engine.compiler import AUTHORED_TIMING_FIELDS

    changed = {field: getattr(before, field, None) for field in AUTHORED_TIMING_FIELDS
               if getattr(before, field, None) != getattr(after, field, None)}
    if changed:
        after._authored_same_bar_fields = {**changed, **getattr(before, "_authored_same_bar_fields", {})}


def prepare(source, strategies, library, options, *, intraday, has_other_clock, bar_label=None, timezone=None):
    from photontest.engine.expression_preparation import clock_indicator_options
    from photontest.engine.mtf import _TF_CALL_RE, resolve_mtf
    from photontest.engine.options import validate_photon_options
    from photontest.engine.run import coerce_to_cache

    from photontest.dsl_field_contract import target_event_formulas

    texts = [getattr(st, field, None) for st in strategies for field in _EXPR_FIELDS] + list(library.values())
    texts += [text for st in strategies for _, text in target_event_formulas(st)]
    texts = [text for text in texts if isinstance(text, str) and text.strip()]
    if not any(_TF_CALL_RE.search(text) for text in texts):
        return strategies, library, None
    refusal = ("on a daily base clock" if not intraday
               # [PY] prepares the strategy, Session and Data clocks first (expression_preparation
               # _prepare_strategy_clock_expressions) and resolves the timeframe reads on the clock context's rows
               else "beside a strategy, Session or Data clock" if has_other_clock
               else "with supplied timeframe bars (tf_data) other than one plain Daily frame"
               if options.get("tf_data") and not _plain_daily_source(source, options["tf_data"])
               else "with a Library item named C" if any(str(name).lower() == "c" for name in library) else None)
    if refusal:
        if not any(_DAILY_CALL.search(text) for text in texts):
            # Weekly()/Hourly()/TF() without Daily(): unprepared, as before; the lowering refuses one that is read
            return strategies, library, None
        raise RustUnsupported(f"Daily()/Weekly()/Hourly()/TF() {refusal} is not supported yet")
    definitions = {str(name).lower(): value for name, value in library.items() if isinstance(value, str)}

    def reads(node, names, seen=frozenset()):
        for item in ast.walk(node):
            if isinstance(item, ast.FuncCall) and item.name.lower() in names:
                return True
            if isinstance(item, ast.Variable):
                key = item.name.lower()
                if key in definitions and key not in seen and reads(parse_expression(definitions[key]), names,
                                                                    seen | {key}):
                    return True
        return False

    fields = {getattr(st, field, None) for st in strategies for field in _EXPR_FIELDS}
    for text in texts:
        for node in ast.walk(parse_expression(text)):
            if not isinstance(node, ast.FuncCall):
                continue
            name = node.name.lower()
            if name == "extern" and any(reads(arg, _TF_FORMS) for arg in node.args[1:]):
                # [PY] expression_preparation._validate_inner: "timeframe special form" inside Extern fails the run
                raise RustUnsupported("Daily()/Weekly()/Hourly()/TF() inside Extern is rejected by the Python engine")
            if (name in _NAMED_WINDOWS and text in fields and len(node.args) == 2
                    and isinstance(node.args[1], ast.Number)
                    and (isinstance(node.args[0], ast.FuncCall) and node.args[0].name.lower() in _TF_FORMS
                         or isinstance(node.args[0], ast.Variable) and reads(node.args[0], _TF_FORMS))):
                # [PY] compiler.py lowers Highest(x, n) of the prepared column (or of a Library alias of it) in a
                # strategy field to an indicator name (highest___TF_..._n) it never builds: "Unknown variable", the
                # Python run fails (a Library item's window is post-processed and runs)
                raise RustUnsupported(f"{node.name}() over a Daily()/Weekly()/Hourly()/TF() read is rejected by the "
                                      "Python engine")
            if name in _TF_FORMS and any(reads(arg, {"extern"}) for arg in node.args):
                # [PY] rewrites the inner Extern to a generated column before resolve_mtf; the period bars do not
                # have it ("Unknown variable"), so the Python run fails
                raise RustUnsupported("Extern inside Daily()/Weekly()/Hourly()/TF() is rejected by the Python engine")

    from photontest.expr_eval import _SCALAR_FUNCTIONS
    pointwise = _TF_FORMS | set(_SCALAR_FUNCTIONS)

    def history(node, seen=frozenset()):
        """A timeframe read under an offset, a window function or a filtered # aggregate."""
        for item in ast.walk(node):
            if isinstance(item, ast.Offset) and reads(item.expr, _TF_FORMS):
                return True
            if isinstance(item, ast.CrossAgg) and len(item.args) > 1 and (
                    reads(item.args[0], _TF_FORMS)
                    # a constant value counts a symbol's missing rows wherever a timeframe filter holds there
                    or not any(isinstance(n, ast.Variable) for n in ast.walk(item.args[0]))
                    and any(reads(arg, _TF_FORMS) for arg in item.args[1:])):
                return True
            if (isinstance(item, ast.FuncCall) and item.name.lower() not in pointwise
                    and any(reads(arg, _TF_FORMS) for arg in item.args)):
                return True
            if isinstance(item, ast.Variable):
                key = item.name.lower()
                if key in definitions and key not in seen and history(parse_expression(definitions[key]),
                                                                      seen | {key}):
                    return True
        return False

    cache = coerce_to_cache(source, dict(options), strategies=strategies)
    if any(history(parse_expression(text)) for text in texts) and np.isnan(np.asarray(cache.C)).any():
        # [PY] fills a symbol's rows without a bar (missing or before its listing) with its period's value, and
        # shifts, windows and filtered # aggregates read those rows of the dense matrix; the core reads a symbol's
        # own bars. Unfiltered # aggregates agree (both count a symbol where its close is finite).
        raise RustUnsupported("an offset, a window or a filtered # aggregate of Daily()/Weekly()/Hourly()/TF() on a "
                              "panel with missing bars is not supported yet")
    # expression_preparation.prepare_expressions' call: the run's available-bar and indicator options
    opts = validate_photon_options(dict(options))
    authored = list(strategies)
    try:
        strategies, library, columns, _ = resolve_mtf(
            strategies, library, cache, base_tf=opts["timeframe"], market=str(opts.get("market", "equity")),
            bars_per_session=opts.get("bars_per_session"), session_boundary_time=opts.get("session_boundary_time"),
            calendar=opts.get("calendar") or None,
            # W1b: one plain supplied Daily frame (checked above) gives the completed days, as on [PY]
            tf_data=options.get("tf_data") or None,
            bar_label=bar_label,
            timezone=timezone or opts.get("timezone"),
            use_available_bars=bool(opts.get("rt_library_use_available_bars", opts.get("use_available_bars", False))),
            base_indicator_options=clock_indicator_options(opts),
        )
    except ValueError as exc:
        # [PY] raises the same error from its own call (a computed lag, a timeframe below the base clock, ...)
        raise RustUnsupported(f"Daily()/Weekly()/Hourly()/TF() preparation: {exc}") from None
    size = sum(np.asarray(values).size for values in columns.values()) * 8
    if size > _COLUMN_BUDGET:
        # the core reads each as a float64 column beside [PY]'s float32 matrices
        raise RustUnsupported(f"Daily()/Weekly()/Hourly()/TF() columns would need {size / 2**30:.1f} GiB "
                              f"(budget {_COLUMN_BUDGET // 2**30} GiB)")
    for before, after in zip(authored, strategies):
        keep_authored(before, after)
    dates = pd.DatetimeIndex(cache.all_dates)
    if dates.tz is not None:
        dates = dates.tz_convert(None)
    return strategies, library, {"outputs": columns, "dates": dates, "symbols": list(cache.symbols)}
