# SPDX-License-Identifier: MIT
"""The engine's Learn step: features as synthetic Library items, checks, fits, columns.

How a run uses it (``engine/run.py``; the Rust core calls the same run with ``learn_only=True``):

1. ``feature_library`` turns every feature into a Library item ``__learn_feature__<i>_<j>`` (spec ``i``, feature
   ``j``), a row condition (``rows``) into ``__learn_rows__<i>`` and a Barrier formula level into
   ``__learn_level__<i>_up`` or ``_down``, so they get indicators, Data and Library reads and the evaluator of every
   other Library item. A row holds the condition where its value is finite and not 0. Levels follow the feature
   rules below and are named ``level up (...)`` in messages.
2. ``check_run`` refuses what this version does not run (Orders mode without given values, Daily-only symbols
   beside intraday data, a name that is taken, a clocked Data item that reads a Learn) and checks every feature with
   ``check_features``: no forward helper, no Learn, no position or trade value, no Extern and nothing on another
   clock, anywhere in the formulas a feature reads, and no ``#OnePerSym`` (it copies a later bar's value back); the
   row condition is checked the same way. ``live_date_problems`` then refuses a read of ``?StartDate`` or
   ``?EndDate`` in them: their value moves with the data's end. Each message names the Learn, the feature (or
   ``rows``) and the path to the problem.
3. After Column outputs and before the Library items that read Learn, the run resolves the feature closure and
   ``run_learn`` fits and forecasts. Its outputs become columns that Data items and strategies read like any other.

Given values (``options["learn_values"]``, live and paper trading): the run fits nothing. Each Learn column is the
given values on the run's dates and symbols (``given_outputs``), missing where none is given, and Orders mode is
allowed. The live layer logs those values (``photontest_live.learn_live``), so every replay reads the same numbers.

``run_learn`` cuts everything at the test end (``targets.test_end_stop``): labels, fits and the report use only bars
up to it, and forecasts are missing from it on. It writes ``options["learn_export_path"]`` (a DataValueFile layout
CSV: ``Date[,Time],Symbol,<aliases>``) when asked.

Trade targets (``TradeWon(name)``, ``TradeRet(name)``): before the fits, the run backtests each primary alone, the
first pass (``primary_trades``): the run's data, capital and options, from the first loaded bar to the test end, on
the core the outer run is on (when Rust cannot run it, the whole run goes to Python). ``primary_problems`` refuses a
primary whose decision bar the trade record cannot give (only daily next-open market entries that cannot carry, by
the effective entry route), a Benchmark, one that scales in and one that reads a Learn; ``position_interest`` names
the interest a run would charge or credit on the primary's positions, which the first pass refuses. A Template
primary comes as ``options["learn_primaries"]`` (the RTS importer); a Strategy primary also trades in the main run,
as written.
``options["learn_first_pass"]`` (``learn compare``) gives the full script's primary and options instead.

Audit (``options["learn_audit"]``, a mapping, from ``photontest learn audit``): after its real fit, each item is
also run as a placebo, on labels one year of bars later (``fit.shift_labels``; ``trading_days_per_year`` bars, times
``bars_per_session`` intraday) and scored against them, and its forecasts go through the cut test
(``causal_check.check_column(..., tests=("cut",), cuts=...)``): the item is fitted again on labels and features cut
at each cut date, and every forecast up to that date must match. The cut dates are one bar after the first, middle and
last refit cutoff with forecasts in the test window, so a fit that reads labels complete 2 or more bars past its
cutoff fails; one that reads only 1 bar past it is not caught. With no forecast to compare the cut test is "not run",
which ``report.audit_failed`` counts as a failure. The cut runs fit
afresh without the fit store, so a stored fit cannot hide a peek. The features are not computed again for the cut
test: the feature checks above keep them causal. An item with Barrier level formulas or a trade target is the
exception: its cut reruns compute its features, row condition and levels again with the run's own preparation on the
data the run was given, cut after the cut row (``run_learn(rebuild=...)``, from ``engine/run.py``), and a trade
target's primary is backtested again on the data cut after each cutoff, so a feature provider or formula that reads
the input's later bars gives other values there. A trade target's known labels must match the full run's in value,
completion row and return. The results go into each report item under ``audit`` (``report.audit_lines`` prints
them). Forecasts do not change.
"""
from __future__ import annotations

import dataclasses
import warnings

from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

FEATURE_KEY_PREFIX = "__learn_feature__"
ROWS_KEY_PREFIX = "__learn_rows__"
LEVEL_KEY_PREFIX = "__learn_level__"

_FORWARD = {"fwdret": "FwdRet", "fwdvol": "FwdVol", "barrier": "Barrier", "untiltrue": "UntilTrue",
            "tradewon": "TradeWon", "traderet": "TradeRet"}
_CLOCK_FORMS = {"daily": "Daily", "hourly": "Hourly", "weekly": "Weekly", "monthly": "Monthly",
                "tf": "TF"}   # expression_preparation._TIMEFRAME_FORMS
_TEST_CLOCK = "Learn features run on the test bar size only"
_TRADE_STATE = ("needs the run's positions or trades, which exist only while the test runs; a Learn feature may "
                "read only market data and formulas over it")


def _key(i: int, j: int) -> str:
    return f"{FEATURE_KEY_PREFIX}{i}_{j}"


def _rows_key(i: int) -> str:
    return f"{ROWS_KEY_PREFIX}{i}"


def _level_key(i: int, name: str) -> str:
    return f"{LEVEL_KEY_PREFIX}{i}_{name}"


def feature_library(specs: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """{'__learn_feature__<i>_<j>': feature text} for every feature of every spec,
    {'__learn_rows__<i>': condition} for every spec with a row condition and {'__learn_level__<i>_up': formula} (and
    ``_down``) for every formula level of a Barrier target (lowercase keys)."""
    library = {_key(i, j): str(text) for i, spec in enumerate(specs) for j, text in enumerate(spec["features"])}
    library.update((_rows_key(i), str(spec["rows"])) for i, spec in enumerate(specs) if spec.get("rows"))
    library.update((_level_key(i, name), str(text)) for i, spec in enumerate(specs)
                   for name, text in (spec.get("levels") or {}).items())
    return library


def _names(ast: Any) -> set[str]:
    """Lowercased names of the variables an AST reads."""
    from photontest.expr_ast import Variable, walk

    return {node.name.lower() for node in walk(ast) if isinstance(node, Variable)}


def feature_closure(feature_keys: Sequence[str], parsed_asts: Mapping[str, Any]) -> set[str]:
    """Every Library key the features read, directly or through other Library items (the feature keys included).

    Names match keys without regard to case, as the Library evaluator reads them.
    """
    by_low = {str(key).lower(): key for key in parsed_asts}
    seen: set[str] = set()
    stack = [by_low[str(key).lower()] for key in feature_keys if str(key).lower() in by_low]
    while stack:
        key = stack.pop()
        if key in seen:
            continue
        seen.add(key)
        stack.extend(by_low[name] for name in _names(parsed_asts[key]) if name in by_low)
    return seen


def _problem(key: str, ast: Any, learn: Mapping[str, str], other_clock: set[str], extern: bool = False) -> str | None:
    """Why one item of a feature's closure cannot be read by a feature, or None."""
    from photontest.dsl_field_contract import is_runtime_identifier
    from photontest.engine.run import _REALTEST_RUNTIME_LIBRARY_FUNCS, _REALTEST_RUNTIME_LIBRARY_IDENTIFIERS
    from photontest.expr_ast import CrossAgg, FuncCall, Variable, walk

    if key.lower() in other_clock:
        return f"Data item '{key}' runs on another clock (BarSize or Session); {_TEST_CLOCK}"
    for node in walk(ast):
        if isinstance(node, CrossAgg) and node.func.lower().lstrip("#") == "onepersym":
            return ("#OnePerSym(...) copies a symbol's value to its earlier bars, so a fit could read a bar after its "
                    "cutoff; a Learn feature may read only its own bar and earlier ones")
        if isinstance(node, FuncCall):
            name = node.name.lower()
            if name in _FORWARD:
                return (f"{_FORWARD[name]}(...) looks at future bars; a Learn feature may read only its own bar and "
                        "earlier ones (FwdRet, FwdVol, Barrier, TradeWon and TradeRet belong in the target)")
            if name == "extern" and not extern:
                return "Extern(...) is not available in Learn features yet; read the other symbol in a Column"
            if name in _CLOCK_FORMS:
                return f"{_CLOCK_FORMS[name]}(...) runs on another clock; {_TEST_CLOCK}"
            if name in _REALTEST_RUNTIME_LIBRARY_FUNCS:
                return f"{node.name}(...) {_TRADE_STATE}"
        elif isinstance(node, Variable):
            name = node.name.lower()
            if name in learn:
                return f"reads Learn '{learn[name]}'; a Learn may not read a Learn (its own or another)"
            if is_runtime_identifier(name) or name in _REALTEST_RUNTIME_LIBRARY_IDENTIFIERS:
                return f"'{node.name}' {_TRADE_STATE}"
    return None


def check_features(specs: Sequence[Mapping[str, Any]], closure: set[str], parsed_asts: Mapping[str, Any],
                   options: Mapping[str, Any], *, extern: bool = False) -> None:
    """Refuse forward helpers, Learn-of-Learn, runtime keys, Extern and other-clock reads, naming the path.

    ``parsed_asts`` holds the Library items, the features and the ``options["data_definitions"]`` expressions
    (authored text, before the run rewrites any of it); only keys in ``closure`` are followed. A Data definition on
    another bar size than ``options["timeframe"]``, or with a Session, is another clock. ``extern``: the signal report
    fits nothing, so its formula reads what a Test reads.
    """
    from photontest.engine.strategy_clock import normalize_decision_timeframe

    learn = {str(spec["alias"]).lower(): str(spec["alias"]) for spec in specs}
    asts = {key: ast for key, ast in parsed_asts.items() if key in closure}
    by_low = {str(key).lower(): key for key in asts}
    base = normalize_decision_timeframe(str(options.get("timeframe") or "1d")) or "1d"
    other_clock = {
        str(name).lower() for name, definition in dict(options.get("data_definitions") or {}).items()
        if isinstance(definition, Mapping) and (
            definition.get("session")
            or (normalize_decision_timeframe(str(definition.get("bar_size") or base)) or base) != base)}
    for i, spec in enumerate(specs):
        for item, what in _starts(i, spec):
            start = by_low.get(item)
            if start is not None:
                found = _first_problem(start, asts, by_low, lambda key: _problem(
                    key, asts[key], learn, other_clock, extern=extern))
                if found is not None:
                    raise ValueError(f"Learn '{spec['alias']}' {what}{found}")


def _starts(i: int, spec: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The synthetic Library keys of spec ``i`` (features, rows, levels) with the name a message gives each."""
    shown = list(spec.get("feature_texts") or spec["features"])
    starts = [(_key(i, j), f"feature {j + 1} ({shown[j]})") for j in range(len(spec["features"]))]
    if spec.get("rows"):
        starts.append((_rows_key(i), f"rows ({spec.get('rows_text') or spec['rows']})"))
    if spec.get("levels"):
        from photontest.learn.targets import parse_target

        shown_levels = dict(zip(("up", "down"), parse_target(str(spec["target"])).levels or ()))
        starts.extend((_level_key(i, name), f"level {name} ({shown_levels.get(name) or text})")
                      for name, text in spec["levels"].items())
    return starts


def _first_problem(start: str, asts: Mapping[str, Any], by_low: Mapping[str, str], problem: Any) -> str | None:
    """Walk the items ``start`` reads, nearest first; the first ``problem(key)`` found as ``[ through 'A' -> 'B']:
    problem``, or None."""
    parent: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        key = queue.popleft()
        found = problem(key)
        if found is not None:
            chain = []
            while parent[key] is not None:
                chain.append(f"'{key}'")
                key = parent[key]
            through = f" through {' -> '.join(reversed(chain))}" if chain else ""
            return f"{through}: {found}"
        for name in sorted(_names(asts[key])):
            dep = by_low.get(name)
            if dep is not None and dep not in parent:
                parent[dep] = key
                queue.append(dep)
    return None


def _parsed(library: Mapping[str, Any], definitions: Mapping[str, Any], features: Mapping[str, str]) -> dict:
    """The parsed formulas of the Library items, the features and the Data definitions (``options["data_definitions"]``
    expressions; tag text with no formula is left out)."""
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    parsed = {key: parse_expression(text) for key, text in {**library, **features}.items()
              if isinstance(text, str) and text.strip()}
    for name, definition in definitions.items():
        expression = definition.get("expression") if isinstance(definition, Mapping) else None
        if isinstance(expression, str) and name not in parsed:
            try:
                parsed[name] = parse_expression(expression)
            except (ExpressionSyntaxError, ValueError):
                continue   # tag text such as a DataValueFile item: no formula, so no reads
    return parsed


_TEST_DATES = {"__rts_startdate": "?StartDate", "__rts_enddate": "?EndDate"}


def live_date_problems(specs: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> list[str]:
    """A Learn feature, row condition or level that reads ``?StartDate`` or ``?EndDate``, directly or through Library
    and Data items, one message each, naming the path. ``check_run`` refuses them in every run, live activation and
    ``photontest learn fit --deployment`` before any run. A run binds those dates to its own first and last test bar,
    which move with the data's end (its last bar, a holdout, ``NumBars`` counted back from it): in a backtest a
    forecast would depend on bars after its date, and live runs (the refit on the deployment's bars, the daily
    forecasts) would read other values than the backtest that was approved."""
    library = {str(key): value for key, value in dict(options.get("library") or {}).items()}
    definitions = {str(key): value for key, value in dict(options.get("data_definitions") or {}).items()}
    parsed = _parsed(library, definitions, feature_library(specs))
    by_low = {str(key).lower(): key for key in parsed}

    def reads(key: str) -> str | None:
        read = sorted(_TEST_DATES[name] for name in _names(parsed[key]) if name in _TEST_DATES)
        if not read:
            return None
        return (f"reads {' and '.join(read)}, which moves with the test window (the data's last bar, a holdout, "
                "NumBars), so forecasts would depend on later bars and a live run would read its own dates; "
                "backtests, live and paper trading refuse it. Write the date as a number")

    problems = []
    for i, spec in enumerate(specs):
        for item, what in _starts(i, spec):
            start = by_low.get(item)
            found = _first_problem(start, parsed, by_low, reads) if start is not None else None
            if found is not None:
                problems.append(f"Learn '{spec['alias']}' {what}{found}")
    return problems


def check_run(specs: Sequence[Mapping[str, Any]], options: Mapping[str, Any], *, data_columns: Sequence[str] = (),
              coarse_bindings: bool = False, extern: bool = False) -> None:
    """The run's refusals for Learn items, before anything is prepared. Raises ValueError naming the item.

    ``options`` are the run options (``library``, ``data_definitions``, ``feature_providers``, ``timeframe``);
    ``data_columns`` are the input's columns; ``coarse_bindings`` is True when Daily-only symbols from a daily
    ``tf_data`` source sit beside intraday data. ``TradeRet`` with a ``budget`` is refused (the search ranks by the
    per-date rank correlation, which sparse trades rarely give); a trade target's primary is checked by
    ``primary_problems`` when its first pass starts.
    """
    from photontest.columns import column_alias_problems, script_column_aliases
    from photontest.engine import orders_mode
    from photontest.expr_ast import Variable, walk

    first = f"Learn '{specs[0]['alias']}'"
    if orders_mode._ACTIVE.get() is not None and options.get("learn_values") is None:
        raise ValueError(f"{first} is not available in Orders mode without given values (its models would be fitted "
                         "again on every run); run a backtest, or trade it through a live deployment")
    if coarse_bindings:
        raise ValueError(f"{first} cannot run beside Daily-only symbols from a daily tf_data source: their rows "
                         "change the bar grid that Learn horizons count on")
    library = {str(key): value for key, value in dict(options.get("library") or {}).items()}
    definitions = {str(key): value for key, value in dict(options.get("data_definitions") or {}).items()}
    taken = {str(name).lower(): f"a data column '{name}'" for name in data_columns
             if str(name) not in ("O", "H", "L", "C", "V")}
    taken.update((alias.lower(), f"a script column '{alias}'")
                 for alias in script_column_aliases(options.get("feature_providers")))
    problems = []
    from photontest.learn.targets import parse_target

    for spec in specs:
        alias = str(spec["alias"])
        if spec.get("budget") and parse_target(str(spec["target"])).kind == "trade_ret":
            problems.append(f"Learn '{alias}': TradeRet takes no budget (the search ranks candidates by the per-date "
                            "rank correlation, which needs 5 scored trades on one date, so sparse trades give almost "
                            "no scored dates); give it a model, for example model = ridge")
        if alias.lower() in taken:
            problems.append(f"Learn '{alias}' has the name of {taken[alias.lower()]}; give the Learn another name")
        problems.extend(f"Learn {problem}" for problem in column_alias_problems(alias, [*library, *definitions]))
    if problems:
        raise ValueError("; ".join(problems))

    features = feature_library(specs)
    parsed = _parsed(library, definitions, features)
    learn = {str(spec["alias"]).lower(): str(spec["alias"]) for spec in specs}
    for name in definitions:
        for key in sorted(feature_closure([name], parsed) if name in parsed else ()):
            read = next((learn[node.name.lower()] for node in walk(parsed[key])
                         if isinstance(node, Variable) and node.name.lower() in learn), None)
            if read is not None:
                raise ValueError(f"Data item '{name}' reads Learn '{read}', but this run's Data items run on clocks "
                                 "(BarSize, Session or DataValueFile) and are prepared before Learn forecasts exist; "
                                 f"read '{read}' in the strategy instead")
    check_features(specs, feature_closure(list(features), parsed), parsed, options, extern=extern)
    dates = live_date_problems(specs, options)
    if dates:
        raise ValueError("; ".join(dates))


# --- the first pass: a trade target's primary, backtested alone -------------------------------------------------

#: Options the first pass leaves out: the Learn ones (it runs before any forecast exists), outputs of the outer run
#: (timing files), and the outer run's own test window (the first pass sets its own).
_FIRST_PASS_DROPPED = ("learn", "learn_values", "learn_audit", "learn_export_path", "learn_primaries",
                       "learn_first_pass", "phase_timing_path", "start_date", "end_date", "analysis_start",
                       "analysis_end", "start_idx")


def trade_primaries(specs: Sequence[Mapping[str, Any]]) -> list[str]:
    """The primaries the trade targets of ``specs`` name (``TradeWon``, ``TradeRet``), each once, in order."""
    from photontest.learn.targets import parse_target

    names: dict[str, str] = {}
    for spec in specs:
        target = parse_target(str(spec["target"]))
        if target.primary is not None:
            names.setdefault(target.primary.casefold(), target.primary)
    return list(names.values())


def _primary(name: str, strategies: Any, options: Mapping[str, Any]) -> Any:
    """The strategy object named ``name``: a strategy of the run, else an entry of ``options["learn_primaries"]``
    (a strategy object, or a strategy dict as the RTS importer writes them)."""
    from photontest.engine.run import coerce_strategies

    for strategy in coerce_strategies(strategies)[0]:
        if str(getattr(strategy, "name", "")).casefold() == name.casefold():
            return strategy
    for key, value in dict(options.get("learn_primaries") or {}).items():
        if str(key).casefold() == name.casefold():
            if isinstance(value, Mapping):
                from photontest.realtest_execution import _strategy_from_dict

                return _strategy_from_dict(value, parameters=dict(options.get("parameters") or {}))
            return value
    raise ValueError(f"the primary '{name}' is not a Strategy or Template of the script")


def _learn_readers(texts: Mapping[str, str], learn: set[str]) -> set[str]:
    """The casefolded names of ``texts`` (Library and Data formulas) that read a Learn alias, directly or through
    other items of ``texts``."""
    import re

    reads = set(learn)
    pending = dict(texts)
    changed = True
    while changed:
        changed = False
        for key, text in list(pending.items()):
            if any(re.search(rf"(?<![\w.]){re.escape(name)}(?![\w.])", text, re.I) for name in reads):
                reads.add(key.casefold())
                del pending[key]
                changed = True
    return reads - learn


_DECISION_BAR = ("the decision bar is not in the trade record; a later branch can read it from the engine, until then "
                 "a primary enters only with daily next-open market orders that cannot carry")


def primary_problems(name: str, strategy: Any, options: Mapping[str, Any]) -> list[str]:
    """Why the primary ``name`` (a strategy object) cannot give trade labels, one message each; empty when it can.

    Its trades are labelled on the bar where each entry was decided, which the trade record does not hold, so the
    primary must enter with daily next-open market orders that cannot carry (then the decision bar is the bar before
    the fill): not on another clock, no limit or stop entry, no other entry time, no ``AllowMissingBar: True`` (a
    daily order then carries to the symbol's next bar), no ``entry_order_days`` above 1, no target positions. The
    entry time is the effective one: the strategy's own, else the run's ``entry_time``, else the next open under the
    RealTest defaults or with ``use_prev_bar_for_entries`` (without either, the open of the decision bar itself);
    ``live_entry_row_is_decision_bar`` and ``fill_latency_bars`` above 0 move the fill too, and so does a volume cap
    with ``volume_overflow = spill`` (an entry the cap holds back keeps working on later bars). It may not be a
    Benchmark, may not scale in, and may not read any Learn, directly or through Library and Data items: the first
    pass runs before any forecast exists. It may not read ``?StartDate`` or ``?EndDate`` in any field, directly or
    through Library and Data items: a run binds them from its whole test window (an RTS import already at import),
    so every first pass, the audit's cuts too, would read the full run's end."""
    import re

    from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, target_event_formulas
    from photontest.engine.options import realtest_bundle_active
    from photontest.engine.strategy_clock import normalize_decision_timeframe
    from photontest.learn.spec import learn_aliases
    from photontest.order_timing import normalize_entry_time

    where = f"the primary '{name}'"
    problems = []
    if getattr(strategy, "is_tracker", False):
        problems.append(f"{where} is a Benchmark, which does not trade the account; name a Strategy or Template")
    try:
        daily = normalize_decision_timeframe(str(options.get("timeframe") or "1d")) == "1d"
    except ValueError:
        daily = False
    clock = getattr(strategy, "decision_timeframe", None) or getattr(strategy, "bar_size", None)
    if not daily or clock not in (None, "1d", "daily") or getattr(strategy, "session", None):
        problems.append(f"{where} runs on another clock than daily bars; {_DECISION_BAR}")
    for field, what in (("entry_limit", "a limit entry"), ("entry_stop", "a stop entry")):
        if str(getattr(strategy, field, None) or "").strip():
            problems.append(f"{where} has {what}; {_DECISION_BAR}")
    raw_time = getattr(strategy, "entry_time", None) or options.get("entry_time")
    try:
        entry_time = normalize_entry_time(raw_time)
    except ValueError:
        entry_time = str(raw_time)
    try:
        realtest = realtest_bundle_active(options)
    except ValueError:
        realtest = False
    if entry_time is None and not realtest and not bool(options.get("use_prev_bar_for_entries", True)):
        problems.append(f"{where} fills at the open of the bar where it was decided (use_prev_bar_for_entries=False "
                        f"without an entry time); {_DECISION_BAR}")
    elif entry_time not in (None, "next_open"):
        problems.append(f"{where} enters at {entry_time}, not the next open; {_DECISION_BAR}")
    if options.get("live_entry_row_is_decision_bar"):
        problems.append(f"{where} fills on the bar where it was decided (live_entry_row_is_decision_bar); "
                        f"{_DECISION_BAR}")
    try:
        latency = int(options.get("fill_latency_bars") or 0)
    except (TypeError, ValueError):
        latency = 0
    if latency > 0:
        problems.append(f"{where} runs with fill_latency_bars = {latency}, so an order fills bars after its decision; "
                        f"{_DECISION_BAR}")
    if getattr(strategy, "allow_missing_bar", None) is True:
        problems.append(f"{where} has AllowMissingBar: True, so a daily order carries to the symbol's next bar and "
                        f"its fill can come days after the decision; {_DECISION_BAR}")
    days = options.get("entry_order_days")
    if days is not None and int(days) > 1:
        problems.append(f"{where} runs with entry_order_days = {int(days)}, so an order can fill days after its "
                        f"decision; {_DECISION_BAR}")
    try:
        participation = float(options.get("max_volume_participation") or 0.0)
    except (TypeError, ValueError):
        participation = 0.0
    if participation > 0.0 and str(options.get("volume_overflow") or "truncate").strip().lower() == "spill":
        problems.append(f"{where} runs with a volume cap and volume_overflow = spill, so an entry the cap holds back "
                        f"keeps working and can fill bars after its decision; {_DECISION_BAR}")
    if str(getattr(strategy, "position_mode", None) or "orders").strip().lower() != "orders":
        problems.append(f"{where} trades target positions, not entries; {_DECISION_BAR}")
    if getattr(strategy, "allow_pyramid", False) or int(getattr(strategy, "max_pyramid", 0) or 0) > 0:
        problems.append(f"{where} scales in (Pyramiding), so one decision bar would own several entries; trade labels "
                        "for such a primary are out of proportion for this version")
    learn = {alias.casefold(): alias for alias in learn_aliases(options) if alias}
    items = {str(key): str(value) for key, value in dict(options.get("library") or {}).items()}
    items.update((str(key), str(value.get("expression") or "")) for key, value in
                 dict(options.get("data_definitions") or {}).items() if isinstance(value, Mapping))
    by_low = {key.casefold(): key for key in items}

    def words(text: str) -> list[str]:
        return [word.casefold() for word in re.findall(r"[A-Za-z_][\w.]*", text)]

    def first_read(text: str, wanted: Mapping[str, str]) -> tuple[str, str] | None:
        """(the name in ``wanted`` that ``text`` reads first, nearest first, and `` through 'A' -> 'B'``), or None."""
        path, seen, queue = {}, set(), [(word, None) for word in words(text)]
        while queue:
            word, parent = queue.pop(0)
            if word in seen:
                continue
            seen.add(word)
            path[word] = parent
            if word in wanted:
                chain, step = [], parent
                while step is not None:
                    chain.append(f"'{by_low[step]}'")
                    step = path[step]
                return wanted[word], f" through {' -> '.join(reversed(chain))}" if chain else ""
            if word in by_low:
                queue.extend((child, word) for child in words(items[by_low[word]]))
        return None

    for field, text in [*((name, getattr(strategy, name, None)) for name in STRATEGY_EXPRESSION_FIELDS),
                        *target_event_formulas(strategy)]:
        if not isinstance(text, str) or not text.strip():
            continue
        found = first_read(text, learn)
        if found is not None:
            problems.append(f"{where} reads Learn '{found[0]}' in {field}{found[1]}; its first pass runs before "
                            "any Learn forecast exists, so a primary may not read a Learn")
    for field, text in vars(strategy).items():
        found = first_read(text, _TEST_DATES) if isinstance(text, str) and text.strip() else None
        if found is not None:
            problems.append(f"{where} reads {found[0]} in {field}{found[1]}; a run binds it from its whole test window, "
                            "so the first pass and every audit cut would read the full run's dates. Write the date "
                            "as a number")
    return problems


def position_interest(strategy: Any, options: Mapping[str, Any]) -> list[str]:
    """The run's interest settings that charge or credit interest on the positions of ``strategy`` (a primary), each
    named as written; empty when none does. The account books that interest, not the trade record (on both cores),
    so a trade label would leave it out. By the primary's side: financing (``accrue_financing_interest``) at a
    nonzero ``long_financing_rate_annual`` or ``short_borrow_rate_annual``; the balance model's short loan
    (``ShortLoanIntPct``) and short-sale cash (``ShortPrcdsIntPct``) interest for a short primary; and for either
    side margin interest on borrowed cash (``MarginIntPct``, or ``RiskFreeRateSym`` on a Margin account), which only
    a position bought on borrowed cash pays. Interest on idle cash (``CashIntPct``) is paid on cash no position
    holds, so it stays allowed."""
    import math

    from photontest.engine.options import _resolve_rt_margin_aliases

    opts = dict(options)
    _resolve_rt_margin_aliases(opts)   # the RealTest percents become the balance model's rates, as the run reads them

    def rate(key: str) -> float:
        try:
            value = float(opts.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return value if math.isfinite(value) and value > 0.0 else 0.0

    short = str(getattr(strategy, "side", None) or "long").strip().lower() == "short"
    found = []
    if bool(opts.get("accrue_financing_interest", False)):
        key = "short_borrow_rate_annual" if short else "long_financing_rate_annual"
        if rate(key):
            found.append(f"accrue_financing_interest with {key} = {rate(key):g}")
    if opts.get("account_interest_model") == "balances_v1":
        balance = [("MarginIntPct", "margin_interest_rate_annual")]
        if short:
            balance += [("ShortLoanIntPct", "short_borrow_interest_rate_annual"),
                        ("ShortPrcdsIntPct", "short_proceeds_interest_rate_annual")]
        found += [f"{name} ({key} = {rate(key):g})" for name, key in balance if rate(key)]
        if opts.get("account_type") == "margin" and (opts.get("risk_free_rate_series") is not None
                                                     or opts.get("_risk_free_rate_symbol")):
            found.append("RiskFreeRateSym on a Margin account (margin interest at the reference rate)")
    return found


def first_pass_options(options: Mapping[str, Any], dates: Any, stop: int, core: str) -> dict[str, Any]:
    """The options of a first pass: the run's, without the Learn and output options and without the Library and
    Data items that read a Learn, on ``core``, from the first loaded bar to the test end (``dates[stop - 1]``). It
    always closes the book at its end (``liquidate_on_end``), so a position still open there is a trade, and a
    pending one; and it attributes funding to each trade (``attribute_funding_per_trade``), so a run that accrues
    funding gives each trade's result after funding (``pnl_incl_funding``)."""
    import pandas as pd

    from photontest.learn.spec import learn_aliases

    learn = {alias.casefold() for alias in learn_aliases(options) if alias}
    out = {key: value for key, value in dict(options).items()
           if key not in _FIRST_PASS_DROPPED and not str(key).startswith("_")}
    library = dict(out.get("library") or {})
    definitions = dict(out.get("data_definitions") or {})
    readers = _learn_readers({**{str(key): str(value) for key, value in library.items()},
                              **{str(key): str(value.get("expression") or "") for key, value in definitions.items()
                                 if isinstance(value, Mapping)}}, learn)
    if library:
        out["library"] = {key: value for key, value in library.items() if str(key).casefold() not in readers}
    if definitions:
        out["data_definitions"] = {key: value for key, value in definitions.items()
                                   if str(key).casefold() not in readers}
    stamps = pd.DatetimeIndex(dates)
    out.update(core=core, analysis_start=stamps[0].isoformat(), analysis_end=stamps[stop - 1].isoformat(),
               liquidate_on_end=True, attribute_funding_per_trade=True)
    return out


def primary_trades(name: str, strategies: Any, df_or_cache: Any, capital: float, options: Mapping[str, Any],
                   dates: Any, symbols: Sequence[str], stop: int, *, timeframe: str | None = None) -> dict[str, Any]:
    """The first pass of primary ``name``: the primary alone, backtested with the run's data, capital and options
    (``first_pass_options``) on the core the outer run is on (``options["_learn_core"]``: the Rust glue's own core
    request; absent: the Python engine), and its trades put on the Learn grid (``dates``, ``symbols``).

    The first pass never falls back on its own: on a Rust run it runs as ``rust_only``. When Rust cannot run it,
    a ``core="rust"`` run raises ``RustUnsupported``, so the outer dispatcher runs the whole backtest, both passes,
    on Python; ``rust_only`` raises ``RustFallbackRefused``. ``options["learn_first_pass"]`` (``learn compare``:
    ``{"strategies": {name: strategy or strategy dict}, "options": run options}`` of the full script) gives the
    primary and the options instead of the run's own, so a variant that leaves out strategies or groups labels the
    full script's trades.

    Returns {"primary", "core" (the core that ran), "fallback" (None: kept for the report), "episodes"}: one
    episode per entry (partial exits folded, ``rts_variants._entry_episodes``) with ``col`` (symbol index),
    ``entry_row`` and ``exit_row`` (Learn grid rows of the entry fill and the last exit fill, found by timestamp),
    ``exit_kind``, ``open`` (part of the entry never closed), ``side``, ``pnl`` (net, partial exits summed, after
    funding when the run accrues it) and ``notional`` (entry price times the quantity entered, ``qty_in``, times
    point value). A trade whose bar or symbol is not on the Learn grid is a ValueError naming it: the two panels
    differ. A primary that ``primary_problems`` refuses is a ValueError before it runs (``timeframe``: the run's
    resolved bar size, when the options do not name it). So is a first pass that applies futures roll costs, and a
    run that charges or credits interest on the primary's positions (``position_interest``): their cash is booked to
    the account, not to the trade record.
    """
    import pandas as pd

    from photontest.engine.rust import dispatch
    from photontest.engine.run import run_backtest
    from photontest.rts_variants import _entry_episodes

    core = str(options.get("_learn_core") or "python").strip().lower()   # as the dispatcher reads it
    given = dict(options.get("learn_first_pass") or {})
    payload = next((value for key, value in dict(given.get("strategies") or {}).items()
                    if str(key).casefold() == name.casefold()), None)
    if payload is not None:
        from photontest.realtest_execution import _strategy_from_dict

        base, primary = dict(given["options"]), payload
        if isinstance(payload, Mapping):
            primary = _strategy_from_dict(payload, parameters=dict(base.get("parameters") or {}))
    else:
        base, primary = dict(options), _primary(name, strategies, options)
    problems = primary_problems(name, primary, {**base, **({"timeframe": timeframe} if timeframe else {})})
    if problems:
        raise ValueError("Learn: " + "; ".join(problems))
    interest = position_interest(primary, base)
    if interest:
        # Claude's final review: with ShortLoanIntPct: 8 every trade of a short primary was labelled won while the
        # account lost money over them; the interest is booked to the account, not to the trade record.
        raise ValueError(f"Learn: the primary '{name}' runs with interest on its positions: {', '.join(interest)}. "
                         "The account books that interest, not the trade record, so its trade labels would leave it "
                         "out. Trade targets do not take position interest in this version; set these rates to 0 "
                         "(interest on idle cash, CashIntPct, may stay)")
    # The first pass's own messages are not the outer run's: its once-per-reason memory is put back, so a later run
    # that falls back for the same reason still warns.
    warned = set(dispatch._warned_reasons)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first = first_pass_options(base, dates, stop, "rust_only" if core in ("rust", "rust_only") else core)
            # The primary runs without Learn options, but its columns still belong to the audit or live fit.
            if options.get("learn_audit") is not None or options.get("check_columns"):
                first["check_columns"] = True
            result = run_backtest([primary], df_or_cache, float(capital), first)
    except dispatch.RustFallbackRefused as exc:
        if core != "rust":
            raise
        reason = str(exc).removeprefix("core='rust_only': the Rust core cannot run this backtest: ")
        raise dispatch.RustUnsupported(f"the first pass of the Learn primary '{name}': {reason}") from exc
    finally:
        dispatch._warned_reasons.clear()
        dispatch._warned_reasons.update(warned)
    result = result[0] if isinstance(result, list) else result
    if result.get("roll_cost_policy") == "apply":
        # Codex final review: the roll cash is booked to the account, not to the trade record, so a trade that
        # gained $2 and paid $10 of roll was labelled a win.
        raise ValueError(f"Learn: the primary '{name}' runs with futures roll costs applied (roll_cost_policy = "
                         "apply); the trade record does not hold each trade's roll cash, so its trade labels would "
                         "leave the roll out. Trade targets do not take futures roll costs in this version")
    own = pd.DatetimeIndex(result.get("bar_dates") or [])
    grid = pd.DatetimeIndex(dates)
    columns = {str(symbol): j for j, symbol in enumerate(symbols)}
    episodes = []
    for episode in _entry_episodes(result.get("trades") or []):
        rows = []
        for key in ("entry_date", "exit_date"):
            bar = int(episode[key])
            stamp = own[bar] if 0 <= bar < len(own) else None
            row = int(grid.get_indexer([stamp])[0]) if stamp is not None else -1
            if row < 0 or str(episode["symbol"]) not in columns:
                raise ValueError(f"the primary '{name}' traded {episode['symbol']} on {stamp}, which is not on the "
                                 "Learn panel (its dates and symbols); the first pass ran on other bars")
            rows.append(row)
        episodes.append({
            "col": columns[str(episode["symbol"])], "entry_row": rows[0], "exit_row": rows[1],
            "exit_kind": str(episode.get("exit_kind") or ""), "open": bool(episode.get("partial")),
            "side": str(episode.get("side") or "long"),
            "pnl": float(episode.get("pnl_incl_funding", episode.get("pnl", np.nan))),
            "notional": float(episode.get("entry_price", np.nan)) * float(episode.get("qty_in", episode.get(
                "shares", np.nan))) * float(episode.get("point_value", 1.0) or 1.0),
        })
    fallback = result.get("core_fallback")
    return {"primary": name, "core": str(result.get("core_path") or "python"),
            "fallback": fallback.get("reason") if isinstance(fallback, Mapping) else None, "episodes": episodes}


# --- the fits ----------------------------------------------------------------------------------------------------


def _member(member: Any, shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(member)
    if values.dtype != np.bool_:
        values = np.asarray(values, dtype=np.float64)
        values = np.isfinite(values) & (values != 0)
    return np.broadcast_to(values, shape)


def _notes(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The report's notes as engine info lines (handler ``learn_report``, which the RTS notes show)."""
    return [{"stage": "info", "handler": "learn_report", "exception_type": "Info", "fallback_action": "reported",
             "message": f"Learn '{item['name']}': {warning}"}
            for item in block.get("items") or () for warning in item.get("warnings") or ()]


def _export(path: Any, outputs: Mapping[str, np.ndarray], dates: Any, symbols: Sequence[str], stop: int,
            intraday: bool) -> None:
    """``Date[,Time],Symbol,<aliases>`` rows for every bar and symbol with a forecast (DataValueFile layout)."""
    import pandas as pd

    names = list(outputs)
    width = len(symbols)
    values = np.stack([np.asarray(outputs[name][:stop]) for name in names], axis=-1) if names \
        else np.empty((stop, width, 0))
    rows, cols = np.nonzero(np.isfinite(values).any(axis=-1))
    stamps = pd.DatetimeIndex(dates)[:stop][rows]
    table: dict[str, Any] = {"Date": stamps.strftime("%Y-%m-%d")}
    if intraday:
        table["Time"] = stamps.strftime("%H:%M")
    table["Symbol"] = np.asarray([str(symbol) for symbol in symbols], dtype=object)[cols]
    for index, name in enumerate(names):
        table[name] = values[rows, cols, index]
    target = Path(str(path)).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(target, index=False, float_format="%.17g")


def _check_audit_options(value: Any) -> None:
    """Refuse an ``options["learn_audit"]`` that is not True or an empty mapping."""
    if value is True:
        return
    if not isinstance(value, Mapping):
        raise ValueError(f"learn_audit must be {{}} or True, not {value!r}")
    if value:
        raise ValueError(f"learn_audit takes no keys, not {', '.join(sorted(str(key) for key in value))}; "
                         "pass {} to run the audit")


def _audit(item: Mapping[str, Any], columns: Mapping[str, np.ndarray], O: np.ndarray, C: np.ndarray,
           symbols: list[str], meta: Mapping[str, Any], shift: int, H: np.ndarray | None = None,
           L: np.ndarray | None = None, levels: Mapping[str, str] | None = None, rows_key: str | None = None,
           rebuild: Any = None, first_pass: Any = None) -> dict[str, Any]:
    """One item's ``audit`` entry: the placebo and the cut test.

    ``levels`` maps an item's formula levels to their feature-library keys. Such an item's cut reruns take their
    features, row condition and levels from ``rebuild(cut_row)`` (the run's synthetic Library items resolved again
    on data cut at that row), not from slices of the full run; without ``rebuild`` its cut test is "not run".
    A trade target's item does the same, and its labels at cutoff ``c`` come from ``first_pass(c + 1)``: its primary
    backtested again on the data cut after bar ``c`` (trades still open there are pending). Its completed labels
    (row, completion row, value, then return) must equal the full run's labels that complete by ``c``, compared
    directly (``_changed_trade_label``), and then every forecast up to the cut date must match; without
    ``first_pass`` and ``rebuild`` its cut test is "not run".
    """
    import pandas as pd

    from photontest.causal_check import CausalCheckError, check_column
    from photontest.learn import fit as fit_module
    from photontest.learn.report import _num, _window, placebo_entry, placebo_skill
    from photontest.learn.targets import labels, parse_target, trade_labels

    settings, label, dates, member = item["settings"], item["labels"], item["dates"], item["member"]
    alias, target, n = str(settings["alias"]), parse_target(str(settings["target"])), len(dates)
    condition = item.get("rows")

    def fit(rows: int, label: Any, values: Mapping[str, np.ndarray] = columns, held: np.ndarray | None = condition,
            **extra: Any) -> dict[str, Any]:
        kept = {} if held is None else {"rows": held[:rows]}
        return fit_module.walk_forward({key: v[:rows] for key, v in values.items()}, label, member[:rows],
                                       dates[:rows], {**settings, **extra}, model=settings["model"],
                                       seed=settings["seed"], **kept)

    # The same history as the real fits, measured from when a label is known: the window and the first refit move
    # back by the shift too.
    placebo = fit(n, label, label_shift=shift, window=int(settings["window"]) + shift,
                  min_history_bars=int(settings.get("min_history_bars") or 0) + shift)
    skill = placebo_skill({**item, "fit": placebo, "labels": fit_module.shift_labels(label, shift),
                           "nw_lag": fit_module.label_lag(label)})   # shifted labels still overlap as the real ones
    audit: dict[str, Any] = {"placebo": placebo_entry(skill, shift, target.kind)}

    def day(row: int) -> str:
        stamp = dates[row]
        return stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else str(stamp)

    # Cut at the first forecast of a refit (cutoff c), with outcomes known only up to c: prices for the labels stop
    # at c while the features run to the forecast row. A fit that reads any outcome completed after its cutoff (even
    # one bar after) then trains on different rows and its forecast changes. Every fit, including the full run the
    # cuts are compared with, is trained afresh: a stored fit cannot stand in for the code under review.
    fresh = fit(n, label, use_store=False)["pred"]
    cutoff_of: dict[int, int] = {}
    cutoffs = [int(c) for c in item["fit"]["cutoffs"]]
    # Cut inside the test window (Codex M1 fix check 4): forecasts before the test start are history it never trades.
    # Each fit is cut at its first forecast in the window, also a fit refitted before the test start that still
    # forecasts in it (Codex M1 fix check 2: a short test inside one fit).
    window = _window(dates, item.get("options") or {})
    for i, c in enumerate(cutoffs if window is not None else ()):
        stop = cutoffs[i + 1] + 1 if i + 1 < len(cutoffs) else n
        forecast = [row for row in range(max(c + 1, window[0]), stop) if np.isfinite(fresh[row]).any()]
        if forecast:
            cutoff_of[forecast[0]] = c
    first = sorted(cutoff_of)
    rows = sorted({first[0], first[len(first) // 2], first[-1]}) if first else []

    trade = target.primary is not None
    cut_labels: dict[int, Any] = {}

    def cut_trades(c: int) -> Any:
        """The trade labels of the primary backtested up to bar ``c`` (on the rows up to ``c``)."""
        if c not in cut_labels:
            cut_labels[c] = trade_labels(target, first_pass(c + 1), O[:c + 1], C[:c + 1], member[:c + 1],
                                         dates[:c + 1], symbols, meta)
        return cut_labels[c]

    def rerun(subset: Mapping[str, pd.DataFrame]) -> np.ndarray:
        rows_ = len(subset["C"])
        c = cutoff_of[rows_ - 1]
        values, held, level_values = columns, condition, None
        if levels or trade:
            # Rebuilt on data cut at this row, so a formula that reads the run's later bars or its end date changes.
            built = rebuild(rows_ - 1)
            shape = (rows_, len(symbols))
            values = {key: np.broadcast_to(np.asarray(built[key], dtype=np.float64), shape) for key in columns}
            held = None if condition is None else _member(built[rows_key], shape)
            level_values = {name: np.asarray(built[key], dtype=np.float64)[:c + 1] for name, key in levels.items()}
        if trade:
            known = cut_trades(c)
            done = np.full((rows_, known.y.shape[1]), -1, dtype=np.int64)
            done[:c + 1] = known.done
            extra = {"done": done}
        else:
            known = labels(target, O[:c + 1], C[:c + 1], member[:c + 1], dates[:c + 1], symbols, meta,
                           H=None if H is None else H[:c + 1], L=None if L is None else L[:c + 1],
                           levels=level_values, default_tick=bool((item.get("options") or {}).get("rt_default_tick")))
            extra = {}
        y = np.full((rows_, known.y.shape[1]), np.nan)
        y[:c + 1] = known.y
        return fit(rows_, dataclasses.replace(known, y=y, **extra), values=values, held=held,
                   use_store=False)["pred"]

    cut: dict[str, Any] = {"status": "pass", "dates": [day(row) for row in rows], "first_change": None,
                           "reason": None}
    inputs = {key: pd.DataFrame(values, index=dates, columns=symbols) for key, values in (("O", O), ("C", C))}
    try:
        if not rows:
            cut.update(status="not run", reason=f"no forecast of a refit in the test window ({n} bars up to the test "
                       "end), so nothing to compare")
        elif levels and rebuild is None:
            cut.update(status="not run", reason="its Barrier level formulas must be rebuilt on history cut at each cut "
                       "date, which only a run through the engine does")
        elif trade and (rebuild is None or first_pass is None):
            cut.update(status="not run", reason="its primary must be backtested again on history cut at each cut "
                       "date, which only a run through the engine does")
        else:
            changed = _changed_trade_label(label, cut_trades, [cutoff_of[row] for row in rows], dates, symbols) \
                if trade else None
            if changed is not None:
                cut.update(status="fail", first_change=changed)
            else:
                check_column(alias, rerun, inputs, fresh, 0, "", tests=("cut",), cuts=rows)
    except CausalCheckError as exc:
        if exc.cell is None:
            if "needs at least" in str(exc):
                reason = f"the data has {n} bars up to the test end, too few for the cut test"
            elif exc.__cause__ is not None:
                reason = f"a fit on history cut at a cut date failed: {exc.__cause__}"
            else:
                reason = str(exc)
            cut.update(status="not run", reason=reason)
        else:
            cut.update(status="fail", first_change={**exc.cell, "full": _num(exc.cell["full"]),
                                                    "got": _num(exc.cell["got"])})
    audit["cut"] = cut
    return audit


def _changed_trade_label(label: Any, cut_trades: Any, cutoffs: Sequence[int], dates: Any,
                         symbols: Sequence[str]) -> dict[str, Any] | None:
    """The first label that differs between the full run (its labels complete by ``c``) and the primary backtested
    up to ``c`` (``cut_trades(c)``), for each cutoff ``c``, as the cut test's ``first_change``; None when all match.
    A label differs in its value or completion row, then in its trade's return (``outcome``, which the report's take
    or skip table scores; relative tolerance 1e-9)."""
    from photontest.learn.report import _num

    full_done = np.asarray(label.done)
    for c in cutoffs:
        known = cut_trades(int(c))
        mine = (full_done[:c + 1] >= 0) & (full_done[:c + 1] <= c)
        theirs = np.asarray(known.done) >= 0
        both = mine & theirs
        same = (mine == theirs) & np.where(both, (np.asarray(known.done) == full_done[:c + 1])
                                           & (known.y == label.y[:c + 1]), True)
        # Within the cut test's tolerance for forecasts (causal_check.RTOL): a cost read off the test end moves it.
        returns = np.where(both, np.isclose(known.outcome, label.outcome[:c + 1], rtol=1e-9, atol=1e-12), True)
        for ok, values, text in ((same, "y", "a trade label known by the cut date changed"),
                                 (returns, "outcome", "a trade return known by the cut date changed")):
            if not ok.all():
                row, j = (int(index) for index in np.argwhere(~ok)[0])
                stamp = dates[row]
                return {"symbol": str(symbols[j]),
                        "date": stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else str(stamp),
                        "full": _num(getattr(label, values)[row, j]) if mine[row, j] else None,
                        "got": _num(getattr(known, values)[row, j]) if theirs[row, j] else None,
                        "label": text}
    return None


def _blocks(value: Any) -> list[Mapping[str, Any]]:
    return [value] if isinstance(value, Mapping) else list(value or ())


def given_outputs(specs: Sequence[Mapping[str, Any]], given: Mapping[str, Any], dates: Any,
                  symbols: Sequence[str]) -> dict[str, np.ndarray]:
    """{alias: (D, N) float64}: each Learn column from ``options["learn_values"]``, aligned by date and symbol name.

    ``given`` maps every alias to one block or a list of blocks ``{"dates": [ISO text], "symbols": [names],
    "values": [[float, ...], ...]}`` (rows are dates). Later blocks win where they overlap. Cells no block names, and
    dates or symbols the run does not have, stay missing. A ValueError names an alias with no values or a block of
    the wrong shape.
    """
    import pandas as pd

    index = pd.DatetimeIndex(dates)
    columns = {str(symbol): j for j, symbol in enumerate(symbols)}
    by_alias = {str(alias).lower(): value for alias, value in dict(given or {}).items()}
    outputs: dict[str, np.ndarray] = {}
    for spec in specs:
        alias = str(spec["alias"])
        if alias.lower() not in by_alias:
            raise ValueError(f"Learn '{alias}': the given values (learn_values) have no entry for it")
        out = np.full((len(index), len(columns)), np.nan)
        for block in _blocks(by_alias[alias.lower()]):
            values = np.asarray(block["values"], dtype=np.float64)
            rows = index.get_indexer(pd.DatetimeIndex(list(block["dates"])))
            cols = np.asarray([columns.get(str(symbol), -1) for symbol in block["symbols"]], dtype=np.int64)
            if values.shape != (len(rows), len(cols)):
                raise ValueError(f"Learn '{alias}': given values of shape {values.shape} for {len(rows)} dates and "
                                 f"{len(cols)} symbols")
            keep_rows, keep_cols = rows >= 0, cols >= 0
            out[np.ix_(rows[keep_rows], cols[keep_cols])] = values[np.ix_(keep_rows, keep_cols)]
        outputs[alias] = out
    return outputs


def _clock(options: Mapping[str, Any]) -> Any:
    from photontest.timeframe import make_timeframe_config

    return make_timeframe_config(timeframe=str(options.get("timeframe") or "1d"),
                                 trading_days_per_year=int(options.get("trading_days_per_year", 252)),
                                 market=str(options.get("market", "equity") or "equity"),
                                 bars_per_session=options.get("bars_per_session"))


def learn_settings(specs: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each spec's resolved settings on the run's clock (``spec.resolve_settings``), with the run's
    ``session_boundary_time``: what ``run_learn`` fits with and the live layer predicts with."""
    from photontest.learn.spec import resolve_settings

    clock = _clock(dict(options or {}))
    out = []
    for spec in specs:
        settings = resolve_settings(spec, intraday=clock.is_intraday, trading_days_per_year=clock.trading_days_per_year,
                                    bars_per_session=clock.bars_per_session)
        settings["session_boundary_time"] = (options or {}).get("session_boundary_time")
        out.append(settings)
    return out


def run_learn(specs: Sequence[Mapping[str, Any]], features: Mapping[str, np.ndarray], O: np.ndarray, C: np.ndarray,
              member: np.ndarray, dates: Any, symbols: list[str], options: Mapping[str, Any],
              fits_out: dict[str, Any] | None = None, *, H: np.ndarray | None = None, L: np.ndarray | None = None,
              rebuild: Any = None, trades: Mapping[str, Any] | None = None, first_pass: Any = None
              ) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    """(outputs {alias: (D, N) float64, NaN from the test end on}, report block, info notes).

    ``features`` maps ``feature_library`` keys to (D, N) matrices on the whole panel; ``O``, ``C``, ``H``, ``L``
    (High and Low, read by a Barrier target only) and ``member`` (the universe) are the panel's; ``options`` are the
    run options (test window, ``timeframe``, ``trading_days_per_year``, ``bars_per_session``,
    ``session_boundary_time``, ``instrument_metadata_by_symbol``, ``learn_export_path``, ``learn_audit``). A
    ValueError names the Learn item. ``fits_out`` (the live fit command, ``photontest.learn.publish``), when given,
    receives for each alias the last two refits (``walk_forward``'s ``fits``) with the resolved settings, the target
    kind and the panel's symbols and dates. ``features`` also holds each Barrier formula level
    (``__learn_level__<i>_up`` and ``_down``). ``rebuild(cut_row)`` (the engine's, for the audit) returns every
    ``feature_library`` key computed again on the run's data cut after ``cut_row``; the audit's cut test of an item
    with formula levels or a trade target uses it. ``trades`` maps each trade target's primary to its first pass
    (``primary_trades``), whose trades become the labels (``targets.trade_labels``); ``first_pass(name, stop)`` runs
    the first pass again on the data cut after row ``stop - 1``, for the audit's cut test.
    """
    import pandas as pd

    from photontest.learn import fit as fit_module
    from photontest.learn.report import learn_block
    from photontest.learn.targets import labels, parse_target, test_end_stop, trade_labels

    options = dict(options or {})
    dates = pd.DatetimeIndex(dates)
    O = np.asarray(O, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    shape = C.shape
    member = _member(member, shape)
    stop = test_end_stop(dates, options)
    clock = _clock(options)
    meta = dict(options.get("instrument_metadata_by_symbol") or {})
    names = [str(symbol) for symbol in symbols]
    audit = options.get("learn_audit")
    if audit is not None:
        _check_audit_options(audit)
    shift = int(clock.periods_per_year)   # one year of bars
    audits = []
    cut_dates = dates[:stop]
    cut_member = np.ascontiguousarray(member[:stop])
    outputs: dict[str, np.ndarray] = {}
    items = []
    prices: dict[str, np.ndarray] = {}   # High and Low up to the test end, made only for a Barrier target
    for i, (spec, settings) in enumerate(zip(specs, learn_settings(specs, options))):
        alias = str(spec["alias"])
        columns = {}
        for j in range(len(settings["features"])):
            values = np.asarray(features[_key(i, j)], dtype=np.float64)
            if values.shape != shape:
                raise ValueError(f"Learn '{alias}' feature {j + 1}: values of shape {values.shape}, not {shape}")
            columns[_key(i, j)] = values[:stop]
        rows = None
        if spec.get("rows"):
            rows = np.ascontiguousarray(_member(features[_rows_key(i)], shape)[:stop])
        target = parse_target(settings["target"])
        if target.kind == "barrier" and not prices and H is not None and L is not None:
            prices = {"H": np.asarray(H[:stop]), "L": np.asarray(L[:stop])}   # their own precision: see labels
        hl = prices if target.kind == "barrier" else {}
        level_keys = {name: _level_key(i, name) for name in spec.get("levels") or {}}
        level_values = {}
        for name, key in level_keys.items():
            values = np.asarray(features[key], dtype=np.float64)
            if values.shape != shape:
                raise ValueError(f"Learn '{alias}' level {name}: values of shape {values.shape}, not {shape}")
            level_values[name] = values[:stop]
        first = None
        if target.primary is not None:
            first = next((value for name, value in dict(trades or {}).items()
                          if name.casefold() == target.primary.casefold()), None)
            if first is None:
                raise ValueError(f"Learn '{alias}': no first pass of the primary '{target.primary}' was run")
        try:
            if first is not None:
                label = trade_labels(target, first, O[:stop], C[:stop], cut_member, cut_dates, names, meta)
            else:
                label = labels(target, O[:stop], C[:stop], cut_member, cut_dates, names, meta, **hl,
                               default_tick=bool(options.get("rt_default_tick")),
                               **({"levels": level_values} if level_values else {}))
            fitted = fit_module.walk_forward(columns, label, cut_member, cut_dates, settings, model=settings["model"],
                                             seed=settings["seed"], **({} if rows is None else {"rows": rows}),
                                             **({"last_fits": 2} if fits_out is not None else {}))
        except ValueError as exc:
            raise ValueError(f"Learn '{alias}': {str(exc).removeprefix('Learn: ')}") from exc
        if fits_out is not None:
            fits_out[alias] = {"fits": fitted.pop("fits"), "settings": settings, "kind": target.kind, "symbols": list(names), "dates": cut_dates}
        pred = np.full(shape, np.nan)
        pred[:stop] = fitted["pred"]
        outputs[alias] = pred
        items.append({"settings": settings, "fit": fitted, "labels": label, "dates": cut_dates, "options": options,
                      "member": cut_member, "rows": rows,
                      **({"nw_lag": fit_module.label_lag(label), "primary": {
                          key: first[key] for key in ("primary", "core", "fallback")}} if first is not None else {})})
        if audit is not None:
            try:
                audits.append(_audit({**items[-1], "member": cut_member, "rows": rows}, columns, O[:stop], C[:stop],
                                     names, meta, shift, **hl, levels=level_keys, rows_key=_rows_key(i),
                                     rebuild=rebuild, first_pass=None if first is None or first_pass is None else (
                                         lambda cut, name=target.primary: first_pass(name, cut))))
            except ValueError as exc:
                raise ValueError(f"Learn '{alias}' audit: {str(exc).removeprefix('Learn: ')}") from exc
    block = learn_block(items)
    for entry, item_audit in zip(block["items"], audits):
        entry["audit"] = item_audit
    if options.get("learn_export_path"):
        _export(options["learn_export_path"], outputs, dates, names, stop, clock.is_intraday)
    return outputs, block, _notes(block)
