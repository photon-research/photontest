"""The per-run producer plan: which parts of a base-clock strategy [PY] evaluates on a producer clock.

With expression clock bindings (Data items, timeframe Externs, sessions, DailySetup:
source_clock.has_expression_clock_bindings), [PY]'s ``expression_preparation._prepare_strategy_clock_expressions``
rewrites every base-clock strategy field: it inlines the Library (``_expand_library_aliases``), substitutes the
static scalars (parameters and the Data items that fold to a number), names the prepared indicators
(``compiler.lower_indicator_calls``), binds Data items and timeframe Externs to producer requests (``bind_contexts``)
and moves every market-pure part onto the strategy's own producer (``_rewrite_clock_market_nodes``). A request is
evaluated on its producer bars; a request on the same producer reads it raw, everything else reads its published
values (``broadcast_completed_period_values``: NaN where the symbol has no producer bar).

This module runs that rewrite with [PY]'s own helpers, in [PY]'s order, before any matrix exists. Only
``bind_contexts``, ``register`` and the clock naming are closures inside [PY]'s pass; they are mirrored here
(``_Binder``) and pinned by ``tests/test_rust_producer_plan.py``, which compares the rewritten fields and Library
with [PY]'s own pass, name for name.

Scope: base-clock strategies (the test clock, no named Session). Strategies on another clock keep the lowering's
own clock path (lower.py ``self.clock``).
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from photontest import expr_ast as A

DECISION_PREFIX = "__strategy_clock_decision_"


@dataclass(frozen=True)
class Request:
    """A producer request: ``node`` on the producer named ``key`` ([PY]'s clock key)."""

    name: str
    key: str
    node: A.Expr
    # The authored bar size and Session of the producer (a Data item's or a timeframe Extern's); None: the reading
    # strategy's own clock
    bar_size: str | None = None
    session: str = ""
    # A Data item read from its DataValueFile: the item's name
    value_file: str | None = None


@dataclass
class ProducerPlan:
    # Per strategy: the fields [PY] rewrote (field -> rewritten AST); None when [PY] leaves the strategy alone or it
    # is not on the base clock
    fields: list[dict[str, A.Expr] | None]
    requests: dict[str, Request] = field(default_factory=dict)  # by lower-case name
    # [PY]'s rewritten Library: only the items whose text changed (key -> text)
    library: dict[str, str] = field(default_factory=dict)
    context_bindings: bool = False
    # Per strategy: the decision gate [PY] puts in front of EntrySetup, ExitRule and SetupSkip (scheduled clocks)
    gates: list[str | None] = field(default_factory=list)
    # The calls lower_indicator_calls named (ma_5 -> MA(C, 5)), by lower-case name: the lowering reads each as the
    # prepared indicator it names (an *_avail alias is the lowering's own helper)
    indicator_calls: dict[str, A.Expr] = field(default_factory=dict)

    def request(self, name: str) -> Request | None:
        return self.requests.get(str(name).lower())


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _clock_name(bar_size: str, *parts: str) -> str:
    digest = _digest("\0".join((bar_size, *parts)))  # not inside the f-string: Python 3.10 and 3.11 allow no backslash there
    return f"__strategy_clock_{bar_size}_{digest}"


class _Binder:
    """[PY]'s ``bind_contexts``, ``register``, ``ensure_clock`` and ``recursive_data_name`` (expression_preparation.py
    ``_prepare_strategy_clock_expressions``), without the clock plans they build: only the names and ASTs."""

    def __init__(self, definitions: Mapping[str, Any], library_asts: Mapping[str, A.Expr],
                 static_data_scalars: Mapping[str, Any], parameters: Mapping[str, Any], preserved: set[str],
                 scheduled: bool):
        self.definitions = definitions
        self.data_names = {str(name).lower(): name for name in definitions}
        self.library_asts = library_asts
        self.static_data_scalars = static_data_scalars
        self.parameters = parameters
        self.preserved = preserved
        self.scheduled = scheduled
        self.requests: dict[tuple[str, str], Request] = {}
        self.indicator_calls: dict[str, A.Expr] = {}

    def lower_indicators(self, ast: A.Expr) -> A.Expr:
        """compiler.lower_indicator_calls, remembering the call behind each name it gives."""
        from photontest.engine.compiler import lower_indicator_calls

        for node in A.walk(ast):
            if isinstance(node, A.FuncCall):
                named = lower_indicator_calls(node, preserve_names=self.preserved)
                if isinstance(named, A.Variable) and not named.name.lower().endswith("_avail"):
                    self.indicator_calls.setdefault(named.name.lower(), node)
        return lower_indicator_calls(ast, preserve_names=self.preserved)

    def ensure_clock(self, value: str, view: Any = None) -> str:
        from photontest.engine.strategy_clock import _normalize_timeframe_code, normalize_strategy_bar_size

        size = _normalize_timeframe_code(value, field_name="Data/Extern BarSize")
        if not self.scheduled:
            return normalize_strategy_bar_size(size)
        if view:
            # [PY] keys a Session clock by its resolved windows; the plan only needs a distinct name
            return size + "_session_" + _digest(str(view))[:10]
        return size

    def register(self, bar_size: str, node: A.Expr, *, preferred_name: str | None = None,
                 source: tuple[str | None, str] = (None, ""), value_file: str | None = None,
                 clock_read: bool = False) -> str:
        from photontest.engine.expression_preparation import _clock_request_key

        canonical = _clock_request_key(node, preferred_name, clock_read)
        key = (bar_size, canonical)
        if key not in self.requests:
            if preferred_name is None:
                preferred_name = _clock_name(bar_size, canonical)
            self.requests[key] = Request(preferred_name, bar_size, node, source[0], source[1], value_file)
        return self.requests[key].name

    @staticmethod
    def recursive_data_name(bar_size: str, data_key: str) -> str:
        return _clock_name(bar_size, "data", data_key)

    def _timeframe_extern(self, node: A.Expr) -> tuple[str, str, A.Expr] | None:
        if not (isinstance(node, A.FuncCall) and node.name.lower() == "extern" and len(node.args) == 2):
            return None
        selector = node.args[0]
        if isinstance(selector, A.UnaryOp) and selector.op == "~":
            if not isinstance(selector.operand, A.Variable):
                raise ValueError("timeframe Extern requires a named timeframe")
            return self.ensure_clock(selector.operand.name), selector.operand.name, node.args[1]
        return None

    def bind(self, node: A.Expr, seen: frozenset[str] = frozenset(), view: Any = None,
             recursive_names: Mapping[str, str] | None = None, lagged_self: frozenset[str] = frozenset(),
             *, library_clock: str | None = None) -> A.Expr:
        from photontest.engine.expression_preparation import (
            _clock_is_market_pure, _expand_library_aliases, _is_runtime_extern,
        )
        from photontest.engine.library import build_scalar_env, substitute_scalars
        from photontest.expr_parser import parse_expression

        recursive_names = recursive_names or {}
        inner, offsets = node, []
        while isinstance(inner, A.Offset):
            offsets.append(inner.n)
            inner = inner.expr
        foreign = self._timeframe_extern(inner)
        if foreign is not None:
            size, authored, expression = foreign
            for offset in reversed(offsets):
                expression = A.Offset(expression, offset)
            return A.Variable(self.register(size, self.bind(expression, seen, recursive_names=recursive_names,
                                                            lagged_self=lagged_self), source=(authored, ""),
                                            clock_read=True))
        if isinstance(node, A.Variable) and node.name.lower() in self.data_names:
            key = node.name.lower()
            if key in seen:
                if key in lagged_self and key in recursive_names:
                    return A.Variable(recursive_names[key])
                raise ValueError(f"cyclic Data definition {node.name!r}")
            definition = self.definitions[self.data_names[key]]
            if (not isinstance(definition, Mapping) or not {"expression", "bar_size"} <= set(definition)
                    or set(definition) - {"expression", "bar_size", "session", "value_file"}):
                raise ValueError(f"invalid Data definition {node.name!r}")
            producer_view = definition.get("session", view)
            producer_clock = self.ensure_clock(definition["bar_size"], producer_view)
            request_name = self.recursive_data_name(producer_clock, key)
            source = (definition["bar_size"], str(definition.get("session") or view or ""))
            if "value_file" in definition:
                from photontest.data_value_files import parse_data_value_tags

                parse_data_value_tags(definition["expression"])
                producer = A.Variable(f"__external_value_{request_name}")
                value_file = key
            else:
                expression = _expand_library_aliases(parse_expression(definition["expression"]), self.library_asts)
                scalars = build_scalar_env({}, dict(self.parameters), referenced_asts={key: expression})
                scalars.update(self.static_data_scalars)
                expression = self.lower_indicators(substitute_scalars(expression, scalars))
                if not _clock_is_market_pure(expression):
                    raise ValueError(f"Data definition {node.name!r} must be a market expression")
                producer = self.bind(expression, seen | {key}, producer_view, {**recursive_names, key: request_name})
                value_file = None
            data = A.Variable(self.register(producer_clock, producer, preferred_name=request_name,
                                            source=source, value_file=value_file))
            if library_clock is not None and library_clock != producer_clock:
                return A.Variable(self.register(producer_clock, data, source=source, clock_read=True))
            return data

        def bind_child(child: A.Expr) -> A.Expr:
            return self.bind(child, seen, view, recursive_names, lagged_self, library_clock=library_clock)

        if isinstance(node, (A.BinOp, A.Compare)):
            return type(node)(node.op, bind_child(node.left), bind_child(node.right))
        if isinstance(node, A.UnaryOp):
            return A.UnaryOp(node.op, bind_child(node.operand))
        if isinstance(node, A.Offset):
            return A.Offset(self.bind(node.expr, seen, view, recursive_names, seen, library_clock=library_clock),
                            bind_child(node.n))
        if isinstance(node, A.FuncCall):
            if _is_runtime_extern(node):
                return node
            return A.FuncCall(node.name, tuple(bind_child(arg) for arg in node.args))
        if isinstance(node, A.CrossAgg):
            return A.CrossAgg(node.func, tuple(bind_child(arg) for arg in node.args))
        return node


def _static_data_scalars(definitions: Mapping[str, Any], library: Mapping[str, Any],
                         library_asts: Mapping[str, A.Expr], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """[PY]'s ``static_data_scalars``: the Data items that fold to a number."""
    from photontest.engine.expression_preparation import _expand_library_aliases
    from photontest.engine.library import _try_const_fold, build_scalar_env, substitute_scalars
    from photontest.expr_parser import parse_expression

    asts: dict[str, A.Expr] = {}
    for name, definition in definitions.items():
        if not isinstance(definition, Mapping) or "expression" not in definition or "value_file" in definition:
            continue
        asts[str(name)] = _expand_library_aliases(parse_expression(definition["expression"]), library_asts)
    scalars = build_scalar_env(dict(library), dict(parameters), referenced_asts={**library_asts, **asts})
    out: dict[str, Any] = {}
    pending = dict(asts)
    for _ in range(len(pending)):
        progressed = False
        for name, expression in list(pending.items()):
            candidate = _try_const_fold(substitute_scalars(expression, scalars))
            if not isinstance(candidate, A.Number):
                continue
            raw = float(candidate.value)
            value = int(raw) if raw.is_integer() else raw
            out[str(name).lower()] = scalars[str(name).lower()] = value
            pending.pop(name, None)
            progressed = True
        if not progressed:
            break
    return out


def build_plan(strategies: list[Any], library: Mapping[str, Any], options: Mapping[str, Any], *,
               on_base: list[bool], scheduled: bool, first_observed: bool, test_key: str,
               input_fields: tuple[str, ...] = (), unscheduled: tuple[bool, ...] | None = None) -> ProducerPlan | None:
    """[PY]'s rewrite of the base-clock strategies (``on_base``) and the Library, or None when [PY] rewrites
    nothing (no expression clock bindings and no clock context).

    ``scheduled``: [PY] runs a clock context (an intraday test with bindings); ``first_observed``: that context has
    no declared calendar; ``test_key``: the test plan's clock key there; ``unscheduled``: run.py's E.4 flags (the
    strategies [PY] leaves on the single-clock path)."""
    from photontest.dsl_field_contract import get_preparable_expression_fields
    from photontest.engine.expression_preparation import (
        _BASE_CLOCK_RUNTIME_FIELDS, _clock_is_market_pure, _expand_library_aliases, _reject_explicit_clock_forms,
        _reject_observed_forecasts, _rewrite_clock_market_nodes,
    )
    from photontest.engine.library import build_scalar_env, substitute_scalars
    from photontest.engine.source_clock import expression_has_clock_context, has_expression_clock_bindings
    from photontest.engine.strategy_clock import normalize_strategy_bar_size
    from photontest.expr_parser import parse_expression
    from photontest.order_timing import normalize_exit_order_time

    context = {**dict(options), "library": dict(library)}
    context_bindings = has_expression_clock_bindings(strategies, context)
    real_bindings = has_expression_clock_bindings(
        [strategy for strategy in strategies if not getattr(strategy, "is_tracker", False)], context)
    if not context_bindings and not scheduled:
        # [PY] rewrites nothing outside a clock context without bindings; inside one (mixed decision clocks) it
        # prepares every test-clock strategy on that clock, bindings or not
        return None
    definitions = dict(options.get("data_definitions") or {})
    parameters = dict(options.get("parameters") or {})
    library_asts = {str(key): parse_expression(value) for key, value in library.items()
                    if isinstance(value, str) and value.strip()}
    texts = [*map(str, library.values()), *map(str, definitions.values()),
             *(str(getattr(strategy, name, "") or "") for strategy in strategies
               for name in get_preparable_expression_fields())]
    if any("__rts_symref_" in text for text in texts):
        raise NotImplementedError("static RealTest symbol references in a clock-prepared run")
    data_names = {str(name).lower(): name for name in definitions}
    if len(data_names) != len(definitions):
        raise ValueError("Data names must be unique ignoring case")
    if data_names.keys() & {str(name).lower() for name in library}:
        raise ValueError("Data and Library names must be distinct")
    preserved = {*data_names, *(str(name).lower() for name in input_fields
                                if str(name).lower() not in {"o", "h", "l", "c", "v"})}
    static = _static_data_scalars(definitions, library, library_asts, parameters)
    binder = _Binder(definitions, library_asts, static, parameters, preserved, scheduled)
    expression_fields = get_preparable_expression_fields()
    gate_fields = {"entry_setup", "exit_rule", "setup_skip"}
    plan = ProducerPlan(fields=[], context_bindings=context_bindings)
    skipped = tuple(unscheduled or (False,) * len(strategies))
    for strategy, base, skip in zip(strategies, on_base, skipped):
        own = context_bindings if getattr(strategy, "is_tracker", False) else real_bindings
        bar_size = test_key if scheduled else (normalize_strategy_bar_size(getattr(strategy, "bar_size", None))
                                               or "daily")
        each_bar = bool(getattr(strategy, "entry_skip_each_bar", False))
        if skip or (not base and not each_bar) or (not scheduled and bar_size == "daily" and not own):
            plan.fields.append(None)
            plan.gates.append(None)
            continue
        name = str(getattr(strategy, "name", "strategy"))
        updates: dict[str, A.Expr] = {}
        # a strategy on its own clock keeps the lowering's clock path; only its EntrySkipEachBar formula runs on the
        # test clock, which [PY] prepares for every owner alike
        gate = f"{DECISION_PREFIX}{bar_size}" if scheduled and base else None
        # an event owner's target formulas are planned as a target quantity_expr, under their own field names
        from photontest.dsl_field_contract import target_event_formulas
        for key, field_name, source in [*((name, name, getattr(strategy, name, None)) for name in expression_fields),
                                        *((key, "quantity_expr", text) for key, text in target_event_formulas(strategy))]:
            if not isinstance(source, str) or not source.strip():
                continue
            if not base and field_name != "entry_skip":
                continue
            ast = _expand_library_aliases(parse_expression(source), library_asts)
            authored = ast
            scalars = build_scalar_env({}, parameters, referenced_asts={field_name: ast})
            scalars.update(static)
            ast = binder.lower_indicators(substitute_scalars(ast, scalars))
            if first_observed:
                _reject_observed_forecasts(ast, f"strategy {name!r} field {field_name!r}", input_fields)
            _reject_explicit_clock_forms(ast, strategy=name, field=field_name)
            if field_name == "entry_skip" and getattr(strategy, "entry_skip_each_bar", False):
                bound = binder.bind(ast, view=None)
                if bound != ast or expression_has_clock_context(authored):
                    if not scheduled:
                        raise ValueError(f"strategy {name!r}: EntrySkipEachBar with a Data item, "
                                         "Extern(~...) or a calendar value needs an intraday test")
                    updates[key] = _rewrite_clock_market_nodes(bound, bar_size=test_key,
                                                                      register=binder.register)
                continue
            bound = binder.bind(ast, view=None)
            if (field_name in _BASE_CLOCK_RUNTIME_FIELDS and bound == ast
                    and not expression_has_clock_context(authored)):
                continue
            ast = bound
            if field_name == "daily_setup":
                if not _clock_is_market_pure(ast):
                    raise ValueError("DailySetup must be a market expression")
                # [PY] reads the request through its prior-session gate (<name>_prior_session); the lowering keeps
                # its own DailySetup gate and reads the request on the Daily clock
                updates[key] = A.Variable(binder.register(binder.ensure_clock("1d"), ast, source=("1d", "")))
                continue
            source_phase_exit = False
            if field_name in {"exit_limit", "exit_stop"}:
                timing_field = f"{field_name}_time"
                default = normalize_exit_order_time(options.get(timing_field), default="intraday",
                                                    field_name=timing_field)
                timing = normalize_exit_order_time(getattr(strategy, timing_field, None), default=default,
                                                   field_name=timing_field)
                source_phase_exit = timing in {"this_close", "next_open", "next_close"}
            if not source_phase_exit:
                ast = _rewrite_clock_market_nodes(ast, bar_size=bar_size, register=binder.register)
            if field_name in gate_fields and gate is not None:
                ast = A.BinOp("&", A.Variable(gate), ast)
            updates[key] = ast
        plan.fields.append(updates if base or updates else None)
        plan.gates.append(gate)
    for key, expression in (library_asts if context_bindings else {}).items():
        bound = binder.bind(_expand_library_aliases(expression, library_asts), library_clock=test_key)
        if bound != expression:
            plan.library[key] = A.ast_to_string(bound)
    plan.requests = {request.name.lower(): request for request in binder.requests.values()}
    plan.indicator_calls = binder.indicator_calls
    return plan
