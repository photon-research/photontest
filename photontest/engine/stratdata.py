"""Causal, end-of-test-period StratData storage (native evidence pending)."""
from dataclasses import fields, replace
import math
import re

import numpy as np

from photontest.dsl_field_contract import (REALTEST_RUNTIME_NAMES, STRATEGY_EXPRESSION_FIELDS, TARGET_EVENT_FIELDS,
                                           target_event_formulas)
from photontest.expr_ast import Expr, Variable, Number, FuncCall, Offset, CrossAgg, String, walk, ast_to_string
from photontest.expr_eval import BarContext, eval_scalar, _SCALAR_FUNCTIONS
from photontest.expr_parser import parse_expression
from photontest.expr_constants import OHLCV_BASES, SPECIAL_NAME_SET
from photontest.normalize import normalize_expression
from photontest.engine.indicator_registry import INDICATOR_REGISTRY, postprocess_signature
from photontest.engine.library import substitute_scalars


# These are summary-level aliases already supported by the runtime scope evaluator.
SUMMARY_NAMES = {name.lower() for name in REALTEST_RUNTIME_NAMES} | {
    "equity", "cash", "poscount", "pendingcount",
    "longexp", "shortexp", "netexp", "grossexp", "strategym2m",
}
CONSUMER_FIELDS = {
    "entry_setup", "setup_score", "setup_skip", "max_setups", "quantity_expr",
    "exit_rule", "exit_limit", "exit_stop", "futures_margin", "roll_cost",
}


def _map_children(node, transform):
    updates = {}
    for field in fields(node):
        value = getattr(node, field.name)
        if isinstance(value, Expr):
            updates[field.name] = transform(value)
        elif isinstance(value, tuple):
            updates[field.name] = tuple(transform(item) if isinstance(item, Expr) else item for item in value)
    return replace(node, **updates)


def legacy_equity(text: str) -> str:
    """StratData keeps its own end-of-period summary history: its S.Equity (also S.Equity[k]) is that history's
    equity, not the trading formulas' statistics series (strategy_numbers.STATISTIC_SERIES)."""
    return re.sub(r"(?<![\w.])S\.Equity(?![\w.])", "equity", text, flags=re.IGNORECASE)


def _validate(node, names, *, same_period=None, lag=0):
    if isinstance(node, Variable):
        low = node.name.lower()
        if low not in names | {"true", "false", "nan"}:
            raise ValueError(f"StratData unsupported symbol or identifier {node.name!r}")
        if same_period is not None and lag == 0:
            same_period.add(low)
    elif isinstance(node, Offset):
        if not isinstance(node.n, Number) or not math.isfinite(node.n.value) or node.n.value < 0 or int(node.n.value) != node.n.value:
            raise ValueError("StratData offsets require constant nonnegative integers; look-ahead is unsupported")
        _validate(node.expr, names, same_period=same_period, lag=lag + int(node.n.value))
    elif isinstance(node, (CrossAgg, String)):
        raise ValueError("StratData unsupported cross-sectional or string expression")
    else:
        if isinstance(node, FuncCall):
            signature = postprocess_signature(node.name.lower(), node.args)
            if signature is not None:
                # Reject implicit market inputs; C exists only as an internal
                # availability mask for native MA/Sum, never as a price source.
                _validate(signature[0], names - {key.lower() for key in OHLCV_BASES},
                          same_period=same_period, lag=lag)
        if isinstance(node, FuncCall) and node.name.lower() in {
            "ma", "sma", "avg", "highest", "lowest", "hhv", "llv", "stddev", "ref"
        } and len(node.args) != 2:
            raise ValueError("StratData indicators require an explicit stored series and period")
        if isinstance(node, FuncCall) and (
            node.name.lower() not in _SCALAR_FUNCTIONS
            and postprocess_signature(node.name.lower(), node.args) is None
            and node.name.lower() not in {"highest", "lowest", "hhv", "llv", "ma", "sma", "avg", "stddev", "ref", "cross"}
        ):
            raise ValueError(f"StratData unsupported function {node.name!r}")
        for field in fields(node):
            value = getattr(node, field.name)
            for child in value if isinstance(value, tuple) else (value,):
                if isinstance(child, Expr):
                    _validate(child, names, same_period=same_period, lag=lag)


class StratData:
    def __init__(self, definitions, parameters=None, *, capacity=0, use_available_bars=False,
                 roc_use_available_bars=False):
        if not isinstance(definitions, dict):
            raise ValueError("StratData requires a named formula mapping")
        self.parameters = {str(name).lower(): float(value) for name, value in (parameters or {}).items()
                           if isinstance(value, (int, float)) and math.isfinite(value)}
        self.formulas = {}
        for name, value in definitions.items():
            low = str(name).lower()
            reserved = (SUMMARY_NAMES | self.parameters.keys() | _SCALAR_FUNCTIONS.keys()
                        | INDICATOR_REGISTRY.keys() | SPECIAL_NAME_SET | {key.lower() for key in OHLCV_BASES})
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,79}", str(name)) or low in self.formulas or low in reserved:
                raise ValueError(f"StratData duplicate or reserved item name {name!r}")
            ast = parse_expression(normalize_expression(legacy_equity(str(value)), source="realtest",
                                                        resolve_functions=True))
            self.formulas[low] = substitute_scalars(ast, self.parameters)
        names = self.formulas.keys() | self.parameters.keys() | SUMMARY_NAMES
        dependencies = {}
        for name, ast in self.formulas.items():
            same_period = set()
            _validate(ast, names, same_period=same_period)
            dependencies[name] = same_period & self.formulas.keys()
        self.order = []
        pending = dict(dependencies)
        while pending:
            ready = [name for name, deps in pending.items() if not deps & pending.keys()]
            if not ready:
                raise ValueError("StratData same-period dependency cycle: " + ", ".join(pending))
            for name in ready:
                self.order.append(name)
                pending.pop(name)
        self.stat_names = {node.name for ast in self.formulas.values() for node in walk(ast)
                           if isinstance(node, Variable) and node.name.lower() in SUMMARY_NAMES}
        self.previous_stats = {name: "rt" + name[6:] for name in self.stat_names if name.startswith("rtprev")}
        self.stat_names |= set(self.previous_stats.values())
        self.rows = []
        self.values = {}
        self.capacity = int(capacity)
        self.use_available_bars = bool(use_available_bars)
        self.roc_use_available_bars = bool(roc_use_available_bars)
        self.available_mask = np.ones(max(1, self.capacity))

    def uses(self, node):
        return any(isinstance(item, Variable) and item.name.lower() in self.formulas for item in walk(node))

    def read_completed(self, scope, expression, formula_bar):
        """Native check pending: item[0] is the latest finished period at this moment.

        A delayed setup additionally caps visibility at its decision bar. Offsets
        then count stored test periods, including for strategies on a slower clock.
        """
        last = int(np.searchsorted(self.rows, formula_bar, side="right")) - 1
        _validate(expression, self.formulas.keys() | self.parameters.keys())
        expression = substitute_scalars(expression, self.parameters)
        if last < 0:
            arrays = {name: np.array([np.nan]) for name in self.formulas}
            arrays.update({name: np.array([value]) for name, value in self.parameters.items()})
            return float(eval_scalar(expression, self._context(arrays, 0)))
        arrays = {name: values[:last+1] for name, values in self.values[scope.lower()].items()}
        return float(eval_scalar(expression, self._context(arrays, last)))

    def _context(self, arrays, bar):
        # The shared native MA/Sum primitives use C only as a physical-bar
        # availability mask. Every stored test period is present; no price exists.
        arrays = {**arrays, "C": self.available_mask[:bar+1]}
        return BarContext(data={name: values[bar] for name, values in arrays.items()},
                          data_arrays=arrays, bar=bar, use_available_bars=self.use_available_bars,
                          roc_use_available_bars=self.roc_use_available_bars)

    def finish_period(self, row, scopes, statistic):
        """Publish only after fills, close marks and accounting have completed."""
        period = len(self.rows)
        for scope in scopes:
            if scope.lower() not in self.values:
                self.values[scope.lower()] = {
                    name: np.full(self.capacity, np.nan) for name in
                    self.formulas.keys() | self.parameters.keys() | self.stat_names}
            history = self.values[scope.lower()]
            for name, value in self.parameters.items():
                history[name][period] = value
            for name in self.stat_names:
                if name not in self.previous_stats:
                    history[name][period] = float(period + 1) if name == "rtnumber" else statistic(scope, name)
            for name, base in self.previous_stats.items():
                history[name][period] = history[base][period-1] if period else np.nan
            # The current period is available to dependencies, but not to consumers
            # until every scope and formula has finished.
            for name in self.order:
                arrays = {key: values[:period+1] for key, values in history.items()}
                history[name][period] = float(eval_scalar(self.formulas[name], self._context(arrays, period)))
        self.rows.append(int(row))


def prepare_stratdata(strategies, options):
    """Bind authored names to the existing runtime Extern path before preparation."""
    if not options.get("strat_data"):
        return strategies
    program = StratData(options["strat_data"], options.get("parameters"))
    names = program.formulas.keys() | program.parameters.keys()
    scopes = {strategy.name.lower() for strategy in strategies} | {"combined"}
    groups = options.get("stats_groups") or {}
    if isinstance(groups, dict):
        scopes.update(str(name).lower() for name in groups)
    else:
        scopes.update(str(group["name"]).lower() for group in groups)
    library = dict(options.get("library") or {})
    aliases = {str(name).lower(): parse_expression(normalize_expression(value))
               for name, value in library.items() if isinstance(value, str)}
    runtime_aliases = {name for name, ast in aliases.items() if program.uses(ast)}
    for _ in range(len(aliases)):
        runtime_aliases |= {name for name, ast in aliases.items() if any(
            isinstance(item, Variable) and item.name.lower() in runtime_aliases for item in walk(ast))}

    def expand(node, seen=frozenset()):
        if isinstance(node, Variable) and node.name.lower() in runtime_aliases:
            name = node.name.lower()
            if name in seen:
                raise ValueError("StratData cyclic Library dependency")
            return expand(aliases[name], seen | {name})
        return _map_children(node, lambda child: expand(child, seen))

    def bind(node, owner):
        if isinstance(node, FuncCall) and node.name.lower() == "extern" and program.uses(node):
            if len(node.args) != 2 or not isinstance(node.args[0], Variable) or not node.args[0].name.startswith("@") or node.args[0].name[1:].lower() not in scopes:
                raise ValueError("StratData Extern requires a fixed strategy, StatsGroup or Combined scope")
            _validate(node.args[1], names)
            return node
        if program.uses(node):
            variables = {item.name.lower() for item in walk(node) if isinstance(item, Variable)}
            if variables <= names | {"true", "false", "nan"}:
                _validate(node, names)
                return FuncCall("extern", (Variable("@" + owner), node))
            if isinstance(node, Offset) or isinstance(node, FuncCall) and node.name.lower() not in _SCALAR_FUNCTIONS:
                raise ValueError("StratData history/indicators cannot mix symbol data or live statistics with stored items")
        return _map_children(node, lambda child: bind(child, owner))

    rewritten = []
    for strategy in strategies:
        updates = {}
        events = dict(getattr(strategy, "target_events", None) or {})
        for field, value in [*((name, getattr(strategy, name, None)) for name in STRATEGY_EXPRESSION_FIELDS),
                             *target_event_formulas(strategy)]:
            if not isinstance(value, str) or not value.strip():
                continue
            ast = expand(parse_expression(normalize_expression(value)))
            if program.uses(ast):
                # an event formula is a target quantity_expr
                if field not in CONSUMER_FIELDS and field not in TARGET_EVENT_FIELDS.values():
                    raise ValueError(f"StratData is unsupported in {field}")
                text = ast_to_string(bind(ast, strategy.name))
                event = next((e for e, name in TARGET_EVENT_FIELDS.items() if name == field), None)
                if event is None:
                    updates[field] = text
                else:
                    events[event] = text
                    updates["target_events"] = events
        rewritten.append(replace(strategy, **updates) if updates else strategy)
    options["library"] = {name: value for name, value in library.items() if str(name).lower() not in runtime_aliases}
    return rewritten
