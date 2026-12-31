"""Lower normalized strategies to the Rust core's IR (spec section 2).

One hash-consed graph for the portfolio. Phase 1 recognises and classifies every node; an operation the Rust core
does not implement yet makes the run fall back (``RustUnsupported``), and the census counts it.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import functools
import math
import operator
import re
from typing import Any

from photontest import expr_ast as A
from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, target_event_formulas
from photontest.engine.rust.dispatch import not_live
from photontest.engine.rust.pieces import in_pieces
from photontest.engine.rust.producer_plan import DECISION_PREFIX
from photontest.expr_eval import window_count_is_runtime
from photontest.engine.strategy_clock import _BAR_SIZE_ALIASES, _DECISION_TIMEFRAME_ALIASES, _LEGACY_BAR_SIZE_CODES

IR_VERSION = 2
# group_<cap>: a formula StatsGroup cap (or a book-reading MaxEntries rule) placed on its first member
# (spec._group_cap_formulas)
GROUP_CAP_FIELDS: tuple[str, ...] = ("group_max_positions", "group_max_gross_exposure", "group_max_net_exposure",
                                     "group_min_net_exposure", "group_max_entries")
LOWERED_FIELDS: tuple[str, ...] = (*STRATEGY_EXPRESSION_FIELDS, "daily_setup", "max_new_positions", *GROUP_CAP_FIELDS)


def is_max_new_field(name: str) -> bool:
    """A MaxNewPos formula field: max_new_positions, or max_new_positions_<k> on a strategy that is the first member
    of several StatsGroups with a formula (spec._max_new_formulas, one field per group)."""
    return name == "max_new_positions" or name.startswith("max_new_positions_")


def lowered_fields(strategy: Any) -> tuple[str, ...]:
    """LOWERED_FIELDS and the strategy's further MaxNewPos formula fields."""
    return (*LOWERED_FIELDS, *(name for name in (getattr(strategy, "_max_new_fields", None) or {}).values()
                               if name != "max_new_positions"))

PRICE_FIELDS = {"o": "O", "open": "O", "h": "H", "high": "H", "l": "L", "low": "L", "c": "C", "close": "C",
                "v": "V", "volume": "V", "vol": "V", "dividend": "dividend", "dividends": "dividend",
                "split": "split"}
SYNTHESIZED = {"barnum", "date", "bardate", "time", "bartime", "bardatetime", "hour", "minute", "dayofweek", "day", "month", "year",
               "datemonth", "dateyear",
               "symbol", "sessionopen", "sessionhigh", "sessionlow", "sessionbarnum", "endofday", "endofweek",
               "endofmonth", "endofquarter", "endofyear", "barsleft", "datebars", "tradingdayofmonth",
               "tradingdaysleftinmonth", "is_in_universe", "nan", "true",
               "false", "extra", "bar_num", "fillfraction_"}
_POSITION_OPS = {"BARS_HELD", "FILL_PRICE", "FILL_SHARES", "FILL_VALUE", "POSITION_SIDE", "IS_EXIT", "EXIT_NUM",
                 "FILL_QTY", "MAE", "MFE", "HIGH_SINCE_ENTRY", "LOW_SINCE_ENTRY", "CLOSE_HIGH_SINCE_ENTRY",
                 "CLOSE_LOW_SINCE_ENTRY", "POSITION_SHARES", "UNREALIZED_PNL", "UNREALIZED_PCT",
                 "COMMISSION_LIFETIME_SUM", "STOP_LIMIT_FILL"}
_POSITION_NAMES = {"prevexitstop", "prevexitlimit", "t.reason", "t.valuein", "t.valueout", "entrydate", "rtbardate",
                   "entrytradevalue", "exittradevalue"}
# C55 (W4.5): the closed-trade fields the Rust core reads (rt.rs TRADE_FIELDS codes) by [PY]'s canonical name, and
# the TradeStat kinds ([PY] core/exprs.py _TF_CANONICAL, _TRADESTAT). T.Fraction, T.MAE/MFE, T.Reason, T.ValueIn/Out
# and T.RollCosts stay refused (position:t.*). T.DateIn/T.DateOut (row 44) are the entry/exit row's yyyymmdd date
# (RealTest guide 11744, 11748), as [PY] reads them.
_TRADE_FIELD_CODES = {"t.profit": 0, "t.netpct": 1, "t.bars": 2, "t.barsheld": 2, "t.pricein": 3, "t.priceout": 4,
                      "t.qtyin": 5, "t.qtyout": 6, "t.side": 7, "t.commin": 8, "t.commout": 9, "t.datein": 10,
                      "t.dateout": 11}
_TRADESTAT_KINDS = {"tradestatsum": 0, "tradestatavg": 1, "tradestatmin": 2, "tradestatmax": 3, "tradestatstddev": 4}


def _trade_item_codes() -> dict[str, int]:
    """Every formula alias of a ported trade field inside a TradeStat item ([PY] core/exprs.py _trade_names)."""
    from photontest.realtest_trade_aliases import FORMULA_TRADE_ALIASES

    return {str(name).lower(): _TRADE_FIELD_CODES[alias.canonical_name.lower()]
            for alias in FORMULA_TRADE_ALIASES if alias.canonical_name.lower() in _TRADE_FIELD_CODES
            for name in alias.aliases}


_SYMBOL_INFO_PREFIXES = ("_rt_", "info")
_SYMBOL_INFO_NAMES = {"pointvalue", "ticksize", "pricemult", "margin"}
# compiler.py reads ROC30 as roc_30, the precomputed ROC(30) indicator (or a same-named input or Library item).
_SHORTHAND_INDICATOR = re.compile(r"(ma|ema|rsi|roc|cci|atr|adx)(?:(\d+)|_([1-9]\d*))")
# The available-bar aliases (normalize.py: a window with a min(BarNum, n) count), expanded by _Lowerer.helper.
_AVAILABLE_MA = re.compile(r"ma_(?:(volume|dollar)_)?([1-9]\d*)_avail")
_AVAILABLE_EXTREME = re.compile(r"(highest|lowest)_([ohlcv])_([1-9]\d*)_avail")
# Prepared indicator families the Rust core computes as Python's base-clock matrix (funcs.rs prepared()): the
# implicit price fields each reads (in order) and its number of literal lengths.
_PREPARED_FAMILIES: dict[str, tuple[tuple[str, ...], int]] = {
    "hvol": (("C",), 1), "natr": (("H", "L", "C"), 1), "pdi": (("H", "L", "C"), 1), "mdi": (("H", "L", "C"), 1),
    "slope": (("C",), 1), "linreg": (("C",), 1), "rsquared": (("C",), 1), "stderr": (("C",), 1),
    "median": (("C",), 1), "dctop": (("H", "L"), 1), "dcbot": (("H", "L"), 1), "dcmid": (("H", "L"), 1),
    "macd": (("C",), 2), "macds": (("C",), 3), "macdh": (("C",), 3), "sincehigh": (("H",), 1),
    "sincelow": (("L",), 1), "correl": ((), 1), "ker": (("C",), 1),
}
# Argument counts Python builds the prepared matrix for (a source field before the length where allowed). Python
# raises for other counts that still name a matrix (MACD(12, 26, 9) unpacks two lengths): refused here.
_PREPARED_ARITY = {"macd": {2}, "macds": {3}, "macdh": {3}, "correl": {3}, "pdi": {1}, "mdi": {1}, "ker": {1}}
# Leaves InSet may compare exactly in float64: calendar and bar-count values (integers), constants, parameters.
_INSET_EXACT_LEAVES = ("const", "synth:", "string")
# Price fields [PY] evaluates with compile_static when they read no position or portfolio value (G8), and the
# static limit_extra and slippage formulas, which go the same way.
_STATIC_PRICE_FIELDS = frozenset({"entry_limit", "entry_stop", "exit_limit", "exit_stop", "limit_extra", "slippage"})
# Fields [PY] evaluates with compile_static when they read no position or portfolio value: there a Sum on the test clock
# is library._call_vec_func -> roll_sum_2d (Bottleneck move_sum, available bars, a float32 result).
_STATIC_SUM_FIELDS = frozenset({"entry_setup", "setup_score", "setup_skip", "quantity_expr", "exit_rule"})
# Of those, the fields whose runtime form [PY] flattens to a FlatExpr when it can (compiler.flatten_expr).
_FLAT_RUNTIME_FIELDS = frozenset({"setup_skip", "quantity_expr", "exit_rule"})
# Series functions and the indicators_v2 family [PY]'s clock preparation builds them with
# (tf_resolve._clock_indicator_matrices): a family in indicators_v2.FLOAT64_FAMILIES is built in float64 on a strategy,
# Data or Extern clock (the "native_float64" flag, ir.rs FunctionOptions float64). Sum is not a prepared family there:
# the clock evaluator post-processes it (library._call_vec_func -> roll_sum_2d, a float32 result).
_FAMILY_KEYS = {"highest": "highest_base", "lowest": "lowest_base", "ma": "ma", "roc": "roc", "atr": "atr",
                "adx": "adx", "cci": "cci", "ema": "ema", "rsi": "rsi", "percentrank": "percentrank_base",
                "stddev": "stddev_base", "bbtop": "bb", "bbbot": "bb"}


def _float64_families() -> frozenset[str]:
    from photontest.indicators_v2 import FLOAT64_FAMILIES

    return frozenset(name for name, key in _FAMILY_KEYS.items() if key in FLOAT64_FAMILIES)


_NATIVE_FLOAT64_FAMILIES = _float64_families()
# Row math functions NumPy evaluates in the operand's dtype (expr_eval._VEC_FUNCTIONS).
_ROW_MATH = frozenset({"exp", "sign", "sin", "cos", "tan", "asin", "acos", "atan", "arcsin", "arccos", "arctan",
                       "rt_sin", "rt_cos", "rt_tan", "rt_asin", "rt_acos", "rt_atan", "logit"})
# Series functions whose prepared (precomputed) base-clock indicator is a float32 matrix in [PY]; the Rust core
# rounds them to float32 (funcs.rs FunctionOptions::precision).
_PREPARED_FLOAT32 = frozenset({"sum", "ma", "ema", "rt_ma", "rt_sum", "highest", "lowest", "roc", "atr", "adx", "cci",
                               "rsi", "percentrank", "rt_percentrank", "bbtop", "bbbot", "rt_percentrankn", "stddev"})
_PORTFOLIO_FUNCS = {"positionsum", "ordersum", "setupsum", "combined", "extern_at", "s"}
# R13 series helpers (rust_core/src/window.rs). Python's row evaluator (static formulas) and eval_scalar (formulas
# that read the position or portfolio) give these the same values; Avg's literal count differs (see window_helper).
_BOTH_HELPERS = frozenset({"cross", "counttrue", "trueinrow", "highestbars", "lowestbars", "nthofmonth", "avg"})
# Only eval_scalar has these; the row evaluator raises "Unknown function" (a static formula falls back and raises).
_SCALAR_HELPERS = frozenset({"sincetrue", "barssince", "ref", "sma", "top", "whentrue", "sumsince", "peak",
                             "peakbars", "trough", "troughbars", "untiltrue"})
# RealTest imports (normalize.py): realtest_series_2d and the realtest_math row functions, literal controls.
_RT_HELPERS = frozenset({"rt_cross", "rt_counttrue", "rt_whentrue", "rt_sumsince", "rt_peak", "rt_peakbars",
                         "rt_trough", "rt_troughbars", "rt_top", "rt_nthofmonth"})
# RealTest EMA-family windows (realtest_indicators.REALTEST_WINDOW_FUNCTIONS), lowered as fn:rt_inline_atr & co.
_SERIES_WINDOWS = frozenset({"sum", "ma", "ema", "rt_ma", "rt_sum", "highest", "lowest", "roc", "atr", "adx", "cci",
                             "rsi", "percentrank", "rt_percentrank", "bbtop", "bbbot", "rt_percentrankn", "stddev"})
_RT_WINDOWS = frozenset(f"rt_{context}_{kind}" for context in ("inline", "stored")
                        for kind in ("ema", "atr", "rsi", "rsif", "adx"))
# Functions of a fixed length that also run on a slower clock (a Weekly strategy, Extern(~Weekly, ...), a Data item with its
# own BarSize), on the clock's own bars.
_CLOCK_FUNCTIONS = frozenset({*_PREPARED_FAMILIES, *_BOTH_HELPERS, *_RT_HELPERS}) - {"nthofmonth", "rt_nthofmonth"}
# eval_scalar's window over rows bar + 1 - n .. bar for a count that reads the position (R15): the family's op.
_RUNTIME_WINDOWS = {"highest": "win_highest", "lowest": "win_lowest", "ma": "win_avg", "stddev": "win_stddev",
                    "sincehigh": "highestbars", "sincelow": "lowestbars"}
_NATIVE_WINDOWS = frozenset({"win_highest", "win_lowest", "win_avg", "win_stddev", "highestbars", "lowestbars"})
_RUNTIME_DEFAULT_SOURCE = {"highest": "H", "lowest": "L", "ma": "C", "stddev": "C", "sincehigh": "H", "sincelow": "L"}
# W18 script memory (spec 5.1): Rust-only call forms. The Python engine refuses them ("<name> needs the Rust core").
# W18 per strategy-symbol fill memory: own bars since the last entry / exit fill (rt.rs PosVar::SinceFill)
# Calendar names a data column of the same name keeps, as [PY] run.py does (a computed matrix never replaces a data
# column); the clock names (Hour, BarTime, EndOfWeek) stay the calendar's.
# (a supplied is_in_universe column is the membership a formula reads, as [PY]'s mask; else a close is present)
_COLUMN_FIRST = {"tradingdayofmonth", "tradingdaysleftinmonth", "is_in_universe",
                 "year", "month", "day", "dayofweek", "dateyear", "datemonth"}
_FILL_MEMORY = {"barssinceentry": "BarsSinceEntry", "bars_since_entry": "BarsSinceEntry",
                "barssinceexit": "BarsSinceExit", "bars_since_exit": "BarsSinceExit"}
_SCRIPT_MEMORY = frozenset({"valuewhen", "atentry", "highestsince", "lowestsince"})
# The calls that make a static formula Rust-only (with the windowed helpers outside eval_scalar): no [PY] dtype to copy.
_EXIT_FIELDS = frozenset({"exit_rule", "exit_stop", "exit_limit"})
_NEW_HELPER_CALL = re.compile(r"\b(?:" + "|".join(sorted(_BOTH_HELPERS | _SCALAR_HELPERS)) + r")\s*\(", re.IGNORECASE)
_HELPER_CALL = re.compile(r"\b(?:" + "|".join(sorted(_BOTH_HELPERS | _SCALAR_HELPERS | set(_RUNTIME_WINDOWS)
                                                       | {"hhv", "llv", "stdev"})) + r")\s*\(", re.IGNORECASE)
# Aggregate item variables (core/exprs.py _ITEM_VARS) -> the position context field the Rust core reads.
_ITEM_VARS = {"side": "side", "shares": "shares", "position_shares": "shares", "fillfraction": "fillfraction",
              "fill_fraction": "fillfraction", "bars_held": "bars_held", "barsheld": "bars_held",
              "fill_price": "fill_price", "fillprice": "fill_price", "stratnum": "stratnum"}


_CLOCK_NAMES = {"": "", "1h": "1h", "h": "1h", "hourly": "1h", "60min": "1h", "1d": "1d", "d": "1d", "daily": "1d",
                "day": "1d", "1w": "1w", "weekly": "1w", "w": "1w", "1mo": "1mo", "monthly": "1mo"}
# [PY] strategy_clock._normalize_timeframe_code (decision_timeframe, Data BarSize, Extern(~x)): its spellings too
# (h4, m30, d1, week, month, ...; P8-H: Extern(~h4, ...) was refused as clock "h4")
_CLOCK_NAMES.update({key: _LEGACY_BAR_SIZE_CODES[value] for key, value in _BAR_SIZE_ALIASES.items()})
_CLOCK_NAMES.update(_DECISION_TIMEFRAME_ALIASES)


def canonical_clock(name: Any) -> str:
    text = str(name or "").strip().lower()
    return _CLOCK_NAMES.get(text, text)


def strategy_clock(strategy: Any) -> Any:
    """The strategy's decision clock: `decision_timeframe`, else a legacy weekly/monthly `bar_size`, else the test's."""
    explicit = getattr(strategy, "decision_timeframe", None)
    if explicit:
        return explicit
    legacy = canonical_clock(getattr(strategy, "bar_size", None))
    return legacy if legacy in ("1w", "1mo") else None


def _runtime_classes() -> dict[str, str]:
    from photontest.engine import codes
    from photontest.engine.compiler import _RUNTIME_VAR_TO_OPCODE

    by_code = {value: name[len("OP_RUNTIME_"):] for name, value in vars(codes).items()
               if name.startswith("OP_RUNTIME_") and isinstance(value, int)}
    return {var: ("position" if by_code.get(op) in _POSITION_OPS else "portfolio")
            for var, op in _RUNTIME_VAR_TO_OPCODE.items()}


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    args: tuple[int, ...]
    attr: Any = None
    clock: str = ""  # the bar size the node is computed on ("" = the test clock)
    # computed in float64 (the "native_float64" flag): a distinct node from the same window rounded to float32
    wide: bool = False


@dataclass
class Program:
    nodes: list[Node] = field(default_factory=list)
    flags: list[set[str]] = field(default_factory=list)
    strategies: list[dict[str, int]] = field(default_factory=list)
    ops: Counter = field(default_factory=Counter)
    refusals: Counter = field(default_factory=Counter)
    # Per strategy: its exit stop, exit limit and exit rule run on eval_scalar (exit_level_on_ast)
    silent_levels: list[tuple[bool, ...]] = field(default_factory=list)
    # Per strategy: a failed stop / limit level keeps the last finite one ([PY] driver.py rts_previous_exit_levels)
    prev_exit_keep: list[tuple[bool, bool]] = field(default_factory=list)
    published: set[int] = field(default_factory=set)  # producer request values read on the base grid (lower.request)
    requests: dict[str, int] = field(default_factory=dict)  # request name -> its published node on the test clock
    gated: bool = False  # the producer plan gates a test-clock strategy on its decision rows (scheduled clocks)
    prelisting_reads: bool = False  # a producer offset or window reads values [PY] has before a symbol lists
    # a test-clock entry setup beside a Weekly strategy can be true before a symbol lists ([PY] has no M2 mask there)
    setup_before_listing: bool = False
    extern_history: set[str] = field(default_factory=set)  # producer symbol Externs reading earlier bars, another clock
    prelisting_dvf: bool = False  # ... or a Data value file's values, which spec.run checks before a symbol lists
    request_clocks: set[str] = field(default_factory=set)  # the producer clocks requests and Data items are read from
    _index: dict[Node, int] = field(default_factory=dict)
    _static_floor_division: set[int] = field(default_factory=set)  # static nodes holding a floor division

    def to_json(self) -> str:
        """The IR as the Rust core reads it (`rust_core/src/ir.rs`)."""
        import json

        nodes = [{"op": n.op, "args": list(n.args), "attr": n.attr if not isinstance(n.attr, tuple) else list(n.attr),
                  "clock": n.clock, "flags": sorted(f)} for n, f in zip(self.nodes, self.flags)]
        return json.dumps({"version": IR_VERSION, "nodes": nodes, "strategies": self.strategies})

    def add(self, node: Node, flags: set[str]) -> int:
        if "native_float64" in flags and not node.wide:
            node = Node(node.op, node.args, node.attr, node.clock, True)
        found = self._index.get(node)
        if found is not None:
            return found
        inner = any(arg in self._static_floor_division for arg in node.args)
        if inner and flags & {"position", "portfolio"}:
            # [PY] evaluates a runtime formula's static floor division as a scalar and raises on a missing quotient
            # for a nonzero divisor (math.floor); the core reads it from a column, where it is NaN
            raise ValueError("floor division of a market value inside a runtime formula is not supported yet")
        self._index[node] = len(self.nodes)
        self.nodes.append(node)
        self.flags.append(flags)
        self.ops[node.op] += 1
        if (inner or node.op == "bin//") and not flags & {"position", "portfolio"}:
            self._static_floor_division.add(len(self.nodes) - 1)
        return len(self.nodes) - 1


def _outside_field_width(method: Any) -> Any:
    """A window's or helper's source has its own dtypes (_post_process_source, the prepared families)."""
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        saved, self.width_mode = self.width_mode, ""
        try:
            return method(self, *args, **kwargs)
        finally:
            self.width_mode = saved
    return wrapped


class _Lowerer:
    def __init__(self, library: Mapping[str, Any], data_definitions: Mapping[str, Any] | None = None,
                 parameters: Mapping[str, Any] | None = None, base_timeframe: str = "1d",
                 options: Mapping[str, Any] | None = None, input_fields: tuple[str, ...] = (),
                 named_clocks: Mapping[tuple[str, str], int] | None = None):
        from photontest.expr_parser import parse_expression

        self.parse = parse_expression
        self.library = {str(k).lower(): v for k, v in library.items()}
        self.data = {str(k).lower(): v for k, v in (data_definitions or {}).items() if isinstance(v, Mapping)}
        self.clock = ""
        self.session = ""
        self.named_clocks = dict(named_clocks or {})
        self.base = canonical_clock(base_timeframe)
        self.options = dict(options or {})
        self.input_fields = {name.lower(): name for name in input_fields}
        self.event_columns: Callable[[], frozenset[str]] = frozenset
        from photontest.engine.options import resolve_library_data_block, resolve_roc_use_available_bars

        self.raw_rank_mode = str(self.options.get("rt_rank_mode", "default") or "default").strip().lower()
        self.rank_mode = self.raw_rank_mode
        if resolve_library_data_block(self.options) and self.rank_mode == "default":
            self.rank_mode = "realtest"
        # use_library_data_block: alias -> its source's Library key (None: [PY] has no copy to read), see lower()
        self.block_aliases: dict[str, str | None] = {}
        self._cross_depth = 0
        self.available = bool(self.options.get("rt_use_available_bars", self.options.get("use_available_bars", True)))
        self.roc_available = resolve_roc_use_available_bars(self.options)
        # Also the flag of a runtime window: these raw options resolve as validate_photon_options resolves the value
        # [PY]'s BarContext and the Numba table read.
        self.library_available = bool(self.options.get("rt_library_use_available_bars", self.available))
        self.in_library = False
        self.in_extern = False
        self.in_data = False
        # [PY]'s producer plan (producer_plan.py): with expression clock bindings a base-clock strategy's fields are
        # its rewrite, read through producer requests. `on_plan`: lowering such a strategy's field or a Library
        # item it reads; `producer`: lowering a request on its producer (the producer's rules, raw reads of
        # requests on the same producer).
        self.plan: Any = None
        self.on_plan = False
        self.producer = False
        self._published: set[int] = set()  # request values as a base read sees them (float64 matrices in [PY])
        self.plan_library: dict[str, str] = {}
        self._selfrefs_read: set[int] = set()
        self._prelisting = False  # the producer formula being lowered reads values [PY] has before a symbol lists
        self.strategy_clock_id = ""
        self.in_portfolio_scope = False
        self.in_item = False  # inside a PositionSum/OrderSum item
        self.in_trade_item = False  # inside a TradeStat item (C55)
        self.combined = False  # inside Combined(...)
        # The field reads the position or portfolio: [PY] evaluates it with eval_scalar (field_text)
        self.scalar = False
        self.in_piece = False  # inside a formula written in pieces: its windows run in float64
        self.flat_field = False  # lowering a field compiler._compile_optional_expr flattens (_FLAT_FIELDS)
        self.field = ""  # the strategy field being lowered (AtEntry reads exit fields only)
        self.pyramid = False  # the strategy pyramids (AtEntry: adds blend into one position)
        self.script_memory_ids: set[int] = set()  # W18 nodes (Rust only): a field reading one has no [PY] width
        # an authored Data item (not a producer request wrapping a strategy's own formula): the windowed helpers keep
        # their Data refusal there only
        self.in_data_item = False
        self.static_sum = False  # lowering a _STATIC_SUM_FIELDS formula that compile_static evaluates
        # The width [PY] computes this field's arithmetic in (begin_width): "static" compile_static's NumPy dtypes,
        # "bar" its per-bar loop, "flat" FlatExpr's rounding inside a comparison, "" float64
        self.width_mode = ""
        self.width_gaps: list[tuple[str, str]] = []  # arithmetic whose width is not proven: (op, operands)
        self._compare_depth = 0
        self._runtime_seen = False
        # [PY]'s dtype kind ("f32", "f64", "b", or a dtype name) of the prices and input columns when it is not the
        # frame default (a prebuilt cache, feature provider outputs)
        self.source_kinds: dict[str, str] = {}
        self.parameters = {str(k).lower(): v for k, v in (parameters or {}).items()}
        self.runtime = _runtime_classes()
        from photontest.dsl_field_contract import REALTEST_RUNTIME_NAMES, REALTEST_STATISTIC_SERIES_NAMES

        self.rt_runtime = {name.lower() for name in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES}
        self.program = Program()
        self._lib_ids: dict[str, int] = {}
        self._in_progress: set[Any] = set()
        self._stack: list[Any] = []
        self._self_refs: dict[Any, int] = {}
        self._lag = 0
        self.members = False  # a cross-sectional function without a filter counts members only (lower())
        self._own_scope = False  # W18: lowering the sources written inside a script-memory call (own-bar lags)

    def text(self, text: Any) -> int:
        if isinstance(text, bool):
            return self.program.add(Node("const", (), float(text)), set())
        if isinstance(text, (int, float)):
            return self.program.add(Node("const", (), float(text)), set())
        from photontest.engine.library import build_scalar_env, substitute_scalars

        ast = self.parse(str(text))
        scalars = build_scalar_env(self.library, self.parameters, referenced_asts={"expression": ast})
        scalars = {key: value for key, value in scalars.items() if str(key).lower() not in {"netexp", "poscount"}}
        return self.expr(substitute_scalars(ast, scalars))

    def _flags(self, args: tuple[int, ...], extra: set[str] | None = None) -> set[str]:
        out: set[str] = set(extra or ())
        for arg in args:
            out |= {f for f in self.program.flags[arg] if f in ("position", "portfolio", "seq", "cross")}
        return out

    def entry_setup(self, value: Any) -> int:
        """Remove a flat Extern gate whose OR alternative is constant true, as in the compiler."""
        nodes = self.program.nodes

        def flat_scope(ident: int) -> bool:
            node = nodes[ident]
            if node.op != "fn:extern@" or len(node.args) != 1:
                return False
            inner = nodes[node.args[0]]
            if inner.op != "cmp==" or len(inner.args) != 2:
                return False
            left, right = (nodes[arg] for arg in inner.args)
            return any(shares.op == "position:shares" and zero.op == "const" and zero.attr == 0
                       for shares, zero in ((left, right), (right, left)))

        def constant_true(ident: int) -> bool:
            node = nodes[ident]
            if node.op == "const":
                return math.isfinite(node.attr) and node.attr != 0
            compare = {"cmp==": operator.eq, "cmp!=": operator.ne, "cmp>": operator.gt,
                       "cmp<": operator.lt, "cmp>=": operator.ge, "cmp<=": operator.le}.get(node.op)
            if compare is None or len(node.args) != 2:
                return False
            left, right = (nodes[arg] for arg in node.args)
            return bool(left.op == right.op == "const" and math.isfinite(left.attr)
                        and math.isfinite(right.attr) and compare(left.attr, right.attr))

        def reduce(ident: int) -> int:
            node = nodes[ident]
            if node.op == "bin&":
                args = tuple(reduce(arg) for arg in node.args)
                return ident if args == node.args else self.program.add(
                    Node(node.op, args, node.attr, node.clock), self._flags(args),
                )
            if node.op == "bin|":
                left, right = node.args
                if ((flat_scope(left) and constant_true(right))
                        or (flat_scope(right) and constant_true(left))):
                    return self.program.add(Node("const", (), 1.0), set())
            return ident

        root = self.text(value)
        return reduce(root)

    def commission(self, value: Any) -> tuple[int, int | None]:
        """Extract the one runtime Sum(expr, BarsHeld) supported by the Python compiler.

        Do this after library expansion, on a copy of the affected graph: another
        field may reference the same Library expression without commission semantics.
        The source remains a child of the placeholder so static preparation sees it.
        """
        root = self.text(value)
        sums: list[int] = []
        stack = [root]
        while stack:
            ident = stack.pop()
            node = self.program.nodes[ident]
            if node.op == "position:__commission_lifetime_sum__":
                raise ValueError("commission uses reserved internal identifier")
            if node.op == "fn:sum":
                sums.append(ident)
            stack.extend(node.args)
        dynamic = [ident for ident in sums if self.program.flags[ident] & {"position", "portfolio"}]
        if not dynamic:
            return root, None
        if len(sums) != 1 or len(dynamic) != 1:
            raise ValueError("commission dynamic Sum supports exactly one non-nested Sum(expr, BarsHeld)")
        ident = dynamic[0]
        node = self.program.nodes[ident]
        if len(node.args) != 3 or self.program.nodes[node.args[1]].op not in {
            "position:barsheld", "position:bars_held",
        }:
            raise ValueError("commission dynamic Sum supports exactly one non-nested Sum(expr, BarsHeld)")
        source = node.args[0]
        replacement = self.program.add(
            Node("position:__commission_lifetime_sum__", (source,), clock=node.clock),
            self._flags((source,), {"position"}),
        )
        copied: dict[int, int] = {ident: replacement}

        def replace(old: int) -> int:
            if old in copied:
                return copied[old]
            item = self.program.nodes[old]
            args = tuple(replace(arg) for arg in item.args)
            copied[old] = old if args == item.args else self.program.add(
                Node(item.op, args, item.attr, item.clock), self.program.flags[old].copy(),
            )
            return copied[old]

        return replace(root), source

    def expr(self, node: A.Expr) -> int:
        add, p = self._add, self.program
        match node:
            case A.Number(v):
                return add(Node("const", (), float(v)), set())
            case A.String(v):
                return add(Node("string", (), v), set())
            case A.Variable(name):
                return self.variable(name)
            case A.Offset(inner, n):
                if (isinstance(inner, A.Variable) and isinstance(n, A.Number) and n.value == 1
                        and inner.name.lower() in {"s.futuresmargin", "s.rollcosts"}):
                    key = "futuresmargin" if inner.name.lower().endswith("futuresmargin") else "rollcosts"
                    return add(Node(f"portfolio:rt{key}prev", ()), {"portfolio"})
                lagged = isinstance(n, A.Number) and n.value >= 1
                self._lag += int(lagged)
                try:
                    inner_id = self.expr(inner)
                finally:
                    self._lag -= int(lagged)
                args = (inner_id, self.expr(n))
                if self.producer and not (isinstance(n, A.Number) and n.value == 0):
                    self._history_read(inner_id)
                if (self._own_scope and lagged and float(n.value).is_integer()
                        and not self.program.flags[inner_id] & {"position", "portfolio"}):
                    # W18 (spec 5.1): a lag written inside a script-memory call counts the symbol's own bars on
                    # every path (a padded row is not a bar): x at the (k+1)th latest own bar, ValueWhen(1, x, k+1)
                    ids = (self.expr(A.Number(1.0)), inner_id, self.expr(A.Number(0.0)), self.expr(A.Number(n.value + 1)))
                    return self._memory(Node("fn:rt_whentrue", ids, "own_bars"), self._flags(ids))
                return add(Node("offset", args), self._flags(args))
            case A.BinOp(op, left, right):
                args = (self.expr(left), self.expr(right))
                flags = self._flags(args)
                # floor division of two float32 values follows [PY]'s float32 quotient in _width_op
                return self._width_op(op, left, right, add(Node(f"bin{op}", args), flags), flags)
            case A.Compare(op, left, right):
                # Bare identifiers on the other side of Symbol are symbol literals,
                # exactly as the Python expression binder resolves them.
                if (isinstance(left, A.Variable) and left.name.lower() == "symbol" and isinstance(right, A.Variable)
                        and right.name.lower() not in (self.library.keys() | self.data.keys() | self.parameters.keys()
                            | self.input_fields.keys() | PRICE_FIELDS.keys() | SYNTHESIZED | self.runtime.keys() | self.rt_runtime)):
                    args = (add(Node("synth:native_symbol", ()), set()),
                            add(Node("synth:symbol_literal", (), right.name.lstrip("$")), set()))
                    return add(Node(f"cmp{op}", args), self._flags(args))
                self._compare_depth += 1
                try:
                    args = (self.expr(left), self.expr(right))
                finally:
                    self._compare_depth -= 1
                texts = [self.program.nodes[a] for a in args]
                compare_text = {"==": str.__eq__, "!=": str.__ne__, "<": str.__lt__, "<=": str.__le__,
                                ">": str.__gt__, ">=": str.__ge__}.get(op)
                if compare_text is not None and all(node.op == "string" for node in texts):
                    # [PY] compares two text literals as written (RTS scripts fold = and <> case-blind in
                    # normalize.py); eval.rs string codes are internal and do not order texts
                    return add(Node("const", (), float(compare_text(str(texts[0].attr), str(texts[1].attr)))), set())
                return add(Node(f"cmp{op}", args), self._flags(args))
            case A.UnaryOp(op, operand):
                args = (self.expr(operand),)
                return add(Node(f"un{op}", args), self._flags(args))
            case A.FuncCall(name, fargs):
                lname = name.lower()
                if lname == "combined" and len(fargs) == 1:
                    match fargs[0]:
                        case A.FuncCall(inner, (A.Compare(op, A.Variable(side), A.Number(zero)), A.Variable(symbol))) \
                                if inner.lower() == "positionsum" and side.lower() == "side" \
                                and zero == 0 and op in {"<", ">"} and symbol.lower() == "symbol":
                            return add(Node("portfolio:symbol_side_count", (), -1.0 if op == "<" else 1.0),
                                       {"portfolio"})
                if (lname == "ordersum" and len(fargs) == 1
                        and not self.in_portfolio_scope and not self.in_extern and not self.combined):
                    match fargs[0]:
                        case A.BinOp("*", A.Variable(left), A.Variable(right)):
                            factors = {left.lower(), right.lower()}
                            if factors in ({"side", "fillfraction"}, {"side", "fill_fraction"}):
                                return add(Node("portfolio:own_order_fraction", ()), {"portfolio"})
                if lname == "combined" and len(fargs) == 1 and not self.in_extern and not self.in_portfolio_scope:
                    saved_combined, self.combined = self.combined, True
                    try:
                        inner = self.expr(fargs[0])
                    finally:
                        self.combined = saved_combined
                    # dsl_special_forms.py: Python runs Combined(...) only around book totals; Combined over a
                    # Library or Data item that reads statistics or other strategy state (Combined(DDX) with
                    # DDX: S.DDPct) is refused there, and would read the evaluating strategy's own state here.
                    ops = {self.program.nodes[i].op for i in self._subtree(inner)}
                    if not any(op.startswith("agg:") for op in ops) and any(
                            op.startswith(("portfolio:", "position:", "fn:extern")) for op in ops):
                        self.program.refusals["Combined() over strategy state outside a book total"] += 1
                    return inner
                if lname in _TRADESTAT_KINDS:
                    return self.tradestat(lname, tuple(fargs))
                if lname in {"positionsum", "ordersum"} and not self.in_portfolio_scope and not self.in_extern:
                    return self.aggregate(lname, fargs)
                if lname == "this" and len(fargs) == 1:
                    if not self.in_item:
                        raise ValueError("This() is available only inside a PositionSum/OrderSum item")
                    saved_item, self.in_item = self.in_item, False
                    try:
                        inner = self.expr(fargs[0])
                    finally:
                        self.in_item = saved_item
                    return add(Node("fn:this", (inner,)), self._flags((inner,), {"position"}))
                if (lname == "extern" and len(fargs) == 2 and isinstance(fargs[0], A.UnaryOp)
                        and fargs[0].op == "~" and isinstance(fargs[0].operand, A.Variable)):
                    # Explicit timeframe producers have no strategy Session view
                    # (expression_preparation.py's Extern producer resolution).
                    saved_session, self.session = self.session, ""
                    try:
                        clock = self._clock(fargs[0].operand.name)
                    finally:
                        self.session = saved_session
                    if saved_session and clock != self.clock:
                        from photontest.engine.rust.dispatch import RustUnsupported
                        raise RustUnsupported("timeframe Extern from a named Session requires an unsupported unscoped cross-clock read")
                    saved, self.clock = self.clock, clock
                    try:
                        inner = self.expr(fargs[1])
                    finally:
                        self.clock = saved
                    if clock == self.clock:
                        return inner
                    return add(Node("clock_read", (inner,), clock), self._flags((inner,)))
                if lname == "extern" and fargs and isinstance(fargs[0], A.Variable) and fargs[0].name.startswith("@"):
                    saved_scope, self.in_portfolio_scope = self.in_portfolio_scope, True
                    try:
                        args = tuple(self.expr(a) for a in fargs[1:])
                    finally:
                        self.in_portfolio_scope = saved_scope
                    return add(Node("fn:extern@", args, fargs[0].name.lower()), self._flags(args, {"portfolio"}))
                if lname == "extern" and len(fargs) == 2 and isinstance(fargs[0], (A.String, A.Variable)):
                    symbol = fargs[0].value if isinstance(fargs[0], A.String) else fargs[0].name
                    if self.in_extern:
                        from photontest.engine.rust.dispatch import RustUnsupported
                        raise RustUnsupported("Nested symbol Extern() is unsupported")
                    if self.producer:
                        from photontest.engine.expression_preparation import _validate_inner
                        try:
                            _validate_inner(fargs[1])  # [PY]'s producer check of the Extern formula
                        except Exception as exc:  # noqa: BLE001 - [PY] raises its own error
                            self.program.refusals[f"producer:Extern formula [PY] rejects ({exc})"] += 1
                    saved, self.in_extern = self.in_extern, True
                    saved_width, saved_depth = self.width_mode, self._compare_depth
                    self.width_mode, self._compare_depth = self._body_width(fargs[1]), 0
                    saved_prelisting, self._prelisting = self._prelisting, False
                    try:
                        args = (self._dense(self.expr(fargs[1]), saved_prelisting),)
                    finally:
                        self._prelisting = saved_prelisting
                        self.width_mode, self._compare_depth = saved_width, saved_depth
                        self.in_extern = saved
                    # On every clock both cores give nan on a period where the symbol has no bar, whatever the formula
                    # (a calendar value, a constant, NoNaN): RealTest guide 13158, 9531-9532; [PY] expr_eval
                    # _extern_no_bar masks by the symbol's close on the producer's own period arrays, panel.rs by the
                    # symbol's close on that clock (a Daily period without one of its bars, before it lists, after it
                    # ends). A lag or window that can carry a value onto a period the symbol misses after its first
                    # bar stays refused where the symbol's data has such a row (spec.run).
                    if (self.producer and self.clock and self._finite_without_bar(args[0], gaps=True)
                            and self._reads_history(args[0])):
                        self.program.extern_history.add(symbol)
                    return add(Node("fn:extern", args, symbol), self._flags(args))
                from photontest.engine.strategy_numbers import netpct_stddev_bars
                bars = netpct_stddev_bars(node)
                if bars is not None:
                    # StdDev(S.NetPct, n): the volatility of the scope's equity over its last n completed bars
                    return add(Node("portfolio:rtnetpctstddev", (), float(bars)), {"portfolio"})
                if lname in _SCRIPT_MEMORY:
                    return self.script_memory(lname, tuple(fargs))
                if lname in _BOTH_HELPERS or lname in _SCALAR_HELPERS or lname in _RT_HELPERS:
                    return self.window_helper(lname, tuple(fargs))
                if lname in _SERIES_WINDOWS:
                    return self.series(lname, fargs)
                early = self.library_available if self.in_library else self.available
                if (pieces := in_pieces(lname, tuple(fargs), early=early)) is not None:
                    return self.piece(lname, pieces)
                if lname in _PREPARED_FAMILIES:
                    return self.prepared(lname, fargs)
                saved_scope = self.in_portfolio_scope
                self.in_portfolio_scope |= lname == "combined"
                try:
                    args = tuple(self.expr(a) for a in fargs)
                finally:
                    self.in_portfolio_scope = saved_scope
                if self.producer and lname in _RT_WINDOWS and args:
                    self._history_read(args[0])
                if lname == "clamp" and (self.producer or self.in_library):
                    if len(args) == 3 and (self.producer or all(isinstance(bound, A.Number) for bound in fargs[1:])):
                        # Library literals are float64. Use the producer's NaN-propagating min/max, so a
                        # missing operand cannot become a finite setup, stop or limit.
                        inner = add(Node("fn:rt_max", args[:2]), self._flags(args[:2]))
                        return add(Node("fn:rt_min", (inner, args[2])), self._flags((inner, args[2])))
                    if self.in_library:
                        self.program.refusals["function:Clamp in Library with unproven operand widths"] += 1
                if lname == "exp" and fargs and self._dtype(fargs[0]) != "f64":
                    # expr_eval._VEC_FUNCTIONS keep a float32 price's dtype; the Rust core computes in float64. An angle (Sine) differs in
                    # its last digits only; exp has no float32 value from a price of 89 on.
                    self.program.refusals["function:exp of a float32 price or indicator"] += 1
                if lname == "pow" and len(fargs) == 2 and self.width_mode in {"static", "bar"} and not (
                        self.clock or self.in_data or self.producer):
                    kinds = (self._width(fargs[0]), self._width(fargs[1]))
                    if "f64" not in kinds:
                        self._width_gap("fn:pow", node, kinds)  # NumPy's own float32 power is not correctly rounded
                if lname == "round":
                    # Round(x): np.round and Python's round agree, to the nearest whole number, ties to even. With
                    # digits they do not (binary against decimal, and a float32 price rounds in float32).
                    if len(fargs) > 1 and self.program.nodes[args[1]].op == "const" and self.program.nodes[args[1]].attr == 0:
                        args = args[:1]
                    if len(args) != 1:
                        self.program.refusals["function:Round with digits"] += 1
                if lname == "tanh":
                    # the core has no tanh: 1 - 2 / (exp(2x) + 1), right at both ends
                    flags = self._flags(args)
                    one, two = (add(Node("const", (), value), set()) for value in (1.0, 2.0))
                    power = add(Node("fn:exp", (add(Node("bin*", (*args, two)), flags),)), flags)
                    return add(Node("bin-", (one, add(Node("bin/", (two, add(Node("bin+", (power, one)), flags))), flags))), flags)
                if lname == "inset" and args and (not self._only_exact_leaves(args[0]) or any(
                        isinstance(item, A.Variable) and item.name.lower() in self.library.keys() | self.data.keys()
                        for item in A.walk(fargs[0]))):
                    # numpy compares a float32 price or indicator (or a value computed from one, a Library or Data
                    # item, an Extern read) with each candidate in float32.
                    self.program.refusals["function:InSet of a float32 price or indicator"] += 1
                extra = {"portfolio"} if lname in _PORTFOLIO_FUNCS else set()
                return add(Node(f"fn:{lname}", args), self._flags(args, extra))
            case A.CrossAgg(func, fargs):
                # a cross sum or mean takes its source's dtypes from _post_process_source below
                saved_width = self.width_mode
                self.width_mode = "" if func.lower() in {"sum", "avg"} else saved_width
                self._cross_depth += 1
                try:
                    args = tuple(self.expr(a) for a in fargs)
                finally:
                    self.width_mode = saved_width
                    self._cross_depth -= 1
                if func.lower() in {"std", "median"} and fargs and self._dtype(fargs[0]) != "f64":
                    # library._eval_cross_sectional_2d reduces in the input's dtype: a float32 price or indicator
                    self.program.refusals[f"cross:{func.lower()} of a float32 price or indicator"] += 1
                name = func.lower()
                if name in {"pctrank", "rtpctrank"} and len(fargs) > 1:
                    # [PY] counts a symbol on rows outside its data range when the value and the filter are finite
                    # there (a constant); the core ranks a symbol on its own rows only.
                    self.program.refusals[f"cross:{name} with a filter"] += 1
                if name in {"sum", "avg"} and fargs:
                    # nansum / nanmean of the base clock's float32 matrix stay float32 (panel.rs sum_avg); clock and
                    # Data preparation evaluate in float64 (no kind is reported there)
                    kinds: list[str] = []
                    args = self._post_process_source(args, fargs[0], kinds)
                    if kinds == ["f32"]:
                        name += "32"
                if self.members and len(fargs) == 1:
                    args = (*args, self.expr(A.Variable("is_in_universe")))  # [PY] library._default_filter
                mode = self.rank_mode
                if mode != self.raw_rank_mode:
                    # use_library_data_block: [PY] run.py ranks the Library (strategy cross-sectionals hoisted into
                    # it, analysis.hoist_cross_sectionals) in realtest mode, Data and clock producers
                    # (expression_preparation) by rt_rank_mode itself
                    from photontest.engine.analysis import CROSS_SECTIONAL_HOIST_FIELDS

                    if self.in_data and not self.in_library:
                        mode = self.raw_rank_mode
                    elif name == "rank" and (self.in_data or self.clock or not (
                            self.in_library or self.field in CROSS_SECTIONAL_HOIST_FIELDS)):
                        # not hoisted (EntryScore, EntrySkip, DailySetup ...): the compiler's own rank mode
                        self.program.refusals["use_library_data_block: #Rank in a Library item a Data item reads, in "
                                              "a field [PY] does not hoist into the Library or on a strategy "
                                              "clock"] += 1
                return add(Node(f"cross:{name}", args, mode), self._flags(args, {"cross"}))
        p.refusals[f"ast:{type(node).__name__}"] += 1
        return add(Node("unknown", (), type(node).__name__), set())

    def _subtree(self, root: int) -> set[int]:
        seen, stack = set(), [root]
        while stack:
            node_id = stack.pop()
            if node_id not in seen:
                seen.add(node_id)
                stack.extend(self.program.nodes[node_id].args)
        return seen

    def _dtype(self, node: A.Expr) -> str:
        """The dtype [PY]'s full-matrix evaluator gives this value (compiler.compile_static ->
        library._eval_vectorized, NumPy promotion): "b" (bool), "f32", "f64", or "?" (not proven float64). Prices,
        inputs and indicators are float32 arrays; numbers are float64 arrays; an offset (C[1]) and a Library item
        are float64; arithmetic on two float32 (or bool) operands stays float32."""
        def promote(*kinds: str) -> str:
            if "f64" in kinds:
                return "f64"
            return "?" if "?" in kinds else "f32" if "f32" in kinds else "b"

        match node:
            case A.Number():
                return "f64"
            case A.Variable(name):
                key = name.lower()
                if key in self.library or (key in self.parameters and isinstance(self.parameters[key], (int, float))):
                    return "f64"  # a Library item is a float64 matrix; a parameter a number
                if key in self.data:
                    return "?"
                if key in PRICE_FIELDS:
                    return "f32" if PRICE_FIELDS[key] in ("O", "H", "L", "C", "V") else "?"
                if key in self.input_fields:
                    from photontest.realtest_normalize import FLOAT64_METADATA_COLUMNS
                    return "f64" if key in FLOAT64_METADATA_COLUMNS or key == "futures_roll_cost" else "f32"
                if key in ("true", "false"):
                    return "b"
                if (key in ("nan", "barnum", "bar_num") or key in self.runtime or key in self.rt_runtime
                        or key in _POSITION_NAMES):
                    return "f64"  # runtime values are float64 scalars
                return "?"  # an indicator shorthand (float32) or another value not proven float64
            case A.Offset(inner, n):
                # a zero count returns the value itself; any other count a float64 array (missing history)
                return self._dtype(inner) if isinstance(n, A.Number) and n.value == 0 else "f64"
            case A.Compare():
                return "b"
            case A.UnaryOp("-", operand):
                kind = self._dtype(operand)
                return "f64" if kind == "b" else kind  # vec_negate widens bool
            case A.UnaryOp("+", operand):
                return self._dtype(operand)
            case A.BinOp(op, left, right):
                kinds = (self._dtype(left), self._dtype(right))
                if op in ("&", "|"):
                    return "?"
                if kinds == ("b", "b"):
                    # vec_add/vec_subtract/vec_divide (and NumPy's floor_divide) widen two bools; multiply keeps bool
                    return {"*": "b", "%": "?", "MOD": "?"}.get(op, "f64")
                return promote(*kinds)
            case A.FuncCall(name, args):
                low = name.lower()
                kinds = [self._dtype(arg) for arg in args]
                if low in ("abs", "round") and kinds:
                    return kinds[0]
                if low in ("exp", "sign", "rt_sin", "rt_cos", "rt_tan") and kinds:
                    return kinds[0] if kinds[0] in ("f32", "f64") else "?"
                if low in ("sqrt", "log", "sqr", "sin", "cos", "tan", "asin", "acos", "atan", "arcsin", "arccos",
                           "arctan", "tanh", "rt_asin", "rt_acos", "rt_atan", "nz", "nonan", "cdf", "icdf", "logit"):
                    return "f64"  # evaluated on a float64 copy
                if low == "isnan":
                    return "b"
                if low in ("min", "max", "rt_min", "rt_max", "clamp", "pow") and kinds:
                    return promote(*kinds)
                if low in ("if", "iif") and len(kinds) == 3:
                    return "f64" if kinds[1] == kinds[2] == "b" else promote(kinds[1], kinds[2])
                return "?"  # an indicator is a float32 matrix; other functions are not proven float64
            case A.CrossAgg(func, args):
                if func.lower() in ("avg", "sum") and args and self._dtype(args[0]) == "f32":
                    return "f32"  # np.nanmean / np.nansum keep a float32 matrix's dtype
                return "f64" if func.lower() in ("avg", "rank") else "?"
        return "?"

    def aggregate(self, name: str, args: tuple[A.Expr, ...]) -> int:
        """PositionSum(item[, symbol]) / OrderSum([item][, symbol]): an item graph summed per position/order."""
        if self.in_item:
            raise ValueError("nested PositionSum/OrderSum items are not supported")
        args = tuple(args)
        symbol = bool(args) and isinstance(args[-1], A.Variable) and args[-1].name.lower() == "symbol" and len(args) == 2
        if symbol:
            args = args[:1]
        if name == "positionsum" and len(args) != 1 or name == "ordersum" and len(args) > 1:
            # A filter argument other than Symbol (the Python loop evaluates it per item): not lowered yet.
            self.program.refusals[f"aggregate:{name} filter argument"] += 1
            return self._add(Node("unknown", (), name), set())
        saved, self.in_item = self.in_item, True
        try:
            item = self.expr(args[0] if args else A.Number(1.0))
        finally:
            self.in_item = saved
        node = Node(f"agg:{name}", (item,), (self.combined, symbol))
        return self._add(node, {"portfolio"})

    def _trade_context(self) -> bool:
        """[PY] core/exprs.py: T.* and TradeStat read the strategy's closed trades in its own fields (not inside a book
        item, a scope, a Library or Data item: not ported)."""
        return not (self.in_item or self.in_trade_item or self.in_extern or self.in_portfolio_scope or self.in_library
                    or self.in_data or self.producer)

    def tradestat(self, name: str, args: tuple[A.Expr, ...]) -> int:
        """C55: TradeStat*(value[, count[, symbol]]) over the strategy's closed trades ([PY] core/exprs.py tradestat,
        driver.py _eval_tradestat: the symbol filter keeps the trades on the symbol whose index is its value)."""
        if not self._trade_context() or not 1 <= len(args) <= 3:
            self.program.refusals[f"{name} outside a strategy's own field"] += 1
            return self._add(Node("unknown", (), name), set())
        if len(args) == 3 and any(isinstance(node, A.Variable) and node.name.lower().startswith("__rts_sym")
                                  for node in A.walk(args[2])):
            # an RTS symbol reference is not the trade's symbol index (KNOWN_BUGS TradeStat-Symbol-RTS-1)
            return self._refuse(f"{name} with a text, RTS symbol or Extern symbol filter")
        extra = tuple(self.expr(arg) for arg in args[1:])
        if len(extra) == 2:
            # [PY] float()s the filter (text "0" is index 0), where the core would compare a string code: refuse a
            # filter that can produce text (a literal, a branch, a Data item lowered into it), an RTS symbol id
            # (a Library alias of $A) or an Extern read (Extern(B, Symbol) reads another index on [PY])
            if any(self.program.nodes[i].op.startswith(("string", "synth:native_symbol", "synth:symbol_literal",
                                                         "fn:extern")) for i in self._subtree(extra[1])):
                return self._refuse(f"{name} with a text, RTS symbol or Extern symbol filter")
        saved, self.in_trade_item = self.in_trade_item, True
        try:
            item = self.expr(args[0])
        finally:
            self.in_trade_item = saved
        # the symbol flag only with a filter (the two-flag form stays as before)
        flags = (_TRADESTAT_KINDS[name], int(len(extra) >= 1), *((1,) if len(extra) == 2 else ()))
        return self._add(Node("trade:stat", (item, *extra), flags), {"portfolio"})

    def _only_exact_leaves(self, root: int) -> bool:
        """Whether a node's subtree reads only constants and synthesized calendar/bar-count values."""
        stack, seen = [root], set()
        while stack:
            ident = stack.pop()
            if ident in seen:
                continue
            seen.add(ident)
            node = self.program.nodes[ident]
            if not node.args and not node.op.startswith(_INSET_EXACT_LEAVES):
                return False
            if node.op.startswith(("fn:extern", "clock_read", "dvf", "cross:")):
                return False
            stack.extend(node.args)
        return True

    @_outside_field_width
    def piece(self, name: str, node: A.Expr) -> int:
        """The formula ``name`` as ``pieces.py`` writes it. Its windows and sums keep float64, and its result has the precision of
        a price, as [PY]'s: on prices that stand still, WMA(C, 10) is C and not a hair above it. Where a piece is refused (a
        slower clock, a symbol's Extern), the refusal names the formula."""
        refusals = self.program.refusals.copy()
        saved, self.in_piece = self.in_piece, True
        try:
            ident = self.expr(node)
        finally:
            self.in_piece = saved
        if self.program.refusals != refusals:
            self.program.refusals.clear()
            self.program.refusals.update(refusals)
            return self._refuse(f"name:{name}")
        if self.clock or self.in_data or self.producer:
            return ident  # slower clocks and Data items are prepared in float64
        return self._add(Node("round32", (ident,)), self._flags((ident,)))

    @_outside_field_width
    def prepared(self, name: str, args: tuple[A.Expr, ...]) -> int:
        """A prepared indicator (indicator_registry.ast_to_indicator_name): its base-clock matrix from the price
        fields. Other forms (formula sources or lengths, other clocks, Data items) are not ported."""
        from photontest.engine.indicator_registry import ast_to_indicator_name

        args = tuple(args)
        runtime = self.runtime_window(name, args)
        if runtime is not None:
            return runtime
        matrix = ast_to_indicator_name(name, list(args))
        sources, count = _PREPARED_FAMILIES[name]
        lengths = args[len(args) - count:]
        if (matrix is None or matrix.endswith("_avail") or len(args) not in _PREPARED_ARITY.get(name, {1, 2})
                or not all(isinstance(n, A.Number) for n in lengths)):
            self.program.refusals[f"series:{name} other than its prepared indicator"] += 1
            return self._add(Node("unknown", (), name), set())
        if name == "correl":
            fields = args[:2]
        elif len(args) > count and name in {"slope", "linreg", "rsquared", "stderr", "median"}:
            fields = (args[0],)  # base_period naming: the named price field
        else:
            fields = tuple(A.Variable(s) for s in sources)  # close_period names read the implicit sources
        if (self.clock or self.in_data) and name not in _CLOCK_FUNCTIONS:
            self.program.refusals[f"series:{name} on a strategy or Data clock"] += 1
        ids = tuple(self.expr(a) for a in (*fields, *lengths))
        if name in {"pdi", "mdi"}:
            # The ADX request's own settings (indicators_v2.adx_2d), as for ADX.
            available = False if self.in_extern else bool(self.options.get("rt_adx_use_available_bars", False))
            seed = not self.in_extern and str(self.options.get("rt_adx_seed_mode") or "photon").strip().lower() == "realtest"
        else:
            available, seed = (True if self.in_extern else self.available), False
        return self._add(Node(f"fn:{name}", ids, (available, True, False, seed)), self._flags(ids))

    def _post_process_source(self, ids: tuple[int, ...], source: A.Expr, kinds: list[str] | None = None) -> tuple[int, ...]:
        """A window function's formula source with [PY]'s NumPy dtypes (numpy_dtypes ``source``): a Library item or
        base-clock field post-processes it (library._rewrite_post_process_ast -> _eval_full_matrix), so float32
        arithmetic of prices (V * C, C / V, V - C) is rounded to float32 before the window, as in a symbol Extern's
        formula (_evaluate_extern_requests). eval_scalar, clock and Data preparation evaluate it in float64."""
        from photontest.engine.library import _ast_is_vectorizable

        if (self.clock or self.in_data or self._scalar_here or self.in_piece
                or isinstance(source, A.Number) or not _ast_is_vectorizable(source)):
            return ids
        root, kind = self.numpy_dtypes(ids[0], "", None, source=True)
        if kinds is not None:
            kinds.append(kind)
        return (root, *ids[1:])

    def _refuse(self, reason: str) -> int:
        self.program.refusals[reason] += 1
        return self._add(Node("unknown", (), reason), set())

    @property
    def _scalar_here(self) -> bool:
        """eval_scalar evaluates this call itself: a runtime field's own formula (a Library, Data or Extern item is a
        prepared matrix there)."""
        return self.scalar and not (self.in_library or self.in_data or self.in_extern)

    def _series_source(self, name: str, node: A.Expr) -> int | None:
        """eval_scalar's window source: a matrix the formula names (_lookup_data_array), static on the base clock."""
        if not isinstance(node, A.Variable) or node.name.lower() in self.data:
            return None
        ident = self.expr(node)
        if self.program.nodes[ident].op in {"const", "string", "unknown", "name"} \
                or self.program.flags[ident] & {"position", "portfolio"}:
            return None
        return ident

    def _numpy_source(self, node: A.Expr) -> tuple[int, str]:
        """A vectorized helper's input as [PY]'s matrix evaluator gives it, with its dtype kind (_dtype). Outside
        eval_scalar (which computes in float64), float32 arithmetic of two float32 matrices (C - O) is rounded to
        float32 once; deeper float32 arithmetic keeps its float64 value (kind "f32?")."""
        ident = self.expr(node)
        if self._scalar_here:
            return ident, "f64"
        kind = self._dtype(node)
        if kind != "f32" or isinstance(node, A.Variable):
            return ident, kind
        if (isinstance(node, A.BinOp) and node.op in {"+", "-", "*", "/"}
                and all(isinstance(side, A.Variable) and self._dtype(side) == "f32" for side in (node.left, node.right))):
            return self._add(Node("round32", (ident,)), self._flags((ident,))), "f32"
        return ident, "f32?"

    def _window_node(self, op: str, sources: tuple[int, ...], params: tuple[A.Expr, ...], static_ok: bool) -> int:
        """A helper node: its sources (static columns) and controls. A control that reads the position is evaluated
        at the event (rt.rs); a computed static control is refused (the row evaluator wants a constant)."""
        ids = tuple(self.expr(p) for p in params)
        for ident in ids:
            node, flags = self.program.nodes[ident], self.program.flags[ident]
            if node.op == "const":
                continue
            if not flags & {"position", "portfolio"} or not static_ok or self.clock:  # rt.rs reads a base-clock source
                return self._refuse(f"helper:{op} with a computed control")
        args = (*sources, *ids)
        # eval_scalar's native rule for a count that reads a value (window.rs `at`)
        attr = None
        if self._scalar_here and op in _NATIVE_WINDOWS and window_count_is_runtime(params[-1]):
            attr = "runtime_available" if self.library_available else "runtime_strict"
        return self._add(Node(f"fn:{op}", args, attr), self._flags(args))

    def runtime_window(self, name: str, args: tuple[A.Expr, ...]) -> int | None:
        """R15: Highest(H, BarsHeld) & co. in a runtime formula: eval_scalar's window (expr_eval.py eval_scalar,
        core/exprs.py _series) with the count read at the event."""
        if (name not in _RUNTIME_WINDOWS or not self._scalar_here or not args or len(args) > 2
                or isinstance(args[-1], A.Number)):
            return None
        period = self.expr(args[-1])
        if not self.program.flags[period] & {"position", "portfolio"}:
            return None
        if self.clock:
            return self._refuse(f"helper:{name} with a runtime count on a strategy clock")
        source = (self._series_source(name, args[0]) if len(args) == 2
                  else self.expr(A.Variable(_RUNTIME_DEFAULT_SOURCE[name])))
        if source is None:
            return self._refuse(f"helper:{name} with a runtime count over a computed series")
        return self._window_node(_RUNTIME_WINDOWS[name], (source,), (args[-1],), True)

    @_outside_field_width
    def window_helper(self, name: str, args: tuple[A.Expr, ...]) -> int:
        """R13: the scalar series helpers (rust_core/src/window.rs), in the forms Python evaluates; any other form
        is refused (Python runs it, or raises)."""
        from photontest.engine.indicator_registry import _period_value

        scalar = self._scalar_here
        if name == "untiltrue":
            # expr_eval: the bars until the condition fires, read forward from the formula bar
            return self._refuse("helper:UntilTrue reads bars after the formula bar (look-ahead)")
        if name in {"sincetrue", "barssince"} and len(args) == 1:
            return self.script_memory("barssince", args)
        if (self.clock or self.in_data_item) and name not in _CLOCK_FUNCTIONS:
            return self._refuse(f"helper:{name} on a strategy or Data clock")
        if self.in_extern:
            return self._refuse(f"helper:{name} inside Extern")
        if name in {"sincetrue", "barssince", "whentrue", "sumsince"} and not scalar:
            return self.static_window(name, args)
        if name in _SCALAR_HELPERS and not scalar:
            return self._refuse(f"helper:{name} outside a runtime formula")

        def number(node: A.Expr, low: float, whole: bool = True) -> bool:
            return (isinstance(node, A.Number) and math.isfinite(node.value) and node.value >= low
                    and (not whole or float(node.value).is_integer()))

        def static(*nodes: A.Expr) -> tuple[int, ...] | None:
            ids = tuple(self.expr(n) for n in nodes)
            return None if any(self.program.flags[i] & {"position", "portfolio"} for i in ids) else ids

        n = len(args)
        if name in _RT_HELPERS:
            controls = {"rt_cross": (2, ()), "rt_counttrue": (2, ((0, True),)), "rt_whentrue": (4, ((0, True), (1, True))),
                        "rt_sumsince": (4, ((0, True), (1, True))), "rt_top": (2, ((1, True),)),
                        "rt_nthofmonth": (6, ((1, True), (None, False)))}
            if name in {"rt_peak", "rt_peakbars", "rt_trough", "rt_troughbars"}:
                arity, rules = n if n in {2, 3} else -1, ((0, False), (1, True))[:max(n - 1, 0)]
            else:
                arity, rules = controls[name]
            if n != arity:
                return self._refuse(f"helper:{name} with {n} arguments")
            sources = args[:arity - len(rules)]
            for node, (low, whole) in zip(args[arity - len(rules):], rules):
                if not isinstance(node, A.Number) or not math.isfinite(node.value):
                    return self._refuse(f"helper:{name} with a computed control")
                if low is not None and (node.value < low or (whole and not float(node.value).is_integer())
                                        or (low == 0 and not whole and node.value <= 0)):
                    return self._refuse(f"helper:{name} control {node.value} (Python raises)")
            if name == "rt_nthofmonth" and not (1 <= args[4].value <= 7 and args[5].value != 0):
                return self._refuse("helper:rt_nthofmonth weekday or ordinal (Python raises)")
            if any(self.program.flags[i] & {"position", "portfolio"} for i in (self.expr(a) for a in sources)):
                return self._refuse(f"helper:{name} of a position or portfolio value")
            kinds = [self._numpy_source(a) for a in sources]
            if name == "rt_sumsince" and not scalar and not (args[2].value == 0 and args[3].value == 1):
                # realtest_series_2d's np.sum of the data window in the data's dtype. A static field runs the per-bar
                # loop (expr_eval._eval_expr_over_all_bars: a float64 matrix); a Library item's post-process passes a
                # named matrix as stored (a float32 price sums in float32) and a formula as a float64 matrix
                # (library._resolve_postprocess_param).
                kind = kinds[1][1]
                if kind == "f32?" or (self.in_library and isinstance(args[1], A.Variable) and kind not in {"f32", "f64"}):
                    return self._refuse("helper:rt_sumsince of data whose dtype is not reproduced")
                if kind == "f32" and self.in_library and isinstance(args[1], A.Variable):
                    name = "rt_sumsince32"
            args_ids = (*(i for i, _ in kinds), *(self.expr(a) for a in args[len(sources):]))
            return self._add(Node(f"fn:{name}", args_ids), self._flags(args_ids))
        if name == "cross":
            ids = static(*args) if n == 2 else None
            if ids is None:
                return self._refuse("helper:cross of a position or portfolio value or with other than two arguments")
            return self._add(Node("fn:cross", ids), self._flags(ids))
        if name == "nthofmonth":
            if n != 1 or not number(args[0], 1):
                return self._refuse("helper:nthofmonth with other than one positive whole constant")
            day = self._add(Node("calendar", (), "TradingDayOfMonth"), set())
            target = self.expr(args[0])
            return self._add(Node("cmp==", (day, target)), set())
        if name in {"counttrue", "trueinrow", "sincetrue", "barssince", "ref"}:
            if n != 2:
                return self._refuse(f"helper:{name} with {n} arguments")
            if name in {"counttrue", "trueinrow"} and not isinstance(args[0], A.Variable):
                ids = static(args[0])  # the condition form: the condition at each earlier bar (get_offset)
                source = ids[0] if ids else None
            else:
                source = self._series_source(name, args[0])
            if source is None:
                return self._refuse(f"helper:{name} over a value that is not a static base-clock matrix")
            if isinstance(args[1], A.Number) and not number(args[1], 0 if name == "ref" else 1):
                return self._refuse(f"helper:{name} count {args[1].value} (Python raises)")
            op = "sincetrue" if name == "barssince" else name
            return self._window_node(op, (source,), (args[1],), scalar)
        if name in {"highestbars", "lowestbars"}:
            if n == 1:
                source: int | None = self.expr(A.Variable("H" if name == "highestbars" else "L"))
            elif n == 2:
                source = self._series_source(name, args[0])
            else:
                source = None
            if source is None:
                return self._refuse(f"helper:{name} over a value that is not a static base-clock matrix")
            if isinstance(args[-1], A.Number) and not number(args[-1], 1):
                return self._refuse(f"helper:{name} count {args[-1].value} (Python raises)")
            return self._window_node(name, (source,), (args[-1],), scalar)
        if name in {"avg", "sma"}:
            period = _period_value(args[-1]) if n == 2 else None
            if name == "avg" and not scalar:
                # a static formula: library._call_vec_func's bottleneck move_mean (min_count 1) of a literal count; a
                # Library item: the post-process _sma_2d (library.classify_library_item) with the Library's
                # UseAvailableBars
                if not (n == 2 and isinstance(period, int) and period >= 1 and isinstance(args[1], A.Number)):
                    return self._refuse("helper:avg other than (series, literal count) in a static formula")
                if self.program.flags[self.expr(args[0])] & {"position", "portfolio"}:
                    return self._refuse("helper:avg of a position or portfolio value")
                source = self._numpy_source(args[0])[0]
                args_ids = (source, self.expr(args[1]))
                if self.in_library:
                    return self._add(Node("fn:avg_pp", args_ids, (self.library_available, False, False, False)),
                                     self._flags(args_ids))
                return self._add(Node("fn:avg", args_ids), self._flags(args_ids))
            if name == "avg" and isinstance(period, int) and n == 2:
                # eval_scalar: postprocess_signature -> _sma_2d over the scalar bars (prefix sums, available bars)
                if period < 1:
                    return self._refuse("helper:avg count (Python raises)")
                ids = static(args[0])
                if ids is None:
                    return self._refuse("helper:avg of a position or portfolio value")
                args_ids = (*ids, self.expr(A.Number(float(period))))
                return self._add(Node("fn:avg_pp", args_ids, (True, False, False, False)), self._flags(args_ids))
            if n not in {1, 2} or (n == 2 and period is not None and not isinstance(period, int)):
                return self._refuse(f"helper:{name} form")
            source = self.expr(A.Variable("C")) if n == 1 else self._series_source(name, args[0])
            if source is None:
                return self._refuse(f"helper:{name} over a value that is not a static base-clock matrix")
            if isinstance(args[-1], A.Number) and not number(args[-1], 1):
                return self._refuse(f"helper:{name} count {args[-1].value} (Python raises)")
            return self._window_node("win_avg", (source,), (args[-1],), True)
        if name == "top":
            source = self._series_source(name, args[0]) if n == 3 else None
            if source is None:
                return self._refuse("helper:top other than (matrix, rank, count)")
            if any(isinstance(a, A.Number) and not number(a, 1) for a in args[1:]):
                return self._refuse("helper:top rank or count (Python raises)")
            return self._window_node("top", (source,), args[1:], True)
        if name in {"whentrue", "sumsince"}:
            sources = (self._series_source(name, args[0]), self._series_source(name, args[1])) if n == 3 else (None,)
            if any(s is None for s in sources):
                return self._refuse(f"helper:{name} other than (matrix, matrix, count)")
            if isinstance(args[2], A.Number) and not number(args[2], 1):
                return self._refuse(f"helper:{name} count (Python raises)")
            return self._window_node(name, sources, (args[2],), True)
        # peak, peakbars, trough, troughbars: the zigzag over the whole history to the formula bar
        source = self._series_source(name, args[0]) if n in {2, 3} else None
        if source is None:
            return self._refuse(f"helper:{name} other than (matrix, pct[, n])")
        if not number(args[1], 0, whole=False) or args[1].value <= 0 or (n == 3 and not number(args[2], 1)):
            return self._refuse(f"helper:{name} with a computed or invalid percent or occurrence")
        ids = (source, *(self.expr(a) for a in args[1:]))
        return self._add(Node(f"fn:{name}", ids), set())

    def _static_sources(self, label: str, args: tuple[A.Expr, ...]) -> tuple[int, ...] | None:
        """W18: sources of a Rust-only helper: any static formula on the base clock (no position or portfolio). A lag
        written in them counts own bars (a Library or Data item keeps its own lags: it is one shared column)."""
        saved, self._own_scope = self._own_scope, True
        try:
            ids = tuple(self.expr(a) for a in args)
        finally:
            self._own_scope = saved
        if any(self.program.flags[i] & {"position", "portfolio"} for i in ids):
            self._refuse(f"{label} of a position or portfolio value")
            return None
        return ids

    def _count(self, label: str, node: A.Expr) -> int | None:
        """A whole-number constant count of at least 1."""
        if not (isinstance(node, A.Number) and math.isfinite(node.value) and node.value >= 1
                and float(node.value).is_integer()):
            self._refuse(f"{label} count must be a whole-number constant of at least 1")
            return None
        return self.expr(node)

    def static_window(self, name: str, args: tuple[A.Expr, ...]) -> int:
        """W18: BarsSince(cond, n), WhenTrue(cond, x, n), SumSince(cond, x, n) in a static formula (entry fields,
        static exit fields, Library items): Rust-only static columns over the kernel eval_scalar's form uses
        (window.rs `at`), with any static source. The Python engine has these only in formulas reading the position."""
        label = {"sincetrue": "BarsSince", "barssince": "BarsSince", "whentrue": "WhenTrue", "sumsince": "SumSince"}[name]
        arity = 2 if label == "BarsSince" else 3
        if len(args) != arity:
            return self._refuse(f"{label} with {len(args)} arguments")
        sources = self._static_sources(label, args[:-1])
        count = self._count(label, args[-1])
        if sources is None or count is None:
            return self._add(Node("unknown", (), label), set())
        op = "sincetrue" if label == "BarsSince" else name
        ids = (*sources, count)
        return self._memory(Node(f"fn:{op}", ids, "own_bars"), self._flags(ids))

    def _memory(self, node: Node, flags: set[str]) -> int:
        ident = self._add(node, flags)
        self.script_memory_ids.add(ident)
        return ident

    def reads_script_memory(self, root: int) -> bool:
        seen, stack = set(), [root]
        while stack:
            ident = stack.pop()
            if ident in seen:
                continue
            if ident in self.script_memory_ids:
                return True
            seen.add(ident)
            stack.extend(self.program.nodes[ident].args)
        return False

    def script_memory(self, name: str, args: tuple[A.Expr, ...]) -> int:
        """W18 (spec 5.1): ValueWhen, BarsSince(cond), HighestSince, LowestSince (static columns per symbol on its own
        bars) and AtEntry (the value on the position's entry decision bar). Rust core only."""
        label = {"valuewhen": "ValueWhen", "atentry": "AtEntry", "highestsince": "HighestSince",
                 "lowestsince": "LowestSince", "barssince": "BarsSince"}[name]
        # a base-clock Data item (also a Library item that reads one: the plan lowers it as a request) is the same
        # per-symbol column; another clock is not
        if self.clock:
            return self._refuse(f"{label} on a strategy or Data clock other than the test clock")
        if self.in_extern:
            return self._refuse(f"{label} inside Extern")
        unknown = lambda: self._add(Node("unknown", (), label), set())  # noqa: E731
        if name == "atentry":
            if len(args) != 1:
                return self._refuse(f"AtEntry with {len(args)} arguments")
            if self.in_library or self.field not in _EXIT_FIELDS:
                return self._refuse("AtEntry outside ExitRule, ExitStop and ExitLimit")
            if self.pyramid:
                return self._refuse("AtEntry with pyramiding (the adds blend into one position)")
            sources = self._static_sources(label, args)
            if sources is None:
                return unknown()
            return self._memory(Node("fn:atentry", sources), self._flags(sources, {"position"}))
        if name == "valuewhen":
            if len(args) not in {2, 3}:
                return self._refuse(f"ValueWhen with {len(args)} arguments")
            sources = self._static_sources(label, args[:2])
            count = self._count(label, args[2]) if len(args) == 3 else self.expr(A.Number(1.0))
            if sources is None or count is None:
                return unknown()
            # the RealTest-import WhenTrue(cond, x, 0, n) kernel (window.rs rt_whentrue): x at the nth latest true bar
            ids = (*sources, self.expr(A.Number(0.0)), count)
            return self._memory(Node("fn:rt_whentrue", ids, "own_bars"), self._flags(ids))
        arity = 1 if name == "barssince" else 2
        if len(args) != arity:
            return self._refuse(f"{label} with {len(args)} arguments")
        sources = self._static_sources(label, args)
        if sources is None:
            return unknown()
        op = "barssince_all" if name == "barssince" else name
        return self._memory(Node(f"fn:{op}", sources, "own_bars"), self._flags(sources))

    def _mark(self) -> tuple[Any, ...]:
        p = self.program
        return len(p.nodes), Counter(p.ops), Counter(p.refusals), dict(self._lib_ids), dict(self._self_refs)

    def _restore(self, mark: tuple[Any, ...]) -> None:
        size, ops, refusals, lib_ids, self_refs = mark
        p = self.program
        for node in p.nodes[size:]:
            if p._index.get(node, -1) >= size:
                del p._index[node]
        del p.nodes[size:], p.flags[size:]
        # copies: field_text restores one mark twice, and the lowering between them must not write into it
        p.ops, p.refusals = Counter(ops), Counter(refusals)
        self._lib_ids, self._self_refs = dict(lib_ids), dict(self_refs)
        self.script_memory_ids = {ident for ident in self.script_memory_ids if ident < size}

    def field_text(self, value: Any, lower: Any = None, scalar: bool = False) -> int:
        """A field's formula. One that reads the position or portfolio is evaluated by [PY]'s eval_scalar, whose
        series helpers differ from the row evaluator's (window_helper): such a field is lowered again in that mode
        (`scalar`: the field always runs on eval_scalar when it calls a helper)."""
        lower = lower or self.text
        if not (isinstance(value, str) and _HELPER_CALL.search(value)):
            return lower(value)
        if not scalar:
            mark = self._mark()
            self._runtime_seen = False
            root = lower(value)
            if not (self._runtime_seen or self.program.flags[root] & {"position", "portfolio"}):
                if sum(self.program.refusals.values()) == sum(mark[2].values()):
                    return root
                # a refused helper may have hidden a runtime count (Ref(C, BarsHeld)): try eval_scalar's reading
                self._restore(mark)
                saved, self.scalar, self._runtime_seen = self.scalar, True, False
                try:
                    root = lower(value)
                finally:
                    self.scalar = saved
                if self._runtime_seen or self.program.flags[root] & {"position", "portfolio"}:
                    return root
                self._restore(mark)
                return lower(value)
            self._restore(mark)
        saved, self.scalar = self.scalar, True
        try:
            return lower(value)
        finally:
            self.scalar = saved

    @_outside_field_width
    def series(self, name: str, args: tuple[A.Expr, ...]) -> int:
        from photontest.engine.indicator_registry import (
            AvailableBars, _available_count_function, _period_value, ast_to_indicator_name,
        )
        from photontest.engine.library import build_scalar_env, substitute_scalars

        # Clock preparation substitutes scalar Data definitions into indicator
        # controls. Do the same before recognizing min(BarNum, n), without
        # folding clocked Data reads elsewhere in the expression.
        alias_count = False
        if args:
            scalars = build_scalar_env({key: item.get("expression") for key, item in self.data.items()
                                        if key not in self.library})
            count = substitute_scalars(args[-1], scalars)
            alias_count = count != args[-1]
            args = (*args[:-1], count)

        runtime = self.runtime_window(name, args)
        if runtime is not None:
            return runtime
        # [PY]'s same-clock producer builds a Data item's windows in float64 (indicators_v2.FLOAT64_FAMILIES): the
        # node runs the producer kernels (ir.rs FunctionOptions float64)
        producer64 = (self.in_data and not self.clock) or self.producer
        available = self.library_available if self.in_library else self.available
        precomputed = ast_to_indicator_name(name, list(args)) is not None
        # A request's Extern(Symbol, ...) runs on its producer with the producer's settings (expression_preparation
        # extern_nodes -> evaluate_tf_expressions), not with the base path's Extern rules.
        extern = self.in_extern and not self.producer
        if name in {"bbtop", "bbbot", "rt_percentrankn"}:
            if name == "rt_percentrankn":
                if len(args) != 3:
                    raise ValueError("PercentRankN requires percentile, source and length")
                args = (args[1], args[0], args[2], A.Variable("C"))
            else:
                if len(args) != 2 or not all(isinstance(arg, A.Number) for arg in args):
                    raise ValueError("BBTop/BBBot require constant length and multiplier")
                precomputed = True
                args = (A.Variable("C"), *args)
            ids = self._post_process_source(tuple(self.expr(a) for a in args), args[0])
            flags = self._flags(ids)
            if (producer64 or self.clock) and name in _NATIVE_FLOAT64_FAMILIES:
                flags.add("native_float64")  # indicators_v2 "bb" in the producer's float64 (funcs.rs call)
            return self._add(Node(f"fn:{name}", ids, (available, precomputed, False, False)), flags)
        # Strict Library calls with an explicit source are post-processed in f64,
        # even when an equivalent precomputed indicator also exists (library.py).
        strict_library = (precomputed and self.in_library and not self.in_extern and not available and len(args) == 2
                          and name in {"ma", "highest", "lowest", "rsi", "stddev"})
        # On a producer clock [PY] binds a strict Library MA or StdDev of a price to the producer's prepared matrix
        # (sma_2d, stddev_2d: Bottleneck, the producer's availability): the node stays precomputed (funcs.rs).
        if strict_library and not (self.clock and name in {"ma", "stddev"}):
            precomputed = False
        if precomputed:
            available = True if extern else self.available
        elif producer64 and name not in {"rt_ma", "rt_sum"}:
            # the producer's expr_eval post-processes a formula window with available bars (expr_eval.py:1513)
            available = True
        if name == "sum" and (producer64 or self.clock or (
                self.static_sum and not (self.in_library or self.in_extern or self._scalar_here))):
            # the producer's, every clock's and compile_static's evaluator (library._call_vec_func) sums with
            # roll_sum_2d: Bottleneck move_sum of a float64 copy, available bars, a float32 result
            precomputed, available, producer64 = True, True, False
        if name in {"rt_ma", "rt_sum"} and (not self.in_library or self.clock):
            available = self.library_available
        period = _period_value(args[-1]) if args else None
        available_count = isinstance(period, AvailableBars) and _available_count_function(name, args)
        if isinstance(period, AvailableBars) and name == "ema":
            self.program.refusals["window:EMA with an available-bar count"] += 1
        # Row 9: [PY]'s producer post-processes MA / rt_ma of a formula (no prepared name) with its Min(BarNum, n)
        # count as an available-bar window (indicator_registry.apply_post_process: AvailableBars forces available
        # bars; MA over the symbol's own producer bars, on_own_rows; rt_ma over its physical bars), the base clock's
        # own-bar count (available_count)
        own_count = (available_count and self.producer and not precomputed and name in {"ma", "rt_ma"})
        if isinstance(period, AvailableBars) and self.producer and not own_count:
            # [PY] binds only the indicator names (lower_indicator_calls: highest_h_3_avail) to the producer's fixed
            # indicator; another call keeps its Min(BarNum, n) count matrix there
            self.program.refusals[f"window:{name} with an available-bar count on a producer"] += 1
        if isinstance(period, AvailableBars):
            if alias_count and self.in_data and not self.clock and not self.producer:
                self.program.refusals["window:same-clock Data available-bar alias needs producer gap alignment"] += 1
            args = (*args[:-1], A.Number(float(period)))
            if (self.clock or self.in_data) and not own_count:
                # Clock and Data preparation bind *_avail to the producer's indicator over available bars
                # (tf_resolve._bind_available_bar_aliases), whatever UseAvailableBars says for a plain count.
                available, available_count = available or available_count, False
        if name in {"atr", "adx", "cci"}:
            if len(args) != 1:
                raise ValueError(f"{name.upper()} requires implicit H, L, C sources and a constant length")
            args = (A.Variable("H"), A.Variable("L"), A.Variable("C"), args[0])
        elif len(args) == 1 and name in {"ma", "ema", "highest", "lowest", "roc", "rsi", "percentrank", "stddev"}:
            source = {"highest": "H", "lowest": "L"}.get(name, "C")
            args = (A.Variable(source), args[0])
        elif len(args) != 2:
            raise ValueError(f"{name} requires a source and a constant length")
        ids = tuple(self.expr(a) for a in args)
        if self.producer:
            self._history_read(ids[0])
        # RT rolling functions determine physical bars from C, independently of
        # missing operands. The other functions retain their union-calendar rows.
        ids += (self.variable("C"),)
        if name == "adx":
            available = False if extern else bool(self.options.get("rt_adx_use_available_bars", False))
        if name == "sum" and not self.in_library:
            available = True
        if name == "sum" and self.in_extern and not (self.clock or self.in_data or self.producer):
            # a symbol Extern's formula runs _eval_vectorized: roll_sum_2d, available bars, a float32 result
            precomputed, available = True, True
        if name == "roc":
            available = self.roc_available
        if name == "stddev" and not (precomputed or strict_library or self.clock or isinstance(period, AvailableBars)):
            formula = self.stddev_formula(args, ids)
            if formula is not None:
                return formula
        # Row 9: StdDev of a formula or of a Data/Library item on a producer (expr_eval's post-process: float64,
        # available bars) or in a base-clock Library or Data item (library._rewrite_post_process_ast: the Library
        # availability) is indicators_v2._roll_std_2d over the symbol's own bars (apply_post_process, on_own_rows):
        # funcs.rs population_std, own.rs
        post_processed = not extern and (self.producer or (not self.clock and (self.in_library or self.in_data)))
        if name == "stddev" and self.clock and not (extern or precomputed or self.producer
                                                    or isinstance(period, AvailableBars)):
            # a strategy's own clock: [PY]'s clock preparation post-processes it as a producer does (expr_eval.eval_row:
            # float64, available bars, the clock's own bars), whatever UseAvailableBars says
            post_processed, available, producer64 = True, True, True
        if name == "stddev" and not post_processed and (
                not (precomputed or strict_library) or (self.clock and not precomputed)):
            # Ported: the prepared indicator (indicators_v2.stddev_2d: the float32 cache, or float64 in clock
            # preparation), a strict Library call on a price field (indicators_v2._roll_std_2d in float64), a
            # formula source in a strategy field (stddev_formula) and the post-processed forms above. A symbol
            # Extern's formula and a field's StdDev of an indicator or item on the test's own bars are not ported.
            self.program.refusals["series:StdDev outside a prepared base-clock indicator or a strategy field's "
                                  "price arithmetic"] += 1
        # Value-changing settings are hash-consed with the node. Tuple layout is
        # mirrored by FunctionOptions::from_attr in the Rust IR reader.
        attr = (available, precomputed, available_count,
                not extern and str(self.options.get("rt_adx_seed_mode") or "photon").strip().lower() == "realtest")
        if name not in {"atr", "adx", "cci"}:
            ids = self._post_process_source(ids, args[0])
        flags = self._flags(ids)
        if (self.producer or self.clock) and name in _NATIVE_FLOAT64_FAMILIES:
            # tf_resolve._clock_indicator_matrices: [PY]'s clock and producer preparation builds these in float64
            flags.add("native_float64")
        if producer64 or self.in_piece:
            # a fifth attribute (FunctionOptions float64): the node is not the base clock's float32 one
            attr = (*attr, True)
        return self._add(Node(f"fn:{name}", ids, attr), flags)

    def stddev_formula(self, args: tuple[A.Expr, ...], ids: tuple[int, ...]) -> int | None:
        """StdDev(formula, n) in a strategy field: indicators_v2._roll_std_2d (population, available bars) over the
        formula, as [PY] post-processes it (indicator_registry.apply_post_process, use_available_bars True).

        A static field runs compile_static's per-bar loop (the vector path has no StdDev of a formula):
        expr_eval._eval_expr_over_all_bars evaluates the source row by row with NumPy, so float32 prices stay
        float32 through +, -, *, / (``round32``), a number is a float64 row and an offset keeps its row's dtype. A
        field that reads the position runs eval_scalar, whose source (_eval_expr_over_scalar_bars) is float64
        throughout. Ported sources: prices and inputs, numbers, literal offsets, +, -, *, / and negation. Anything
        else (an indicator, a function, a Library or Data item, a position value) returns None (refused); so does
        a count other than a literal whole number of at least 2, or a Library, Data or Extern formula.
        """
        if (self.in_library or self.in_data or self.in_extern or self.flat_field or len(args) != 2
                or not isinstance(args[1], A.Number) or not float(args[1].value).is_integer() or args[1].value < 2):
            return None  # a flattened field (FlatExpr) has no StdDev of a formula: [PY] raises
        p, rows = self.program, not self._scalar_here
        # A Library or Data item is its stored matrix in [PY] (evaluated by other rules); its graph may also be an
        # inline formula's (hash-consing), so both are refused.
        stored = {ident for key, ident in self._lib_ids.items() if key[0] in {"library", "data"}}
        memo: dict[int, tuple[int, str] | None] = {}

        def visit(ident: int) -> tuple[int, str] | None:
            if ident in memo:
                return memo[ident]
            node, flags = p.nodes[ident], p.flags[ident]
            op, out = node.op, None
            if flags & {"position", "portfolio", "seq", "cross"} or node.clock or (ident in stored and op != "const"):
                out = None
            elif op == "const":
                out = (ident, "f64")
            elif op in {"field", "input"}:
                kind = self.source_kinds.get(str(node.attr), "f32" if op == "field" else None)
                if kind is None and op == "input":
                    from photontest.realtest_normalize import FLOAT64_METADATA_COLUMNS
                    kind = ("f64" if str(node.attr).lower() in FLOAT64_METADATA_COLUMNS
                            or node.attr == "futures_roll_cost" else "f32")
                out = (ident, kind) if kind in {"f32", "f64"} else None
            elif op == "offset":
                count = p.nodes[node.args[1]]
                inner = visit(node.args[0])
                if (count.op == "const" and float(count.attr).is_integer() and count.attr >= 0
                        and inner is not None):
                    out = (self._rebuild(node, flags, [inner[0], node.args[1]]), inner[1])
            elif op == "un-":
                inner = visit(node.args[0])
                if inner is not None:
                    out = (self._rebuild(node, flags, [inner[0]]), inner[1])
            elif op in {"bin+", "bin-", "bin*", "bin/"}:
                left, right = visit(node.args[0]), visit(node.args[1])
                if left is not None and right is not None:
                    new = self._rebuild(node, flags, [left[0], right[0]])
                    if rows and left[1] == right[1] == "f32":
                        out = (p.add(Node("round32", (new,), None, node.clock), set(flags)), "f32")
                    else:
                        out = (new, "f64")
            memo[ident] = out
            return out

        source = visit(ids[0])
        if source is None:
            return None
        ids = (source[0], *ids[1:])
        attr = (True, False, False, not self.in_extern and str(self.options.get("rt_adx_seed_mode") or "photon")
                .strip().lower() == "realtest")
        return self._add(Node("fn:stddev", ids, attr), self._flags(ids))

    def numpy_dtypes(self, root: int, field: str, text: Any, *, source: bool = False) -> Any:
        """A static price field with Python's NumPy dtypes, node by node (G8).

        compiler.compile_static evaluates a static price field with library._eval_vectorized: the price cache and
        prepared indicators keep their matrix dtype (float32 for a frame), a number is a float64 array, and every
        operation follows NumPy's result type. The Rust core computes in float64, so each +, -, *, / of two float32
        operands gets a ``round32`` node (float64 arithmetic of two float32 values rounded once to float32 equals
        the float32 operation). Kinds: "f32", "f64", "b" (a comparison or logical value: bool, or float64 where a
        side is missing, so its NumPy dtype depends on the data). Every node of the field needs a rule; a node
        without one, or a mix whose result dtype the data decides, refuses the run (Python runs it).
        Returns the new root; the original nodes stay for the other fields that read them.

        ``source``: the source of a post-processed window function (library._rewrite_post_process_ast evaluates it
        with _eval_full_matrix, NumPy's dtypes as above). Nothing is refused there: a node without a rule keeps its
        value and counts as "u" (width unknown), and arithmetic whose width the data decides is left unrounded. Returns
        (new root, kind).
        """
        from photontest.engine.library import _ast_is_vectorizable

        class _Width(Exception):
            pass

        p = self.program
        data_ids = {ident for key, ident in self._lib_ids.items() if key[0] == "data"}
        library_roots = {ident: key[1] for key, ident in self._lib_ids.items() if key[0] == "library"}
        memo: dict[int, tuple[int, str]] = {}

        def refuse(what: str) -> tuple[int, str]:
            if source:
                raise _Width
            p.refusals[f"dtype:{what} in a static price field ({field})"] += 1
            return root, "refused"  # the run is refused; the kind only has to end the walk

        def mix(kinds: list[str], op: str) -> str | None:
            """NumPy's result kind for these operands; None when the data or an unknown width decides it."""
            unique = set(kinds)
            arithmetic = op in {"bin+", "bin-", "bin*", "bin/", "fn:pow"} or op[3:] in _ROW_MATH
            if "u" in unique:
                # "u": a float32 or float64 (or bool) matrix whose values Rust has, width not known here. With a
                # float64 operand the result is float64 either way; a selection of u values only is u; anything else
                # (u with float32, u + u) depends on the width.
                if "f64" in unique and unique <= {"u", "f64"}:
                    return "f64"
                return "u" if unique == {"u"} and not arithmetic else None
            if unique == {"f32"}:
                return "f32"
            if "f32" in unique and "b" in unique:
                return None
            if "f64" in unique or "f32" in unique:
                return "f64"
            # only comparison/logical values: + and - of two bools are float64 (expr_eval.vec_add/vec_subtract),
            # / is float64 (vec_divide); * and min/max/abs keep a bool
            return "f64" if op in {"bin+", "bin-", "bin/", "un-"} else "b"

        def visit(ident: int) -> tuple[int, str]:
            if ident in memo:
                return memo[ident]
            try:
                out = visit_node(ident)
            except _Width:
                out = (ident, "u")
            memo[ident] = out
            return out

        def visit_node(ident: int) -> tuple[int, str]:
            node, flags = p.nodes[ident], p.flags[ident]
            op = node.op
            if op == "const" or op in {"synth:nan", "synth:bar_num", "synth:barnum"}:
                # a float64 array (a scalar Data or Library item is substituted as a number); BarNum is run.py's
                # float64 matrix
                out = (ident, "f64")
            elif flags & {"position", "portfolio", "seq"}:
                out = refuse(op)
            elif ident in self._published:
                out = (ident, "f64")  # a producer request: a float64 matrix (ClockRows) in [PY]
            elif ident in data_ids:
                # a Data item's matrix: its values are the Rust core's (the Data item parity), its width is the
                # preparation's (float32 or float64), so it is only combined where the width cannot matter
                out = (ident, "u")
            elif op in {"synth:true", "synth:false"}:
                out = (ident, "b")
            elif op in {"field", "input"}:
                kind = self.source_kinds.get(str(node.attr), "f32" if op == "field" else None)
                if kind is None and op == "input":
                    from photontest.realtest_normalize import FLOAT64_METADATA_COLUMNS
                    kind = ("f64" if str(node.attr).lower() in FLOAT64_METADATA_COLUMNS
                            or node.attr == "futures_roll_cost" else "f32")  # spec.columnar / the cache's dtypes
                out = (ident, kind) if kind in {"f32", "f64", "b"} else refuse(f"{op} {node.attr} of dtype {kind}")
            elif op.startswith("fn:") and op[3:] in _PREPARED_FLOAT32 and node.attr and node.attr[1] \
                    and not node.clock:
                # the prepared indicator matrix: float32 from a float32 cache. A producer's float64 node on the test
                # clock is refused where its width could matter.
                if "native_float64" in flags and op[3:] in _NATIVE_FLOAT64_FAMILIES:
                    if op in {"fn:highest", "fn:lowest"} and p.nodes[node.args[0]].op == "field":
                        out = (ident, "u")  # the window's extreme is one of the prices: equal at either width
                    else:
                        out = refuse(f"{op} prepared on the native float64 clock path")
                elif self.source_kinds.get("C", "f32") == "f32":
                    out = (ident, "f32")
                else:
                    out = refuse(f"{op} on a float64 price cache")
            elif op.startswith("cmp") or op in {"bin&", "bin|", "un~"}:
                out = (self._rebuild(node, flags, [visit(a)[0] for a in node.args]), "b")
            elif op in {"bin+", "bin-", "bin*", "bin/"}:
                (left, ld), (right, rd) = visit(node.args[0]), visit(node.args[1])
                kind = mix([ld, rd], op)
                new = self._rebuild(node, flags, [left, right])
                if kind is None and source:
                    out = (new, "u")
                elif kind is None:
                    out = refuse(f"{op} of float32 and a comparison value or of a value of unknown width")
                elif kind == "f32":
                    out = (p.add(Node("round32", (new,), None, node.clock), set(flags)), "f32")
                else:
                    out = (new, kind)
            elif op in {"un-", "fn:abs", "fn:round", "fn:max", "fn:min", "fn:rt_max", "fn:rt_min", "fn:clamp", "fn:if", "fn:iif"}:
                # selections: the value is one operand's, only the result type matters
                visited = [visit(a) for a in node.args]
                values = visited[1:] if op in {"fn:if", "fn:iif"} else visited
                kind = mix([k for _, k in values], op)
                if op in {"fn:if", "fn:iif"} and kind == "b":
                    kind = "f64"  # expr_eval._vec_if: a bool result type gives float64
                new = self._rebuild(node, flags, [i for i, _ in visited])
                out = (refuse(f"{op} of float32 and a comparison value or of a value of unknown width")
                       if kind is None else (new, kind))
            elif op in {"fn:nonan", "fn:nz", "fn:sqrt", "fn:log", "fn:sqr"}:
                # expr_eval._vec_nonan and library._call_vec_func sqrt/log/sqr widen to float64 first
                out = (self._rebuild(node, flags, [visit(a)[0] for a in node.args]), "f64")
            elif op == "fn:pow" or (op.startswith("fn:") and op[3:] in _ROW_MATH):
                # NumPy evaluates a float32 result in its own float32 routine (not correctly rounded): refused;
                # a float64 result type (float32 widened by a float64 operand) is float64 as in Rust
                visited = [visit(a) for a in node.args]
                kind = mix([k for _, k in visited], op)
                if kind != "f64":
                    out = refuse(f"{op} of a float32 or comparison value")
                else:
                    out = (self._rebuild(node, flags, [i for i, _ in visited]), "f64")
            elif op == "round32":
                inner = visit(node.args[0])[0]  # an operand already rounded visits to this very node
                out = (ident if inner == ident else self._rebuild(node, flags, [inner]), "f32")
            elif op in {"fn:barssince_all", "fn:highestsince", "fn:lowestsince"}:
                out = (ident, "f64")  # W18 Rust-only columns (float64; no [PY] dtype)
            elif op in {"fn:avg", "fn:avg_pp", "fn:rt_sumsince32"} or (op.startswith("fn:") and op[3:] in _RT_HELPERS | _RT_WINDOWS):
                # library._call_vec_func avg (bottleneck on a float64 copy), realtest_series_2d (float64 copy, the
                # field's float64 dtype; the EMA-family windows via library._eval_vectorized's apply_post_process on
                # float64 copies of the operands, compile_static's float64 dtype), realtest_math's vectorized row
                # functions (float64; NthOfMonth bool)
                out = (self._rebuild(node, flags, [visit(a)[0] for a in node.args]),
                       "b" if op == "fn:rt_nthofmonth" else "f64")
            elif op == "offset":
                inner, kind = visit(node.args[0])
                count = p.nodes[node.args[1]]
                if count.op != "const":
                    out = refuse("offset with a computed count")
                else:
                    # library._eval_vectorized: x[0] is x; x[n] is a float64 array (bool widened too)
                    out = (self._rebuild(node, flags, [inner, node.args[1]]), kind if count.attr == 0 else "f64")
            else:
                out = refuse(op)
            if ident in library_roots and out[1] != "refused":
                # run.py resolve_library stores a Library item as a float64 matrix (float32 arithmetic inside it
                # is rounded first), evaluated like a field when its formula is vectorizable. The graph cannot tell
                # a Library read from the same formula written inline, which stays float32: refused then.
                if not _ast_is_vectorizable(self.parse(str(self.library[library_roots[ident]]))):
                    out = refuse(f"Library item {library_roots[ident]} evaluated bar by bar")
                elif out[1] == "f32":
                    out = refuse(f"Library item {library_roots[ident]} holding a float32 result")
                elif out[1] == "u":
                    out = (out[0], "f64")  # stored as a float64 matrix
            return out

        if source:
            return visit(root)  # (root, kind)
        from photontest.engine.compiler import normalize_compile_ast

        # compile_expression normalizes the field (Clamp -> rt_min(rt_max())) before compile_static; a field that is not
        # vectorizable runs the per-bar loop, whose scalar dtypes are not those above
        if not _ast_is_vectorizable(normalize_compile_ast(self.parse(str(text)))):
            return refuse("a formula compile_static evaluates bar by bar")[0]
        return visit(root)[0]

    def begin_width(self, name: str, value: Any) -> None:
        """How [PY] computes this field. Without a position or portfolio read it runs compile_static: NumPy's dtypes
        on the vector path, row dtypes on the per-bar loop. A runtime form runs FlatExpr when it can, which rounds
        float32 arithmetic inside a comparison, else eval_scalar, which is float64 as the core is."""
        import numpy as np

        from photontest.engine import compiler as C
        from photontest.engine.library import ExpressionError, eval_vectorized_static_ast
        from photontest.engine.strategy_numbers import reads_book

        self.static_sum, self.width_mode, self.width_gaps = False, "", []
        if name not in _STATIC_SUM_FIELDS or self.clock:
            return
        mark = self._mark()
        try:
            root = self.field_text(value, self.entry_setup if name == "entry_setup" else None)
            runtime = bool(self.program.flags[root] & {"position", "portfolio"})
            memory = self.reads_script_memory(root)
        finally:
            self._restore(mark)
        text = value if isinstance(value, str) else A.ast_to_string(value)
        if not runtime and memory:
            return  # W18: a Rust-only static formula has no [PY] width to copy (float64)
        if runtime:
            # compiler.py keeps a SetupSkip's or Quantity's aggregates for eval_scalar (preserve_aggregate_funcs)
            kept = name != "exit_rule" and C._contains_runtime_aggregate_func(C._rewrite_portfolio_intrinsics(
                C._strip_extern_calls(C.lower_indicator_calls(self.parse(text))), preserve_aggregate_funcs=True))
            if name in _FLAT_RUNTIME_FIELDS and not kept and not exit_level_on_ast(text) and not (
                    name == "exit_rule" and reads_book(text, name)):
                self.width_mode = "flat"
            return
        self.static_sum = not self.on_plan
        lowered = C.normalize_compile_ast(C._strip_extern_calls(C.lower_indicator_calls(self.parse(text))))
        stub = {str(node.name): np.zeros((2, 1), dtype=np.float32)
                for node in A.walk(lowered) if isinstance(node, A.Variable)}
        try:
            vector = eval_vectorized_static_ast(lowered, stub, dtype=np.float64) is not None
        except (ExpressionError, KeyError, ValueError, TypeError, IndexError):
            vector = False
        self.width_mode = "static" if vector else "bar"

    def end_width(self, name: str, value: Any) -> None:
        """Refuse by name what begin_width's mode cannot prove."""
        mode, self.static_sum, self.width_mode = self.width_mode, False, ""
        if mode and self.width_gaps:
            what, detail = self.width_gaps[0]
            self.program.refusals[f"dtype:{what} of unproven width in {name} ({detail})"] += 1

    def _body_width(self, text: Any, library_key: str | None = None) -> str:
        """[PY]'s path for a Library item (resolve_library) or a symbol Extern's formula (_evaluate_extern_requests):
        NumPy's dtypes on the float32 cache, on the vector path or the per-bar loop; the result is a float64 matrix.
        Clock, Data and producer formulas evaluate in float64 (no width)."""
        from photontest.engine import library as Lib
        from photontest.engine.compiler import lower_indicator_calls

        if self.clock or self.in_data or self.producer:
            return ""
        ast = text if isinstance(text, A.Expr) else self.parse(str(text))
        if library_key is None:
            return "static" if Lib._ast_is_vectorizable(lower_indicator_calls(ast)) else "bar"
        if any(isinstance(node, A.Variable) and node.name.lower() == library_key for node in A.walk(ast)):
            return "bar"  # _eval_self_ref_expr evaluates row by row

        def rewritten(node: A.Expr) -> A.Expr:  # library._rewrite_post_process_ast: such a window is a stored matrix
            match node:
                case A.FuncCall(name, args):
                    low = str(name).lower()
                    if Lib._func_requires_post_process(low, args) or (
                            not self.library_available and Lib._func_needs_strict_post_process(low, args)):
                        return A.Variable("__post")
                    return A.FuncCall(name, tuple(rewritten(arg) for arg in args))
                case A.BinOp(op, left, right):
                    return A.BinOp(op, rewritten(left), rewritten(right))
                case A.Compare(op, left, right):
                    return A.Compare(op, rewritten(left), rewritten(right))
                case A.UnaryOp(op, operand):
                    return A.UnaryOp(op, rewritten(operand))
                case A.Offset(inner, count):
                    return A.Offset(rewritten(inner), rewritten(count))
                case A.CrossAgg(func, args):
                    return A.CrossAgg(func, tuple(rewritten(arg) for arg in args))
            return node

        return "static" if Lib._ast_is_vectorizable(rewritten(ast)) else "bar"

    def _width_gap(self, what: str, node: A.Expr, kinds: tuple[str, ...]) -> None:
        """A Library or Extern body is lowered once and read by any field, so its gap refuses the run itself. The
        refusal names the operands' kinds and the formula, so a census can tell which operand is not proven."""
        text = A.ast_to_string(node)
        detail = f"{'/'.join(kinds)}: {text if len(text) <= 120 else text[:117] + '...'}"
        if self.in_library or self.in_extern:
            self.program.refusals[f"dtype:{what} of unproven width in a Library or Extern formula ({detail})"] += 1
        else:
            self.width_gaps.append((what, detail))

    def _width_op(self, op: str, left: A.Expr, right: A.Expr, ident: int, flags: set[str]) -> int:
        """Round float32 +, -, *, / as [PY] does in this field, Library item or Extern formula."""
        mode = self.width_mode
        if (not mode or (mode == "flat" and not self._compare_depth)
                or self.clock or self.in_data or self.producer or self._scalar_here):
            return ident
        kinds = (self._width(left), self._width(right))
        if "f64" in kinds:
            return ident
        if mode == "flat" and op not in {"+", "-", "*", "/"}:
            return ident  # FlatExpr computes these in float64
        if op not in {"+", "-", "*", "/", "%", "MOD"}:
            if op not in {"&", "|"} and not set(kinds) <= {"b", "B"}:
                self._width_gap(f"bin{op}", A.BinOp(op, left, right), kinds)  # NumPy's float32 floor division
            return ident
        if set(kinds) <= {"f32", "B"} and "f32" in kinds:
            # fmod of two float32 values is exact in either width, and float64 (at least 2p + 2 bits) rounds the
            # sum in np.mod's sign step, like +, -, * and /, to the float32 result
            return self.program.add(Node("round32", (ident,)), set(flags))  # a bool operand widens to float32
        if "?" in kinds and not set(kinds) <= {"b", "B"}:
            self._width_gap(f"bin{op}", A.BinOp(op, left, right), kinds)
        elif mode != "flat" and "b" in kinds and "f32" in kinds and op != "*":
            # a comparison is bool, or float64 where a side is missing: the data decides this result's width;
            # a product by 0 or 1 is the operand at either width
            self._width_gap(f"bin{op} of a comparison and float32", A.BinOp(op, left, right), kinds)
        return ident

    def _width(self, node: A.Expr) -> str:
        """_dtype for this formula's mode, with windows resolved: "f32", "f64", "b" (a comparison: bool, or float64
        where a side is missing), "B" (always bool) or "?" (not proven)."""
        from photontest.engine.compiler import lower_indicator_calls
        from photontest.engine.indicator_registry import ast_to_indicator_name

        # A base-clock prepared indicator is float32 on every cache: run.py's compute_indicators stores float32
        # (indicators_v2 reads float32 prices), as the core's precomputed values (funcs.rs precision).
        indicator = "f32"

        def promote(*kinds: str) -> str:
            if "f64" in kinds or "?" in kinds or "f32" in kinds:
                return "f64" if "f64" in kinds else "?" if "?" in kinds else "f32"
            return "b" if "b" in kinds else "B"

        def prepared(low: str, args: tuple[A.Expr, ...]) -> bool:
            if low in _PREPARED_FAMILIES:
                return True
            if ast_to_indicator_name(low, list(args)) is None:
                return False
            # series(): a strict Library call with an explicit source is post-processed in float64
            return not (self.in_library and not self.in_extern and not self.library_available and len(args) == 2
                        and low in {"ma", "highest", "lowest", "rsi", "stddev"})

        match node:
            case A.Variable(name):
                key = name.lower()
                if self.plan is not None and self.on_plan and self.plan.request(key) is not None:
                    return "f64"  # a published request is a float64 matrix
                if key in self.library or key in self.data or key in self.parameters:
                    return self._dtype(node)
                if key in PRICE_FIELDS and PRICE_FIELDS[key] in ("O", "H", "L", "C", "V"):
                    kind = self.source_kinds.get(PRICE_FIELDS[key], "f32")
                    return kind if kind in ("f32", "f64") else "?"
                if key in self.input_fields:
                    kind = self.source_kinds.get(str(self.input_fields[key]))
                    return kind if kind in ("f32", "f64") else self._dtype(node)
                if key in {"sessionopen", "sessionhigh", "sessionlow"}:
                    kind = self.source_kinds.get("O", "f32")  # run.py builds them in the open's dtype
                    return kind if kind in ("f32", "f64") else "?"
                # The unresolved MA shorthand reads the same prepared matrix as a direct MA call; an available-bar
                # alias is run.py's available_bar_matrices indicator (compute_indicators' float32 storage).
                if (key.startswith("ma_") and _SHORTHAND_INDICATOR.fullmatch(key)) or (
                        _AVAILABLE_MA.fullmatch(key) or _AVAILABLE_EXTREME.fullmatch(key)):
                    return indicator
                kind = self._dtype(node)
                return indicator if kind == "?" and lower_indicator_calls(node) is not node else kind
            case A.Offset(inner, count):
                if self.width_mode == "flat":
                    return "f64"
                if self.width_mode == "bar" and isinstance(count, A.Number):
                    return self._width(inner)  # a row keeps its matrix dtype on the per-bar loop
                return self._dtype(node)
            case A.UnaryOp("-", operand):
                kind = self._width(operand)
                return "f64" if kind in ("b", "B") else kind
            case A.UnaryOp("+", operand):
                return self._width(operand)
            case A.BinOp(op, left, right) if op in ("+", "-", "*", "/"):
                kinds = (self._width(left), self._width(right))
                if set(kinds) <= {"b", "B"}:
                    return ("B" if kinds == ("B", "B") else "b") if op == "*" else "f64"
                return promote(*kinds)
            case A.BinOp(op, left, right) if op in ("%", "MOD"):
                if self.width_mode == "flat":
                    return "f64"
                kinds = (self._width(left), self._width(right))
                return "?" if set(kinds) <= {"b", "B"} else promote(*kinds)
            case A.Compare():
                return "b"
            case A.CrossAgg(func, args):
                low = func.lower()
                if low in {"avg", "sum", "std", "median", "highest", "lowest", "oneperdate", "onepersym"} and args:
                    return self._width(args[0])  # library._eval_cross_sectional_2d keeps its input's dtype
                return "f64" if low in {"count", "rank"} else self._dtype(node)
            case A.FuncCall(name, args):
                low = name.lower()
                if low == "extern":
                    return "f64"  # a generated float64 matrix
                if low in {"inset", "isnan"}:
                    return "B"
                if prepared(low, args):
                    return indicator
                if low == "sum" and (self.in_extern or (self.static_sum and not self.in_library)):
                    return "f32"
                if low in _SERIES_WINDOWS or low in _RT_WINDOWS or low in _RT_HELPERS:
                    return "f64"  # a post-processed window on a float64 copy
                if low in ("abs", "round", "min", "max", "rt_min", "rt_max", "clamp") and args:
                    return promote(*(self._width(arg) for arg in args))
                if low in ("if", "iif") and len(args) == 3:
                    kinds = (self._width(args[1]), self._width(args[2]))
                    return "f64" if set(kinds) <= {"b", "B"} else promote(*kinds)
                if low == "nz" and len(args) == 2 and self.width_mode == "flat":
                    return promote(*(self._width(arg) for arg in args))
        return self._dtype(node)

    def _rebuild(self, node: Node, flags: set[str], args: list[int]) -> int:
        if tuple(args) == node.args:
            return self.program._index[node]
        return self.program.add(Node(node.op, tuple(args), node.attr, node.clock, node.wide), set(flags))

    def _clock(self, name: Any) -> str:
        """Clock names are canonical; the test's own timeframe (or no clock) is the base clock ""."""
        clock = canonical_clock(name)
        named = self.named_clocks.get((self.session, clock or self.base))
        if named is not None:
            return f"named:{named}"
        return "" if clock in ("", self.base) else clock

    def _add(self, node: Node, flags: set[str]) -> int:
        if flags & {"position", "portfolio"}:
            self._runtime_seen = True
        if node.op in ("const", "string"):
            return self.program.add(node, flags)
        return self.program.add(Node(node.op, node.args, node.attr, self.clock), flags)

    def _on_clock(self, clock: str, text: Any) -> int:
        saved, self.clock = self.clock, clock
        try:
            return self.text(text)
        finally:
            self.clock = saved

    def _bind_self_ref(self, ident: Any, root: int) -> None:
        """Bind the only permitted metadata backedge after its expression exists."""
        ref = self._self_refs.get(ident)
        if ref is not None:
            old = self.program.nodes[ref]
            bound = Node("selfref", (), root, old.clock)
            del self.program._index[old]
            self.program.nodes[ref] = bound
            self.program._index[bound] = ref

    @_outside_field_width
    def helper(self, key: str) -> int:
        """Expand the available-bar aliases (*_avail) on the union calendar."""
        match = _AVAILABLE_MA.fullmatch(key)
        if match:
            kind, period = match.groups()
            source: A.Expr = A.Variable("V" if kind == "volume" else "C")
            if kind == "dollar":
                source = A.BinOp("*", A.Variable("V"), A.Variable("C"))
            name = "ma"
        else:
            match = _AVAILABLE_EXTREME.fullmatch(key)
            if not match:
                return self._add(Node(f"helper:{key}", ()), set())
            name, field, period = match.groups()
            source = A.Variable(field.upper())
        if self.in_data and not self.clock and not self.producer:
            # [PY] binds it to the same-clock producer's fixed indicator (float64, the producer's availability)
            self.program.refusals["window:same-clock Data available-bar alias needs producer gap alignment"] += 1
        args = (self.expr(source), self.expr(A.Number(float(period))), self.variable("C"))
        if isinstance(source, A.BinOp) and not (self.clock or self.producer):
            # IndicatorCacheV2 ma_dollar: (C * V).astype(dtype) of the float32 price cache, a float32 product
            args = (self._add(Node("round32", (args[0],)), self._flags((args[0],))), *args[1:])
        # Keep the helper producer's f64 computation and price-dtype storage. Every path reads the indicator over
        # the symbol's available bars (tf_resolve._bind_available_bar_aliases).
        available = True
        flags = self._flags(args)
        if self.producer or self.clock:
            flags.add("native_float64")
        # available_count on the MA alias: its window counts the symbol's own bars (own.rs, indicators_v2 own_bar_ma)
        return self._add(Node(f"fn:{name}", args, (available, True, name == "ma", False)), flags)

    _HISTORY_OPS = frozenset({f"fn:{name}" for name in (*_SERIES_WINDOWS, *_RT_WINDOWS, *_PREPARED_FAMILIES,
                                                        *_BOTH_HELPERS, *_SCALAR_HELPERS, *_RT_HELPERS)}
                             | {"offset", "selfref"})

    def _reads_history(self, root: int) -> bool:
        """Whether a formula reads earlier bars (an offset, a window, a recursive item)."""
        return any(self.program.nodes[i].op in self._HISTORY_OPS for i in self._subtree(root))

    def _finite_without_bar(self, root: int, gaps: bool = False) -> bool:
        """Whether a producer value can be finite on a row where the symbol has no bar ([PY]'s producer keeps every
        row of the grid, also before the symbol lists). Missing values propagate through arithmetic (except a
        division by zero, which is 0 in [PY], and a power), comparisons, windows and offsets before a symbol lists;
        constants, calendar values, NoNaN/IsNaN, Extern, cross-sectional values, inputs and Data value files do not.
        ``gaps``: any row without a bar, also inside the symbol's data, where offsets and windows read earlier bars."""
        memo: dict[int, bool] = {}
        history = self._HISTORY_OPS

        def visit(ident: int) -> bool:
            if ident in memo:
                return memo[ident]
            node = self.program.nodes[ident]
            op, args = node.op, node.args
            memo[ident] = True  # a cycle (selfref) is conservative
            if ident in self._published or op in {"field", "synth:nan"}:
                out = False
            elif gaps and op in history:
                out = True
            elif op == "bin/" and len(args) == 2:
                out = visit(args[1])  # expr_eval.vec_divide: x / 0 is 0, also for a missing x
            elif op == "fn:pow":
                out = any(visit(a) for a in args)  # NaN ** 0 and 1 ** NaN are 1
            elif (op == "fn:if" and len(args) == 3 and self.program.nodes[args[1]].op == "synth:nan"
                  and self.program.nodes[args[0]].op == "fn:isnan"
                  and self.program.nodes[self.program.nodes[args[0]].args[0]].op == "field"):
                out = False  # NaN without a bar by construction (a producer BarNum, a published request)
            elif op == "fn:if" and len(args) == 3:
                out = visit(args[0]) and (visit(args[1]) or visit(args[2]))
            elif op in {"bin&", "bin|"}:
                out = visit(args[0])
            elif op in {"fn:max", "fn:min"}:
                out = any(visit(a) for a in args)
            elif op == "selfref":
                # a recursive item's lagged self: missing before the symbol lists when its formula keeps a missing
                # self missing (checked once the item is bound, lower())
                self._selfrefs_read.add(ident)
                out = False
            elif op == "dvf":
                # a Data value file: missing before the symbol lists unless the file has values there (spec.run
                # checks the aligned columns)
                self.program.prelisting_dvf = True
                out = False
            elif not args or op in {"fn:isnan", "fn:nonan", "fn:nz", "fn:extern", "clock_read"} \
                    or op.startswith(("cross:", "synth:", "calendar", "input", "string")):
                out = True
            else:
                # arithmetic, comparisons, offsets, windows, rt_min/rt_max, math: missing in, missing out
                out = all(visit(a) for a in args)
            memo[ident] = out
            return out

        return visit(root)

    def _history_read(self, ident: int) -> None:
        """A producer offset or window reads earlier rows: a value [PY] has before a symbol lists, which the core's
        symbol slice does not hold. The producer formula then runs on the symbol's grid view (`_dense`)."""
        if self._finite_without_bar(ident):
            self._prelisting = True

    _NOT_DENSE = ("clock_read", "cross:", "session_ohl", "selfref", "synth:is_in_universe", "position:", "portfolio:",
                  "agg:", "trade:", "fn:extern@")

    def _dense(self, root: int, saved: bool) -> int:
        """Close a producer formula (a request, a symbol Extern's formula) whose lag or window read values before a
        symbol lists (`_history_read`): [PY]'s producer holds every grid row, so on the base clock it runs on each
        late lister's grid view (`fn:dense`, panel.rs). Another clock, or a value the view does not hold (a clock read,
        a cross-sectional rank, a recursive item, runtime state), keeps the refusal (spec.run, a late lister)."""
        found, self._prelisting = self._prelisting, saved
        if not found:
            return root
        nodes, stack, seen = self.program.nodes, [root], set()
        while stack:
            ident = stack.pop()
            if ident in seen:
                continue
            seen.add(ident)
            node = nodes[ident]
            if node.clock or node.op.startswith(self._NOT_DENSE):
                self.program.prelisting_reads = True
                return root
            if node.op != "fn:extern":  # the source's own column (its formula is closed on its own)
                stack.extend(node.args)
        return self._add(Node("fn:dense", (root,)), self._flags((root,)))

    def request(self, key: str) -> int:
        """A producer request of the plan: its producer values, raw on the same producer, else published."""
        request = self.plan.request(key)
        if request.bar_size is None:
            clock = self.strategy_clock_id  # a part of the strategy's own formula: the strategy's producer
        else:
            saved_session, self.session = self.session, request.session.casefold()
            try:
                clock = self._clock(request.bar_size)
            finally:
                self.session = saved_session
        ident = ("request", key)
        if ident in self._in_progress:
            # [PY] reads a lagged recursive Data item's own in-progress values (library.resolve_library)
            if self._stack and self._stack[-1] == ident and self._lag > 0:
                ref = self._add(Node("selfref", (), key), {"seq"})
                self._self_refs[ident] = ref
                return ref
            self.program.refusals[f"cycle:{key}"] += 1
            return self._add(Node("name", (), key), set())
        if ident not in self._lib_ids:
            if request.value_file is not None:
                item = self.data[request.value_file]
                node = Node("dvf", (), (str(item.get("value_file") or ""), str(item.get("expression") or "").lower(),
                                        request.value_file), clock)
                self._lib_ids[ident] = self.program.add(node, set())
            else:
                self._in_progress.add(ident)
                self._stack.append(ident)
                saved = (self.clock, self.in_library, self.in_extern, self.in_data, self.producer, self._lag,
                         self.in_item, self.combined, self.in_portfolio_scope, self._own_scope)
                self.clock, self.in_library, self.in_extern, self.in_data, self.producer = clock, False, False, True, True
                self._lag, self.in_item, self.combined, self.in_portfolio_scope = 0, False, False, False
                self._own_scope = False
                saved_item, self.in_data_item = self.in_data_item, self.in_data_item or request.bar_size is not None
                saved_prelisting, self._prelisting = self._prelisting, False
                try:
                    self._lib_ids[ident] = self.expr(request.node)
                    self._bind_self_ref(ident, self._lib_ids[ident])
                    if ident in self._self_refs and self._prelisting:
                        self.program.prelisting_reads = True  # a recursive item (sequential): not on the view
                    else:
                        self._lib_ids[ident] = self._dense(self._lib_ids[ident], saved_prelisting)
                finally:
                    self._prelisting = saved_prelisting
                    self.in_data_item = saved_item
                    (self.clock, self.in_library, self.in_extern, self.in_data, self.producer, self._lag,
                     self.in_item, self.combined, self.in_portfolio_scope, self._own_scope) = saved
                    self._stack.pop()
                    self._in_progress.discard(ident)
        raw = self._lib_ids[ident]
        if self.producer and clock == self.clock:
            return raw
        if clock == self.clock:
            # broadcast_completed_period_values: NaN where the symbol has no producer bar (period_end_validity:
            # O, H, L, C and V finite; the source boundary makes them finite together)
            node = self._add(Node("fn:if", (self._no_bar(), self._add(Node("synth:nan", ()), set()), raw)),
                             self._flags((raw,)))
        else:
            source = raw
            if not clock:
                # [PY] reads another clock's request as published on the source grid (NaN where the symbol has no
                # bar there), sampled at the reading producer's rows; the core's Base-to-clock read takes raw rows
                close = self.program.add(Node("field", (), "C", ""), set())
                missing = self.program.add(Node("fn:isnan", (close,), None, ""), set())
                nan = self.program.add(Node("synth:nan", (), None, ""), set())
                source = self.program.add(Node("fn:if", (missing, nan, raw), None, ""), self._flags((raw,)))
            node = self._add(Node("clock_read", (source,), clock), self._flags((raw,)))
        self.program.request_clocks.add(clock)
        self._published.add(node)
        if not self.clock:
            self.program.requests.setdefault(key, node)
        return node

    def _no_bar(self) -> int:
        close = self._add(Node("field", (), "C"), set())
        return self._add(Node("fn:isnan", (close,)), set())

    def variable(self, name: str) -> int:
        add = self._add
        key = name.lower()
        if self.in_trade_item:
            # [PY] core/exprs.py: a TradeStat item reads the trade's fields only
            code = _trade_item_codes().get(key)
            if code is None:
                self.program.refusals[f"trade:{key} in a TradeStat item"] += 1
                return add(Node("name", (), key), set())
            return add(Node("trade:item", (), code), {"portfolio"})
        if key in self.block_aliases:
            # [PY] run.py copies the resolved Library item to the alias after the Library, the hoisted
            # cross-sectionals and the Data and clock producers ran: only a base-clock strategy field reads it
            source = self.block_aliases[key]
            if key in self.input_fields:
                # [PY]'s lower-case lookup meets the data column and the copy under one name
                return self._refuse(f"use_library_data_block reserved alias {key} beside a data column of that name")
            if source is None:
                return self._refuse(f"use_library_data_block reserved alias {key} without a static Library formula "
                                    "of its source name")
            if (self.in_library or self.in_data or self.in_extern or self.clock or self._cross_depth
                    or self.field == "daily_setup"):
                return self._refuse(f"use_library_data_block reserved alias {key} in a Library or Data item, an "
                                    "Extern, a cross-sectional function, DailySetup or on a strategy clock")
            return self.variable(source)
        if self.plan is not None and self.on_plan:
            if self.plan.request(key) is not None:
                return self.request(key)
            if key.startswith(DECISION_PREFIX):
                # [PY]'s decision gate on a scheduled test clock: the symbol has the period's bar (decision_mask is
                # every row for the test clock's own plan; spec.run checks it)
                return add(Node("un~", (self._no_bar(),)), set())
            call = self.plan.indicator_calls.get(key)
            if call is not None and key not in self.input_fields:
                # compiler.lower_indicator_calls named this call: the prepared indicator it reads
                return self.expr(call)
        if self.producer and key in {"barnum", "bar_num"}:
            # tf_resolve: a producer's BarNum is NaN on a row without the symbol's bar
            count = add(Node(f"synth:{key}", ()), set())
            return add(Node("fn:if", (self._no_bar(), add(Node("synth:nan", ()), set()), count)), set())
        if self.in_item and key in _ITEM_VARS:
            return add(Node(f"position:{_ITEM_VARS[key]}", ()), {"position"})
        if key in {"s.futuresmargin", "s.rollcosts"}:
            return add(Node("portfolio:rt" + key[2:], ()), {"portfolio"})
        # These allocator leaves are runtime values even when a same-named
        # Library item exists (compiler.flatten_expr resolves runtime first).
        if key in {"netexp", "poscount"}:
            return add(Node(f"portfolio:{key}", ()), {"portfolio"})
        if key in self.library:
            ident = ("library", key, self.clock, self.in_extern, self.in_data, self.in_item, self.combined,
                     self.on_plan)
            if ident in self._in_progress:
                # only a direct self-reference read through a lag (`X: X[1] + 1`) is a sequential item
                if self._stack and self._stack[-1] == ident and self._lag > 0:
                    ref = add(Node("selfref", (), key), {"seq"})
                    self._self_refs[ident] = ref
                    return ref
                self.program.refusals[f"cycle:{key}"] += 1
                return add(Node("name", (), key), set())
            if ident not in self._lib_ids:
                self._in_progress.add(ident)
                self._stack.append(ident)
                saved, self.in_library = self.in_library, True
                saved_piece, self.in_piece = self.in_piece, False  # the item is stored for every reader
                saved_lag, self._lag = self._lag, 0
                saved_scope, self._own_scope = self._own_scope, False
                saved_width, saved_depth = self.width_mode, self._compare_depth
                text = self.library[key]
                if self.on_plan and self.plan is not None:
                    # [PY]'s rewritten Library (Data and timeframe Extern reads are published requests)
                    text = self.plan_library.get(key, text)
                self.width_mode, self._compare_depth = self._body_width(text, key) if isinstance(text, str) else "", 0
                try:
                    self._lib_ids[ident] = self.text(text)
                    self._bind_self_ref(ident, self._lib_ids[ident])
                finally:
                    self.width_mode, self._compare_depth = saved_width, saved_depth
                    self.in_library, self._lag, self._own_scope = saved, saved_lag, saved_scope
                    self.in_piece = saved_piece
                    self._stack.pop()
                    self._in_progress.discard(ident)
            return self._lib_ids[ident]
        if key in self.data:
            item = self.data[key]
            saved_session = self.session
            self.session = str(item.get("session") or "").casefold()
            clock = self._clock(item.get("bar_size"))
            self.session = saved_session
            ident = ("data", key, clock)
            self.program.request_clocks.add(clock)
            if ident not in self._lib_ids:
                expression = str(item.get("expression") or "")
                if "#datavaluefile" in expression.lower():
                    node = Node("dvf", (), (str(item.get("value_file") or ""), expression.lower(), key), clock)
                    self._lib_ids[ident] = self.program.add(node, set())
                else:
                    if ident in self._in_progress:
                        if self._stack and self._stack[-1] == ident and self._lag > 0:
                            ref = add(Node("selfref", (), key), {"seq"})
                            self._self_refs[ident] = ref
                            return ref
                        self.program.refusals[f"cycle:{key}"] += 1
                        return add(Node("name", (), key), set())
                    self._in_progress.add(ident)
                    self._stack.append(ident)
                    saved_lag, self._lag = self._lag, 0
                    saved_context = self.in_library, self.in_extern, self.in_data, self.in_data_item, self.in_piece
                    self.in_library = self.in_extern = self.in_piece = False
                    self.in_data = self.in_data_item = True
                    try:
                        self._lib_ids[ident] = self._on_clock(clock, expression)
                        self._bind_self_ref(ident, self._lib_ids[ident])
                    finally:
                        self.in_library, self.in_extern, self.in_data, self.in_data_item, self.in_piece = saved_context
                        self._lag = saved_lag
                        self._stack.pop()
                        self._in_progress.discard(ident)
            inner = self._lib_ids[ident]
            if clock == self.clock:
                return inner
            return add(Node("clock_read", (inner,), clock), self._flags((inner,)))
        if key in self.parameters and isinstance(self.parameters[key], (int, float, bool)):
            return self.program.add(Node("const", (), float(self.parameters[key])), set())
        if key.endswith("_avail"):
            return self.helper(key)
        if key.startswith("__rts_symbol_expr_"):
            # RealTest ?Symbol text test: a per-symbol constant, bound once the symbols are known (spec.run).
            return add(Node("rts_symbol_expr", (), name), set())
        if key.startswith("__rts_symbol_literal_"):
            symbol = bytes.fromhex(key[len("__rts_symbol_literal_"):]).decode()
            return add(Node("synth:symbol_literal", (), symbol), set())
        if key == "__rts_symbol":
            return add(Node("synth:native_symbol", ()), set())
        if key.startswith("__rts_symtext_"):
            # Symbol = "TEXT" (normalize.py): eval.rs string codes give a symbol's name its native code
            return add(Node("string", (), bytes.fromhex(key[len("__rts_symtext_"):]).decode()), set())
        if key in _FILL_MEMORY and key not in self.input_fields:  # a column of that name keeps its meaning
            label = _FILL_MEMORY[key]
            if self.clock:
                return self._refuse(f"{label} on a strategy or Data clock other than the test clock")
            if label == "BarsSinceEntry" and self.pyramid:
                return self._refuse("BarsSinceEntry with pyramiding (an add is not an entry of its own)")
            return self._memory(Node(f"position:{key.replace('_', '')}", ()), {"position"})
        if key in _TRADE_FIELD_CODES and self._trade_context():
            # C55: the slot's last closed trade ([PY] OP_TRADE_VAR; canonical names only outside an item)
            return add(Node("trade:last", (), _TRADE_FIELD_CODES[key]), {"portfolio"})
        if key in _POSITION_NAMES or key.startswith("t."):
            return add(Node(f"position:{key}", ()), {"position"})
        if key in self.rt_runtime or key.startswith("sd"):
            if key in ("rtequity", "rtalloc") and not self._lag:
                return self._refuse(f"{key} read without an offset (S.Equity / S.Alloc series are read periods back)")
            if key == "rtnetpct" and not self._lag:
                # The unfinished period's NetPct; the Python contract refuses it in trading formulas (Wave Q11).
                # S.NetPct[k] (k >= 1) reads completed bars.
                self.program.refusals["name:rtnetpct current-period read"] += 1
            return add(Node(f"portfolio:{key}", ()), {"portfolio"})
        if key.startswith("_rt_meta_") and key in self.input_fields:
            # On the Daily or a named clock a data column is the value at the symbol's last real bar of the period
            # (eval.rs ClockRead, marked `|bar`; calendar values and Data value files keep the plain read)
            if self.clock.startswith("named:") or self.clock == "1d":
                source = self.program.add(Node("input", (), self.input_fields[key]), set())
                return add(Node("clock_read", (source,), _COLUMN_READ), set())
            if self.clock:
                self.program.refusals[f"input:{key} on {self.clock}"] += 1
            return add(Node("input", (), self.input_fields[key]), set())
        if key.startswith(_SYMBOL_INFO_PREFIXES) or key in _SYMBOL_INFO_NAMES or key == "list_num" and key not in self.input_fields:
            return add(Node(f"syminfo:{key}", ()), set())
        if key in PRICE_FIELDS:
            return add(Node("field", (), PRICE_FIELDS[key]), set())
        if key in self.runtime:
            kind = self.runtime[key]
            return add(Node(f"{kind}:{key}", ()), {kind})
        if key == "extra" and key in self.input_fields:
            if self.clock.startswith("named:") or self.clock == "1d":
                source = self.program.add(Node("input", (), self.input_fields[key]), set())
                return add(Node("clock_read", (source,), _COLUMN_READ), set())
            if self.clock:
                self.program.refusals[f"input:{key} on {self.clock}"] += 1
            return add(Node("input", (), self.input_fields[key]), set())
        if key == "bardatetime" and key in self.input_fields:
            # [PY] computes BarDateTime on its clock-context path over a data column of that name (seen on hourly
            # bars); not checked on every path, so no core picks one
            self.program.refusals["a data column named BarDateTime"] += 1
        if key == "bardatetime" and self.plan is None and (self.in_library or self.in_data):
            # [PY] evaluates a Library or Data item without a producer plan on its base context, which has no
            # BarDateTime (it raises "Unknown variable"); the Python engine reports it
            self.program.refusals["BarDateTime in a Library or Data item without a Data clock"] += 1
        if key in SYNTHESIZED and not (key in _COLUMN_FIRST and key in self.input_fields):
            if key in {"sessionopen", "sessionhigh", "sessionlow"}:
                session = add(Node("calendar", (), "SessionId"), set())
                return add(Node("session_ohl", (session,), {"sessionopen": "O", "sessionhigh": "H", "sessionlow": "L"}[key]), set())
            return add(Node(f"synth:{key}", ()), set())
        if key in self.input_fields:
            # [PY] D10 (run.py): a data column named like an indicator is read as the column (an info line says so)
            if self.clock.startswith("named:") or self.clock == "1d":
                if key.startswith("sv__") and key in self.event_columns():
                    # [PY] sums a StoreValue event column over the period (datasets.period_values); the core's
                    # column read takes the last real bar only
                    self.program.refusals[f"StoreValue event column {self.input_fields[key]} on a coarser clock "
                                          "(its period sum)"] += 1
                source = self.program.add(Node("input", (), self.input_fields[key]), set())
                return add(Node("clock_read", (source,), _COLUMN_READ), set())
            if self.clock:
                self.program.refusals[f"input:{key} on {self.clock}"] += 1
            return add(Node("input", (), self.input_fields[key]), set())
        if key.startswith("s.") or key.startswith("@") or key == "fillfraction":
            return add(Node(f"portfolio:{key}", ()), {"portfolio"})
        shorthand = _SHORTHAND_INDICATOR.fullmatch(key)
        if shorthand:
            family, period = shorthand.group(1), int(shorthand.group(2) or shorthand.group(3))
            canonical = f"{family}_{period}"
            if canonical != key and (canonical in self.input_fields or canonical in self.library
                                     or canonical in self.data):
                return self.variable(canonical)
            if period > 0:
                return self.series(family, (A.Number(float(period)),))
        if (pieces := in_pieces(key, ())) is not None:  # TR and TrueRange are written without brackets
            return self.piece(key, pieces)
        self.program.refusals[f"name:{key.lstrip('$')}"] += 1
        return add(Node("name", (), key), set())


# A data column read onto the Daily or a named clock from the base bars (eval.rs ClockRead's `|bar` mark).
_COLUMN_READ = "|bar"


def reads_column_on_clock(program: Program, root: int) -> bool:
    """The formula at `root` reads a data column onto a coarser clock."""
    seen, stack = set(), [root]
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        node = program.nodes[node_id]
        if node.op == "clock_read" and node.attr == _COLUMN_READ and program.nodes[node.args[0]].attr != "is_in_universe":
            return True
        stack.extend(node.args)
    return False


_FLAT_CALLS = frozenset({"combined", "extern", "if", "iif", "iff", "max", "min", "rt_max", "rt_min", "nz", "pow", "abs"})


def exit_level_on_ast(value: Any) -> bool:
    """compiler.py: an exit stop, limit or rule that FlatExpr cannot hold (compile_expression raises NotImplementedError: a
    series helper, a computed offset, an aggregate, a trade alias or a statistic) is evaluated with eval_scalar
    (`exit_*_fallback_ast`), and driver.py (_calculate_exit_level, _exit_rule_hit) then skips a non-finite value
    without the warning the FlatExpr path reports."""
    from photontest.engine import compiler as C
    from photontest.expr_parser import parse_expression

    if not isinstance(value, str) or not value.strip():
        return False
    try:
        ast = C._rewrite_portfolio_intrinsics(C.lower_indicator_calls(parse_expression(value)))
        ast = C._rewrite_portfolio_intrinsics(C.normalize_compile_ast(ast))
    except Exception:  # noqa: BLE001 - the run reports it
        return False
    names = {node.name.lower() for node in A.walk(ast) if isinstance(node, A.Variable)}
    if (C._contains_runtime_aggregate_func(ast) or names & (C._RUNTIME_TRADE_ALIAS_NAMES - set(C._RUNTIME_VAR_TO_OPCODE))
            or names & C._RUNTIME_AST_NAMES):
        return True
    runtime = set(C._RUNTIME_VAR_TO_OPCODE) | C._RUNTIME_TRADE_ALIAS_NAMES | C._RUNTIME_AST_NAMES
    if C.classify_expression(ast, runtime) == "matrix":
        return False
    for node in A.walk(ast):
        if isinstance(node, A.CrossAgg):
            return True
        if isinstance(node, A.FuncCall) and str(node.name).strip().lower() not in _FLAT_CALLS:
            return True
        if isinstance(node, A.Offset) and not (isinstance(node.expr, A.Variable) and isinstance(node.n, A.Number)):
            return True
    return False


def _keeps_previous_level(value: Any) -> bool:
    """driver.py rts_previous_exit_levels: the level runs on eval_scalar and its own formula calls rt_min or rt_max."""
    from photontest.expr_parser import parse_expression

    if not exit_level_on_ast(value):
        return False
    return any(isinstance(node, A.FuncCall) and str(node.name).casefold() in {"rt_min", "rt_max"}
               for node in A.walk(parse_expression(value)))


def _inline_symbol_extern(text: str) -> bool:
    from photontest.engine.strategy_numbers import has_inline_symbol_extern

    return has_inline_symbol_extern(text)


# The fields whose runtime identifiers the Python compiler checks (compiler.py _assert_field_runtime_contract), with
# the contract each is checked under; a MaxNewPos or group cap formula is checked as max_setups.
_RUNTIME_CONTRACT = {**{name: name for name in (
    "entry_setup", "setup_score", "setup_skip", "entry_limit", "entry_stop", "limit_extra", "exit_rule", "exit_limit",
    "exit_stop", "slippage", "commission", "quantity_expr", "max_setups", "price_round", "qty_round", "roll_cost",
    "futures_margin", "reduce", "category", "exit_qty", "exit_stop_qty", "exit_limit_qty", "entry_skip", "entry_score")},
    "max_new_positions": "max_setups", **{name: "max_setups" for name in GROUP_CAP_FIELDS}}


def inline_runtime_aliases(strategies: list[Any], library: Mapping[str, Any],
                           parameters: Mapping[str, Any] | None = None) -> list[Any]:
    """The strategies with their runtime Library aliases inlined, as [PY] run.py does before compiling them."""
    from photontest.engine.library import preprocess_library
    from photontest.engine.run import _inline_runtime_library_aliases_in_strategies, _runtime_library_keys

    _, parsed, _ = preprocess_library(dict(library), dict(parameters or {}))
    runtime_keys = _runtime_library_keys(library, parsed)
    return _inline_runtime_library_aliases_in_strategies(
        strategies, {key: ast for key, ast in parsed.items() if key in runtime_keys})


def runtime_contract_error(strategies: list[Any], library: Mapping[str, Any],
                           parameters: Mapping[str, Any] | None = None) -> str | None:
    """The Python compiler's runtime-identifier error for a field of these strategies (after the runtime Library
    aliases are inlined, as the lowering does), if it rejects one, or an exit quantity read outside its contract."""
    for strategy in inline_runtime_aliases(strategies, library, parameters):
        for name in lowered_fields(strategy):
            value = getattr(strategy, name, None)
            error = isinstance(value, str) and value.strip() and _runtime_contract_error(strategy, name, value)
            if error:
                return f"{getattr(strategy, 'name', '')}: {error}"
    return None


def _runtime_contract_error(strategy: Any, name: str, text: str) -> str | None:
    """The Python compiler's runtime-identifier error for this field, if it rejects the formula, or the identifiers
    an exit quantity reads outside its contract."""
    from photontest.engine.compiler import (_RUNTIME_AST_NAMES, _assert_field_runtime_contract,
                                            _rewrite_portfolio_intrinsics, normalize_compile_ast)
    from photontest.expr_parser import parse_expression

    contract = _RUNTIME_CONTRACT.get("max_new_positions" if is_max_new_field(name) else name)
    if contract == "quantity_expr" and getattr(strategy, "position_mode", "orders") == "target":
        contract = None
    if contract is None:
        return None
    try:
        ast = _rewrite_portfolio_intrinsics(normalize_compile_ast(parse_expression(text)), preserve_aggregate_funcs=True)
    except Exception:  # noqa: BLE001 - the lowering reports what it cannot parse
        return None
    if name in ("exit_qty", "exit_stop_qty", "exit_limit_qty") and not any(
            isinstance(node, A.Variable) and node.name.lower() in _RUNTIME_AST_NAMES for node in A.walk(ast)):
        # Compiled without the field contract (compiler.py _compile_optional_expr): an identifier outside it reads
        # the evaluator's default, 0 (driver.py _eval_exit_qty_pct passes no Shares, FillValue or Side).
        from photontest.dsl_field_contract import find_unsupported_runtime_identifiers
        from photontest.engine.compiler import _strip_extern_calls

        outside = find_unsupported_runtime_identifiers(_strip_extern_calls(ast, preserve_flat_scope=False), name)
        return (f"{name} reads {', '.join(outside)} outside its field contract (the Python engine reads 0 there)"
                if outside else None)
    try:
        _assert_field_runtime_contract(ast, contract)
    except ValueError as exc:
        return str(exc)
    return None


# The Python compiler refuses these fields' formulas when they read a name the field contract forbids (a name
# with no value on that path would read 0). The same check here makes the run fall back, so Python reports it.
def _flat_static(text: Any) -> bool | str:
    """compiler.py's static slippage: _flatten_static_or_lookup makes a FlatExpr of the formula when it can, which
    the fill evaluates in float64 (numpy_dtypes does not apply); only a formula FlatExpr cannot hold is a
    compile_static matrix. Inside a comparison FlatExpr rounds float32 matrix arithmetic (flatten_expr), not
    reproduced: "compare"."""
    import numpy as np

    from photontest.engine.compiler import _flatten_static_expr, lower_indicator_calls
    from photontest.expr_ast import Compare, Variable, walk
    from photontest.expr_parser import parse_expression

    ast = parse_expression(str(text))
    names = {str(node.name) for node in walk(lower_indicator_calls(ast)) if isinstance(node, Variable)}
    try:
        _flatten_static_expr(ast, {name: np.zeros((1, 1)) for name in names})
    except NotImplementedError:
        return False
    return "compare" if any(isinstance(node, Compare) for node in walk(ast)) else True


# Fields compiler._compile_optional_expr flattens (FlatExpr).
_FLAT_FIELDS = frozenset({"exit_qty", "exit_stop_qty", "exit_limit_qty", "qty_final", "strategy_score", "reduce"})
_CONTRACT_CHECKED_FIELDS = _FLAT_FIELDS


def _assert_field_contract(name: str, value: Any) -> None:
    from photontest.engine import compiler
    from photontest.expr_parser import parse_expression

    node = parse_expression(value) if isinstance(value, str) else value
    node = compiler._rewrite_portfolio_intrinsics(compiler.normalize_compile_ast(node))  # as _compile_optional_expr
    compiler._assert_field_runtime_contract(node, name)


def _attach_plan(lowerer: Any, strategies: list[Any], library: Mapping[str, Any],
                 data_definitions: Mapping[str, Any] | None, parameters: Mapping[str, Any] | None,
                 base_timeframe: str, on_base: list[bool], scheduled: bool | None, first_observed: bool | None,
                 input_fields: tuple[str, ...], runtime_keys: Any, unscheduled: tuple[bool, ...] | None = None) -> None:
    """[PY]'s producer plan for this run (producer_plan.build_plan), and the static Library items whose rewritten
    call reads a producer request (_library_count_refusals)."""
    from photontest.engine.rust.producer_plan import build_plan
    from photontest.engine.source_clock import has_expression_clock_bindings
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    options = {**lowerer.options, "parameters": dict(parameters or {})}
    if data_definitions:
        options["data_definitions"] = dict(data_definitions)
    else:
        options.pop("data_definitions", None)
    intraday = canonical_clock(base_timeframe) not in {"1d", "1w", "1mo"}
    if scheduled is None:
        scheduled = intraday and has_expression_clock_bindings(strategies, {**options, "library": dict(library)})
    if first_observed is None:
        first_observed = bool(scheduled) and not options.get("calendar")
    try:
        plan = build_plan(strategies, library, options, on_base=on_base, scheduled=bool(scheduled),
                          first_observed=bool(first_observed),
                          test_key=_normalize_timeframe_code(base_timeframe, field_name="timeframe"),
                          input_fields=tuple(input_fields), unscheduled=unscheduled)
    except NotImplementedError as exc:
        lowerer.program.refusals[f"plan:{exc}"] += 1
        return
    except Exception as exc:  # noqa: BLE001 - [PY]'s own preparation raises it; the Python engine reports it
        lowerer.program.refusals[f"plan:{type(exc).__name__}: {exc}"] += 1
        return
    if plan is None:
        return
    lowerer.plan = plan
    if any(isinstance(text, str) and re.search(r"(?i)\bbardatetime\b", str(plan.library.get(key, text)))
           for key, text in library.items()):
        # [PY] evaluates a Library item its plan leaves with a bare BarDateTime on its base context, which has none
        # (it raises "Unknown variable"), also where a strategy-clock request inlines it; the Python engine reports it
        lowerer.program.refusals["BarDateTime in a Library or Data item without a Data clock"] += 1
    lowerer.program.gated = any(plan.gates)
    lowerer.plan_library = {str(key).lower(): text for key, text in plan.library.items()}
    for item in _library_count_refusals(plan, runtime_keys):
        lowerer.program.refusals[f"window:a Library count reads a Data item ({item}: [PY] decides)"] += 1


def _library_count_refusals(plan: Any, runtime_keys: Any) -> list[str]:
    """Static Library items whose rewritten indicator call reads a producer request.

    run.py resolves every static Library item, used or not, after clock preparation, with the rewritten text (Data
    reads are request matrices there). Whether [PY] accepts such a call depends on the call and the data (a source
    window is post-processed; a count must be a constant matrix: "<name>() count must be a constant", or
    library._as_float_scalar's error for a Sum/Avg count that varies or is NaN where a symbol has no bar). The core
    does not resolve unused Library items, so these runs go to [PY], which returns their result or its own error.

    Row 14 (R11.1): the arguments are classified by the call's post-process signature (postprocess_signature: the
    series, then the controls). A request read only in the series of a call whose controls are all literal is a
    post-processed source ([PY] apply_post_process, no count error): a window the series lowering ports
    (_SERIES_WINDOWS) is lowered as any Library window. A request in a control, a control that is not literal, a call
    without a signature or another function stays refused.
    """
    from photontest.engine.indicator_registry import ast_to_indicator_name, postprocess_signature
    from photontest.engine.library import _KNOWN_INDICATOR_FUNCS
    from photontest.expr_parser import parse_expression

    def reads(expr: Any) -> bool:
        return any(isinstance(item, A.Variable) and plan.request(item.name) is not None for item in A.walk(expr))

    runtime = {str(key).lower() for key in runtime_keys}
    found = []
    for key, text in plan.library.items():
        if str(key).lower() in runtime:
            continue
        for node in A.walk(parse_expression(text)):
            if not isinstance(node, A.FuncCall) or node.name.lower() not in _KNOWN_INDICATOR_FUNCS:
                continue
            if not any(reads(arg) for arg in node.args) \
                    or ast_to_indicator_name(node.name.lower(), list(node.args)) is not None:
                continue
            signature = postprocess_signature(node.name.lower(), tuple(node.args))
            if node.name.lower() not in _SERIES_WINDOWS or signature is None or any(
                    param is None or (isinstance(param, A.Expr) and reads(param)) for param in signature[1]):
                found.append(f"{key}: {node.name.lower()}")
    return found


def _parse(text: str) -> A.Expr:
    from photontest.expr_parser import parse_expression

    return parse_expression(text)


def _script_memory_guards(lowerer: "_Lowerer", strategies: list[Any], parsed_library: Mapping[str, Any]) -> None:
    """W18 (spec 5.1) refusals on the AUTHORED form, before the producer plan inlines Library items, rewrites Extern
    and caches Data requests across strategies: a script-memory call inside Extern or on another clock, AtEntry
    anywhere but written in an exit field, and AtEntry / BarsSinceEntry with pyramiding."""
    library = {str(k).lower(): v for k, v in parsed_library.items()}
    memo: dict[tuple[Any, ...], frozenset[tuple[str, bool, bool, bool]]] = {}

    def item(kind: str, key: str, extern: bool, other: bool, stack: frozenset) -> frozenset:
        tag = (kind, key, extern, other)
        if tag in stack:
            return frozenset()
        if tag not in memo:
            if kind == "library":
                ast = library[key]
            else:
                definition = lowerer.data[key]
                text = str(definition.get("expression") or "")
                if "#datavaluefile" in text.lower():
                    memo[tag] = frozenset()
                    return memo[tag]
                saved, lowerer.session = lowerer.session, str(definition.get("session") or "").casefold()
                try:
                    other = other or bool(lowerer._clock(definition.get("bar_size")))
                finally:
                    lowerer.session = saved
                ast = lowerer.parse(text)
            memo[tag] = visit(ast, extern, True, other, stack | {tag})
        return memo[tag]

    def visit(node: Any, extern: bool, in_item: bool, other: bool, stack: frozenset) -> frozenset:
        found: set[tuple[str, bool, bool, bool]] = set()
        if isinstance(node, str):
            node = lowerer.parse(node)
        if not isinstance(node, (A.FuncCall, A.CrossAgg, A.Variable, A.BinOp, A.UnaryOp, A.Compare, A.Offset)):
            return frozenset()
        if isinstance(node, A.FuncCall):
            name = str(node.name).lower()
            label = {"valuewhen": "ValueWhen", "atentry": "AtEntry", "highestsince": "HighestSince",
                     "lowestsince": "LowestSince"}.get(name)
            if name in {"barssince", "sincetrue"} and len(node.args) == 1:
                label = "BarsSince"
            if label:
                found.add((label, in_item, extern, other))
            inner_extern = extern or name == "extern"
            for arg in node.args:
                found |= visit(arg, inner_extern, in_item, other, stack)
            return frozenset(found)
        if isinstance(node, A.Variable):
            key = str(node.name).lower()
            if key in library:
                return item("library", key, extern, other, stack)
            if key in lowerer.data:
                return item("data", key, extern, other, stack)
            if key in _FILL_MEMORY and key not in lowerer.input_fields and key not in lowerer.parameters:  # user names win
                return frozenset({(_FILL_MEMORY[key], in_item, extern, other)})
            return frozenset()
        children = {A.BinOp: lambda n: (n.left, n.right), A.Compare: lambda n: (n.left, n.right),
                    A.UnaryOp: lambda n: (n.operand,), A.Offset: lambda n: (n.expr, n.n),
                    A.CrossAgg: lambda n: n.args}[type(node)](node)
        for child in children:
            found |= visit(child, extern, in_item, other, stack)
        return frozenset(found)

    refuse = lambda reason: lowerer.program.refusals.__setitem__(reason, lowerer.program.refusals[reason] + 1)  # noqa: E731
    for strategy in strategies:
        pyramid = bool(getattr(strategy, "allow_pyramid", False))
        on_clock = bool(lowerer._clock(strategy_clock(strategy)))
        for field_name, value in [*((name, getattr(strategy, name, None)) for name in STRATEGY_EXPRESSION_FIELDS),
                                  *target_event_formulas(strategy)]:
            if isinstance(value, str) and not value.strip() or isinstance(value, (bool, int, float)) or value is None:
                continue
            try:
                found = visit(value, False, False, on_clock, frozenset())
            except Exception:  # noqa: BLE001 - a parse error is reported by the field's own lowering
                continue
            for label, in_item, extern, other in found:
                if extern:
                    refuse(f"{label} inside Extern")
                elif other:
                    refuse(f"{label} on a strategy or Data clock other than the test clock")
                if label == "AtEntry" and in_item:
                    refuse("AtEntry inside a Library or Data item (write it in the exit field)")
                elif label == "AtEntry" and field_name not in _EXIT_FIELDS:
                    refuse("AtEntry outside ExitRule, ExitStop and ExitLimit")
                if pyramid and label in {"AtEntry", "BarsSinceEntry"}:
                    refuse(f"{label} with pyramiding (the adds blend into one position)")


def lower(strategies: list[Any], library: Mapping[str, Any],
          data_definitions: Mapping[str, Any] | None = None,
          parameters: Mapping[str, Any] | None = None, base_timeframe: str = "1d",
          *, options: Mapping[str, Any] | None = None, input_fields: tuple[str, ...] = (),
          named_clocks: Mapping[tuple[str, str], int] | None = None,
          source_kinds: Mapping[str, str] | None = None, scheduled: bool | None = None,
          first_observed: bool | None = None, producer_plan: bool = True,
          unscheduled: tuple[bool, ...] | None = None, selectors_bound: bool = False,
          event_columns: Callable[[], frozenset[str]] = frozenset, members: bool = False) -> Program:
    """``scheduled``/``first_observed``: [PY] runs a clock context (without a declared calendar) for this run
    (spec.run passes the session context's; None derives it: an intraday test with expression clock bindings).
    ``producer_plan=False`` keeps every field on the base path (evalcheck's Library probes). ``event_columns``: gives the
    source's StoreValue event columns, lower-cased (``datasets.event_columns``), read only when a coarser clock reads
    a StoreValue column; a coarser clock refuses them. ``members``: the data has non-members (``is_in_universe``), so a
    cross-sectional function without a filter of its own counts members only."""
    from photontest.engine.library import preprocess_library
    from photontest.engine.run import _inline_runtime_library_aliases_in_strategies, _runtime_library_keys

    source_strategies = list(strategies)
    # The Python path expands runtime Library aliases before compiling fields.
    # A dynamic alias may therefore shadow a builtin name, while a static item
    # leaves the compiler's builtin precedence intact.
    _, parsed, _ = preprocess_library(dict(library), dict(parameters or {}))
    runtime_keys = _runtime_library_keys(library, parsed)
    strategies = _inline_runtime_library_aliases_in_strategies(
        strategies, {key: ast for key, ast in parsed.items() if key in runtime_keys},
    )
    lowerer = _Lowerer(library, data_definitions, parameters, base_timeframe, options, input_fields, named_clocks)
    lowerer.members = members
    from photontest.engine.options import resolve_library_data_block
    if resolve_library_data_block(options):
        from photontest.engine.run import LIBRARY_DATA_ALIASES

        # [PY] run.py copies `source in mats` (the exact key; a static Library formula is resolved into mats)
        lowerer.block_aliases = {alias.lower(): source.lower() if isinstance(library.get(source), str)
                                 and source not in runtime_keys else None
                                 for source, alias in LIBRARY_DATA_ALIASES.items()}
    lowerer.source_kinds = dict(source_kinds or {})
    lowerer.event_columns = functools.cache(event_columns)
    _script_memory_guards(lowerer, source_strategies, parsed)
    on_base = [not lowerer._clock(strategy_clock(strategy)) and not getattr(strategy, "session", None)
               for strategy in source_strategies]
    if producer_plan:
        _attach_plan(lowerer, source_strategies, library, data_definitions, parameters, base_timeframe, on_base,
                     scheduled, first_observed, input_fields, runtime_keys, unscheduled)
    weekly_book = canonical_clock(base_timeframe) == "1d" and any(
        canonical_clock(strategy_clock(strategy)) == "1w" for strategy in source_strategies)
    for index, strategy in enumerate(strategies):
        if not selectors_bound and getattr(strategy, "_selector_contract", None) is not None:
            lowerer.program.refusals["a selector contract"] += 1
        lowerer.session = str(getattr(strategy, "session", None) or "").casefold()
        lowerer.clock = lowerer._clock(strategy_clock(strategy))
        lowerer.strategy_clock_id = lowerer.clock
        rewritten = lowerer.plan.fields[index] if lowerer.plan is not None else None
        lowerer.on_plan = lowerer.plan is not None and on_base[index]
        effective = {}
        table: dict[str, int] = {}
        # an event owner's formulas lower exactly as a target quantity_expr, kept under their own field names
        for key, name, value in [*((name, name, getattr(strategy, name, None)) for name in lowered_fields(strategy)),
                                 *((key, "quantity_expr", text) for key, text in target_event_formulas(strategy))]:
            if name == "reduce" and (not isinstance(value, (str, A.Expr))
                                     or getattr(strategy, "position_mode", "orders") == "target"):
                continue  # Scalar floors travel on the strategy spec; target rebalances do not use Reduce.
            if rewritten and key in rewritten:
                value = A.ast_to_string(rewritten[key])
            effective[key] = value
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            lowerer.flat_field = name in _FLAT_FIELDS
            lowerer.field = name
            lowerer.pyramid = bool(getattr(strategy, "allow_pyramid", False))
            try:
                lowerer.begin_width(name, value)
                if name in _CONTRACT_CHECKED_FIELDS and isinstance(value, (str, A.Expr)):
                    _assert_field_contract(name, value)
                if name == "commission":
                    table[name], source = lowerer.commission(value)
                    if source is not None:
                        table["commission_lifetime_sum"] = source
                elif name == "entry_setup":
                    table[name] = lowerer.field_text(value, lowerer.entry_setup)
                elif name == "daily_setup":
                    # The previous UTC day's value gates entries; computed on the unscoped daily clock.
                    saved = lowerer.session, lowerer.clock
                    lowerer.session = ""
                    lowerer.clock = lowerer._clock("1d")
                    try:
                        table[name] = lowerer.field_text(value)
                    finally:
                        lowerer.session, lowerer.clock = saved
                    if reads_column_on_clock(lowerer.program, table[name]):
                        # the core's gate completes UTC days (DayPlan) where [PY] completes its own Daily plan
                        lowerer.program.refusals["daily_setup: a data column in DailySetup"] += 1
                elif (is_max_new_field(name) or name in GROUP_CAP_FIELDS) and _inline_symbol_extern(value):
                    # The Python engine refuses it (compiler.py); a Library item holds such a read.
                    from photontest.engine.rust.dispatch import RustUnsupported
                    raise RustUnsupported(f"{getattr(strategy, 'name', '')}: inline Extern in a MaxNewPos formula")
                elif name in _FLAT_FIELDS and isinstance(value, str) and _NEW_HELPER_CALL.search(value):
                    # compiler._compile_optional_expr flattens these (FlatExpr has no series helper): [PY] raises
                    # unless an exit quantity reads a statistic (then eval_scalar runs it)
                    lowerer.program.refusals[f"helper:a series helper in {name}"] += 1
                    continue
                elif name == "entry_skip" and getattr(strategy, "entry_skip_each_bar", False):
                    # EntrySkipEachBar: the formula reads the test (base) clock, as in Python's preparation. A
                    # calendar value, Data item or Extern(~...) puts its market parts on producer requests (the
                    # plan's rewrite); otherwise the base builder computes it.
                    saved = lowerer.session, lowerer.clock, lowerer.on_plan, lowerer.strategy_clock_id
                    lowerer.session = ""
                    lowerer.clock = lowerer.strategy_clock_id = lowerer._clock("")
                    # the plan's test-clock rewrite (published Data reads), for an owner on its own clock too
                    lowerer.on_plan = lowerer.on_plan or bool(rewritten and name in rewritten)
                    try:
                        table[name] = lowerer.field_text(value, scalar=True)
                    finally:
                        lowerer.session, lowerer.clock, lowerer.on_plan, lowerer.strategy_clock_id = saved
                else:
                    # compiler.py: an EntrySkip FlatExpr cannot hold runs on eval_scalar (FF-2), static or not
                    table[name] = lowerer.field_text(value, scalar=name == "entry_skip")
                if (name in _STATIC_PRICE_FIELDS and not lowerer.clock
                        and not lowerer.program.flags[table[name]] & {"position", "portfolio"}
                        and not lowerer.reads_script_memory(table[name])):
                    # compiler.py compile_static on the strategy's test clock (per strategy: a weekly strategy
                    # beside it does not change it); strategy clocks use the float64 clock path
                    flat = name == "slippage" and _flat_static(value)
                    if flat == "compare":
                        lowerer.program.refusals["dtype:a comparison in a FlatExpr slippage formula"] += 1
                    elif not flat:
                        table[name] = lowerer.numpy_dtypes(table[name], name, value)
                lowerer.end_width(name, value)
                if key != name and name in table:
                    table[key] = table.pop(name)
            except Exception as exc:  # a parse error: the Python engine reports it
                lowerer.program.refusals[f"parse:{type(exc).__name__}: {exc}"] += 1
        lowerer.on_plan = lowerer.static_sum = False
        lowerer.field, lowerer.pyramid = "", False
        lowerer.width_mode = ""
        if "entry_setup" in table and not lowerer.clock and weekly_book:
            selfrefs = set(lowerer._selfrefs_read)
            lowerer.program.setup_before_listing |= lowerer._finite_without_bar(table["entry_setup"])
            lowerer._selfrefs_read = selfrefs
        lowerer.program.strategies.append(table)
        lowerer.program.silent_levels.append(tuple(exit_level_on_ast(effective.get(name))
                                                   for name in ("exit_stop", "exit_limit", "exit_rule")))
        lowerer.program.prev_exit_keep.append((_keeps_previous_level(effective.get("exit_stop")),
                                               _keeps_previous_level(effective.get("exit_limit"))))
    if lowerer.plan is not None:
        # [PY] evaluates every registered request, also one only an unused Library item reads (an error there stops
        # the run): lower each, so a form the core does not reproduce refuses here and [PY] reports it
        lowerer.on_plan, lowerer.session = True, ""
        lowerer.clock = lowerer.strategy_clock_id = ""
        for key, request in lowerer.plan.requests.items():
            if request.bar_size is not None:
                try:
                    lowerer.request(key)
                except Exception as exc:  # noqa: BLE001 - [PY] reports it
                    lowerer.program.refusals[f"parse:{type(exc).__name__}: {exc}"] += 1
        lowerer.on_plan = False
    # a cross-sectional value over a late lister's grid-view value: [PY] ranks or sums its values before it lists too,
    # the core's cross barrier reads the symbol's own rows only
    nodes = lowerer.program.nodes
    for node in nodes:
        if node.op.startswith("cross:") and not lowerer.program.prelisting_reads:
            stack, seen = list(node.args), set()
            while stack:
                ident = stack.pop()
                if ident in seen:
                    continue
                seen.add(ident)
                if nodes[ident].op == "fn:dense":
                    lowerer.program.prelisting_reads = True
                    break
                stack.extend(nodes[ident].args)
    for ref in list(lowerer._selfrefs_read):
        root = lowerer.program.nodes[ref].attr
        if isinstance(root, int) and lowerer._finite_without_bar(root):
            lowerer.program.prelisting_reads = True
    lowerer.program.published = set(lowerer._published)
    return lowerer.program
