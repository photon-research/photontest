"""Regular research Scan built on PhotonTest's shared expression pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.dsl_field_contract import is_runtime_identifier
from photontest.engine.compiler import _DEFINED_NAMES, lower_indicator_calls
from photontest.engine.expression_preparation import prepare_expressions
from photontest.engine.indicator_registry import indicator_name_to_request
from photontest.engine.indicators import compute_indicators
from photontest.engine.library import (
    _eval_full_matrix,
    preprocess_library,
    resolve_library,
)
from photontest.expr_ast import FuncCall, UnaryOp, Variable, ast_to_string, walk
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache


@dataclass(frozen=True, slots=True)
class ScanSort:
    key: str
    ascending: bool = True

    def __post_init__(self) -> None:
        key = str(self.key).strip()
        if not key:
            raise ValueError("ScanSort key must be non-empty")
        object.__setattr__(self, "key", key)


@dataclass(frozen=True, slots=True)
class ScanSpec:
    columns: Mapping[str, str] | Sequence[tuple[str, str]]
    filter: str | None = None
    sort: Sequence[ScanSort] = ()
    start: str | pd.Timestamp | None = None
    end: str | pd.Timestamp | None = None
    _column_items: tuple[tuple[str, str], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        raw_items = (
            self.columns.items() if isinstance(self.columns, Mapping) else self.columns
        )
        items: list[tuple[str, str]] = []
        seen: set[str] = set()
        for raw_name, raw_expression in raw_items:
            name = str(raw_name).strip()
            expression = str(raw_expression).strip()
            if not name or not expression:
                raise ValueError("Scan columns require non-empty names and expressions")
            if name.lower() in {"date", "symbol"}:
                raise ValueError(
                    f"Scan column {name!r} conflicts with an identity column"
                )
            if name.lower() in seen:
                raise ValueError(f"Duplicate Scan column {name!r}")
            seen.add(name.lower())
            items.append((name, expression))
        if not items:
            raise ValueError("ScanSpec requires at least one expression column")
        sorts = tuple(
            item if isinstance(item, ScanSort) else ScanSort(*item)
            for item in self.sort
        )
        filter_expression = (
            str(self.filter).strip() if self.filter is not None else None
        )
        object.__setattr__(self, "columns", MappingProxyType(dict(items)))
        object.__setattr__(self, "_column_items", tuple(items))
        object.__setattr__(self, "filter", filter_expression or None)
        object.__setattr__(self, "sort", sorts)

    @property
    def column_items(self) -> tuple[tuple[str, str], ...]:
        return self._column_items


@dataclass(frozen=True, slots=True)
class ScanResult:
    _frame: pd.DataFrame = field(repr=False)
    visible_columns: tuple[str, ...]
    evaluated_expression_count: int

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame.copy(deep=True)

    def to_pandas(self) -> pd.DataFrame:
        return self.frame

    @property
    def row_count(self) -> int:
        return len(self._frame)


_SCAN_STATE_FORMS = {
    "testscan",
    "combined",
    "setupsum",
    "positionsum",
    "ordersum",
    "tradestatavg",
    "tradestatmin",
    "tradestatmax",
    "tradestatsum",
    "filternum",
}
_CONSTANT_NAMES = {"true", "false", "nan"}


def _run_matrices(data: pd.DataFrame | SharedDataCache, cache: SharedDataCache, options: Mapping[str, Any], asts: Sequence[Any],
                  base: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The names a Test adds to the data: calendar names, the bar counter, session prices and symbol names. A data
    column of the same name wins, as in a Test."""
    from photontest import bar_context as bars
    from photontest.tf_resolve import _bind_symbol_aliases

    own = {str(name).lower() for name in base}
    read = {node.name.lower() for ast in asts for node in walk(ast) if isinstance(node, Variable)} - own
    calendar = bars.run_calendar(pd.DatetimeIndex(cache.all_dates), options, read, data)
    bars.refuse_unplaceable_calendar_reads(calendar, read)
    O, H, L, C, V = (np.asarray(getattr(cache, name), dtype=np.float64) for name in "OHLCV")
    held = np.isfinite(C)
    matrices = {**bars.calendar_matrices(calendar, C.shape), "is_in_universe": held}
    matrices["BarNum"] = matrices["bar_num"] = np.where(held, np.cumsum(held, axis=0), 0.0)
    if any(name.startswith("session") for name in read):
        matrices.update(zip(("SessionOpen", "SessionHigh", "SessionLow"), bars.build_session_ohl_matrices(
            O, H, L, calendar["SessionId"], dtype=C.dtype)))
        matrices["SessionVWAP"] = bars.build_session_vwap_matrix(H, L, C, V, calendar["SessionId"], dtype=C.dtype)
    _bind_symbol_aliases(matrices, list(cache.symbols), dict(enumerate(asts)), dtype=C.dtype)
    return {name: values for name, values in matrices.items() if name.lower() not in own}


def _as_cache(data: pd.DataFrame | SharedDataCache) -> SharedDataCache:
    if isinstance(data, SharedDataCache):
        return data
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Scan data must be a DataFrame or SharedDataCache")
    if data.index.has_duplicates:
        raise ValueError("Scan does not support duplicate date/symbol identity rows")
    return SharedDataCache.from_df(data, validation_mode="warn")


def _base_matrices(cache: SharedDataCache) -> dict[str, np.ndarray]:
    matrices = {
        name: np.asarray(getattr(cache, name)) for name in ("O", "H", "L", "C", "V")
    }
    for name, value in dict(cache.extra_matrices or {}).items():
        if isinstance(value, np.ndarray) and value.ndim == 2:
            matrices[str(name)] = value
    return matrices


def _validate_expression_references(
    ast: Any,
    *,
    owner: str,
    column_positions: Mapping[str, int],
    current_position: int,
    available_names: set[str],
) -> None:
    static_symbol_nodes = {
        id(node.args[0].operand if isinstance(node.args[0], UnaryOp) and node.args[0].op == "~" else node.args[0])
        for node in walk(ast)
        if isinstance(node, FuncCall)
        and node.name.lower() == "extern"
        and len(node.args) == 2
    }
    for node in walk(ast):
        if isinstance(node, FuncCall) and node.name.lower() in _SCAN_STATE_FORMS:
            raise ValueError(
                f"Scan {owner!r} uses unsupported TestScan/runtime form {node.name}()"
            )
        if not isinstance(node, Variable):
            continue
        if id(node) in static_symbol_nodes:
            continue
        name = node.name
        low = name.lower()
        if node is ast and low == "__rts_symbol":
            raise ValueError(f"Scan {owner!r} is a symbol alone, which is no number to show; compare it, Symbol = $SPY")
        if low in _CONSTANT_NAMES or low in available_names:
            continue
        if indicator_name_to_request(name) is not None:
            continue
        if is_runtime_identifier(name):
            raise ValueError(
                f"Scan {owner!r} uses unsupported runtime identifier {name!r}"
            )
        if low in column_positions:
            target = column_positions[low]
            relation = "self" if target == current_position else "forward"
            raise ValueError(
                f"Scan column {owner!r} has a {relation} reference to "
                f"{list(column_positions)[target]!r}"
            )
        raise ValueError(f"Scan {owner!r} references unknown column {name!r}")


def _evaluate_matrix(
    ast: Any, matrices: dict[str, np.ndarray], symbols: list[str], *, use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
) -> np.ndarray:
    value = np.asarray(
        _eval_full_matrix(
            ast, matrices, symbols=symbols, rank_mode="default", dtype=np.float64,
            use_available_bars=use_available_bars,
            roc_use_available_bars=roc_use_available_bars,
        )
    )
    if value.ndim != 2 or value.shape != matrices["C"].shape:
        raise ValueError(
            f"Scan expression returned shape {value.shape}; expected {matrices['C'].shape}"
        )
    return value


def _filter_mask(value: np.ndarray) -> np.ndarray:
    if value.dtype == bool:
        return value.copy()
    numeric = np.asarray(value, dtype=np.float64)
    return np.isfinite(numeric) & (numeric != 0.0)


def run_scan(
    spec: ScanSpec,
    data: pd.DataFrame | SharedDataCache,
    library: Mapping[str, Any] | None = None,
    *,
    options: Mapping[str, Any] | None = None,
) -> ScanResult:
    """Evaluate one regular Scan over the complete supplied data snapshot."""

    if not isinstance(spec, ScanSpec):
        raise TypeError("run_scan requires a ScanSpec")
    given = options or {}
    own = [*getattr(data, "columns", ()), *(given.get("library") or {}), *(library or {}),
           *(given.get("data_definitions") or {}), *(name for name, _ in spec.column_items)]
    # As in a Test (compile_portfolio): a Data item named Rsi2 is that item, not the RSI shorthand.
    token = _DEFINED_NAMES.set(frozenset(str(name).lower() for name in own))
    try:
        return _run_scan(spec, data, library, options)
    finally:
        _DEFINED_NAMES.reset(token)


def _run_scan(
    spec: ScanSpec, data: pd.DataFrame | SharedDataCache, library: Mapping[str, Any] | None,
    options: Mapping[str, Any] | None,
) -> ScanResult:
    cache = _as_cache(data)
    opts = dict(options or {})
    use_available_bars = bool(opts.get('rt_library_use_available_bars', opts.get('use_available_bars', False)))
    windows = bool(opts.get('rt_library_use_available_bars', opts.get('use_available_bars', True)))  # of the named columns
    user_library = dict(opts.get("library") or {})
    user_library.update(library or {})
    column_positions = {
        name.lower(): index for index, (name, _) in enumerate(spec.column_items)
    }
    conflicts = set(column_positions) & {str(name).lower() for name in user_library}
    producer_columns = {
        name.lower() for name, expression in spec.column_items
        if isinstance((node := parse_expression(expression)), Variable)
        and node.name.lower() == name.lower()
    }
    conflicts -= producer_columns
    if conflicts:
        raise ValueError(
            f"Scan columns conflict with library names: {', '.join(sorted(conflicts))}"
        )

    preparation_library = dict(user_library)
    for name, expression in spec.column_items:
        ast = parse_expression(expression)
        if not (isinstance(ast, Variable) and ast.name.lower() == name.lower()):
            preparation_library[name] = expression
    filter_key = "__scan_filter__"
    if spec.filter is not None:
        preparation_library[filter_key] = spec.filter
    from photontest.engine.source_clock import normalize_existing_clock_path, resolve_scheduled_clocks
    from photontest.engine.options import resolve_roc_use_available_bars
    from photontest.timeframe import resolve_timeframe_options

    opts = resolve_timeframe_options(opts, data)
    roc_use_available_bars = opts["_roc_use_available_bars"] = resolve_roc_use_available_bars(opts)
    names = list(dict(spec.column_items)) + ([filter_key] if spec.filter is not None else [])
    scan_expressions = dict(spec.column_items)
    if spec.filter is not None:
        scan_expressions[filter_key] = spec.filter
    carriers = [SimpleNamespace(bar_size=None, decision_timeframe=opts.get("timeframe") if options is not None else None,
                               quantity_expr=scan_expressions[name], name=name)
                for name in names]
    carriers = normalize_existing_clock_path(carriers, data, options=opts)
    clock_context = resolve_scheduled_clocks(data, options=opts, strategies=carriers)
    prepared = prepare_expressions(
        carriers, preparation_library, cache, options=opts, clock_context=clock_context,
    )
    rewritten = dict(prepared.library)
    library_names = {str(name).lower(): name for name in user_library}
    for name, strategy in zip(names, prepared.strategies):
        producer = library_names.get(name.lower()) if name.lower() in producer_columns else None
        rewritten[name] = rewritten[producer] if producer is not None else strategy.quantity_expr
    base = _base_matrices(cache)
    base.update(prepared.generated_matrices)
    base.update(_run_matrices(data, cache, opts, [parse_expression(text) for text in rewritten.values()
                                            if isinstance(text, str)], base))

    indicator_requests, _, _ = preprocess_library(rewritten)
    if indicator_requests:
        # Only the requested families, and never over a data column of the same name (L2).
        data_columns = {str(name).lower() for name in base}
        base.update({
            key: value for key, value in compute_indicators(
                cache, indicator_requests, use_available_bars=windows,
                roc_use_available_bars=roc_use_available_bars,
            ).items() if str(key).lower() not in data_columns
        })

    rewritten_user_library = {name: rewritten[name] for name in user_library}
    matrices = resolve_library(
        rewritten_user_library,
        base,
        symbols=cache.symbols,
        use_available_bars=windows,
        roc_use_available_bars=roc_use_available_bars,
    )
    available = {str(name).lower() for name in matrices}
    evaluated: dict[str, np.ndarray] = {}
    expression_cache: dict[str, np.ndarray] = {}

    for position, (name, _source) in enumerate(spec.column_items):
        ast = lower_indicator_calls(parse_expression(str(rewritten[name])))
        _validate_expression_references(
            ast,
            owner=name,
            column_positions=column_positions,
            current_position=position,
            available_names=available,
        )
        key = ast_to_string(ast)
        value = expression_cache.get(key)
        if value is None:
            value = _evaluate_matrix(ast, matrices, cache.symbols, use_available_bars=use_available_bars,
                                     roc_use_available_bars=roc_use_available_bars)
            expression_cache[key] = value
        matrices[name] = value
        matrices[name.lower()] = value
        available.add(name.lower())
        evaluated[name] = value

    if spec.filter is None:
        selected = np.isfinite(np.asarray(cache.C, dtype=np.float64))
    else:
        filter_ast = lower_indicator_calls(parse_expression(str(rewritten[filter_key])))
        _validate_expression_references(
            filter_ast,
            owner="filter",
            column_positions=column_positions,
            current_position=len(spec.column_items),
            available_names=available,
        )
        filter_key_canonical = ast_to_string(filter_ast)
        filter_value = expression_cache.get(filter_key_canonical)
        if filter_value is None:
            filter_value = _evaluate_matrix(filter_ast, matrices, cache.symbols, use_available_bars=use_available_bars,
                                            roc_use_available_bars=roc_use_available_bars)
            expression_cache[filter_key_canonical] = filter_value
        selected = _filter_mask(filter_value) & np.isfinite(
            np.asarray(cache.C, dtype=np.float64)
        )

    if clock_context is not None:
        selected &= np.asarray(clock_context.test_plan.decision_mask, dtype=bool)[:, None]
    dates = (clock_context.source_ends if clock_context is not None
             else pd.to_datetime(np.asarray(cache.all_dates)))
    def date_bound(value):
        stamp = pd.Timestamp(value)
        if dates.tz is not None and stamp.tz is None:
            stamp = stamp.tz_localize(clock_context.calendar_timezone if clock_context is not None else dates.tz)
        return stamp
    if spec.start is not None:
        selected &= np.asarray(dates >= date_bound(spec.start))[:, None]
    if spec.end is not None:
        selected &= np.asarray(dates <= date_bound(spec.end))[:, None]
    if (
        spec.start is not None
        and spec.end is not None
        and date_bound(spec.start) > date_bound(spec.end)
    ):
        raise ValueError("Scan start must be <= end")

    row_index, symbol_index = np.nonzero(selected)
    visible = tuple(name for name, _ in spec.column_items if not name.startswith("_"))
    payload: dict[str, Any] = {
        "date": dates.to_numpy()[row_index],
        "symbol": np.asarray(cache.symbols, dtype=object)[symbol_index],
    }
    for name in visible:
        payload[name] = evaluated[name][row_index, symbol_index]
    frame = pd.DataFrame(payload, columns=("date", "symbol", *visible))

    valid_sort_keys = {"date", "symbol", *evaluated}
    for item in spec.sort:
        if item.key not in valid_sort_keys:
            raise ValueError(f"Invalid Scan sort key {item.key!r}")
        if item.key.startswith("_"):
            frame[item.key] = evaluated[item.key][row_index, symbol_index]
    sort_keys = [item.key for item in spec.sort]
    ascending = [item.ascending for item in spec.sort]
    for identity in ("date", "symbol"):
        if identity not in sort_keys:
            sort_keys.append(identity)
            ascending.append(True)
    if sort_keys and not opts.get("_scan_no_sort", False):
        frame = frame.sort_values(
            sort_keys,
            ascending=ascending,
            na_position="last",
            kind="mergesort",
            ignore_index=True,
        )
    hidden_sort_columns = [column for column in frame if column.startswith("_")]
    if hidden_sort_columns:
        frame = frame.drop(columns=hidden_sort_columns)
    frame = frame.loc[:, ["date", "symbol", *visible]]
    return ScanResult(
        _frame=frame,
        visible_columns=visible,
        evaluated_expression_count=len(expression_cache),
    )


def run_rts_scan(
    config: Mapping[str, Any], data: pd.DataFrame | SharedDataCache,
) -> ScanResult:
    """Execute an imported regular RTS Scan through the research scanner."""
    scan = config.get("scan")
    if not isinstance(scan, Mapping):
        raise ValueError("RTS scan mode requires an imported Scan section; TestScan is unsupported")
    raw_settings = dict(config.get("realtest_source", {}).get("execution_settings", {}).get("raw_fields", {}))
    settings = {str(key).casefold(): value for key, value in raw_settings.items()}
    flags = {}
    for name in ("ScanNoWindow", "ScanNoDefCols", "ScanNoHeader"):
        value = str(settings.get(name.casefold(), "false")).strip().casefold()
        if value not in {"true", "false", "1", "0", "yes", "no"}:
            raise ValueError(f"RTS {name} requires a literal True or False")
        flags[name] = value in {"true", "1", "yes"}
    if flags["ScanNoWindow"] and not str(settings.get("savescanas", "")).strip().strip('"'):
        raise ValueError("RTS ScanNoWindow requires SaveScanAs")
    columns = list(scan.get("columns") or [])
    for name, expression in columns + [("Filter", scan.get("filter") or "1")]:
        if str(name).casefold().startswith("filter") and str(name).casefold() != "filter":
            raise ValueError(f"RTS Scan multi-row filter {name!r} is unsupported")
        if re.search(r"\bFilterNum\b", str(expression), re.I):
            raise ValueError(f"RTS Scan {name!r} uses unsupported FilterNum")
    # A hidden constant permits the native Filter-only/default-column form.
    if not columns:
        columns = [("__rts_scan_identity__", "1")]
    visible_names = {str(name).casefold(): str(name) for name, _ in columns if not str(name).startswith("_")}
    if not flags["ScanNoDefCols"]:
        visible_names.update(date="date", symbol="symbol")
    sorts = []
    if scan.get("sort"):
        for raw in str(scan["sort"]).split(","):
            token = raw.strip()
            descending = token.startswith("-")
            name = token[1:].strip() if descending else token
            if not re.fullmatch(r"[A-Za-z_]\w*", name) or name.casefold() not in visible_names:
                raise ValueError(f"Unsupported RTS Scan Sort column {token!r}; use visible column names with an optional leading dash")
            key = visible_names[name.casefold()]
            if any(item.key == key for item in sorts):
                raise ValueError(f"Duplicate RTS Scan Sort column {name!r}")
            sorts.append(ScanSort(key, ascending=not descending))
    library = dict(config.get("library") or {})
    for name, value in (config.get("parameters") or {}).items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"RTS Scan parameter {name!r} must have a numeric default")
        library[name] = str(value)
    options = dict(config.get("engine_options") or {})
    options.update(data_definitions=dict(config.get("data_definitions") or {}))
    if config.get("sessions"):
        options["sessions"] = config["sessions"]
    if flags["ScanNoWindow"]:
        options["_scan_no_sort"] = True
    return run_scan(
        ScanSpec(columns=columns, filter=scan.get("filter"), sort=sorts,
                 start=options.get("analysis_start", config.get("start_date")),
                 end=config.get("end_date")),
        data, library=library, options=options,
    )


__all__ = ["ScanResult", "ScanSort", "ScanSpec", "run_scan", "run_rts_scan"]
