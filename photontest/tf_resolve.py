"""Multi-Timeframe DSL resolution for Daily/Hourly/Weekly/TF() expressions.

Pipeline (called from the engine before strategy compilation):
  1. extract_tf_calls    — walk AST, find Daily/Hourly/Weekly/TF function calls
  2. validate_tf_calls   — reject nesting, position vars, lower-TF, non-multiples
  3. extract_all_tf_calls — orchestrate 1+2 across all strategy fields, group by (tf, expr)
  4. resolve_tf_data     — user DataFrame > flexdata auto-load > aggregate fallback
  5. aggregate_to_timeframe — OHLCV aggregation from base bars to higher TF (fallback)
  6. build_period_map    — map each base bar to its higher-TF period index
  7. evaluate_tf_expressions — compute inner expressions on HTF data (lag>=1)
  8. evaluate_tf_lag0    — running OHLCV aggregation for lag=0 (live/forming bar)
  9. broadcast_to_base   — shift by lag, index by period_map → (D_base, N) arrays
 10. rewrite_expr_ast    — replace TF calls with variable references in AST
"""
import hashlib, logging, time
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Iterable
from types import SimpleNamespace
import numba as nb
import numpy as np, pandas as pd
from .expr_ast import (Expr, Number, String, Variable, Offset, BinOp, UnaryOp, Compare,
                       FuncCall, CrossAgg, walk, ast_to_string)
from .expr_parser import parse_expression
from .dsl_field_contract import get_preparable_expression_fields
from .own_bars import own_rows_of

logger = logging.getLogger(__name__)

_TF_CODE_MAP = {
    "m1": "1m", "m2": "2m", "m5": "5m", "m15": "15m", "m30": "30m",
    "h1": "1h", "h4": "4h", "d1": "1d", "w1": "1w",
}
_TF_ALIAS_MAP = {"daily": "1d", "hourly": "1h", "weekly": "1w"}
_TF_NAMES = set(_TF_ALIAS_MAP) | {"tf"}
_POSITION_CONTEXT_VARS = {
    "fill_price",
    "bars_held",
    "entry_price",
    "is_exit",
    "high_since_entry",
    "low_since_entry",
    "close_high_since_entry",
    "close_low_since_entry",
    "highest_since_entry",
    "lowest_since_entry",
    "trailing_high",
    "trailing_low",
    "trail_high",
    "trail_low",
}
_TF_MINUTES = {
    "1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440, "1w": 10080,
}
_EXPR_FIELDS = get_preparable_expression_fields()

_SESSION_FUNCTION_AGGREGATIONS = {
    "samebaravg": "avg",
    "samebarsum": "sum",
    "samebarmin": "min",
    "samebarmax": "max",
    "samebarmed": "med",
}
_SESSION_FUNCTION_NAMES = frozenset(
    {"relvol", "mostrecent", *_SESSION_FUNCTION_AGGREGATIONS}
)


def _has_derived_percentrank(node: Expr) -> bool:
    """Whether PercentRank needs the arbitrary-series post-process path."""
    for item in walk(node):
        if not (
            isinstance(item, FuncCall)
            and str(item.name).lower() == "percentrank"
            and len(item.args) == 2
        ):
            continue
        source = item.args[0]
        if not (
            isinstance(source, Variable)
            and str(source.name).upper() in {"O", "H", "L", "C", "V"}
        ):
            return True
    return False


@dataclass(frozen=True)
class TFCall:
    timeframe: str
    inner_expr: Expr
    lag: int
    canonical_key: str


@dataclass
class TFCallGroup:
    timeframe: str
    inner_expr: Expr
    canonical_key: str
    lags: set[int] = field(default_factory=set)


@dataclass
class TFCallsInfo:
    eval_groups: dict[str, dict[str, TFCallGroup]] = field(default_factory=dict)
    var_map: dict[str, str] = field(default_factory=dict)


def _request_spec_has_content(req: dict | None) -> bool:
    """Return True only when an indicator-request spec contains real work.

    collect_indicator_requests() always returns the full request-shape dict,
    even when every family is empty. Callers that need to choose between a
    pure OHLCV fast path and an indicator-building slow path must inspect the
    contents rather than rely on dict truthiness.
    """
    if not req:
        return False
    for value in req.values():
        if isinstance(value, dict):
            if any(bool(inner) for inner in value.values()):
                return True
            continue
        if isinstance(value, (set, list, tuple)):
            if value:
                return True
            continue
        if value:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Extract TF calls from AST
# ---------------------------------------------------------------------------

def extract_tf_calls(expr_ast: Expr) -> list[TFCall]:
    """Walk AST depth-first to find Daily/Hourly/Weekly/TF function calls."""
    calls: list[TFCall] = []
    def _visit(node: Expr):
        match node:
            case Offset(inner, n):
                if isinstance(inner, FuncCall) and inner.name in _TF_NAMES:
                    raise ValueError(
                        f"Use lag parameter instead of [{ast_to_string(n)}] offset "
                        f"on TF calls: {ast_to_string(node)}"
                    )
                _visit(inner); _visit(n)
            case FuncCall(name, args) if name in _TF_ALIAS_MAP:
                if not args:
                    raise ValueError(f"{name}() requires at least one argument")
                inner_expr = args[0]
                lag = 1
                if len(args) > 1:
                    if not isinstance(args[1], Number):
                        raise ValueError(
                            f"Lag argument to {name}() must be a number, "
                            f"got: {ast_to_string(args[1])}"
                        )
                    lag = int(args[1].value)
                tf = _TF_ALIAS_MAP[name]
                calls.append(TFCall(tf, inner_expr, lag,
                                    f"{tf}:{ast_to_string(inner_expr)}"))
            case FuncCall(name, args) if name == "tf":
                if len(args) < 2:
                    raise ValueError("tf() requires at least 2 args: tf(code, expr)")
                if not isinstance(args[0], Variable) or args[0].name not in _TF_CODE_MAP:
                    raise ValueError(
                        f"First arg to tf() must be a timeframe code "
                        f"({', '.join(sorted(_TF_CODE_MAP))}), "
                        f"got: {ast_to_string(args[0])}"
                    )
                tf = _TF_CODE_MAP[args[0].name]
                inner_expr = args[1]
                lag = 1
                if len(args) > 2:
                    if not isinstance(args[2], Number):
                        raise ValueError(
                            f"Lag argument to tf() must be a number, "
                            f"got: {ast_to_string(args[2])}"
                        )
                    lag = int(args[2].value)
                calls.append(TFCall(tf, inner_expr, lag,
                                    f"{tf}:{ast_to_string(inner_expr)}"))
            case BinOp(_, left, right) | Compare(_, left, right):
                _visit(left); _visit(right)
            case UnaryOp(_, operand):
                _visit(operand)
            case FuncCall(_, args) | CrossAgg(_, args):
                for a in args:
                    _visit(a)
            case String() | Number() | Variable():
                pass
    _visit(expr_ast)
    return calls


# ---------------------------------------------------------------------------
# 2. Validate TF calls
# ---------------------------------------------------------------------------

def validate_tf_calls(calls: list[TFCall], base_tf: str,
                      base_tf_minutes: int) -> list[TFCall]:
    """Validate calls. Same-TF calls are kept (aggregation is identity, lag still applies)."""
    valid = []
    for call in calls:
        for node in walk(call.inner_expr):
            if isinstance(node, FuncCall) and node.name in _TF_NAMES:
                raise ValueError(
                    f"Nested TF calls not allowed: {node.name}() inside "
                    f"{call.timeframe} expression"
                )
            if isinstance(node, Variable) and node.name in _POSITION_CONTEXT_VARS:
                raise ValueError(
                    f"Position-context variable '{node.name}' not allowed "
                    f"in TF expressions"
                )
        tf_min = _TF_MINUTES.get(call.timeframe)
        if tf_min is None:
            raise ValueError(f"Unknown timeframe: {call.timeframe}")
        if tf_min < base_tf_minutes:
            raise ValueError(
                f"TF {call.timeframe} ({tf_min}m) is lower than base "
                f"{base_tf} ({base_tf_minutes}m)"
            )
        if tf_min % base_tf_minutes != 0:
            raise ValueError(
                f"TF {call.timeframe} ({tf_min}m) is not an integer multiple "
                f"of base {base_tf} ({base_tf_minutes}m)"
            )
        if call.timeframe == base_tf:
            logger.debug("TF %s same as base %s — kept (lag still applied)",
                         call.canonical_key, base_tf)
        valid.append(call)
    return valid


# ---------------------------------------------------------------------------
# 3. Extract from all strategies
# ---------------------------------------------------------------------------

def extract_all_tf_calls(strategies, base_tf: str,
                         base_tf_minutes: int) -> TFCallsInfo:
    """Extract, validate, and group TF calls from all strategy expressions."""
    info = TFCallsInfo()
    for strat in strategies:
        for fld in _EXPR_FIELDS:
            expr_str = getattr(strat, fld, None)
            if not expr_str or not isinstance(expr_str, str):
                continue
            try:
                ast = parse_expression(expr_str)
            except Exception:
                continue
            raw = extract_tf_calls(ast)
            validated = validate_tf_calls(raw, base_tf, base_tf_minutes)
            for call in validated:
                by_key = info.eval_groups.setdefault(call.timeframe, {})
                if call.canonical_key not in by_key:
                    by_key[call.canonical_key] = TFCallGroup(
                        call.timeframe, call.inner_expr, call.canonical_key
                    )
                by_key[call.canonical_key].lags.add(call.lag)
    return info


# ---------------------------------------------------------------------------
# 4. Aggregate OHLCV to higher timeframe
# ---------------------------------------------------------------------------

def aggregate_to_timeframe(base_df: pd.DataFrame, target_tf_minutes: int,
                           session_ids: np.ndarray,
                           base_tf_minutes: int) -> pd.DataFrame:
    """Aggregate intraday OHLCV to a higher timeframe.

    Returns MultiIndex (date, symbol) DataFrame with O,H,L,C,V columns,
    sorted by (date, symbol) — row order matches build_period_map indices.
    Weekly bars are dated by the week's last base row across all symbols:
    RealTest dates a non-daily bar by its closing date, and one shared date
    keeps every symbol on the same period row.

    Bound ``StoreValue`` columns (``attrs["dataset_columns"]``) come along by
    ``data_sources.datasets.period_values``: the value at the symbol's last
    bar with a close in the period, or the sum over its bars for an event
    column (``event_columns``, from the binding in ``attrs["datasets"]``).
    """
    from .data_sources.datasets import event_columns, period_values

    bars_per_period = target_tf_minutes // base_tf_minutes
    bound = [column for column in base_df.attrs.get("dataset_columns") or () if column in base_df.columns]
    events = event_columns(base_df) if bound else frozenset()
    bound += [column for column in ("is_in_universe",) if column in base_df.columns]
    df = base_df[["O", "H", "L", "C", "V", *bound]].copy().reset_index()
    df.loc[df[["O", "H", "L", "C"]].isna().all(axis=1), "V"] = np.nan  # a padding row's volume is no bar's
    unique_dates = np.sort(df["date"].unique())
    date_to_sid = dict(zip(unique_dates, session_ids))
    df["_sid"] = df["date"].map(date_to_sid)
    if target_tf_minutes >= 10080:
        iso = pd.DatetimeIndex(df["date"]).isocalendar()
        df["_grp"] = iso["year"].values * 100 + iso["week"].values
        grp_cols = ["_grp", "symbol"]
    elif target_tf_minutes >= 1440:
        logger.warning(
            "Aggregating intraday to daily; auction prices may differ "
            "from actual daily data"
        )
        grp_cols = ["_sid", "symbol"]
    else:
        df["_bar"] = df.groupby(["_sid", "symbol"]).cumcount()
        df["_sub"] = df["_bar"] // bars_per_period
        grp_cols = ["_sid", "_sub", "symbol"]
    grouped = df.groupby(grp_cols, sort=True)
    agg = grouped.agg(
        date=("date", "first"), O=("O", "first"), H=("H", "max"),
        L=("L", "min"), C=("C", "last"), V=("V", "sum"),
    ).reset_index()
    if bound:
        # each period's rows in time order (the base frame's order); C's "last" skips a missing close, so the
        # period's last real bar is its last row with a close (pandas "last" would skip a missing value too)
        group = grouped.ngroup().to_numpy()
        real = np.isfinite(df["C"].to_numpy(dtype=np.float64))
        for column in bound:
            agg[column] = period_values(df[column].to_numpy(dtype=np.float64), real, group, len(agg),
                                        event=column.lower() in events)
    if target_tf_minutes >= 10080:
        agg["date"] = agg["_grp"].map(df.groupby("_grp")["date"].max())
    out = agg[["date", "symbol", "O", "H", "L", "C", "V", *bound]].copy()
    return out.sort_values(["date", "symbol"]).set_index(["date", "symbol"])


def closing_day_calendar(closing_dates, next_first_dates) -> dict[str, np.ndarray]:
    """Bar context for periods dated by their closing day.

    A completed period is read (lag >= 1) from the next period's first bar, so
    its end-of-day/week/month/quarter/year flags compare its closing day with
    the next period's first day, never with that period's future closing day.
    ``next_first_dates[i]`` is period i's first day.
    """
    from .bar_context import build_bar_context_vectors
    calendar = build_bar_context_vectors(closing_dates)
    close = pd.DatetimeIndex(closing_dates)
    first = pd.DatetimeIndex(next_first_dates)
    if len(close) != len(first):
        raise ValueError("closing and first period dates must align")
    if len(close) > 1:
        a, b = close[:-1], first[1:]
        iso_a, iso_b = a.isocalendar(), b.isocalendar()
        flags = {
            "EndOfDay": a.normalize() != b.normalize(),
            "EndOfWeek": (iso_a["week"].to_numpy() != iso_b["week"].to_numpy())
            | (iso_a["year"].to_numpy() != iso_b["year"].to_numpy()),
            "EndOfMonth": a.month != b.month,
            "EndOfQuarter": (a.month - 1) // 3 != (b.month - 1) // 3,
            "EndOfYear": a.year != b.year,
        }
        for name, flag in flags.items():
            calendar[name] = calendar[name].copy()
            calendar[name][:-1] = np.asarray(flag, dtype=np.float32)
    return calendar


# ---------------------------------------------------------------------------
# 5. Build period map (base bar → HTF period index)
# ---------------------------------------------------------------------------

def build_period_map(base_dates: np.ndarray, target_tf: str,
                     target_tf_minutes: int, session_ids: np.ndarray,
                     base_tf_minutes: int,
                     htf_date_to_row: dict[int, int] | None = None,
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Map each base bar to its higher-TF period index.

    Returns (period_indices, period_starts) both int32 shape (D_base,).
    period_starts[r] = first base bar in the same period as bar r.
    """
    D = len(base_dates)
    if D == 0:
        e = np.zeros(0, dtype=np.int32)
        return e, e.copy()
    if target_tf_minutes >= 10080:
        dt = pd.DatetimeIndex(base_dates)
        iso = dt.isocalendar()
        wk_keys = list(zip(iso["year"], iso["week"]))
        if htf_date_to_row is not None:
            htf_dates = pd.to_datetime([str(d) for d in htf_date_to_row], format="%Y%m%d")
            htf_iso = htf_dates.isocalendar()
            wk_map = dict(zip(
                zip(htf_iso["year"], htf_iso["week"]), htf_date_to_row.values(),
            ))
        else:
            unique_wks = sorted(set(wk_keys))
            wk_map = {w: i for i, w in enumerate(unique_wks)}
        pi = np.array([wk_map.get(w, -1) for w in wk_keys], dtype=np.int32)
    elif target_tf_minutes >= 1440:
        if htf_date_to_row is not None:
            pi = np.array(
                [htf_date_to_row.get(int(s), -1) for s in session_ids],
                dtype=np.int32,
            )
        else:
            u_sids = np.unique(session_ids)
            sid_idx = {int(s): i for i, s in enumerate(u_sids)}
            pi = np.array([sid_idx[int(s)] for s in session_ids], dtype=np.int32)
    else:
        bpp = target_tf_minutes // base_tf_minutes
        bar_in_sess = np.zeros(D, dtype=np.int32)
        cnt, prev = 0, session_ids[0]
        for r in range(D):
            if session_ids[r] != prev:
                cnt = 0; prev = session_ids[r]
            bar_in_sess[r] = cnt; cnt += 1
        sub = bar_in_sess // bpp
        seen_order: list[int] = []
        max_sub: dict[int, int] = {}
        for r in range(D):
            sid = int(session_ids[r])
            if sid not in max_sub:
                seen_order.append(sid); max_sub[sid] = 0
            max_sub[sid] = max(max_sub[sid], int(sub[r]))
        offset: dict[int, int] = {}
        cum = 0
        for sid in seen_order:
            offset[sid] = cum; cum += max_sub[sid] + 1
        pi = np.array(
            [offset[int(session_ids[r])] + int(sub[r]) for r in range(D)],
            dtype=np.int32,
        )
    # period_starts: first base bar in each period
    ps = np.zeros(D, dtype=np.int32)
    first: dict[int, int] = {}
    for r in range(D):
        p = int(pi[r])
        if p not in first:
            first[p] = r
        ps[r] = first[p]
    return pi, ps


# ---------------------------------------------------------------------------
# 6. Evaluate expressions on HTF data
# ---------------------------------------------------------------------------


def _session_function_nodes(node: Expr) -> list[FuncCall]:
    return [
        item for item in walk(node)
        if isinstance(item, FuncCall) and str(item.name).lower() in _SESSION_FUNCTION_NAMES
    ]


def _positive_session_lookback(node: Expr, *, function_name: str) -> int:
    if not isinstance(node, Number):
        raise ValueError(f"{function_name}() lookback must be a positive integer constant")
    value = node.value
    if isinstance(value, bool):
        raise ValueError(f"{function_name}() lookback must be a positive integer constant")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{function_name}() lookback must be a positive integer constant"
        ) from exc
    if not np.isfinite(number) or number < 1 or number != int(number):
        raise ValueError(f"{function_name}() lookback must be a positive integer constant")
    return int(number)


def _session_grid(
    calendar: dict[str, np.ndarray],
    row_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    session_values = calendar.get("SessionId")
    elapsed_values = calendar.get("SessionMin")
    if session_values is None or elapsed_values is None:
        raise ValueError(
            "session-relative functions require SessionId and SessionMin bar context"
        )
    session_ids = np.asarray(session_values)
    elapsed_minutes = np.asarray(elapsed_values)
    if session_ids.ndim != 1 or elapsed_minutes.ndim != 1:
        raise ValueError("SessionId and SessionMin bar context must be one-dimensional")
    if len(session_ids) != row_count or len(elapsed_minutes) != row_count:
        raise ValueError(
            "SessionId and SessionMin bar context must match the evaluated timeframe"
        )
    return session_ids, elapsed_minutes


def _evaluate_session_operand(
    expr: Expr,
    arrays: dict[str, np.ndarray],
    *,
    dtype: np.dtype,
    symbols: list[str],
    rank_mode: str,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
) -> np.ndarray:
    """Evaluate one session-function operand once over the prepared context."""
    first = next(iter(arrays.values()), None)
    if first is None:
        raise ValueError("session-function preparation requires a non-empty data context")
    row_count, symbol_count = np.asarray(first).shape
    result = np.full((row_count, symbol_count), np.nan, dtype=dtype)
    from .expr_eval import eval_row
    from .engine.library import _make_row_context

    for row in range(row_count):
        context = _make_row_context(
            {key: value[row] for key, value in arrays.items()},
            bar=row,
            all_data=arrays,
            dtype=dtype, symbols=symbols, rank_mode=rank_mode,
            use_available_bars=use_available_bars,
            roc_use_available_bars=roc_use_available_bars,
        )
        result[row] = np.asarray(eval_row(expr, context), dtype=dtype)
    return result


def _most_recent(values: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=dtype)
    prior = np.full(values.shape[1], np.nan, dtype=dtype)
    for row in range(values.shape[0]):
        current = np.asarray(values[row], dtype=dtype)
        finite = np.isfinite(current)
        prior[finite] = current[finite]
        result[row] = prior
    return result


def _prepare_session_functions(
    node: Expr,
    arrays: dict[str, np.ndarray],
    *,
    session_ids: np.ndarray,
    elapsed_minutes: np.ndarray,
    dtype: np.dtype,
    prepared: dict[str, str],
    symbols: list[str],
    rank_mode: str,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
) -> Expr:
    """Replace session-relative calls with matrices prepared for this context."""
    from .engine.session_functions import relative_volume, same_bar

    def rewrite(current: Expr) -> Expr:
        match current:
            case FuncCall(name, args):
                function_name = str(name).lower()
                if function_name not in _SESSION_FUNCTION_NAMES:
                    return FuncCall(
                        name,
                        tuple(rewrite(argument) for argument in args),
                    )

                canonical = ast_to_string(current)
                prepared_name = prepared.get(canonical)
                if prepared_name is not None:
                    return Variable(prepared_name)

                if function_name == "relvol":
                    if len(args) != 1:
                        raise ValueError("RelVol() requires exactly one lookback argument")
                    lookback = _positive_session_lookback(
                        args[0], function_name="RelVol"
                    )
                    if "V" not in arrays:
                        raise ValueError("RelVol() requires volume data")
                    values = relative_volume(
                        arrays["V"], session_ids, elapsed_minutes, lookback
                    )
                elif function_name == "mostrecent":
                    if len(args) != 1:
                        raise ValueError("MostRecent() requires exactly one expression argument")
                    operand = rewrite(args[0])
                    values = _most_recent(
                        _evaluate_session_operand(operand, arrays, dtype=dtype, symbols=symbols, rank_mode=rank_mode,
                                                  use_available_bars=use_available_bars,
                                                  roc_use_available_bars=roc_use_available_bars),
                        dtype=dtype,
                    )
                else:
                    if len(args) != 2:
                        raise ValueError(
                            f"{name}() requires an expression and one lookback argument"
                        )
                    lookback = _positive_session_lookback(
                        args[1], function_name=str(name)
                    )
                    operand = rewrite(args[0])
                    values = same_bar(
                        _evaluate_session_operand(operand, arrays, dtype=dtype, symbols=symbols, rank_mode=rank_mode,
                                                  use_available_bars=use_available_bars,
                                                  roc_use_available_bars=roc_use_available_bars),
                        session_ids,
                        elapsed_minutes,
                        lookback,
                        _SESSION_FUNCTION_AGGREGATIONS[function_name],
                    )

                digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
                prepared_name = f"__session_function_{digest}"
                while prepared_name in arrays and prepared_name not in prepared.values():
                    prepared_name = f"{prepared_name}_x"
                arrays[prepared_name] = np.asarray(values, dtype=dtype).copy()
                prepared[canonical] = prepared_name
                return Variable(prepared_name)

            case BinOp(op, left, right):
                return BinOp(op, rewrite(left), rewrite(right))
            case Compare(op, left, right):
                return Compare(op, rewrite(left), rewrite(right))
            case Offset(inner, offset):
                return Offset(rewrite(inner), rewrite(offset))
            case UnaryOp(op, operand):
                return UnaryOp(op, rewrite(operand))
            case CrossAgg(function, args):
                return CrossAgg(function, tuple(rewrite(argument) for argument in args))
            case String() | Number() | Variable():
                return current
        raise TypeError(f"Unknown AST node: {type(current)}")

    return rewrite(node)

def resolve_realtest_static_symbols(node: Expr, symbols: list[str]) -> Expr:
    """Resolve literal numeric RTS Extern selectors once the full panel is known."""
    native_symbols = sorted({str(symbol).upper(): str(symbol) for symbol in symbols}.items())

    def rewrite(current):
        if isinstance(current, FuncCall):
            args = tuple(rewrite(arg) for arg in current.args)
            if current.name.lower() == "extern" and len(args) == 2 and isinstance(args[0], Variable) and args[0].name.startswith("__rts_symref_"):
                selector = args[0]
                if selector.name.startswith("__rts_symref_num_"):
                    number = int(selector.name[len("__rts_symref_num_"):].replace("neg_", "-"))
                    if not 1 <= number <= len(native_symbols):
                        return selector
                    symbol = native_symbols[number - 1][1]
                else:
                    name = bytes.fromhex(selector.name[len("__rts_symref_"):]).decode().upper()
                    symbol = dict(native_symbols).get(name)
                    if symbol is None:
                        return selector
                return FuncCall(current.name, (String(symbol), args[1]))
            return FuncCall(current.name, args)
        if isinstance(current, (BinOp, Compare)):
            return type(current)(current.op, rewrite(current.left), rewrite(current.right))
        if isinstance(current, UnaryOp):
            return UnaryOp(current.op, rewrite(current.operand))
        if isinstance(current, Offset):
            return Offset(rewrite(current.expr), rewrite(current.n))
        if isinstance(current, CrossAgg):
            return CrossAgg(current.func, tuple(rewrite(arg) for arg in current.args))
        return current
    return rewrite(node)


def _bind_available_bar_aliases(arrays: dict[str, np.ndarray], expressions: dict[str, Expr],
                                data_names: Iterable[str], cache, np_dtype, options: dict) -> None:
    """Bind the normalized MIN(BarNum,N) names this clock reads.

    ``X_avail`` is indicator X over the symbol's available bars, as native RealTest reads that count, whatever the
    run's UseAvailableBars says for a plain count. With that setting on it is the clock's own X; with it off it is
    built here with available bars. The Rust lowering mirrors this. Only a computed indicator has an available-bar
    alias: a data column or other input of that name has no window to shorten (L2), so X_avail stays unknown.
    """
    from .expr_ast import Variable, walk
    from .engine.indicator_registry import indicator_name_to_request
    from .engine.library import merge_indicator_requests
    inputs = {str(name).lower() for name in data_names}
    wanted = {node.name for expression in expressions.values() for node in walk(expression)
              if isinstance(node, Variable) and node.name.lower().endswith("_avail")
              and node.name[:-6].lower() not in inputs and indicator_name_to_request(node.name[:-6]) is not None}
    if not wanted:
        return
    source = arrays
    gappy_ma = own_rows_of(cache.C) is not None and any(name.lower().startswith("ma_") for name in wanted)
    if not options.get("use_available_bars", True) or gappy_ma:
        requests: dict = {}
        for name in sorted(wanted):
            requests = merge_indicator_requests(requests, indicator_name_to_request(name[:-6]))
        source = _clock_indicator_matrices(cache, requests, np_dtype,
                                           {**options, "use_available_bars": True, "own_bar_ma": True})
    names = {str(name).lower(): name for name in source}
    for name in wanted:
        base = names.get(name[:-6].lower())
        if base is not None:
            arrays.setdefault(name, source[base])


def _clock_indicator_matrices(cache, requests: dict, np_dtype, options: dict) -> dict[str, np.ndarray]:
    """The indicator matrices TF expressions read: the base path's builder (compute_indicators)
    with the run's indicator options ``options`` (its keyword arguments).

    Families in ``FLOAT64_FAMILIES`` are built in the evaluator's dtype; the others are float32
    only and are cast to it.
    """
    from .engine.indicators import build_in_column_blocks, compute_indicators, indicator_footprint
    from .indicators_v2 import FLOAT64_FAMILIES

    wide = {key: value for key, value in requests.items() if value and key in FLOAT64_FAMILIES}
    narrow = {key: value for key, value in requests.items() if value and key not in FLOAT64_FAMILIES}
    built: dict[str, np.ndarray] = {}
    if wide:
        built.update(build_in_column_blocks(
            cache, partial(compute_indicators, requests=wide, dtype=np_dtype, **options),
            matrices=indicator_footprint(wide, itemsize=np.dtype(np_dtype).itemsize),
        ))
    if narrow:
        cast: dict[int, np.ndarray] = {}  # aliases keep sharing one array
        for name, value in build_in_column_blocks(
            cache, partial(compute_indicators, requests=narrow, **options),
            matrices=indicator_footprint(narrow, itemsize=4),
        ).items():
            if value.dtype == np.float32 and np.dtype(np_dtype) != np.float32:
                value = cast.setdefault(id(value), value.astype(np_dtype))
            built[name] = value
    return built


def bind_realtest_list_constants(bindings, symbols, rows, *, dtype, ordered_include_lists=None):
    """Bind requested list values through the canonical ordered-list accessors."""
    requests = bindings.get("lists") or []
    if not requests:
        return {}
    from .realtest_source_models import RealTestSourceModel
    from .engine.strategy_clock import ClockRows

    payload = bindings.get("ordered_include_lists", []) if ordered_include_lists is None else ordered_include_lists
    # Native CSV imports without IncludeList still create implicit list 1.
    if not payload:
        payload = [{"symbols": symbols}]
    model = RealTestSourceModel.from_dict({"ordered_include_lists": payload})
    row_index = np.zeros(rows, dtype=np.intp)
    result = {}
    for request in requests:
        values = [model.is_in_list(symbol, request["reference"]) if "reference" in request
                  else model.first_list_number(symbol) for symbol in symbols]
        result[request["column"]] = ClockRows(np.asarray([values], dtype=dtype), row_index)
    return result


def _names_apart_from_symbol(expression: Expr) -> set[str]:
    """The names used outside every comparison and call that reads ``Symbol``.

    A symbol's name is a value only beside it (``Symbol == AAA``, ``InSet(Symbol, AAA, BBB)``). Anywhere else, beside a
    script's ``__rts_symbol`` too, it is an unknown name and stays one: its column number there traded another symbol."""
    def is_symbol(node):
        return isinstance(node, Variable) and node.name.lower() == "symbol"

    nodes, names, at = list(walk(expression)), set(), 0
    while at < len(nodes):  # walk() lists a node just before all that is in it
        node = nodes[at]
        beside = (any(map(is_symbol, walk(node))) if isinstance(node, Compare)
                  else isinstance(node, FuncCall) and any(map(is_symbol, node.args)))
        if isinstance(node, Variable):
            names.add(node.name.lower())
        at += sum(1 for _ in walk(node)) if beside else 1
    return names


def _bind_symbol_aliases(
    arrays: dict[str, np.ndarray], symbols: list[str], expressions: dict[str, Expr],
    *, dtype: np.dtype, known_symbols: list[str] | None = None,
) -> None:
    """Expose only referenced symbol filters without allocating symbol panels."""
    from .expr_ast import Variable, walk

    referenced = {
        node.name.lower()
        for expression in expressions.values()
        for node in walk(expression)
        if isinstance(node, Variable)
    }
    from .engine.strategy_clock import ClockRows

    sample = next((value for value in arrays.values() if isinstance(value, (np.ndarray, ClockRows)) and len(value.shape) == 2), None)
    if sample is None:
        return
    rows, columns = sample.shape
    native_names = {name for name in referenced if name == "__rts_symbol" or name.startswith(("__rts_symref_", "__rts_symbol_expr_", "__rts_symbol_literal_", "__rts_symtext_"))}
    native_symbols = sorted({str(symbol).upper() for symbol in (known_symbols if known_symbols is not None else symbols)}) if native_names else []
    native_lookup = {symbol: index + 1 for index, symbol in enumerate(native_symbols)}
    row_index = np.zeros(rows, dtype=np.intp) if native_names else None
    for name in native_names:
        if name == "__rts_symbol":
            values = [native_lookup[str(symbol).upper()] for symbol in symbols]
        elif name.startswith("__rts_symbol_literal_"):
            symbol = bytes.fromhex(name[len("__rts_symbol_literal_"):]).decode()
            if symbol.upper() not in native_lookup:
                raise ValueError(f"RealTest unrecognized symbol literal {symbol!r}")
            values = [native_lookup[symbol.upper()]] * columns
        elif name.startswith("__rts_symtext_"):
            # Symbol = "TEXT" (normalize.py): the named symbol's code, 0 (never a symbol's) when it names none
            symbol = bytes.fromhex(name[len("__rts_symtext_"):]).decode()
            values = [native_lookup.get(symbol.upper(), 0)] * columns
        elif name.startswith("__rts_symref_num_"):
            raw = name[len("__rts_symref_num_"):].replace("neg_", "-")
            number = int(raw)
            values = [number if 1 <= number <= len(native_symbols) else np.nan] * columns
        elif name.startswith("__rts_symref_"):
            symbol = bytes.fromhex(name[len("__rts_symref_"):]).decode()
            values = [native_lookup.get(symbol.upper(), np.nan)] * columns
        elif name.startswith("__rts_symbol_expr_"):
            values = [rts_symbol_expression_value(name, symbol) for symbol in symbols]
        else:
            continue
        arrays[name] = ClockRows(np.asarray([values], dtype=dtype), row_index)

    unavailable = {name for name in native_names if name in arrays
                   and np.isnan(arrays[name].values).any()}

    def check_unavailable_boolean(node):
        if isinstance(node, Variable):
            return node.name.lower() in unavailable
        if isinstance(node, (Number, String)):
            return False
        if isinstance(node, Offset):
            return check_unavailable_boolean(node.expr) or check_unavailable_boolean(node.n)
        if isinstance(node, UnaryOp):
            missing = check_unavailable_boolean(node.operand)
            if node.op == "~" and missing:
                raise ValueError("RealTest unavailable SymRef Boolean expressions are unsupported; use IsNaN explicitly")
            return missing
        if isinstance(node, (BinOp, Compare)):
            missing = check_unavailable_boolean(node.left) | check_unavailable_boolean(node.right)
            if missing and (isinstance(node, Compare) or node.op in {"&", "|"}):
                raise ValueError("RealTest unavailable SymRef comparisons/Boolean expressions are unsupported; use IsNaN explicitly")
            return missing
        if isinstance(node, (FuncCall, CrossAgg)):
            missing = [check_unavailable_boolean(arg) for arg in node.args]
            if isinstance(node, FuncCall) and node.name.lower() == "isnan":
                return False
            if isinstance(node, FuncCall) and node.name.lower() == "nonan":
                return any(missing[1:])
            if isinstance(node, FuncCall) and node.name.lower() == "if" and missing and missing[0]:
                raise ValueError("RealTest unavailable SymRef conditional expressions are unsupported; use IsNaN explicitly")
            return any(missing)
        return False

    if unavailable:
        for expression in expressions.values():
            check_unavailable_boolean(expression)

    symbol_lookup = {str(symbol).lower(): index for index, symbol in enumerate(symbols)}
    # a Library item that is only a name (``t: SPY``) is judged where a formula reads it
    items = {str(key).lower(): expression.name.lower() for key, expression in expressions.items()
             if isinstance(expression, Variable) and str(key).lower() in referenced}
    apart = {name for key, expression in expressions.items() if str(key).lower() not in items
             for name in _names_apart_from_symbol(expression)}
    for _ in items:  # an item may name an item
        apart |= {name for key, name in items.items() if key in apart}
    aliases = {  # as written, SPY or $SPY: the symbol
        prefix + str(symbol): str(symbol).lower()
        for symbol in (known_symbols if known_symbols is not None else symbols) for prefix in ("", "$")
        if prefix + str(symbol).lower() in referenced - apart
    }
    needs_index = "symbol" in referenced
    if not needs_index and not aliases:
        return
    sample = next((value for value in arrays.values() if isinstance(value, np.ndarray)), None)
    if sample is None or sample.ndim != 2:
        return
    rows, columns = sample.shape
    occupied = {str(name).lower() for name in arrays}
    if needs_index:
        indices = np.arange(columns, dtype=dtype)
        arrays["symbol"] = np.broadcast_to(indices, (rows, columns))
        occupied.add("symbol")
    for alias, symbol in aliases.items():
        if alias.lower() in occupied:
            continue
        symbol_index = symbol_lookup.get(symbol, -1)
        arrays[alias] = np.broadcast_to(np.asarray(symbol_index, dtype=dtype), (rows, columns))
        occupied.add(alias.lower())


@dataclass(frozen=True)
class _Failed:
    error: Exception


def _expression_matrices(expr: Expr) -> int:
    """Estimated full matrices one evaluation holds: the result, one per nesting level
    (a node keeps its left operand while the right one is evaluated) and one per
    Offset series the row evaluator caches."""
    def depth(node: Expr) -> int:
        match node:
            case BinOp(_, left, right) | Compare(_, left, right):
                return 1 + max(depth(left), depth(right))
            case UnaryOp(_, operand):
                return 1 + depth(operand)
            case Offset(inner, _):
                return 1 + depth(inner)
            case FuncCall(_, args) | CrossAgg(_, args):
                return 1 + max((depth(arg) for arg in args), default=0)
        return 0

    return 1 + depth(expr) + sum(1 for node in walk(expr) if isinstance(node, Offset))


def _numeric_offset_expression(expression: Expr, matrices: dict[str, np.ndarray], dtype) -> bool:
    """Numeric fixed offsets have the same values and NaN boundary in both evaluators."""
    if isinstance(expression, Number):
        return True
    if isinstance(expression, Variable):
        if expression.name.lower() in {"true", "false"}:
            return False
        if expression.name.lower() in {"nan", "inf"}:
            return True
        actual = expression.name
        if actual not in matrices:
            actual = {name.lower(): name for name in matrices}.get(actual.lower())
        value = matrices.get(actual)
        return (value is not None and value.dtype == np.dtype(dtype)
                and value.dtype.kind == "f")
    if isinstance(expression, Offset):
        return (isinstance(expression.n, Number) and np.isfinite(expression.n.value)
                and expression.n.value >= 0 and expression.n.value == int(expression.n.value)
                # get_offset looks up a bare Variable in all_data, not special constants.
                and not (isinstance(expression.expr, Variable)
                         and expression.expr.name.lower() in {"nan", "inf", "true", "false"})
                and _numeric_offset_expression(expression.expr, matrices, dtype))
    if isinstance(expression, BinOp):
        return (expression.op in {"+", "-", "*", "/", "%"}
                and _numeric_offset_expression(expression.left, matrices, dtype)
                and _numeric_offset_expression(expression.right, matrices, dtype))
    if isinstance(expression, UnaryOp):
        return expression.op in {"+", "-"} and _numeric_offset_expression(
            expression.operand, matrices, dtype)
    return False


def _matrix_offset_expression(expression: Expr, matrices: dict[str, np.ndarray], dtype) -> bool:
    """Numeric shifts, and predicates over them, whose stored TF values match the row evaluator.

    Predicates can be bool on complete rows but float64 across a matrix with NaN.
    Comparisons and logic preserve their 0/1/NaN values; arithmetic and shifts of
    those intermediates can change rounding or missing-history behavior, so they stay on rows.
    """
    if isinstance(expression, Variable) and expression.name.lower() in {"true", "false"}:
        return True
    if (isinstance(expression, Compare) and expression.op in {">", "<", ">=", "<=", "==", "!="}
            or isinstance(expression, BinOp) and expression.op in {"&", "|"}):
        return (_matrix_offset_expression(expression.left, matrices, dtype)
                and _matrix_offset_expression(expression.right, matrices, dtype))
    if isinstance(expression, UnaryOp) and expression.op == "~":
        return _matrix_offset_expression(expression.operand, matrices, dtype)
    # Numeric trees keep the whole-matrix path they had before predicates were added.
    return _numeric_offset_expression(expression, matrices, dtype)


# Rows recomputed before an incremental expression's stored prefix ends; they must equal the stored ones.
_TAIL_OVERLAP_ROWS = 2


def _offset_lookback(expr: Expr) -> int:
    """Rows of history a causal expression reads before its row: nested constant Offsets add up."""
    depth = 0
    for node in walk(expr):
        if isinstance(node, Offset) and isinstance(node.n, Number):
            depth = max(depth, int(node.n.value) + _offset_lookback(node.expr))
    return depth


def _own_bar_percentrank_source(expr: Expr, matrices) -> str | None:
    """The matrix name of ``PercentRank(matrix, n)`` with a literal window, else None."""
    if not (isinstance(expr, FuncCall) and str(expr.name).lower() == "percentrank" and len(expr.args) == 2):
        return None
    source, window = expr.args
    if not (isinstance(source, Variable) and source.name in matrices
            and isinstance(window, Number) and window.value >= 2 and window.value == int(window.value)):
        return None
    return source.name


def _own_bar_start(values: np.ndarray, bars: int) -> int:
    """First row from which every column still has its last ``bars`` non-missing values."""
    rows = values.shape[0]
    if rows == 0:
        return 0
    present = ~np.isnan(values)
    counts = present[::-1].cumsum(axis=0)  # present values from each row (counted back) to the end
    reached = counts[-1] >= bars
    # A column with ``bars`` values needs rows from where it reaches them; a shorter one needs all of
    # its values (from its first present row); a column with none needs nothing.
    starts = np.where(reached, rows - 1 - (counts >= bars).argmax(axis=0), present.argmax(axis=0))
    starts = np.where(present.any(axis=0), starts, rows)
    return int(starts.min())


def _extend_rows(previous: np.ndarray, start: int, rows: int) -> np.ndarray:
    """A ``rows``-row output whose first ``start`` rows are ``previous``'s, ready for the new rows.

    ``previous`` is the stored output. When it is the leading rows of a buffer with spare rows and only
    rows after it change, the new rows go into that buffer, so a step allocates nothing: rows already
    published are never written. Otherwise a buffer with spare rows for later steps is allocated."""
    base = previous.base
    if (isinstance(base, np.ndarray) and base.flags.writeable and base.ndim == 2
            and base.dtype == previous.dtype and base.shape[1:] == previous.shape[1:]
            and base.shape[0] >= rows and start == previous.shape[0]
            and np.shares_memory(base[:1], previous[:1])
            and previous.__array_interface__["data"][0] == base.__array_interface__["data"][0]):
        return base[:rows]
    buffer = np.empty((rows + max(256, rows // 8),) + previous.shape[1:], dtype=previous.dtype)
    buffer[:start] = previous[:start]
    return buffer[:rows]


def _same_values(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape:
        return False
    if np.issubdtype(left.dtype, np.floating):
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def evaluate_tf_expressions(tf_df: pd.DataFrame, expressions: dict[str, Expr],
                            base_symbols: list[str],
                            dtype: str = "float32",
                            extra_matrices: dict[str, np.ndarray] | None = None,
                            *,
                            prebuilt_cache=None,
                            bar_context: dict[str, np.ndarray] | None = None,
                            strict: bool = False,
                            rank_mode: str = "default",
                            base_indicator_options: dict | None = None,
                            use_available_bars: bool = False,
                            storage_dtypes: dict[str, Any] | None = None,
                            _session_cache_scope: str | None = None,
                            incremental: bool = False,
                            _bar_num_cache: dict | None = None,
                            ) -> dict[str, np.ndarray]:
    """Evaluate inner TF expressions on aggregated HTF data.

    ``base_indicator_options`` (compute_indicators keyword arguments) makes
    every indicator the base path builds come from compute_indicators, so a
    strategy clock matches the same strategy on pre-aggregated bars.

    ``incremental`` (engine option ``incremental_preparation``, inside a step session) extends
    every proven-causal expression from the session's stored rows: the expression runs on the new
    rows plus its Offset look-back and two overlap rows that must equal the stored ones; anything
    else, or a mismatch, evaluates the whole history as without it.

    ``storage_dtypes`` is the clock compiler's per-expression storage proof;
    it changes completed output storage only. Computation and extra inputs
    still use ``dtype``. Omitted entries keep that dtype.

    Returns {canonical_key: (D_htf, N) ndarray}.
    """
    from .shared_cache import SharedDataCache
    from .expr_analysis import collect_indicator_requests
    from .expr_eval import AssertFailure, RowContext, eval_row
    from .bar_context import build_bar_context_vectors
    from .engine.setup_scheduler import SetupTask, current_scheduler, matrix_bytes, run_tasks
    np_dtype = np.float32 if dtype == "float32" else np.float64
    roc_use_available_bars = bool((base_indicator_options or {}).get("roc_use_available_bars", False))
    output_dtypes = {key: (storage_dtypes or {}).get(key, np_dtype) for key in expressions}
    cache = prebuilt_cache if prebuilt_cache is not None else SharedDataCache.from_df(tf_df, dtype=dtype)
    indicator_cache = cache  # what the clock's indicators are built from, before extra_matrices joins it
    data_columns = dict(cache.extra_matrices or {})  # the data's own columns, before any indicator
    D, N = cache.C.shape
    # Pre-compute indicators needed by inner expressions
    other = {f: None for f in _EXPR_FIELDS if f != "entry_setup"}
    proxies = [SimpleNamespace(entry_setup=ast_to_string(e), **other)
               for e in expressions.values()]
    try:
        req = collect_indicator_requests(proxies)
        if _request_spec_has_content(req):
            options = dict(base_indicator_options or {})
            if base_indicator_options is not None and incremental and _session_cache_scope is not None:
                from .engine.session import preparation_cache
                persistent = preparation_cache()
                if persistent is not None:
                    from .engine import incremental_indicators
                    from .indicators_v2 import FLOAT64_FAMILIES
                    extended = {key: value for key, value in req.items()
                                if value and key in FLOAT64_FAMILIES and key in incremental_indicators.FAMILIES}
                    if extended:
                        cache = cache.with_extra(incremental_indicators.build(
                            cache, extended, np_dtype, options, persistent, _session_cache_scope))
                        req = {key: value for key, value in req.items() if key not in extended}
            cache = cache.with_extra(_clock_indicator_matrices(cache, req, np_dtype, options))
    except Exception as exc:
        if strict:
            raise ValueError(f"TF indicator preparation failed: {exc}") from exc
        logger.warning("TF indicator build failed: %s", exc)
    if extra_matrices:
        normalized_extra: dict[str, np.ndarray] = {}
        for name, value in extra_matrices.items():
            matrix = np.asarray(value, dtype=np_dtype)
            if matrix.shape != (D, N):
                raise ValueError(
                    f"higher-timeframe extra matrix {name!r} has shape {matrix.shape}, "
                    f"expected {(D, N)}"
                )
            normalized_extra[str(name)] = matrix
        data_columns.update(normalized_extra)
    if data_columns:
        # A computed indicator never replaces a data column or a caller's input of the same name,
        # whatever its case (L2): the evaluator reads an exact name first.
        data_lower = {str(name).lower() for name in data_columns}
        cache = replace(cache, extra_matrices={
            **{name: value for name, value in (cache.extra_matrices or {}).items()
               if str(name).lower() not in data_lower}, **data_columns})
    # 2D arrays for row-by-row evaluation
    a2d: dict[str, np.ndarray] = {
        "O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V,
    }
    if cache.extra_matrices:
        a2d.update(cache.extra_matrices)
    _bind_available_bar_aliases(a2d, expressions, data_columns, indicator_cache, np_dtype,
                                dict(base_indicator_options or {}))
    # RealTest's ``Symbol = $AAA`` syntax is normalized to
    # ``symbol == aaa`` before it reaches the expression evaluator.  The
    # producer-clock evaluator works on a (period, symbol) matrix, so expose
    # the same numeric symbol index and known literal aliases used by the
    # runtime's per-symbol context.  Keep the aliases limited to declared
    # symbols so unrelated misspelled variables still fail in strict mode.
    known_symbols = list(dict.fromkeys([*cache.symbols, *base_symbols]))
    _bind_symbol_aliases(
        a2d, list(cache.symbols), expressions,
        dtype=np.dtype(np_dtype), known_symbols=known_symbols,
    )
    calendar = build_bar_context_vectors(cache.all_dates, include_week=any(
        isinstance(node, Variable) and node.name.lower() == "rtweek"
        for expression in expressions.values() for node in walk(expression)
    )) if bar_context is None else bar_context
    from .bar_context import formula_names, refuse_unplaceable_calendar_reads
    refuse_unplaceable_calendar_reads(calendar, {
        node.name for expression in expressions.values() for node in walk(expression)
        if isinstance(node, Variable)
    })
    for k, v in formula_names(calendar, a2d).items():
        vector = np.asarray(v, dtype=np_dtype)
        if vector.ndim == 1:
            vector = vector[:, None]
        a2d[k] = np.broadcast_to(vector, (D, N))
    # BarNum counts observed bars of this symbol on the producer clock, not
    # rows in the union calendar. Later listings must initialize at one.
    # Each symbol's count is its own column, so column blocks are setup tasks.
    def count_bars(columns: slice) -> np.ndarray:
        present = np.isfinite(cache.C[:, columns])
        return np.where(present, np.cumsum(present, axis=0), np.nan)

    bar_num_key = (id(cache.C), (D, N), id(cache.all_dates), np.dtype(np_dtype), _session_cache_scope)
    cached_bar_num = None if _bar_num_cache is None else _bar_num_cache.get(bar_num_key)
    if cached_bar_num is None:
        blocks = current_scheduler().column_blocks(N)
        if len(blocks) == 1:
            bar_num = count_bars(slice(None)).astype(np_dtype, copy=False)
        else:
            bar_num = np.empty((D, N), dtype=np_dtype)

            def fill(columns: slice) -> None:
                bar_num[:, columns] = count_bars(columns)

            run_tasks([SetupTask(partial(fill, columns), nbytes=matrix_bytes((D, columns.stop - columns.start), np.float64, 3))
                       for columns in blocks])
        if _bar_num_cache is not None:
            # Shared by later evaluations: read-only, so an in-place write fails instead of leaking.
            bar_num.setflags(write=False)
            # Keep the identity-keyed inputs alive until this preparation ends.
            _bar_num_cache[bar_num_key] = (cache.C, cache.all_dates, bar_num)
    else:
        bar_num = cached_bar_num[2]
    a2d["BarNum"] = bar_num
    a2d["bar_num"] = a2d["BarNum"]
    session_function_context = any(
        _session_function_nodes(expression)
        for expression in expressions.values()
    )
    prepared_expressions = expressions
    if session_function_context:
        session_ids, elapsed_minutes = _session_grid(calendar, D)
        prepared: dict[str, str] = {}
        prepared_expressions = {
            key: _prepare_session_functions(
                expression,
                a2d,
                session_ids=session_ids,
                elapsed_minutes=elapsed_minutes,
                dtype=np.dtype(np_dtype),
                prepared=prepared, symbols=list(cache.symbols), rank_mode=rank_mode,
                use_available_bars=use_available_bars,
                roc_use_available_bars=roc_use_available_bars,
            )
            for key, expression in expressions.items()
        }
    from .engine.library import _make_row_context, eval_vectorized_static_ast

    matrix_offsets = {
        key for key, expression in prepared_expressions.items()
        if any(isinstance(node, Offset) for node in walk(expression))
        and _matrix_offset_expression(expression, a2d, np_dtype)
    }
    reuse = None
    causal_keys: set[str] = set()
    retained_without_option: set[str] = set()
    own = own_rows_of(a2d["C"])
    if _session_cache_scope is not None:
        from .engine.session import preparation_cache
        from .engine.window_cache import expression_dependencies
        persistent = preparation_cache()
        if persistent is not None:
            dependencies = {
                key: expression_dependencies(expression, a2d)
                for key, expression in prepared_expressions.items()
                if not _has_derived_percentrank(expression)
                and (incremental or (key not in matrix_offsets
                                     and any(isinstance(node, Offset) for node in walk(expression))))
            }
            retained_without_option = {
                key for key, expression in prepared_expressions.items()
                if key not in matrix_offsets and any(isinstance(node, Offset) for node in walk(expression))
            }
            if incremental:
                for key, expression in prepared_expressions.items():
                    source = _own_bar_percentrank_source(expression, a2d)
                    if source is not None:
                        dependencies[key] = {source}
            causal_keys = {key for key, reads in dependencies.items() if reads}
            if own is not None:  # offsets of a gappy symbol count the bars its closes mark
                dependencies = {key: reads | {"C"} if key in causal_keys else reads
                                for key, reads in dependencies.items()}
            referenced = set().union(*(dependencies[key] for key in causal_keys))
            if causal_keys:
                reuse = persistent.begin(
                    (_session_cache_scope, tuple(
                        (key, ast_to_string(expression))
                        for key, expression in prepared_expressions.items()
                    )),
                    (tuple(cache.symbols), tuple(base_symbols), dtype, strict,
                     rank_mode, base_indicator_options, use_available_bars,
                     tuple((key, np.dtype(value).str) for key, value in output_dtypes.items())),
                    np.asarray(cache.all_dates), {name: a2d[name] for name in referenced},
                    dependencies={key: dependencies[key] for key in causal_keys},
                )

    def previous_output(key):
        return reuse.prefix(key) if reuse is not None and key in causal_keys else (None, 0)

    def tail_evaluate(key: str, expr: Expr) -> np.ndarray | None:
        """The expression from its stored prefix on, or None to evaluate the whole history."""
        previous, start = previous_output(key)
        if previous is None or start <= 0:
            return None
        source = _own_bar_percentrank_source(expr, a2d)
        if source is not None:
            # Each symbol's window counts its own (non-missing) bars: start where every symbol
            # still has its last window - 1 bars plus the overlap rows before the stored end.
            lo = _own_bar_start(a2d[source][:start], int(expr.args[1].value) - 1 + _TAIL_OVERLAP_ROWS)
        else:
            lo = max(0, start - _offset_lookback(expr) - _TAIL_OVERLAP_ROWS)
            if own is not None:  # keep each symbol's look-back in own bars, across its holes
                lo = min(lo, _own_bar_start(a2d["C"][:start], _offset_lookback(expr) + _TAIL_OVERLAP_ROWS))
        sliced = {}
        for name in reuse.reads(key):
            value = a2d.get(name)
            if not (isinstance(value, np.ndarray) and value.ndim == 2 and value.shape == (D, N)):
                reuse.fallback(key, f"input {name!r} is not a (bars, symbols) matrix")
                return None
            sliced[name] = value[lo:]
        try:
            if source is not None:
                from .engine.library import _eval_post_process_expr

                tail = _eval_post_process_expr(
                    expr, sliced, symbols=list(cache.symbols), rank_mode=rank_mode,
                    use_available_bars=use_available_bars, roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=False,
                    rank_input_sources={}, rank_input_classifications={}, dtype=np.dtype(np_dtype),
                )
            else:
                tail = eval_vectorized_static_ast(
                    expr, sliced, symbols=list(cache.symbols), rank_mode=rank_mode,
                    dtype=np_dtype, use_available_bars=use_available_bars,
                )
        except Exception as exc:
            reuse.fallback(key, f"tail evaluation failed: {type(exc).__name__}")
            return None
        tail = np.asarray(tail, dtype=output_dtypes[key])
        if tail.shape != (D - lo, N) or previous.dtype != tail.dtype:
            reuse.fallback(key, "tail shape or dtype differs")
            return None
        check = max(lo, start - _TAIL_OVERLAP_ROWS)
        if not _same_values(tail[check - lo:start - lo], previous[check:start]):
            reuse.fallback(key, "overlap rows differ from the stored rows")
            return None
        out = _extend_rows(previous, start, D)
        out[start:] = tail[start - lo:]
        reuse.extended(key, out)
        return out

    def row_output(key):
        previous, start = previous_output(key)
        out = np.full((D, N), np.nan, dtype=output_dtypes[key])
        if start:
            out[:start] = previous[:start]
        return out, start

    # Evaluate each expression at each bar. PercentRank over an arbitrary
    # series is a whole-matrix rolling transform; use the same vectorized
    # post-process implementation as ordinary Data/Library expressions.
    # Expressions are independent setup tasks; results keep the expressions' order.
    def evaluate(key: str, expr: Expr) -> np.ndarray:
        previous, start = previous_output(key)
        if start == D and previous is not None:
            if reuse is not None:
                reuse.reused(key, previous)
            return previous
        if _has_derived_percentrank(expr):
            from .engine.library import _eval_post_process_expr

            if incremental and reuse is not None and key in causal_keys:
                extended = tail_evaluate(key, expr)
                if extended is not None:
                    return extended
            return np.asarray(
                _eval_post_process_expr(
                    expr,
                    a2d,
                    symbols=list(cache.symbols),
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=False,
                    rank_input_sources={},
                    rank_input_classifications={},
                    dtype=np.dtype(np_dtype),
                ),
                dtype=output_dtypes[key],
            )
        # The ordinary library evaluator already handles static full matrices.
        # Proven numeric shifts and predicates share the row path's stored values.
        # Other Offset trees keep their original row boundary behavior.
        if key in matrix_offsets or not any(isinstance(item, Offset) for item in walk(expr)):
            if incremental and reuse is not None and key in causal_keys:
                extended = tail_evaluate(key, expr)
                if extended is not None:
                    return extended
            try:
                matrix = eval_vectorized_static_ast(
                    expr, a2d, symbols=list(cache.symbols),
                    rank_mode=rank_mode, dtype=np_dtype,
                    use_available_bars=use_available_bars,
                )
            except Exception:
                matrix = None
            if matrix is not None:
                return np.asarray(matrix, dtype=output_dtypes[key])
        out, start = row_output(key)
        full_series_cache: dict[Expr, np.ndarray] = {}
        for r in range(start, D):
            ctx = _make_row_context(
                {k: v[r] for k, v in a2d.items()},
                bar=r, all_data=a2d, dtype=np.dtype(dtype),
                symbols=list(cache.symbols), rank_mode=rank_mode,
                use_available_bars=use_available_bars,
                roc_use_available_bars=roc_use_available_bars,
            )
            ctx.full_series_cache = full_series_cache
            try:
                out[r] = eval_row(expr, ctx)
            except AssertFailure as exc:
                raise AssertFailure(f"{exc}; formula={key}; strategy=Data; date/time={cache.all_dates[r]}") from exc
            except Exception as exc:
                if strict:
                    raise ValueError(f"TF expression {key!r} failed at bar {r}: {exc}") from exc
        return out

    # Row evaluation (Offset expressions) is Python-bound: concurrent row loops only
    # contend for the GIL, so they run in a single task, alongside the whole-matrix
    # expressions. Share one row pass only when no derived full-series cache is built;
    # cache-bearing formulas use evaluate() one at a time so their temporaries die
    # before the next formula. The first failing expression in order still raises.
    row_keys = [
        key for key, expr in prepared_expressions.items()
        if key not in matrix_offsets and not _has_derived_percentrank(expr)
        and any(isinstance(item, Offset) for item in walk(expr))
    ]
    from .engine.indicator_registry import ast_to_indicator_name, postprocess_signature

    cached_row_keys = {
        key for key in row_keys
        if any(
            isinstance(item, FuncCall)
            and ast_to_indicator_name(item.name.lower(), list(item.args)) not in a2d
            and postprocess_signature(item.name.lower(), item.args) is not None
            for item in walk(prepared_expressions[key])
        )
    }
    shared_row_keys = [key for key in row_keys if key not in cached_row_keys]
    other_keys = [key for key in prepared_expressions if key not in set(row_keys)]
    full_seconds: dict[str, float] = {}

    def attempt(key: str) -> Any:
        started = time.perf_counter()
        try:
            return evaluate(key, prepared_expressions[key])
        except Exception as exc:  # raised below in expression order, as a serial run would
            return _Failed(exc)
        finally:
            full_seconds[key] = time.perf_counter() - started

    def rows() -> list[Any]:
        outs, starts = {}, {}
        for key in shared_row_keys:
            previous, start = previous_output(key)
            if start == D and previous is not None:
                outs[key], starts[key] = previous, D
            else:
                outs[key], starts[key] = row_output(key)
        failed: dict[str, _Failed] = {}
        for r in range(min(starts.values(), default=D), D):
            ctx = _make_row_context(
                {k: v[r] for k, v in a2d.items()},
                bar=r, all_data=a2d, dtype=np.dtype(dtype),
                symbols=list(cache.symbols), rank_mode=rank_mode,
                use_available_bars=use_available_bars,
                roc_use_available_bars=roc_use_available_bars,
            )
            for key in shared_row_keys:
                if key in failed or r < starts[key]:
                    continue
                try:
                    outs[key][r] = eval_row(prepared_expressions[key], ctx)
                except AssertFailure as exc:
                    raise AssertFailure(f"{exc}; formula={key}; strategy=Data; date/time={cache.all_dates[r]}") from exc
                except Exception as exc:
                    if strict:
                        error = ValueError(f"TF expression {key!r} failed at bar {r}: {exc}")
                        error.__cause__, error.__suppress_context__ = exc, True  # raise ... from exc
                        failed[key] = _Failed(error)
        cached = {key: attempt(key) for key in row_keys if key in cached_row_keys}
        return [cached[key] if key in cached_row_keys else failed.get(key) or outs[key]
                for key in row_keys]

    computed = run_tasks([
        SetupTask(
            rows,
            nbytes=matrix_bytes((D, N), np.float64, len(row_keys) + max(
                (_expression_matrices(prepared_expressions[key]) for key in row_keys), default=0,
            )),
        ),
        *(
            SetupTask(partial(attempt, key),
                      nbytes=matrix_bytes((D, N), np.float64, _expression_matrices(prepared_expressions[key])))
            for key in other_keys
        ),
    ])
    by_key = dict(zip(row_keys, computed[0]))
    by_key.update(zip(other_keys, computed[1:]))
    del computed
    results: dict[str, np.ndarray] = {}
    for key in prepared_expressions:
        value = by_key.pop(key)
        if isinstance(value, _Failed):
            raise value.error
        results[key] = value
    if reuse is not None:
        # With incremental_preparation, an output is kept for the next step only when it pays for its
        # memory (window_cache.worth_keeping), judged by the time its last full evaluation took.
        # Outputs the cache kept before the option are kept as before.
        from .engine.window_cache import worth_keeping
        carried = reuse.owner.report["extended"] | reuse.owner.report["reused"]
        costs = {key: reuse.cost(key) if key in carried else full_seconds.get(key) for key in causal_keys}
        kept = {
            key for key in causal_keys
            if not incremental or key in retained_without_option
            or worth_keeping(costs[key], results[key].nbytes)
        }
        results.update(reuse.commit(
            {key: results[key] for key in results if key in kept},
            {id(value) for value in a2d.values()},
            {key: costs[key] for key in kept if costs[key] is not None},
        ))
    # Align columns to base_symbols order when HTF has different symbols
    htf_symbols = cache.symbols
    if htf_symbols != base_symbols:
        htf_sym_to_col = cache.symbol_to_col
        reorder = [htf_sym_to_col.get(sym, -1) for sym in base_symbols]
        N_base = len(base_symbols)
        for key in results:
            aligned = np.full((D, N_base), np.nan, dtype=output_dtypes[key])
            for col_out, col_in in enumerate(reorder):
                if col_in >= 0:
                    aligned[:, col_out] = results[key][:, col_in]
            results[key] = aligned
    return results


# ---------------------------------------------------------------------------
# 7. Broadcast HTF values to base timeframe
# ---------------------------------------------------------------------------

def broadcast_to_base(htf_values: np.ndarray, period_indices: np.ndarray,
                      lag: int) -> np.ndarray:
    """Index htf_values by period_indices after shifting by lag rows (NaN fill)."""
    D_htf, N = htf_values.shape
    if lag > 0:
        shifted = np.full_like(htf_values, np.nan)
        if lag < D_htf:
            shifted[lag:] = htf_values[:-lag]
    else:
        shifted = htf_values
    D_base = len(period_indices)
    out = np.full((D_base, N), np.nan, dtype=htf_values.dtype)
    valid = (period_indices >= 0) & (period_indices < D_htf)
    out[valid] = shifted[period_indices[valid]]
    return out


# ---------------------------------------------------------------------------
# 8. AST rewrite (replace TF calls with variable references)
# ---------------------------------------------------------------------------

def _build_broadcast_key(node: FuncCall) -> str:
    """Reconstruct broadcast key ({tf}:{inner_str}:{lag}) from a TF FuncCall."""
    name, args = node.name, node.args
    if name in _TF_ALIAS_MAP:
        tf = _TF_ALIAS_MAP[name]
        inner, lag = args[0], int(args[1].value) if len(args) > 1 else 1
    elif name == "tf":
        tf = _TF_CODE_MAP[args[0].name]
        inner, lag = args[1], int(args[2].value) if len(args) > 2 else 1
    else:
        raise ValueError(f"Not a TF function: {name}")
    return f"{tf}:{ast_to_string(inner)}:{lag}"


def resolve_tf_data(
    tf: str,
    symbols: list[str],
    base_start: pd.Timestamp,
    base_end: pd.Timestamp,
    tf_data_config: dict,
    base_df: pd.DataFrame | None,
    session_ids: np.ndarray,
    base_tf_minutes: int,
    adjusted: bool | None = None,
) -> tuple[pd.DataFrame, dict[int, int] | None]:
    """Resolve higher-TF data: user DataFrame > flexdata > aggregate.

    ``adjusted``: the base data's price basis (``SharedDataCache.build_metadata["adjusted"]``); a flexdata load
    reads the same basis (None: flexdata's default).

    ``base_end`` is a bar-open timestamp and remains an exclusive timestamp
    cutoff when passed to FlexData, including when it falls at midnight.

    Returns (htf_df, htf_date_to_row_or_None).
    htf_date_to_row maps YYYYMMDD -> row index, provided only for external
    (non-aggregated) daily-or-higher data so build_period_map can align.
    """
    cfg = tf_data_config.get(tf)
    tf_min = _TF_MINUTES.get(tf, 1440)
    if isinstance(cfg, pd.DataFrame):
        htf_df = cfg
        htf_date_to_row = _build_htf_date_to_row(htf_df) if tf_min >= 1440 else None
        return htf_df, htf_date_to_row
    if isinstance(cfg, dict):
        raise ValueError(
            f"tf_data[{tf!r}] descriptor must be resolved to a DataFrame before engine use; "
            "use the managed source loader"
        )
    if cfg == "flexdata":
        from .data import load_flexdata
        htf_df = load_flexdata(
            symbols=symbols,
            start=base_start - pd.DateOffset(years=1),
            end=base_end,
            timeframe=tf,
            realtime=False,
            **({} if adjusted is None else {"adjusted": bool(adjusted)}),
        )
        htf_date_to_row = _build_htf_date_to_row(htf_df) if tf_min >= 1440 else None
        return htf_df, htf_date_to_row
    # Fallback: aggregate from base data
    agg_df = aggregate_to_timeframe(base_df, tf_min, session_ids, base_tf_minutes)
    return agg_df, None


def _build_htf_date_to_row(htf_df: pd.DataFrame) -> dict[int, int]:
    """Build YYYYMMDD -> row index mapping from external HTF data."""
    htf_dates = htf_df.index.get_level_values("date").unique().sort_values()
    return {int(dt.strftime('%Y%m%d')): i for i, dt in enumerate(htf_dates)}


def rewrite_expr_ast(node: Expr, var_map: dict[str, str]) -> Expr:
    """Replace TF function calls in AST with variable references from var_map."""
    match node:
        case FuncCall(name, _) if name in _TF_NAMES:
            bkey = _build_broadcast_key(node)
            if bkey not in var_map:
                raise KeyError(f"No variable mapping for broadcast key: {bkey}")
            return Variable(var_map[bkey])
        case BinOp(op, left, right):
            return BinOp(op, rewrite_expr_ast(left, var_map),
                         rewrite_expr_ast(right, var_map))
        case Compare(op, left, right):
            return Compare(op, rewrite_expr_ast(left, var_map),
                           rewrite_expr_ast(right, var_map))
        case Offset(inner, n):
            return Offset(rewrite_expr_ast(inner, var_map),
                          rewrite_expr_ast(n, var_map))
        case UnaryOp(op, operand):
            return UnaryOp(op, rewrite_expr_ast(operand, var_map))
        case FuncCall(name, args):
            return FuncCall(name, tuple(rewrite_expr_ast(a, var_map) for a in args))
        case CrossAgg(func, args):
            return CrossAgg(func, tuple(rewrite_expr_ast(a, var_map) for a in args))
        case String() | Number() | Variable():
            return node
    raise TypeError(f"Unknown AST node: {type(node)}")


# ---------------------------------------------------------------------------
# 6b. Evaluate expressions with lag=0 (running aggregation)
# ---------------------------------------------------------------------------

def evaluate_tf_lag0(
    base_O: np.ndarray, base_H: np.ndarray, base_L: np.ndarray,
    base_C: np.ndarray, base_V: np.ndarray,
    htf_df: pd.DataFrame,
    period_indices: np.ndarray,
    period_starts: np.ndarray,
    expressions: dict[str, "Expr"],
    base_symbols: list[str],
    dtype: str = "float32",
    *,
    current_bar_dates: np.ndarray | None = None,
    bar_context: dict[str, np.ndarray] | None = None,
    use_available_bars: bool = False,
    base_indicator_options: dict | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate HTF expressions with lag=0 (running OHLCV aggregation).

    For each base bar r in period p, the current period's OHLCV row is replaced
    with a running aggregate (O=first, H=cummax, L=cummin, C=current, V=cumsum)
    computed from base bars [period_start : r+1].

    ``current_bar_dates`` (one per base bar) is required when completed periods
    are dated by their closing day (weekly): the in-progress period has not
    closed, so its calendar values (all but BarNum) are those of a period
    dated by base bar r's own date and treated as the latest period, exactly
    what data ending at bar r produces, instead of revealing the period's
    future closing day. ``bar_context`` overrides the completed periods'
    calendar (see ``closing_day_calendar``). ``base_indicator_options`` are the run's
    indicator options (compute_indicators keyword arguments), as for
    ``evaluate_tf_expressions``.

    Returns {canonical_key: (D_base, N) ndarray} — one value per base bar.
    """
    from .shared_cache import SharedDataCache
    from .expr_analysis import collect_indicator_requests
    from .expr_eval import AssertFailure, RowContext, eval_row
    from .bar_context import build_bar_context_vectors

    np_dtype = np.float32 if dtype == "float32" else np.float64
    D_base, N = base_O.shape
    results = {key: np.full((D_base, N), np.nan, dtype=np_dtype)
               for key in expressions}

    orig_cache = SharedDataCache.from_df(htf_df, dtype=dtype)
    D_htf = orig_cache.C.shape[0]
    if D_htf == 0:
        return results
    if list(orig_cache.symbols) != list(base_symbols):
        # Work in the daily columns' symbol order (reordered to base_symbols at the end): the forming row on
        # daily column j is built from that symbol's base column, missing when the base has no such symbol.
        base_col = {symbol: j for j, symbol in enumerate(base_symbols)}
        take = np.array([base_col.get(symbol, -1) for symbol in orig_cache.symbols], dtype=np.int64)

        def _to_htf_order(matrix):
            out = np.full((D_base, len(take)), np.nan, dtype=np.result_type(matrix.dtype, np.float32))
            out[:, take >= 0] = matrix[:, take[take >= 0]]
            return out

        base_O, base_H, base_L, base_C, base_V = map(_to_htf_order, (base_O, base_H, base_L, base_C, base_V))
        N = len(take)
        results = {key: np.full((D_base, N), np.nan, dtype=np_dtype) for key in expressions}

    # Indicator requirements from inner expressions
    other = {f: None for f in _EXPR_FIELDS if f != "entry_setup"}
    proxies = [SimpleNamespace(entry_setup=ast_to_string(e), **other)
               for e in expressions.values()]
    req = collect_indicator_requests(proxies)
    needs_indicators = _request_spec_has_content(req)

    # Bar-context vectors (constant regardless of running OHLCV)
    bar_ctx_2d: dict[str, np.ndarray] = {}
    needs_week = any(isinstance(node, Variable) and node.name.lower() == "rtweek"
                     for expression in expressions.values() for node in walk(expression))
    calendar = build_bar_context_vectors(orig_cache.all_dates, include_week=needs_week) if bar_context is None else bar_context
    from .bar_context import formula_names, refuse_unplaceable_calendar_reads
    refuse_unplaceable_calendar_reads(calendar, {
        node.name for expression in expressions.values() for node in walk(expression)
        if isinstance(node, Variable)
    })
    for k, v in formula_names(calendar, orig_cache.extra_matrices or ()).items():
        bar_ctx_2d[k] = np.broadcast_to(
            np.asarray(v).astype(np_dtype).reshape(-1, 1), (D_htf, N)
        ).copy()
    # BarNum counts this symbol's own HTF rows, as for lag >= 1.
    present = np.isfinite(orig_cache.C)
    bars_before = np.cumsum(present, axis=0) - present
    bar_ctx_2d["BarNum"] = np.where(present, bars_before + 1, np.nan).astype(np_dtype)
    current_ctx = None
    if current_bar_dates is not None:
        if len(current_bar_dates) != D_base:
            raise ValueError("current_bar_dates must have one date per base bar")
        htf_dates = pd.DatetimeIndex(orig_cache.all_dates)
        htf_months = np.asarray(htf_dates.year * 12 + htf_dates.month)
        current = pd.DatetimeIndex(current_bar_dates)
        current_months = np.asarray(current.year * 12 + current.month)

        def current_ctx(p: int, r: int) -> dict[str, float]:
            # Earlier rows of the same month (and one before) are all the
            # month/session counters of the last row can depend on.
            start = max(int(np.searchsorted(htf_months[:p], current_months[r], side="left")) - 1, 0)
            window = htf_dates[start:p].append(current[r:r + 1])
            return {
                k: float(v[-1])
                for k, v in formula_names(build_bar_context_vectors(window, include_week=needs_week)).items()
                if k != "BarNum" and k in bar_ctx_2d
            }

    if needs_indicators:
        _lag0_with_indicators(
            base_O, base_H, base_L, base_C, base_V,
            htf_df, orig_cache, period_indices, period_starts,
            expressions, req, bar_ctx_2d, results,
            D_htf, N, np_dtype, base_symbols, current_ctx, use_available_bars,
            bars_before, dict(base_indicator_options or {}),
        )
    else:
        _lag0_fast(
            base_O, base_H, base_L, base_C, base_V,
            orig_cache, period_indices, period_starts,
            expressions, bar_ctx_2d, results,
            D_htf, N, np_dtype, base_symbols, current_ctx, use_available_bars,
            bars_before, bool((base_indicator_options or {}).get("roc_use_available_bars", False)),
        )

    # Align columns to base_symbols order if HTF has different symbols
    htf_symbols = orig_cache.symbols
    if htf_symbols != base_symbols:
        htf_sym_to_col = orig_cache.symbol_to_col
        reorder = [htf_sym_to_col.get(sym, -1) for sym in base_symbols]
        N_base = len(base_symbols)
        for key in results:
            aligned = np.full((D_base, N_base), np.nan, dtype=np_dtype)
            for col_out, col_in in enumerate(reorder):
                if col_in >= 0:
                    aligned[:, col_out] = results[key][:, col_in]
            results[key] = aligned

    return results


def _forming_unknown_extras(cache) -> list[str]:
    """Extra columns whose forming-period value is the completed period's.

    Static symbol metadata (group codes, Info*, tick sizes, categorical
    columns) and roll costs are known at the open and keep their value.
    """
    from .realtest_normalize import FLOAT64_METADATA_COLUMNS
    categorical = (cache.build_metadata or {}).get("categorical_columns") or {}
    return [
        name for name in (cache.extra_matrices or {})
        if str(name).lower() not in FLOAT64_METADATA_COLUMNS
        and str(name) != "futures_roll_cost" and name not in categorical
    ]


def _set_forming_row(a2d, p, bars_before, extra_names) -> None:
    """Row p is the forming period: BarNum counts it once the symbol has a base
    bar in it, and per-period extra columns stay unknown until it completes."""
    a2d["BarNum"][p] = np.where(np.isfinite(a2d["C"][p]), bars_before[p] + 1, np.nan)
    for name in extra_names:
        a2d[name][p] = np.nan


def _forming_bar(base_O, base_H, base_L, base_C, base_V, ps: int, r: int):
    """The forming period's bar on base row r from each symbol's bars in rows ps..r, reduced like the completed
    period (``aggregate_to_timeframe``): each field skips its own missing values, so O = the first reported open,
    H/L = max/min, C = the latest reported close, V = the sum over its bars (0 when no volume is reported; a
    padding row's volume does not count); all missing before the symbol's first bar (a row with any reported price)."""
    O, H, L, C, V = (np.asarray(a[ps:r + 1, :]) for a in (base_O, base_H, base_L, base_C, base_V))
    fo, fh, fl, fc, fv = (np.isfinite(a) for a in (O, H, L, C, V))
    priced = fo | fh | fl | fc  # a volume-only row (padding) is not a bar
    seen = priced.any(axis=0)
    cols = np.arange(O.shape[1])
    first_open = np.where(fo.any(axis=0), O[fo.argmax(axis=0), cols], np.nan)
    last_close = np.where(fc.any(axis=0), C[len(C) - 1 - fc[::-1].argmax(axis=0), cols], np.nan)
    high = np.where(fh.any(axis=0), np.max(np.where(fh, H, -np.inf), axis=0), np.nan)
    low = np.where(fl.any(axis=0), np.min(np.where(fl, L, np.inf), axis=0), np.nan)
    volume = np.sum(np.where(fv & priced, V, 0.0), axis=0)
    return tuple(np.where(seen, value, np.nan) for value in (first_open, high, low, last_close, volume))


def _lag0_fast(
    base_O, base_H, base_L, base_C, base_V,
    orig_cache, period_indices, period_starts,
    expressions, bar_ctx_2d, results,
    D_htf, N, np_dtype, base_symbols, current_ctx, use_available_bars,
    bars_before, roc_use_available_bars,
):
    """Fast path: expressions use only OHLCV + bar context (no indicators).

    Modifies orig_cache OHLCV arrays in place at row p (restores after).
    """
    from .expr_eval import AssertFailure, RowContext, eval_row

    a2d: dict[str, np.ndarray] = {
        "O": orig_cache.O, "H": orig_cache.H, "L": orig_cache.L,
        "C": orig_cache.C, "V": orig_cache.V,
    }
    extra_names = _forming_unknown_extras(orig_cache)
    a2d.update({name: matrix.copy() for name, matrix in (orig_cache.extra_matrices or {}).items()})
    known_symbols = list(dict.fromkeys([*orig_cache.symbols, *base_symbols]))
    _bind_symbol_aliases(
        a2d, list(orig_cache.symbols), expressions,
        dtype=np.dtype(np_dtype), known_symbols=known_symbols,
    )
    a2d.update(bar_ctx_2d)
    own = own_rows_of(orig_cache.C)  # built before the forming row is written over row p

    for p in np.unique(period_indices[period_indices >= 0]):
        if p >= D_htf:
            continue
        bars_in_p = np.where(period_indices == p)[0]
        if len(bars_in_p) == 0:
            continue
        saved = {k: a2d[k][p].copy() for k in ("O", "H", "L", "C", "V", *bar_ctx_2d, *extra_names)}
        for r in bars_in_p:
            ps = int(period_starts[r])
            a2d["O"][p], a2d["H"][p], a2d["L"][p], a2d["C"][p], a2d["V"][p] = _forming_bar(
                base_O, base_H, base_L, base_C, base_V, ps, int(r))
            _set_forming_row(a2d, p, bars_before, extra_names)
            if current_ctx is not None:
                for k, v in current_ctx(int(p), int(r)).items():
                    a2d[k][p] = v
            ctx = RowContext(
                data={k: v[p] for k, v in a2d.items()},
                bar=p, all_data=a2d, symbols=list(orig_cache.symbols),
                dtype=np.dtype(np_dtype),
                use_available_bars=use_available_bars, own_rows=own,
                roc_use_available_bars=roc_use_available_bars,
            )
            for key, expr in expressions.items():
                try:
                    results[key][r] = eval_row(expr, ctx)
                except AssertFailure as exc:
                    raise AssertFailure(f"{exc}; formula={key}; strategy=Data; date/time={orig_cache.all_dates[p]}") from exc
                except Exception as exc:
                    raise ValueError(f"TF lag-zero expression {key!r} failed at base bar {r}: {exc}") from exc
        for k, v in saved.items():
            a2d[k][p] = v


def _lag0_with_indicators(
    base_O, base_H, base_L, base_C, base_V,
    htf_df, orig_cache, period_indices, period_starts,
    expressions, req, bar_ctx_2d, results,
    D_htf, N, np_dtype, base_symbols, current_ctx, use_available_bars,
    bars_before, indicator_options,
):
    """Slow path: expressions reference indicators that depend on OHLCV.

    Rebuilds the HTF matrices (row p replaced, as on the fast path) and the
    requested indicators (``_clock_indicator_matrices``) per bar.
    """
    from .expr_eval import AssertFailure, RowContext, eval_row

    extra_names = _forming_unknown_extras(orig_cache)
    own = own_rows_of(np.asarray(orig_cache.C))  # completed periods: the forming row reads back from its place
    for p in np.unique(period_indices[period_indices >= 0]):
        if p >= D_htf:
            continue
        bars_in_p = np.where(period_indices == p)[0]
        if len(bars_in_p) == 0:
            continue
        for r in bars_in_p:
            ps = int(period_starts[r])
            a2d: dict[str, np.ndarray] = {
                key: getattr(orig_cache, key).copy() for key in ("O", "H", "L", "C", "V")
            }
            a2d["O"][p], a2d["H"][p], a2d["L"][p], a2d["C"][p], a2d["V"][p] = _forming_bar(
                base_O, base_H, base_L, base_C, base_V, ps, int(r))
            extras = {name: matrix.copy() for name, matrix in (orig_cache.extra_matrices or {}).items()}
            for name in extra_names:
                extras[name][p] = np.nan
            mod_cache = replace(orig_cache, **a2d, extra_matrices=extras or None)
            built = _clock_indicator_matrices(mod_cache, req, np_dtype, indicator_options)
            extras_lower = {str(name).lower() for name in extras}
            a2d.update({name: value for name, value in built.items()
                        if str(name).lower() not in extras_lower})  # a data column wins (L2)
            a2d.update(extras)
            _bind_available_bar_aliases(a2d, expressions, extras, mod_cache, np_dtype, indicator_options)
            known_symbols = list(dict.fromkeys([*mod_cache.symbols, *base_symbols]))
            _bind_symbol_aliases(
                a2d, list(mod_cache.symbols), expressions,
                dtype=np.dtype(np_dtype), known_symbols=known_symbols,
            )
            a2d.update(bar_ctx_2d)
            a2d["BarNum"] = a2d["BarNum"].copy()
            _set_forming_row(a2d, p, bars_before, ())
            if current_ctx is not None:
                for k, v in current_ctx(int(p), int(r)).items():
                    a2d[k] = a2d[k].copy()
                    a2d[k][p] = v
            ctx = RowContext(
                data={k: v[p] for k, v in a2d.items()},
                bar=p, all_data=a2d, symbols=list(mod_cache.symbols),
                dtype=np.dtype(np_dtype),
                use_available_bars=use_available_bars, own_rows=own,
                roc_use_available_bars=bool(indicator_options.get("roc_use_available_bars", False)),
            )
            for key, expr in expressions.items():
                try:
                    results[key][r] = eval_row(expr, ctx)
                except AssertFailure as exc:
                    raise AssertFailure(f"{exc}; formula={key}; strategy=Data; date/time={mod_cache.all_dates[p]}") from exc
                except Exception as exc:
                    raise ValueError(f"TF lag-zero expression {key!r} failed at base bar {r}: {exc}") from exc


def rts_symbol_expression_value(name: str, symbol: str) -> float:
    """A RealTest ``?Symbol`` expression (``__rts_symbol_expr_<hex>``) folded for one symbol."""
    import json

    from .normalize import normalize_expression
    from .realtest_normalize import _preserve_quoted_literals

    expression = bytes.fromhex(name[len("__rts_symbol_expr_"):]).decode()
    folded = parse_expression(normalize_expression(
        _preserve_quoted_literals(expression, lambda text: text.replace("__rts_symbol_text", json.dumps(str(symbol)))),
        source="realtest"))
    if not isinstance(folded, Number):
        raise ValueError("RealTest ?Symbol must terminate in a numeric constant")
    return float(folded.value)
