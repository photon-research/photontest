"""Run imported RealTest RTS cases through PhotonTest and emit evidence artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dataclass_fields, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
import contextlib
import contextvars
from collections import Counter
import csv
import json
import os
import tempfile
import time
import re
import sys
import warnings

import numpy as np
import pandas as pd

from photontest import csv_cache
from photontest.advanced_strategy import AdvancedStrategy
from photontest.bar_context import build_period_selected_mask
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.dsl_field_contract import is_runtime_identifier
from photontest.timeframe import infer_market_from_index
from photontest.expr_ast import BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, String, UnaryOp, Variable
from photontest.expr_parser import parse_expression
from photontest.metrics.trade_metrics import closed_trades
from photontest.realtest_artifacts import (
    ArtifactValidationError,
    FIXTURE_MANIFEST_SCHEMA_VERSION,
    PROFILE_LINEAGE_SCHEMA_VERSION,
    RUN_METADATA_SCHEMA_VERSION,
    SOURCE_ALLOCATOR_TRACE_SCHEMA_VERSION,
    SOURCE_IMPORT_SCHEMA_VERSION,
    SOURCE_IR_SCHEMA_VERSION,
    SOURCE_STATS_SCHEMA_VERSION,
    SOURCE_TESTLIST_SCHEMA_VERSION,
    SOURCE_TRADES_SCHEMA_VERSION,
    file_identity,
    stable_json_sha256,
    validate_fixture_manifest,
    write_json_artifact,
)
from photontest.realtest_data_derivation import data_derivation_from_fixture_manifest
from photontest.realtest_source_models import RealTestOrderedIncludeList
from photontest.rt_audit import AuditFinding, audit_rts_file
from photontest.rts_import import import_rts, parse_rts_file, parse_rts_text
from photontest.realtest_source_logic import source_logic_sha256


ROOT = Path(__file__).resolve().parents[1]
DATA_REQUIREMENTS_SCHEMA_VERSION = "photontest.realtest.data-requirements.v1"

STATS_COLUMNS = [
    "SchemaVersion",
    "Date",
    "Strategy",
    "Equity",
    "RealizedBalance",
    "Positions",
    "Invested",
    "Exposure",
    "NetExposure",
    "ClosedTrades",
]
TRADE_COLUMNS = [
    "SchemaVersion",
    "strategy",
    "symbol",
    "side",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "shares",
    "pnl",
    "bars_held",
]
TESTLIST_COLUMNS = [
    "SchemaVersion",
    "Strategy",
    "Trades",
    "NetProfit",
    "FinalEquity",
]
ALLOCATOR_TRACE_COLUMNS = [
    "SchemaVersion",
    "EventType",
    "Outcome",
    "Strategy",
    "Symbol",
    "BarDate",
    "SourceSetupDate",
    "FillEvaluationDate",
    "SizingQtyType",
    "SizingQuantity",
    "SizingEquityBase",
    "SizingCashBase",
    "SizingBudgetClipApplied",
    "SizingRoundMode",
    "SizingRoundStep",
    "SizingFinalShares",
    "Raw",
]
RT_EXPRESSION_FIELDS = (
    "entry_setup",
    "exit_rule",
    "daily_setup",
    "entry_limit",
    "entry_stop",
    "exit_limit",
    "exit_stop",
    "limit_extra",
    "setup_score",
    "setup_skip",
    "slippage",
    "open_slip",
    "close_slip",
    "limit_slip",
    "stop_slip",
    "quantity_expr",
    "category",
)
SOURCE_FIELD_ALIASES = {
    "entrysetup": "entry_setup",
    "exitrule": "exit_rule",
    "dailysetup": "daily_setup",
    "entrylimit": "entry_limit",
    "entrystop": "entry_stop",
    "exitlimit": "exit_limit",
    "exitstop": "exit_stop",
    "limitextra": "limit_extra",
    "setupscore": "setup_score",
    "setupskip": "setup_skip",
    "slippage": "slippage",
    "openslip": "open_slip",
    "closeslip": "close_slip",
    "limitslip": "limit_slip",
    "stopslip": "stop_slip",
    "quantity": "quantity_expr",
}
CORE_DATA_IDENTIFIERS = {
    "o",
    "h",
    "l",
    "c",
    "v",
    "open",
    "high",
    "low",
    "close",
    "volume",
}
STATIC_EXPRESSION_IDENTIFIERS = {
    "true",
    "false",
    "nan",
    "none",
    "inf",
    "bar",
    "barnum",
    "bar_num",
    "date",
    "year",
    "month",
    "day",
}
REALTEST_RUNTIME_LIBRARY_IDENTIFIERS = {
    "side",
    "shares",
    "fillfraction",
    "fill_fraction",
    "symbol",
}
FALLBACK_FUNCTION_IDENTIFIERS = {
    "abs",
    "avg",
    "combined",
    "count",
    "denserank",
    "extern",
    "highest",
    "if",
    "iif",
    "iff",
    "log",
    "lowest",
    "ma",
    "max",
    "median",
    "min",
    "oneperdate",
    "onepersym",
    "ordersum",
    "pctrank",
    "percentrank",
    "percentile",
    "positionsum",
    "rank",
    "roc",
    "round",
    "rt_round",
    "rtdenserank",
    "rtpctrank",
    "setupsum",
    "sqrt",
    "std",
    "sum",
    "this",
    "tradestatavg",
    "tradestatmax",
    "tradestatmin",
    "tradestatsum",
    "zscore",
}
GENERATED_INDICATOR_IDENTIFIER_PATTERNS = (
    re.compile(r"^(?:highest|lowest)_[ohlcv]_\d+(?:_avail)?$", re.I),
    re.compile(r"^ma_(?:[ohlcv]|volume)_\d+(?:_avail)?$", re.I),
    re.compile(r"^ma_dollar_\d+(?:_avail)?$", re.I),
)
KNOWN_RT_RUN_ARTIFACT_NAMES = {
    "execution_error.json",
    "rt_profile_manifest.json",
    "run_metadata.json",
    "source-allocator-trace.csv",
    "source-import.json",
    "source-ir.json",
    "source-stats.csv",
    "source-testlist.csv",
    "source-trades.csv",
    "warnings.json",
}


@dataclass(frozen=True)
class RealTestExecutionRequest:
    source_path: str | Path
    fixture_manifest_path: str | Path
    output_dir: str | Path
    engine_option_overrides: Mapping[str, Any] | None = None
    run_metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RealTestExecutionResult:
    status: str
    output_dir: Path
    artifact_paths: dict[str, Path]
    blocked_reasons: list[str]


_SOURCE_TIMEFRAME_ALIASES = {
    "daily": "1d",
    "day": "1d",
    "1-day": "1d",
    "minute": "1m",
    "1-minute": "1m",
    "2-minute": "2m",
    "5-minute": "5m",
    "10-minute": "10m",
    "15-minute": "15m",
    "20-minute": "20m",
    "30-minute": "30m",
    "hour": "1h",
    "hourly": "1h",
    "1-hour": "1h",
    "4-hour": "4h",
    "8-hour": "8h",
}
_SOURCE_TIMEFRAME_DELTAS = {
    "1m": pd.Timedelta(minutes=1),
    "2m": pd.Timedelta(minutes=2),
    "5m": pd.Timedelta(minutes=5),
    "10m": pd.Timedelta(minutes=10),
    "15m": pd.Timedelta(minutes=15),
    "20m": pd.Timedelta(minutes=20),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "8h": pd.Timedelta(hours=8),
    "1d": pd.Timedelta(days=1),
}


def _normalize_source_bar_size(value: Any | None) -> str | None:
    if value in (None, ""):
        return None
    # RealTest accepts a comma-separated stored-size list. The first entry is
    # the actual source resolution; later entries are prebuilt aggregates.
    text = str(value).split(",", 1)[0].strip().lower()
    text = _SOURCE_TIMEFRAME_ALIASES.get(text, text)
    if text not in _SOURCE_TIMEFRAME_DELTAS:
        raise ArtifactValidationError(
            f"unsupported source bar size {value!r}; declare a supported intraday or Daily size"
        )
    return text


def _normalize_bar_times(value: Any | None) -> str:
    if value in (None, ""):
        return "end"
    text = str(value).strip().lower()
    text = {"open": "start", "close": "end", "date": "end"}.get(text, text)
    if text not in {"start", "end"}:
        raise ArtifactValidationError("BarTimes must be Start or End")
    return text


def _normalize_csv_time(value: Any) -> str:
    if pd.isna(value):
        raise ValueError("empty time value")
    text = str(value).strip()
    # CSV readers turn an unquoted HHMM value such as 900 into an integer.
    # Restore the documented fixed-width forms before pandas parses it.
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        text = text.split(".", 1)[0]
        if len(text) <= 4:
            text = text.zfill(4)
        elif len(text) != 6:
            raise ValueError(f"unsupported numeric time {value!r}")
    return text


_CSV_COLUMN_NAMES = {
    "date": "date", "time": "time", "symbol": "symbol",
    "open": "O", "high": "H", "low": "L", "close": "C", "volume": "V",
}


def _csv_recipe(recipe: Mapping[str, Any] | None) -> dict[str, Any]:
    return {str(key).replace("_", "").casefold(): value for key, value in (recipe or {}).items()}


def normalize_csv_symbol(value: Any) -> str:
    """Native CSV identity changes literal spaces only, before key ownership."""
    return str(value).replace(" ", "_").upper()


def read_csv_symbol_lists(
    recipe: Mapping[str, Any],
    *,
    source_path: str | Path | None = None,
) -> tuple[dict[str, str] | None, set[str], dict[str, list[str]]]:
    """Read local lists with the legacy three-part result shape."""
    includes, excludes, ordered = read_ordered_csv_symbol_lists(recipe, source_path=source_path)
    named: dict[str, list[str]] = {}
    named_keys: dict[str, set[str]] = {}
    for include_list in ordered:
        if include_list.name:
            values = named.setdefault(include_list.name, [])
            keys = named_keys.setdefault(include_list.name, set())
            for symbol in include_list.symbols:
                key = normalize_csv_symbol(symbol)
                if key not in keys:
                    values.append(symbol)
                    keys.add(key)
    if includes is not None:
        named = {
            name: [includes[normalize_csv_symbol(symbol)] for symbol in symbols]
            for name, symbols in named.items()
        }
    return includes, excludes, named


def read_ordered_csv_symbol_lists(
    recipe: Mapping[str, Any],
    *,
    source_path: str | Path | None = None,
) -> tuple[dict[str, str] | None, set[str], list[RealTestOrderedIncludeList]]:
    """Resolve local IncludeList occurrences while retaining their ordinal positions."""
    settings = _csv_recipe(recipe)
    source_path = source_path or settings.get("sourcepath")
    includes: dict[str, str] | None = None
    excludes: set[str] = set()
    ordered: list[RealTestOrderedIncludeList] = []
    for key in ("includelist", "excludelist"):
        declarations = settings.get(key, [])
        if isinstance(declarations, str):
            declarations = [declarations]
        for declaration in declarations:
            text = str(declaration).strip()
            match = re.search(r'\{\s*"([^"{}]+)"\s*\}\s*$', text)
            tag = match.group(1) if match else None
            text = text[:match.start()].strip() if match else text
            if "{" in text or "}" in text or ">" in text:
                raise ArtifactValidationError(f"unsupported {key} annotation or symbol alias")
            ref = text.strip('"').replace("\\", "/")
            if ref.casefold().endswith((".txt", ".csv")):
                path = (_resolve_import_recipe_path(ref, Path(source_path)) if source_path
                        else Path(ref).expanduser().resolve())
                if not path.is_file():
                    raise ArtifactValidationError(f"missing {key} list file: {path}")
                if path.suffix.casefold() == ".txt":
                    values = path.read_text(encoding="utf-8-sig").splitlines()
                else:
                    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
                    columns = [name for name in table.columns
                               if any(label in str(name).casefold() for label in ("symbol", "ticker", "underlying"))]
                    if not columns:
                        raise ArtifactValidationError(f"{key} CSV has no symbol/ticker/underlying column")
                    values = table[columns].to_numpy().ravel().tolist()
            else:
                if "/" in ref or "\\" in ref or ref.startswith(("&", ".")):
                    raise ArtifactValidationError(f"{key} requires literal symbols or a local TXT/CSV file")
                values = ref.split(",")
            symbols: dict[str, str] = {}
            for value in values:
                spelling = str(value).strip()
                if spelling:
                    symbols.setdefault(normalize_csv_symbol(spelling), spelling)
            if key == "includelist":
                if includes is None:
                    includes = {}
                for symbol, spelling in symbols.items():
                    includes.setdefault(symbol, spelling)
                ordered.append(RealTestOrderedIncludeList(name=tag, symbols=list(symbols.values())))
            else:
                if tag:
                    raise ArtifactValidationError("ExcludeList tags are unsupported")
                excludes.update(symbols)
    return includes, excludes, ordered


def _used_category_codes(values: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """A Categorical's codes (-1 for a missing value) and only the categories some row still uses.

    A row filter keeps every category, so after one the unused ones are dropped and the codes renumbered, as
    ``pd.factorize`` would give them (a level must not list a symbol or date without rows).
    """
    codes = values.cat.codes.to_numpy(copy=False)
    categories = values.cat.categories
    used = np.zeros(len(categories), dtype=bool)
    used[codes[codes >= 0]] = True
    if used.all():
        return codes, categories
    renumbered = np.cumsum(used) - 1
    return np.where(codes < 0, -1, renumbered[codes]), categories[used]


def _distinct_codes(values: pd.Series) -> tuple[np.ndarray, Any]:
    """``pd.factorize(values, use_na_sentinel=False)``'s codes and distinct values, read off a Categorical's codes
    when it has no missing value (in category order, not first appearance)."""
    if isinstance(values.dtype, pd.CategoricalDtype) and values.cat.codes.to_numpy(copy=False).min(initial=0) >= 0:
        return _used_category_codes(values)
    return pd.factorize(values, use_na_sentinel=False)


def _map_distinct(values: pd.Series, function: Callable[[Any], Any]) -> pd.Series:
    """``function`` of every row, called once per distinct value: a long bar file repeats few of them."""
    codes, distinct = _distinct_codes(values)
    mapped = np.empty(len(distinct), dtype=object)
    mapped[:] = [function(value) for value in distinct]
    mapped_codes, categories = pd.factorize(mapped)
    labels = pd.Categorical.from_codes(mapped_codes[codes], categories=pd.Index(categories, dtype=object))
    return pd.Series(labels, index=values.index, name=values.name)


def _sorted_codes(values: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """Integer codes into the sorted distinct values (-1 for a missing value), as a MultiIndex level holds them."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        codes, categories = _used_category_codes(values)
        distinct = pd.Index(np.asarray(categories, dtype=object), dtype=object)
    else:
        codes, distinct = pd.factorize(values)
        if isinstance(distinct, pd.CategoricalIndex):
            distinct = pd.Index(np.asarray(distinct, dtype=object), dtype=object)
    order = distinct.argsort()
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return np.where(codes < 0, -1, rank[codes]), distinct.take(order)


def _csv_blank(values: pd.Series) -> pd.Series:
    """Missing or empty cells. A numeric column cannot hold empty text, so its values are never formatted."""
    blank = values.isna()
    if not pd.api.types.is_numeric_dtype(values):
        blank = blank | values.astype(str).str.strip().eq("")
    return blank


class CsvImportRefusal(ArtifactValidationError):
    """A file the import cannot read as it is, said in one sentence that needs no other in front of it."""


_DATE_AND_TIME = re.compile(r"(\S.*?)[T ]\s*(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(Z|[+-]\d{2}:?\d{2})?", re.I)


def _split_date_times(frame: pd.DataFrame, source_timeframe: str | None) -> pd.DataFrame:
    """A Date column that carries times of day as a date and a time. A file with one bar a day for each symbol, stamped at
    its close for example, stays as it is: nothing is lost by its day alone."""
    codes, tokens = _distinct_codes(frame["date"])
    parts = [_DATE_AND_TIME.fullmatch(str(token).strip()) for token in tokens]
    if not any(parts):
        return frame
    names = [part[1] if part else str(token).strip() for part, token in zip(parts, tokens)]
    days, symbols = pd.factorize(np.asarray(names, dtype=object))[0][codes].astype(np.int64), _distinct_codes(frame["symbol"])[0]
    width = int(symbols.max(initial=0)) + 1
    if len(np.unique(days * width + symbols)) == len(np.unique(codes.astype(np.int64) * width + symbols)):
        return frame
    if not all(parts):
        raise CsvImportRefusal("Some rows of the Date column hold a time of day and some do not. Give every row a time, or put the "
                               "times in a Time column.")
    if any(part[3] for part in parts):
        raise CsvImportRefusal("The Date column holds times with a time zone. Write the exchange's own times without a zone.")
    if source_timeframe in {None, "1d"}:
        raise CsvImportRefusal(f"The Date column holds times of day ({str(tokens[0]).strip()}), and BarSize is Daily. Set BarSize to "
                               "the size of the bars.")
    clocks = np.asarray([part[2] for part in parts], dtype=object)
    return frame.assign(date=np.asarray(names, dtype=object)[codes], time=clocks[codes])


def _repeated_rows(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows whose key an earlier row has, and for each of them that first row."""
    order = np.argsort(keys, kind="stable")
    new = np.r_[True, keys[order][1:] != keys[order][:-1]]
    first = order[np.maximum.accumulate(np.where(new, np.arange(len(order)), 0))]
    return order[~new], first[~new]


def _repeat_line(frame: pd.DataFrame, repeated: np.ndarray, first: np.ndarray) -> str:
    """A repeated date and symbol with other prices, by its first example; "" when every repeat is the same row again."""
    for column, name in (("C", "close"), ("O", "open"), ("H", "high"), ("L", "low"), ("V", "volume")):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        other = np.flatnonzero(~((values[repeated] == values[first]) | (np.isnan(values[repeated]) & np.isnan(values[first]))))
        if other.size:
            row, one = repeated[other.min()], first[other.min()]
            when = pd.Timestamp(frame["date"].iloc[one])
            stamp = when.strftime("%m/%d/%Y" + (" %H:%M" if when != when.normalize() else ""))
            return (f" {frame['symbol'].iloc[one]} on {stamp} stands twice, {name} {values[one]:.10g} and {values[row]:.10g}; "
                    "the first is used.")
    return ""


def _import_notes(rows: int, no_close: int, repeats: tuple[int, str] | None, absent: Sequence[str]) -> list[str]:
    """What the import left out of the file and why. Rows that the person asked to leave out (StartDate, EndDate, NoWeekends,
    RemoveLatest, the symbol lists) are not named."""
    repeated, example = repeats or (0, "")
    why = [text for count, text in ((repeated, f"{repeated:,} repeat{'s' if repeated == 1 else ''} a date and symbol"),
                                    (no_close, f"{no_close:,} {'has' if no_close == 1 else 'have'} no close")) if count]
    notes = [f"Read {rows - repeated - no_close:,} of {rows:,} rows: {', '.join(why)}.{example}"] if why else []
    if absent:
        notes.append(f"IncludeList names {', '.join(absent[:5])}{', ...' if len(absent) > 5 else ''}, which the file does not have.")
    return notes


_SHARED_CSV_READS: contextvars.ContextVar[dict | None] = contextvars.ContextVar("shared_csv_reads", default=None)


@contextlib.contextmanager
def _shared_csv_reads():
    """Within one RTS run, the test-window projection and the bar load parse a CSV file once.

    The projection's read keeps the file's whole parsed table, keyed by the file's identity (path, size, mtime,
    inode) and read options; the bar load of the same file takes it. Nothing is kept after the block.
    """
    token = _SHARED_CSV_READS.set({})
    try:
        yield
    finally:
        _SHARED_CSV_READS.reset(token)


def _read_clean_csv(path: Path, columns: Sequence[str], positions: Sequence[int], *, separator: str, skiprows: int,
                    projection: bool, full_positions: Sequence[int] = ()) -> pd.DataFrame | None:
    """A multi-threaded read of a file whose every number is finite, or None for the general reader.

    Blank, NaN, text or short cells all land in the general reader, which owns those rules. ``full_positions``
    (the bar load's columns) lets a projection inside ``_shared_csv_reads`` parse them for that later load.
    """
    try:
        import pyarrow as pa
        from pyarrow import compute, csv as arrow_csv
    except ImportError:
        return None
    names = [columns[i] for i in positions]
    labels = {"date", "time", "symbol"}
    shared = _SHARED_CSV_READS.get()
    key = None
    if shared is not None:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino, tuple(columns), separator, skiprows)
    read_names = names
    if key is not None and projection and set(names) <= {columns[i] for i in full_positions}:
        read_names = [columns[i] for i in full_positions]
    table = shared.pop((key, tuple(names)), None) if key is not None and not projection else None
    if table is None:
        try:
            table = arrow_csv.read_csv(
                path,
                read_options=arrow_csv.ReadOptions(column_names=list(columns), skip_rows=skiprows, block_size=1 << 24),
                parse_options=arrow_csv.ParseOptions(delimiter=separator),
                convert_options=arrow_csv.ConvertOptions(
                    include_columns=read_names, null_values=[], strings_can_be_null=False,
                    column_types={name: pa.dictionary(pa.int32(), pa.string()) for name in read_names if name in labels}))
        except pa.ArrowException:
            return None
        if read_names is not names:
            shared[(key, tuple(read_names))] = table
            table = table.select(names)
    for name in names:
        kind = table.schema.field(name).type
        if name in labels:
            continue
        if not (pa.types.is_integer(kind) or pa.types.is_floating(kind)) or table[name].null_count:
            return None
        if pa.types.is_floating(kind) and not compute.all(compute.is_finite(table[name])).as_py():
            return None
    frame = table.to_pandas(self_destruct=read_names is names)
    del table
    pa.default_memory_pool().release_unused()  # hand Arrow's freed CSV buffers back to the system
    if projection and "C" in frame:
        frame["C"] = True
    return frame


def _read_csv_frame(
    path: Path, recipe: Mapping[str, Any] | None, *, projection: bool, inferred_symbol: str | None = None,
) -> pd.DataFrame:
    """One CSV file's frame; a long-lived run worker reuses an unchanged file's earlier read."""
    from photontest.app_services.worker import run_cache
    return run_cache.frame(
        "csv", path, [recipe, projection, inferred_symbol],
        lambda: _read_csv_file(path, recipe, projection=projection, inferred_symbol=inferred_symbol),
    )


def _read_csv_file(
    path: Path, recipe: Mapping[str, Any] | None, *, projection: bool, inferred_symbol: str | None = None,
) -> pd.DataFrame:
    """Inspect the first record on the same open stream used for the only CSV read."""
    settings = _csv_recipe(recipe)
    number_format = str(settings.get("csvnumfmt", "Point")).strip().casefold()
    if number_format not in {"point", "comma"}:
        raise ArtifactValidationError("csvnumfmt must be Point or Comma")
    delimiter = str(settings.get("csvdelim", "Semicolon" if number_format == "comma" else "Comma")).strip().casefold()
    if delimiter not in {"comma", "semicolon", "tab"}:
        raise ArtifactValidationError("csvdelim must be Comma, Semicolon or Tab")
    separator = {"comma": ",", "semicolon": ";", "tab": "\t"}[delimiter]
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        first = next((row for row in csv.reader(stream, delimiter=separator) if row), None)
        if first is None:
            raise ArtifactValidationError(f"empty OHLCV CSV: {path}")
        stream.seek(0)
        ignored_positions: set[int] = set()
        if recipe is None:
            rename = {variant: target for name, target in _CSV_COLUMN_NAMES.items()
                      for variant in (name, name.title())}
            columns = [rename.get(name, name) for name in first]
            header = 0
        else:
            fields = str(settings.get("csvfields") or "Auto").strip()
            detected = [_CSV_COLUMN_NAMES.get(name.strip().casefold(), name.strip()) for name in first]
            header_fields = {"date", "C"}
            header = 0 if header_fields.issubset(detected) else None
            if fields.casefold() == "auto":
                columns = ([_CSV_COLUMN_NAMES.get(name.strip().casefold(), name.strip()) for name in first]
                           if header == 0 else (["date", "O", "H", "L", "C", "V"] if inferred_symbol is not None
                                              else ["date", "symbol", "O", "H", "L", "C", "V"]))
            else:
                field_names = fields.split(",")
                if any(name.strip().casefold() in {"o", "h", "l", "c", "v"} for name in field_names):
                    raise ArtifactValidationError("CSVFields does not accept OHLCV short-name aliases")
                ignored_positions = {i for i, name in enumerate(field_names) if not name.strip()}
                columns = [_CSV_COLUMN_NAMES.get(name.strip().casefold(), name.strip())
                           if name.strip() else f"__ignored_{i}"
                           for i, name in enumerate(field_names)]
        required = {"date", "C"}
        if recipe is None:
            required.update({"O", "H", "L", "V"})
        if inferred_symbol is None:
            required.add("symbol")
        missing = sorted(required - set(columns))
        if missing:
            label = "CSVFields" if recipe is not None and settings.get("csvfields") else "OHLCV CSV"
            raise ArtifactValidationError(f"{label} missing columns: {', '.join(missing)}")
        skiprows = 0
        labels = first if header == 0 else None
        no_close = 0
        if recipe is not None:
            reader = csv.reader(stream, delimiter=separator)
            previous_line = 0
            for row in reader:
                row_start = previous_line
                previous_line = reader.line_num
                if not row:
                    continue
                detected = [_CSV_COLUMN_NAMES.get(name.strip().casefold(), name.strip()) for name in row]
                if fields.casefold() == "auto" and header_fields.issubset(detected):
                    columns = detected
                position = columns.index("date")
                try:
                    valid_date = position < len(row) and pd.notna(pd.to_datetime(row[position], errors="raise", format="mixed"))
                except (TypeError, ValueError):
                    valid_date = False
                if valid_date:
                    close_position = columns.index("C")
                    if close_position >= len(row) or not row[close_position].strip():
                        no_close += 1
                        continue
                    first = row
                    skiprows = row_start
                    break
                price_positions = [columns.index(name) for name in ("O", "H", "L", "C") if name in columns]
                if len(row) > max(price_positions):
                    prices = [row[i].replace(",", "") if number_format == "point"
                              else row[i].replace(".", "").replace(",", ".") for i in price_positions]
                    if pd.to_numeric(pd.Series(prices), errors="coerce").notna().all():
                        raise ArtifactValidationError(f"invalid Date value in OHLCV CSV at row {row_start + 1}")
                if len(row) > 1:
                    labels = row
            else:
                raise ArtifactValidationError("CSVFields found no valid Date/data records")
            while len(columns) > len(first) and len(columns) - 1 in ignored_positions:
                columns.pop()
            if len(columns) < len(first):
                for i in range(len(columns), len(first)):
                    if labels is not None and i < len(labels) and labels[i].strip():
                        columns.append(labels[i].strip())
                    else:
                        columns.append(f"__ignored_{i}")
                        ignored_positions.add(i)
            header = None
            stream.seek(0)
        meaningful = [name for i, name in enumerate(columns) if i not in ignored_positions]
        if len(meaningful) != len(set(meaningful)):
            raise ArtifactValidationError("CSVFields contains duplicate fields")
        short_first = len(columns) > len(first)
        if short_first and any(name not in {"O", "H", "L", "V"} and i not in ignored_positions
                               for i, name in enumerate(columns[len(first):], start=len(first))):
            raise ArtifactValidationError("CSVFields count does not match the CSV record width")
        positions = [i for i, name in enumerate(columns)
                     if (name in ({"date", "time", "symbol", "C"} if recipe is not None else {"date", "time", "symbol"})
                         if projection else i not in ignored_positions)]
        converters = ({"C": lambda value: value is not None and bool(str(value).strip())}
                      if projection and recipe is not None else {})
        # Python's reader pads a short first row; the usual C reader keeps the
        # fast narrow projection and file-local row order.
        usecols = (lambda name: name in {columns[i] for i in positions}) if short_first else positions
        frame = None
        if recipe is not None and number_format == "point" and not short_first and skiprows <= 1:
            frame = _read_clean_csv(path, columns, positions, separator=separator, skiprows=skiprows,
                                    projection=projection,
                                    full_positions=[i for i in range(len(columns)) if i not in ignored_positions])
        if frame is None:
            frame = pd.read_csv(stream, header=header, skiprows=skiprows, names=columns, usecols=usecols,
                                sep=separator, decimal="," if number_format == "comma" else ".",
                                engine="python" if short_first else "c", converters=converters,
                                keep_default_na=recipe is None,
                                dtype={name: str for name in columns if name in {"date", "time", "symbol"}})
    if inferred_symbol is not None:
        frame["symbol"] = inferred_symbol
    elif recipe is not None:
        frame["symbol"] = _map_distinct(frame["symbol"], normalize_csv_symbol)
    if recipe is not None:
        admitted = frame["C"] if projection else ~_csv_blank(frame["C"])
        if not admitted.all():
            no_close += int((~admitted.astype(bool)).sum())
            frame = frame.loc[admitted].copy()
        if no_close:
            frame.attrs["no_close"] = no_close
    if recipe is not None and not projection:
        for name in ("O", "H", "L"):
            if name not in frame.columns:
                frame[name] = np.nan
        if "V" not in frame.columns:
            frame["V"] = 0
        for name in ("C", "O", "H", "L", "V"):
            values = frame[name]
            blank = _csv_blank(values)
            if not pd.api.types.is_numeric_dtype(values):
                values = values.astype(str)
                mark, right = (",", "Comma") if number_format == "point" else (".", "Point")
                bad = values.str.contains(rf"^\s*0\{mark}|\{mark}(?:\d{{0,2}}|\d{{4,}})\s*$", regex=True) & ~blank
                if bad.any():  # thousands stand in groups; only the last one shows a decimal mark
                    raise ArtifactValidationError(f"{values[bad].iloc[0].strip()!r} uses {mark!r} as the decimal mark: write "
                                                  f"CSVNumFmt: {right} and CSVDelim: {delimiter.title()} in the Import section")
                if number_format == "point":
                    values = values.str.replace(",", "", regex=False)
                else:
                    values = values.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
                parsed = pd.to_numeric(values, errors="coerce")
                invalid = parsed.isna() & ~blank
                if invalid.any():
                    row = int(frame.index[np.flatnonzero(invalid.to_numpy())[0]]) + skiprows + 1
                    raise ArtifactValidationError(f"invalid {name} value in OHLCV CSV at row {row}")
                values = parsed
            if name != "C" and blank.any():
                replacement = {"O": frame["C"], "V": 0}
                if name in {"H", "L"}:
                    replacement[name] = frame[["O", "C"]].max(axis=1) if name == "H" else frame[["O", "C"]].min(axis=1)
                values = values.where(~blank, replacement[name])
            frame[name] = values
    return frame


def _is_yahoo(settings: Mapping[str, Any]) -> bool:
    """Whether an Import recipe names Yahoo Finance (``DataSource: Yahoo``)."""
    return str(settings.get("datasource") or "").split("{")[0].strip().casefold() == "yahoo"


def _read_csv_inputs(path: Path, recipe: Mapping[str, Any] | None, *, projection: bool) -> pd.DataFrame:
    settings = _csv_recipe(recipe)
    if _is_yahoo(settings):
        from photontest.data import load_saved_yahoo, yahoo_symbols

        bars = load_saved_yahoo(yahoo_symbols(path), long_history=_csv_literal_flag(settings, "longhistory"))
        return bars.reset_index()[["date", "symbol", *([] if projection else "OHLCV")]]
    if not path.is_dir() and not settings.get("datapath"):
        return _read_csv_frame(path, recipe, projection=projection)
    if recipe is None:
        raise ArtifactValidationError("CSV directories require an explicit Import DataPath recipe")
    paths = settings.get("datapath") or [str(path)]
    if isinstance(paths, str):
        paths = [paths]
    groups: list[list[pd.DataFrame]] = []
    spellings: dict[str, str] = {}
    for raw in paths:
        folder = (_resolve_import_recipe_path(raw, Path(settings["sourcepath"])) if settings.get("sourcepath")
                  else Path(raw).expanduser().resolve())
        if not folder.is_dir():
            raise ArtifactValidationError(f"missing DataPath folder: {folder}")
        files = sorted((item for item in folder.iterdir() if item.is_file() and item.suffix.casefold() == ".csv"),
                       key=lambda item: item.name.casefold())
        if not files:
            raise ArtifactValidationError(f"DataPath has no CSV files: {folder}")
        frames = []
        for item in files:
            symbol = spellings.setdefault(normalize_csv_symbol(item.stem), item.stem)
            frames.append(_read_csv_frame(item, recipe, projection=projection, inferred_symbol=symbol))
        groups.append(frames)
    if settings.get("csvfile"):
        csvfile = (_resolve_import_recipe_path(settings["csvfile"], Path(settings["sourcepath"])) if settings.get("sourcepath")
                   else Path(settings["csvfile"]).expanduser().resolve())
        file_frame = _read_csv_frame(csvfile, recipe, projection=projection)
        source_order = [key for key in settings if key in {"csvfile", "datapath"}]
        # One symbol across a folder and this file is one instrument, spelled as its first declared source spells it
        # (controls c1, c2).
        if source_order.index("csvfile") < source_order.index("datapath"):
            spelled = {normalize_csv_symbol(symbol): symbol for symbol in file_frame["symbol"].unique()}
            groups = [[frame.assign(symbol=frame["symbol"].map(lambda symbol: spelled.get(normalize_csv_symbol(symbol), symbol)))
                       for frame in frames] for frames in groups]
            groups.insert(0, [file_frame])
        else:
            groups.append([file_frame.assign(symbol=file_frame["symbol"].map(
                lambda symbol: spellings.get(normalize_csv_symbol(symbol), symbol)))])
    # Later declared sources replace overlapping bars, while file-local duplicates
    # still belong to their first authored row and untouched dates remain.
    out = pd.concat([frame for frames in reversed(groups) for frame in frames], ignore_index=True)
    out.attrs = {name: total for name, total in (
        ("no_close", sum(frame.attrs.get("no_close", 0) for frames in groups for frame in frames)),
        ("overlapping_sources", len(groups) > 1)) if total}
    return out


def _apply_csv_import_bounds(frame: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    if not settings.get("startdate") and not settings.get("enddate"):
        return frame
    from photontest.rts_import import _normalize_rts_date

    dates = frame["date"]
    keep = np.ones(len(frame), dtype=bool)
    for key, sentinel in (("startdate", "earliest"), ("enddate", "latest")):
        raw = settings.get(key)
        if raw in (None, "") or str(raw).strip().casefold() == sentinel:
            continue
        if (str(settings.get("dateinput", "MDY")).strip().upper() == "DMY"
                and re.fullmatch(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}", str(raw).strip())):
            raise ArtifactValidationError(f"DateInput inheritance for Import {key} is unsettled")
        bound = _normalize_rts_date(str(raw), date_input=str(settings.get("dateinput") or "MDY"))
        if bound is None:
            raise ArtifactValidationError(f"Import {key} has an unsupported date: {raw!r}")
        comparison = dates.dt.tz_localize(None)
        if len(bound) == 10:
            comparison = comparison.dt.normalize()
        keep &= comparison >= pd.Timestamp(bound) if key == "startdate" else comparison <= pd.Timestamp(bound)
    return frame.loc[keep]


def _csv_literal_flag(settings: Mapping[str, Any], key: str) -> bool:
    value = settings.get(key)
    if value is None:
        return False
    text = str(value).strip().casefold()
    if text == "partial" and _is_yahoo(settings):
        return False  # an unfinished bar is never loaded
    if text not in {"true", "false"}:
        raise ArtifactValidationError(f"Import {key} must be literal True or False")
    return text == "true"


def _normalize_csv_date_tokens(values: pd.Series, date_format: str, *, date_input: Any = None) -> pd.Series:
    from photontest.rts_import import _normalize_rts_date

    def normalize(raw: Any) -> str:
        token = raw.strip() if isinstance(raw, str) else raw
        numeric_date = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}", str(token))
        if (str(date_input).strip().upper() == "DMY" and not date_format and numeric_date
                and int(numeric_date.group(1)) <= 12 and int(numeric_date.group(2)) <= 12):
            raise ArtifactValidationError("DateInput inheritance for Import CSV dates is unsettled; use CSVDateFmt")
        value = _normalize_rts_date(str(token), date_input=date_format or "MDY")
        if value is None:
            # Keep supported ISO timestamp/zone spelling on the existing pandas
            # timestamp path; script constants deliberately have a narrower type.
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?", str(token)):
                value = str(token)
            else:
                raise ArtifactValidationError(f"invalid Date value in OHLCV CSV: {token!r}")
        return value
    return _map_distinct(values, normalize)


def _before_either_way(first: str, second: str, year: str, cutoff: Any) -> bool:
    """Whether the numeric date ``first/second/year`` is a day before ``cutoff`` (a date) in every way it reads:
    day first or month first, and a two-digit year in either century. A reading that is no valid day does not count;
    with none valid it is False."""
    import datetime

    years = [int(year)] if len(year) != 2 else [1900 + int(year), 2000 + int(year)]
    found = []
    for day, month in ((int(first), int(second)), (int(second), int(first))):
        for value in years:
            try:
                found.append(datetime.date(value, month, day))
            except ValueError:
                continue
    return bool(found) and all(day < cutoff for day in found)


def _undeclared_csv_day_first(dates: pd.Series, holdout_start: str | None = None) -> bool:
    """Whether a CSV with no declared format writes its numeric dates day first.

    One order holds for the whole file (row-by-row parsing put 01/02 in January and 13/02 in February). A part above
    12 settles it. A file that proves both orders is refused; one that proves neither stays month-first, with a warning.
    With a sealed holdout (``holdout_start``) only dates before it in every reading count (``_before_either_way``),
    so a sealed row cannot change how the visible rows are read (Codex final review: one sealed 13/01 row turned a
    month-first history day-first).
    """
    parts = pd.Series(dates.astype(str).unique()).str.extract(
        r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?!\d)").dropna()
    if holdout_start is not None and not parts.empty:
        cutoff = pd.Timestamp(str(holdout_start)).date()
        parts = parts[[_before_either_way(*row, cutoff) for row in parts.itertuples(index=False)]]
    parts = parts[[0, 1]].astype(int)
    if parts.empty:
        return False
    day_first, month_first = bool((parts[0] > 12).any()), bool((parts[1] > 12).any())
    if day_first and month_first:
        raise ArtifactValidationError("CSV dates mix day-first and month-first rows; "
                                      "declare CSVDateFmt: MDY or DMY, or write YYYY-MM-DD")
    if not day_first and not month_first:
        warnings.warn("CSV dates fit both month-first and day-first; read as month-first (MDY). "
                      "Declare CSVDateFmt: DMY if the file is day-first, or write YYYY-MM-DD (a DataValueFile has no CSVDateFmt).", stacklevel=2)
    return day_first


def _csv_day_first(dates: pd.Series, date_format: str, holdout_start: str | None = None) -> bool:
    """Whether a CSV read without an Import recipe writes its numeric dates day first: as declared (``date_format``,
    ``CSVDateFmt`` upper-cased, or empty), else as its own dates show (``_undeclared_csv_day_first``). The bar loader
    and the test-window reader (``rts_import._source_dates_symbols``) both ask here, so the test window is read from
    the same dates as the bars, and with a sealed holdout from the visible rows alone."""
    return date_format == "DMY" if date_format else _undeclared_csv_day_first(dates, holdout_start)


def load_ohlcv_csv(
    path: str | Path,
    *,
    bar_times: str | None = None,
    source_bar_size: str | None = None,
    csv_date_format: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    projection: bool = False,
    _window_dates_only: bool = False,
    holdout_start: str | None = None,
) -> pd.DataFrame:
    """Load one CSV through the generic or explicitly authored RTS recipe.

    Projection admits identical date/symbol rows without materializing prices.
    The test-window mapper can request distinct dates when it needs no symbols.
    Source clocks retain their authored labels; shared clock preparation resolves
    actual period ends. Only RTS recipes normalize symbols and duplicate keys.
    A large single file's bars are kept in the CSV load cache (``photontest.csv_cache``)
    after a full load that raised and warned nothing; a later load of the unchanged file
    with the same settings, or its projection, reads them there. SymInfo prices and the
    frame's attributes are applied after every load.
    ``holdout_start`` (a sealed holdout) leaves out the rows from that date on before any row rule, as on the file
    cut there, so ``RemoveLatest`` drops the last day before it; with no row left it raises.
    """
    settings = _csv_recipe(recipe)
    if settings.get("excludeif") not in (None, ""):
        raise ArtifactValidationError("Import ExcludeIf is refused: terminal-history selection introduces look-ahead")
    date_format = str(csv_date_format or settings.get("csvdatefmt") or "").strip().upper()
    if date_format not in {"", "MDY", "DMY"}:
        raise ArtifactValidationError("CSVDateFmt must be MDY or DMY for local CSV imports")
    has_symbol_lists = settings.get("includelist") is not None or settings.get("excludelist") is not None
    single_file = not settings.get("datapath") and not _is_yahoo(settings) and not Path(path).is_dir()
    # Every setting the bars depend on, a keyword winning over the recipe as below. An entry is written only by a
    # full load of the same file and settings that raised nothing (a projection checks less), so a hit skips the
    # checks of _build_ohlcv_frame; SymInfo prices and attributes below apply on every load.
    cache_key = csv_cache.make_cache_key(Path(path), {
        "recipe": None if recipe is None else settings, "date_format": date_format,
        "bar_times": bar_times or settings.get("bartimes"), "bar_size": source_bar_size or settings.get("barsize"),
        **({} if holdout_start is None else {"holdout_start": str(holdout_start)}),
    }) if single_file and not has_symbol_lists else None
    cached = (csv_cache.read_cached_frame(cache_key, projection=projection,
                                          window_dates_only=_window_dates_only and recipe is not None)
              if cache_key is not None else None)
    if cached is not None:
        out, meta = cached
        has_time = bool(meta["has_time"])
        if meta.get("notes") and not projection:
            out.attrs["import_notes"] = list(meta["notes"])
        compact_window = _window_dates_only and projection and recipe is not None and has_time
    elif cache_key is None or projection:
        out, has_time, compact_window = _build_ohlcv_frame(
            path, recipe, settings, date_format, bar_times, source_bar_size, projection, _window_dates_only,
            has_symbol_lists, single_file, holdout_start)
    else:
        # A load that warned is not kept, so every load of the file warns as this one did (also when it then fails).
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.simplefilter("ignore", ResourceWarning)  # Python's own clean-up, of whatever ran before
                out, has_time, compact_window = _build_ohlcv_frame(
                    path, recipe, settings, date_format, bar_times, source_bar_size, projection, _window_dates_only,
                    has_symbol_lists, single_file, holdout_start)
        finally:
            # Sent again as from the module that raised each one, so the caller's filters (by module too) and that
            # module's once-per-place record act as on an uncached load.
            modules = {getattr(module, "__file__", None): module for module in list(sys.modules.values())}
            for item in caught:
                module = modules.get(item.filename)
                warnings.warn_explicit(
                    item.message, item.category, item.filename, item.lineno, source=item.source,
                    module=getattr(module, "__name__", None),
                    registry=None if module is None else vars(module).setdefault("__warningregistry__", {}))
        if not caught:
            csv_cache.write_cached_frame(cache_key, out, has_time=has_time, notes=out.attrs.get("import_notes", ()))
    if compact_window:
        return out
    if not projection and (settings.get("syminfofile") or settings.get("syminfo")):
        from photontest.data_sources.symbol_info import foreign_currency_line, read_sym_info_files, normalize_sym_info_economics

        paths = settings.get("syminfofile") or settings.get("syminfo")
        paths = paths if isinstance(paths, list) else [paths]
        paths = [_resolve_import_recipe_path(value, Path(settings.get("sourcepath") or path))
                 for value in paths]
        economics = normalize_sym_info_economics(read_sym_info_files(paths))
        facts = {symbol: economics.get(normalize_csv_symbol(symbol)) or {} for symbol in out.index.levels[1]}
        out.attrs["symbol_currency"] = {**out.attrs.get("symbol_currency", {}), **{symbol: fact["currency"] for symbol, fact in facts.items() if "currency" in fact}}
        if line := foreign_currency_line(facts):
            out.attrs["import_currencies"] = line
            out.attrs["import_notes"] = [*out.attrs.get("import_notes", ()), line]
        factors = out.index.get_level_values("symbol").map(
            lambda symbol: economics.get(normalize_csv_symbol(symbol), {}).get("price_mult", 1.0))
        if np.any(np.asarray(factors) != 1):
            # Native CSV PriceMult divides OHLC only; generic Extra is not a price field.
            out[["O", "H", "L", "C"]] = out[["O", "H", "L", "C"]].div(np.asarray(factors), axis=0)
    if not projection:
        from photontest.data import widen_bar_ranges
        out = widen_bar_ranges(out, Path(path).name)
    source_timeframe = _normalize_source_bar_size(source_bar_size or settings.get("barsize"))
    if source_timeframe is not None or has_time:
        if source_timeframe is not None:
            out.attrs["timeframe"] = source_timeframe
        if has_time:
            out.attrs["bar_label"] = _normalize_bar_times(bar_times or settings.get("bartimes"))
            if infer_market_from_index(out.index) == "crypto":
                out.attrs["market"] = "crypto"
    return out


def _build_ohlcv_frame(
    path: str | Path,
    recipe: Mapping[str, Any] | None,
    settings: Mapping[str, Any],
    date_format: str,
    bar_times: str | None,
    source_bar_size: str | None,
    projection: bool,
    window_dates_only: bool,
    has_symbol_lists: bool,
    single_file: bool,
    holdout_start: str | None = None,
) -> tuple[pd.DataFrame, bool, bool]:
    """``load_ohlcv_csv``'s bars before SymInfo prices and attributes, whether the file has a Time column, and
    whether the frame is only the test window's distinct dates."""
    shared_csv = _SHARED_CSV_READS.get()
    shares = shared_csv is not None and single_file and recipe is not None
    # The projection keeps its parse under the identity seen before its read and the bar load looks it up under the
    # one seen after its read, so a file replaced during either read is parsed again.
    stat = Path(path).stat() if shares and projection else None
    frame = _read_csv_inputs(Path(path), recipe, projection=projection)
    if shares and not projection:
        stat = Path(path).stat()
    source_timeframe = _normalize_source_bar_size(source_bar_size or settings.get("barsize"))
    no_close, repeats, absent = frame.attrs.get("no_close", 0), None, []
    overlapping, rows = frame.attrs.get("overlapping_sources", False), len(frame) + no_close
    if "time" not in frame.columns and not _is_yahoo(settings):
        frame = _split_date_times(frame, source_timeframe)
    has_time = "time" in frame.columns
    date_cache_key = None
    cached_time_parse = None
    if stat is not None and has_time:
        date_cache_key = ("parsed_dates", str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino,
                          date_format, str(settings.get("dateinput") or ""), len(frame))
        if not projection:
            cached_time_parse = shared_csv.pop(date_cache_key, None)
    if recipe is not None and cached_time_parse is None:
        frame["date"] = _normalize_csv_date_tokens(frame["date"], date_format, date_input=settings.get("dateinput"))
    # A recipe already rewrote its dates as ISO text above, and pandas 3.1 applies dayfirst even to ISO text
    day_first = False if recipe is not None else _csv_day_first(frame["date"], date_format, holdout_start)
    deduplicate_on_sort = recipe is not None and not has_symbol_lists and single_file
    compact_window = False
    date_layout = None
    effective_bar_times = _normalize_bar_times(bar_times or settings.get("bartimes"))
    if has_time:
        if source_timeframe is None:
            raise ArtifactValidationError(
                "intraday CSV requires an explicit source bar size; refusing to infer fine resolution"
            )
        if cached_time_parse is not None:
            pair_codes, parsed = cached_time_parse
        else:
            try:
                # Each distinct date and time pair is parsed once; a long file repeats a few thousand of them.
                day_codes, days = _distinct_codes(frame["date"])
                clock_codes, clocks = _distinct_codes(frame["time"])
                clock_text = np.array([_normalize_csv_time(value) for value in clocks], dtype=object)
                day_codes = day_codes.astype(np.int64, copy=True)
                day_codes *= len(clocks)
                day_codes += clock_codes
                pair_codes, pairs = pd.factorize(day_codes)
                parsed = pd.to_datetime(
                    pd.Series(np.asarray(days, dtype=object)[pairs // len(clocks)], dtype=object).str.strip()
                    + " " + pd.Series(clock_text[pairs % len(clocks)], dtype=object),
                    errors="raise", format="mixed", dayfirst=day_first,
                )
            except (TypeError, ValueError) as exc:
                raise ArtifactValidationError(f"invalid Date/Time values in OHLCV CSV: {exc}") from exc
            if projection and date_cache_key is not None and shared_csv is not None:
                shared_csv[date_cache_key] = (pair_codes, parsed)
        compact_window = (window_dates_only and projection and recipe is not None and single_file
                          and not has_symbol_lists and pd.api.types.is_datetime64_any_dtype(parsed))
        if compact_window:
            # The test-window mapper only needs to know if a timestamp exists. All
            # admitted symbols at that timestamp share the same date filters.
            frame = pd.DataFrame({"date": parsed})
        elif (deduplicate_on_sort and pd.api.types.is_datetime64_any_dtype(parsed) and not parsed.hasnans
              and holdout_start is None
              and not any(settings.get(key) for key in ("startdate", "enddate", "noweekends", "removelatest"))):
            # Without row filters, derive the output date codes from the distinct
            # parsed timestamps without expanding and factorizing the Date column.
            codes, dates = _sorted_codes(parsed)
            date_layout = codes[pair_codes], dates
        else:
            frame["date"] = parsed.array.take(pair_codes)
    else:
        if effective_bar_times != "end":
            raise ArtifactValidationError("BarTimes: Start requires a CSV Time column")
        try:
            frame["date"] = pd.to_datetime(
                frame["date"].astype(object), errors="raise", format="mixed", dayfirst=day_first,
            ).dt.normalize()
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError(f"invalid Date values in OHLCV CSV: {exc}") from exc
    # A single file already normalized its symbol spellings on read. Its final stable
    # sort can also pick the first row of each key. Lists may rewrite the keys, and
    # directory imports may use filename spellings, so keep their earlier deduplication.
    if recipe is not None and not deduplicate_on_sort:
        date_codes = pd.factorize(frame["date"], use_na_sentinel=False)[0].astype(np.int64)
        symbol_codes, symbol_keys = pd.factorize(_map_distinct(frame["symbol"], normalize_csv_symbol),
                                                 use_na_sentinel=False)
        # A stable sort keeps each key's first file row first, so every later equal key is a repeat.
        keys = date_codes * len(symbol_keys) + symbol_codes
        by_key = np.argsort(keys, kind="stable")
        repeated = by_key[1:][keys[by_key[1:]] == keys[by_key[:-1]]]
        if repeated.size:
            if not projection and not overlapping:  # a later source replaces an earlier one's bars on purpose
                repeats = repeated.size, _repeat_line(frame, *_repeated_rows(keys))
            first = np.ones(len(frame), dtype=bool)
            first[repeated] = False
            frame = frame.loc[first]
    elif recipe is None:
        frame["symbol"] = frame["symbol"].astype(str)
    if holdout_start is not None:
        # Sealed rows go first, so no row rule (RemoveLatest above all) sees them (Codex M1 fix check 2).
        cutoff = pd.Timestamp(str(holdout_start)).normalize()
        if frame["date"].dt.tz is not None:
            cutoff = cutoff.tz_localize(frame["date"].dt.tz)
        frame = frame.loc[frame["date"] < cutoff]
        if frame.empty:
            raise ArtifactValidationError(f"no data before holdout_start {cutoff.date().isoformat()}")
    frame = _apply_csv_import_bounds(frame, settings)
    if has_symbol_lists:
        includes, excludes, _ = read_csv_symbol_lists(settings)
        symbols = _map_distinct(frame["symbol"], normalize_csv_symbol)
        keep = ~symbols.isin(excludes)
        if includes is not None:
            keep &= symbols.isin(includes)
        frame = frame.loc[keep].copy()
        if includes is not None:
            frame["symbol"] = symbols.loc[keep].map(includes)
        if frame.empty:
            raise ArtifactValidationError("Import CSV has no matching symbols/bars after list admission")
        absent = sorted(includes[name] for name in set(includes or {}) - set(symbols.unique()))
    if _csv_literal_flag(settings, "noweekends"):
        frame = frame.loc[frame["date"].dt.day_of_week < 5]
    if _csv_literal_flag(settings, "removelatest") and source_timeframe in {None, "1d"}:
        frame = frame.loc[frame["date"] != frame["date"].max()]
    if compact_window:
        return pd.DataFrame(index=pd.DatetimeIndex(frame["date"]).unique().sort_values()), has_time, True
    ordered = ([] if projection else ["O", "H", "L", "C", "V"]) + [
        c for c in frame.columns if c not in {"date", "time", "symbol", "O", "H", "L", "C", "V"}
    ]
    date_codes, dates = _sorted_codes(frame["date"]) if date_layout is None else date_layout
    symbol_codes, symbols = _sorted_codes(frame["symbol"])
    if date_codes.min(initial=0) < 0 or symbol_codes.min(initial=0) < 0:  # missing labels sort last in pandas
        out = frame.set_index(["date", frame["symbol"].astype(object).rename("symbol")])[ordered].sort_index()
        if deduplicate_on_sort:
            out = out.loc[~out.index.duplicated(keep="first")]
    else:
        keys = date_codes * len(symbols) + symbol_codes
        already_strict = len(keys) <= 1 or bool(np.all(keys[:-1] < keys[1:]))
        if already_strict:
            index = pd.MultiIndex(levels=[dates, symbols], codes=[date_codes, symbol_codes],
                                  names=["date", "symbol"], verify_integrity=False)
            out = pd.DataFrame({col: frame[col].array for col in ordered}, index=index, copy=False)
        else:
            order = np.argsort(keys, kind="stable")
            if deduplicate_on_sort:
                sorted_keys = keys[order]
                keep = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]] if len(order) else np.empty(0, dtype=bool)
                if not keep.all():
                    order = order[keep]
                    if not projection:
                        dates_now = pd.Series(np.asarray(dates)[date_codes], index=frame.index)
                        repeats = len(keep) - len(order), _repeat_line(frame.assign(date=dates_now), *_repeated_rows(keys))
            index = pd.MultiIndex(levels=[dates, symbols], codes=[date_codes[order], symbol_codes[order]],
                                  names=["date", "symbol"], verify_integrity=False)
            out = pd.DataFrame({col: frame[col].array.take(order) for col in ordered}, index=index, copy=False)
    out.attrs.update({name: frame.attrs[name] for name in ("yahoo_stale", "yahoo_quoted", "yahoo_missing", "yahoo_simulated", "symbol_currency") if name in frame.attrs})
    if notes := [] if projection else _import_notes(rows, no_close, repeats, absent):
        out.attrs["import_notes"] = notes
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        try:
            out[col] = pd.to_numeric(out[col])
        except (TypeError, ValueError):
            pass
    return out, has_time, False


def select_import_csv_recipe(
    imported_config: Mapping[str, Any],
    *,
    source_path: str | Path | None = None,
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select the declared input identity, never infer a source from its order."""
    source = imported_config.get("realtest_source")
    source = source if isinstance(source, Mapping) else {}
    csv_directives = {"csvfile", "csvfields", "csvdatefmt", "csvnumfmt", "csvdelim", "datapath", "includelist", "excludelist", "barsize", "bartimes", "syminfo", "syminfofile"}
    recipes = [_csv_recipe(item) for item in source.get("import_sources", [])
               if isinstance(item, Mapping)
               and ("datasource" in _csv_recipe(item) or csv_directives.intersection(_csv_recipe(item)))
               and re.fullmatch(r'(?:csv|yahoo)\s*(?:\{\s*"[^"{}]+"\s*\})?',
                                    str(_csv_recipe(item).get("datasource", "CSV")).strip(), re.I)]
    if len(recipes) > 1:
        selected = []
        data_path = data_path or imported_config.get("data_source")
        if data_path is not None:
            target = Path(data_path).resolve()
            for item in recipes:
                refs = ([item["csvfile"]] if item.get("csvfile") else []) + list(item.get("datapath", []))
                for ref in refs:
                    candidate = (_resolve_import_recipe_path(ref, Path(source_path)) if source_path
                                 else Path(str(ref)).resolve())
                    if candidate == target or (candidate.is_dir() and target.parent == candidate):
                        selected.append(item)
                        break
        if len(selected) != 1:
            raise ArtifactValidationError("multiple Import CSV recipes require one matching declared data identity")
        recipe = dict(selected[0])
    elif recipes:
        recipe = dict(recipes[0])
    else:
        imports = source.get("import_settings")
        recipe = {key: value for key, value in _csv_recipe(imports if isinstance(imports, Mapping) else {}).items()
                  if value not in (None, "")}
    if not recipe:
        return {}
    execution = source.get("execution_settings")
    raw_fields = execution.get("raw_fields") if isinstance(execution, Mapping) else {}
    raw_fields = raw_fields if isinstance(raw_fields, Mapping) else {}
    inherited_date_input = next((value for key, value in raw_fields.items() if str(key).casefold() == "dateinput"), "MDY")
    recipe.setdefault("dateinput", inherited_date_input)
    if source_path is not None:
        recipe["sourcepath"] = str(source_path)
    return recipe


def import_bar_size(source: Path, recipe: Mapping[str, Any], test_size: str | None, *, holdout_start: str | None = None) -> str | None:
    """The bar size of an Import that does not write one, read from the bars' times: None for a file without bars inside the day, and
    where ``test_size`` (the Settings BarSize) fits times that name no size by themselves, thin minutes for example."""
    from photontest.timeframe import bar_size
    from photontest.user_frame import _longest_symbols

    if not _may_hold_times(source, recipe):
        return None
    try:
        dates = load_ohlcv_csv(source, recipe=recipe, projection=True, source_bar_size="1m", holdout_start=holdout_start)
    except (ValueError, OSError):
        return None  # the load of the bars says what is wrong with the file
    symbols = _longest_symbols(dates)
    sizes = {bar_size(stamps) for stamps in symbols}
    if len(sizes) == 1 and (size := sizes.pop()) is not None:
        return None if size == "1d" else size
    minutes = pd.Series(np.concatenate([np.diff(times.asi8)[times[1:].normalize() == times[:-1].normalize()]
                                        for times in (stamps.as_unit("ns") for stamps in symbols)])) / 60e9
    fits = _SOURCE_TIMEFRAME_DELTAS.get(test_size or "")
    if minutes.empty or (fits is not None and test_size != "1d" and (minutes % (fits.total_seconds() / 60) == 0).all()):
        return None
    common = minutes.value_counts(normalize=True)
    if common.iloc[0] >= 0.75:
        raise CsvImportRefusal(f"The bars are {common.index[0]:g} minutes apart. PhotonTest reads bars of 1, 2, 5, 10, 15, 20 and 30 minutes "
                               "and of 1, 4 and 8 hours.")
    raise CsvImportRefusal(f"Write BarSize in Import: the bars are {' and '.join(f'{step:g}' for step in sorted(common.index[:2]))} minutes "
                           "apart.")


def import_lines(notes: Iterable[Any], data: pd.DataFrame | None) -> list[str]:
    """What a run and ``-check`` say about the file of an Import: the bar size read from its times, the rows left out,
    and that an order sheet leaves LongHistory out."""
    return [*(note.message for note in notes if note.level == "info" and note.path in (
                "_portfolio.import.BarSize", "_portfolio.import.LongHistory")),
            *(line for line in (() if data is None else data.attrs.get("import_notes", ()))
              if not _converts(notes) or line != data.attrs.get("import_currencies"))]


def _converts(notes: Iterable[Any]) -> bool:
    """The script has a Currency line."""
    return any(note.path == "_portfolio.settings.Currency" for note in notes)


def _may_hold_times(source: Path, recipe: Mapping[str, Any]) -> bool:
    """A look at the start of the file, so that a large daily one is not read once more."""
    if "time" in str(recipe.get("csvfields") or "").casefold():
        return True
    if source.is_dir():
        source = next((item for item in sorted(source.iterdir()) if item.suffix.casefold() == ".csv"), source)
    if not source.is_file():
        return False
    with source.open("rb") as handle:
        head = handle.read(65536).decode("utf-8", "replace")
    return bool(re.search(r"\d:\d\d", head) or re.search(r"\btime\b", head, re.I))


def load_import_csv(source: str | Path, source_metadata: Mapping[str, Any], options: Mapping[str, Any],
                    *, holdout_start: str | None = None) -> pd.DataFrame:
    """The bars of a script's Import section, by its own recipe."""
    recipe = {key.casefold(): value for key, value in
              select_import_csv_recipe({"realtest_source": source_metadata}, data_path=source).items()}
    fields = (source_metadata.get("execution_settings") or {}).get("raw_fields") or {}
    recipe.setdefault("dateinput", next((value for key, value in fields.items() if key.casefold() == "dateinput"), "MDY"))
    imported = source_metadata.get("import_settings") or {}
    return load_ohlcv_csv(source, recipe=recipe, bar_times=imported.get("bar_times") or options.get("bar_label"),
                          source_bar_size=(recipe.get("barsize") or imported.get("bar_size") or options.get("flexdata_timeframe")
                                           or options.get("timeframe")), holdout_start=holdout_start)


def _csv_loader_options(
    source_path: Path,
    manifest: Mapping[str, Any],
    imported_config: Mapping[str, Any],
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve parsed source facts independently of the test/decision clock."""
    options = manifest.get("engine_options")
    options = options if isinstance(options, Mapping) else {}
    recipe = select_import_csv_recipe(imported_config, source_path=source_path, data_path=data_path)
    source_bar_size = (manifest.get("source_bar_size") or manifest.get("source_timeframe")
                       or recipe.get("barsize"))
    bar_times = (manifest.get("source_bar_times") or manifest.get("bar_times")
                 or manifest.get("source_bar_label") or recipe.get("bartimes") or options.get("bar_label"))
    return {
        "source_bar_size": _normalize_source_bar_size(source_bar_size),
        "bar_times": _normalize_bar_times(bar_times),
        "csv_date_format": recipe.get("csvdatefmt"),
        "recipe": recipe or None,
    }


def _resolve_import_recipe_path(raw: Any, source_path: Path) -> Path:
    text = str(raw or "").strip().strip('"').replace("\\", "/")
    if text.casefold().startswith("?scriptpath?/"):
        text = text[len("?scriptpath?/"):]
    candidate = Path(text).expanduser()
    if candidate.is_absolute() or re.match(r"^[A-Za-z]:/", text):
        return candidate.resolve()
    return (source_path.parent / candidate).resolve()


def _validate_import_csv_recipe(
    source_path: Path,
    imported_config: Mapping[str, Any],
    data_path: Path,
) -> None:
    """Bind native CSV recipe metadata to the manifest-owned input file."""
    source = imported_config.get("realtest_source")
    source = source if isinstance(source, Mapping) else {}
    imports = source.get("import_settings")
    imports = imports if isinstance(imports, Mapping) else {}

    import_sources = source.get("import_sources")
    has_data_path = any(
        isinstance(item, Mapping)
        and any(key.casefold() == "datapath" and value not in (None, "", [])
                for key, value in item.items())
        for item in import_sources or []
    )
    if has_data_path or imports.get("datapath") not in (None, "", []):
        raise ArtifactValidationError(
            "Import DataPath cannot be used by the single-file fixture runner"
        )
    csv_file = imports.get("csv_file")
    if csv_file not in (None, ""):
        recipe_path = _resolve_import_recipe_path(csv_file, source_path)
        if recipe_path != data_path.resolve():
            raise ArtifactValidationError(
                "Import CSVFile does not match the fixture manifest data file: "
                f"{csv_file!r} -> {recipe_path}; manifest -> {data_path.resolve()}"
            )



def run_realtest_imported_case(request: RealTestExecutionRequest) -> RealTestExecutionResult:
    source_path = Path(request.source_path)
    manifest_path = Path(request.fixture_manifest_path)
    output_dir = Path(request.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_known_artifacts(output_dir)

    manifest = _read_manifest(manifest_path)
    _assert_source_identity(source_path, manifest)
    imported_config, import_notes = import_rts(source_path)
    if (imported_config.get("datasets") or {}).get("prices"):
        # The manifest names one trade-bar CSV and no price dataset: the run would trade on trade OHLC.
        raise ValueError(f"Prices: {imported_config['datasets']['prices']} is not supported by the frozen-fixture "
                         "runner (its manifest data is trade bars only); run the script with photontest -test")
    if (imported_config.get("datasets") or {}).get("cash"):
        # The manifest data is never bound to a dataset: the run would charge a stale or no funding column.
        raise ValueError("Funding: StoreValue is not supported by the frozen-fixture runner (its manifest data is "
                         "never bound to a catalog dataset); run the script with photontest -test")
    script = parse_rts_file(source_path)
    data_path = _resolve_manifest_path(manifest_path, manifest["data"])
    _validate_import_csv_recipe(source_path, imported_config, data_path)
    data = load_ohlcv_csv(
        data_path,
        **_csv_loader_options(source_path, manifest, imported_config, data_path),
    )
    options = _merged_engine_options(imported_config, manifest, request.engine_option_overrides)
    from photontest.data import bind_realtest_stock_data
    data = bind_realtest_stock_data(data, {**imported_config, "engine_options": options})
    if options.get("analysis_start") or options.get("analysis_end"):
        # Execution starts at analysis_start; source history before it still
        # feeds indicators. The engine does not crop input at analysis_end.
        dates = pd.DatetimeIndex(data.index.get_level_values("date")).tz_localize(None)
        keep = np.ones(len(data), dtype=bool)
        if imported_config.get("start_date"):
            keep &= dates >= pd.Timestamp(imported_config["start_date"])
        for end in (options.get("analysis_end"), imported_config.get("end_date")):
            if end:
                comparison_dates = dates.normalize() if len(str(end)) == 10 else dates
                keep &= comparison_dates <= pd.Timestamp(end)
        filtered = data.loc[keep].copy()
        from photontest.futures_identity import preserve_roll_costs_on_frame_filter
        preserve_roll_costs_on_frame_filter(data, filtered, authored=any(
            strategy.get("roll_cost") is not None and str(strategy["roll_cost"]).strip()
            for strategy in imported_config.get("strategies", [])))
        data = filtered
    data, data_profile_filter = _apply_data_profile_filter(data, manifest,
        authored_roll_cost=any(strategy.get("roll_cost") is not None
            and str(strategy["roll_cost"]).strip()
            for strategy in imported_config.get("strategies", [])))

    if any(note.level == "error" and str(note.path).startswith("_portfolio.data.")
           for note in import_notes):
        data_value_findings = []
    else:
        data, data_value_findings = _bind_data_value_files(
            data,
            source_path,
            script.data,
            data_items=script.data_items,
        )
    imported_config, config_findings = _apply_execution_config_overrides(
        imported_config,
        manifest=manifest,
        data_columns=list(data.columns),
    )
    data_requirements = _build_data_requirements(
        source_path=source_path,
        script=script,
        data=data,
        imported_config=imported_config,
    )
    audit_report = audit_rts_file(source_path)
    audit_findings = [asdict(finding) for finding in audit_report.findings]
    audit_findings = _apply_audit_overrides(
        audit_findings,
        manifest=manifest,
        data_value_findings=data_value_findings,
        config_findings=config_findings,
    )
    audit_findings = _dedupe_findings(
        [*audit_findings, *_data_requirement_findings(data_requirements)]
    )
    import_note_dicts = [asdict(note) for note in import_notes]

    blocked_reasons = [
        f"import error: {note.path}: {note.message}"
        for note in import_notes
        if note.level == "error"
        # Manifest-bound execution settings are adjudicated by the source audit and
        # explicit execution-config overrides below. Strategy/group lowering errors
        # have no such alternate authority and must stop execution.
        and not str(note.path).startswith("_portfolio.settings.")
        and _manifest_import_note_coverage(note, manifest) is None
    ]
    blocked_reasons.extend(
        [
            f"unsupported: {finding['construct']}: {finding['message']}"
            for finding in audit_findings
            if (
                finding.get("compatibility_class") == "unsupported"
                and finding.get("status") != "acknowledged"
            )
        ]
    )
    status = "blocked" if blocked_reasons else "completed"

    artifacts: dict[str, Path] = {}
    source_identity = file_identity(source_path, base_dir=ROOT).to_dict()
    data_identity = file_identity(data_path, base_dir=ROOT).to_dict()
    source_import = {
        "schema_version": SOURCE_IMPORT_SCHEMA_VERSION,
        "status": "blocked" if blocked_reasons else "imported",
        "source": source_identity,
        "fixture_id": manifest.get("fixture_id"),
        "imported_config": imported_config,
        "import_notes": import_note_dicts,
        "audit_summary": _summarize_findings(audit_findings),
        "audit_findings": audit_findings,
        "data_requirements": data_requirements,
        "data_profile_filter": data_profile_filter,
    }
    artifacts["source-import.json"] = write_json_artifact(output_dir / "source-import.json", source_import)

    source_ir = _build_source_ir(
        source_path,
        script,
        imported_config,
        status="blocked" if blocked_reasons else "compiled",
        blocked_reasons=blocked_reasons,
    )
    artifacts["source-ir.json"] = write_json_artifact(output_dir / "source-ir.json", source_ir)
    artifacts["warnings.json"] = write_json_artifact(
        output_dir / "warnings.json",
        {
            "warnings": import_note_dicts,
            "blocked_reasons": blocked_reasons,
            "data_requirements": data_requirements,
            "data_profile_filter": data_profile_filter,
        },
    )
    artifacts["rt_profile_manifest.json"] = write_json_artifact(
        output_dir / "rt_profile_manifest.json",
        _build_profile_manifest(
            manifest=manifest,
            source_identity=source_identity,
            data_identity=data_identity,
            data=data,
            source_logic_sha256=source_logic_sha256(script),
            imported_config=imported_config,
            data_requirements=data_requirements,
            data_profile_filter=data_profile_filter,
        ),
    )

    if status == "completed":
        try:
            results = _run_photon(
                imported_config,
                manifest,
                data,
                engine_option_overrides=request.engine_option_overrides,
            )
        except Exception as exc:  # noqa: BLE001 - evidence runner must preserve failures
            status = "failed"
            blocked_reasons.append(f"photon_execution_failed: {type(exc).__name__}: {exc}")
            artifacts["execution_error.json"] = write_json_artifact(
                output_dir / "execution_error.json",
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
        else:
            strategy_results = _strategy_results(results)
            reporting_data = data
            source_offset = int(strategy_results[0].get("source_bar_offset") or 0)
            if source_offset:
                # Analysis-window results rebase trade indices and equity to
                # this calendar; warmup remains in the execution input above.
                dates = pd.Index(data.index.get_level_values("date")).unique().sort_values()
                reporting_data = data.loc[data.index.get_level_values("date") >= dates[source_offset]]
            date_strings = _date_strings(reporting_data)
            trace_records = _allocator_trace_records(results)
            artifacts["source-trades.csv"] = _write_trades(output_dir / "source-trades.csv", strategy_results, date_strings)
            artifacts["source-stats.csv"] = _write_stats(
                output_dir / "source-stats.csv",
                strategy_results,
                date_strings,
                reporting_data,
                initial_capital=_initial_capital(manifest),
                start_idx=0 if source_offset else _explicit_start_idx(manifest),
            )
            artifacts["source-testlist.csv"] = _write_testlist(
                output_dir / "source-testlist.csv",
                strategy_results,
                initial_capital=_initial_capital(manifest),
            )
            if trace_records:
                artifacts["source-allocator-trace.csv"] = _write_allocator_trace(
                    output_dir / "source-allocator-trace.csv",
                    trace_records,
                    imported_config=imported_config,
                    manifest=manifest,
                )

    metadata = {
        "schema_version": RUN_METADATA_SCHEMA_VERSION,
        "status": status,
        "source": source_identity,
        "data": data_identity,
        "fixture_id": manifest.get("fixture_id"),
        "engine_options": _merged_engine_options(
            imported_config,
            manifest,
            request.engine_option_overrides,
        ),
        "data_profile_filter": data_profile_filter,
        "artifacts": {path.name: path.name for path in artifacts.values()},
        "blocked_reasons": blocked_reasons,
    }
    if request.run_metadata:
        metadata["diagnostic_metadata"] = _json_public_safe(dict(request.run_metadata))
    artifacts["run_metadata.json"] = write_json_artifact(output_dir / "run_metadata.json", metadata)

    return RealTestExecutionResult(
        status=status,
        output_dir=output_dir,
        artifact_paths={path.name: path for path in artifacts.values()},
        blocked_reasons=blocked_reasons,
    )


def _clear_known_artifacts(output_dir: Path) -> None:
    for name in KNOWN_RT_RUN_ARTIFACT_NAMES:
        path = output_dir / name
        if path.exists() and path.is_file():
            path.unlink()


def _read_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    validate_fixture_manifest(payload)
    return dict(payload)


def _resolve_manifest_path(manifest_path: Path, identity: Mapping[str, Any]) -> Path:
    raw_path = Path(str(identity.get("path") or ""))
    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append(manifest_path.parent / raw_path)
        candidates.append(ROOT / raw_path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise ArtifactValidationError(f"manifest file path does not exist: {raw_path}")


def _assert_source_identity(source_path: Path, manifest: Mapping[str, Any]) -> None:
    expected = dict(manifest.get("source") or {})
    actual = file_identity(source_path).to_dict()
    if expected.get("sha256") != actual["sha256"]:
        raise ArtifactValidationError("source identity does not match fixture manifest")


def _apply_data_profile_filter(
    data: pd.DataFrame,
    manifest: Mapping[str, Any],
    *, authored_roll_cost: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    profile_filter = manifest.get("data_profile_filter")
    if not isinstance(profile_filter, Mapping):
        return data, None

    input_dates = _date_strings(data)
    input_symbols = [str(s) for s in pd.Index(data.index.get_level_values("symbol")).unique().sort_values()]
    requested_symbols = _profile_filter_symbols(profile_filter)
    start_date = _profile_filter_date(profile_filter.get("start_date"))
    end_date = _profile_filter_date(profile_filter.get("end_date"))

    keep = pd.Series(True, index=data.index)
    if requested_symbols:
        keep &= pd.Index(data.index.get_level_values("symbol")).astype(str).isin(requested_symbols)
    if start_date is not None:
        keep &= pd.Index(data.index.get_level_values("date")) >= start_date
    if end_date is not None:
        keep &= pd.Index(data.index.get_level_values("date")) <= end_date

    filtered = data.loc[keep].copy().sort_index()
    if filtered.empty:
        raise ArtifactValidationError("data_profile_filter produced an empty dataset")

    from photontest.futures_identity import preserve_roll_costs_on_frame_filter
    preserve_roll_costs_on_frame_filter(data, filtered, authored=authored_roll_cost)
    output_dates = _date_strings(filtered)
    output_symbols = [str(s) for s in pd.Index(filtered.index.get_level_values("symbol")).unique().sort_values()]
    missing_symbols = sorted(set(requested_symbols) - set(input_symbols)) if requested_symbols else []
    excluded_symbols = sorted(set(input_symbols) - set(output_symbols))
    summary = {
        "status": "applied",
        "input_row_count": int(len(data)),
        "output_row_count": int(len(filtered)),
        "input_symbol_count": len(input_symbols),
        "output_symbol_count": len(output_symbols),
        "input_start_date": input_dates[0] if input_dates else None,
        "input_end_date": input_dates[-1] if input_dates else None,
        "output_start_date": output_dates[0] if output_dates else None,
        "output_end_date": output_dates[-1] if output_dates else None,
        "requested_symbol_count": len(requested_symbols),
        "requested_symbols_sample": _sample_values(requested_symbols),
        "missing_requested_symbol_count": len(missing_symbols),
        "missing_requested_symbols_sample": _sample_values(missing_symbols),
        "excluded_symbol_count": len(excluded_symbols),
        "excluded_symbols_sample": _sample_values(excluded_symbols),
        "start_date": start_date.date().isoformat() if start_date is not None else None,
        "end_date": end_date.date().isoformat() if end_date is not None else None,
        "reason": profile_filter.get("reason"),
    }
    return filtered, summary


def _profile_filter_symbols(profile_filter: Mapping[str, Any]) -> list[str]:
    raw = profile_filter.get("symbols")
    if raw in (None, ""):
        return []
    if isinstance(raw, str):
        symbols = [item.strip() for item in raw.split(",")]
    else:
        try:
            symbols = [str(item).strip() for item in raw]
        except TypeError as exc:
            raise ArtifactValidationError("data_profile_filter.symbols must be a list or comma-separated string") from exc
    return sorted({symbol for symbol in symbols if symbol})


def _profile_filter_date(value: Any) -> pd.Timestamp | None:
    if value in (None, ""):
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ArtifactValidationError(f"invalid data_profile_filter date: {value}")
    return pd.Timestamp(parsed).normalize()


def _sample_values(values: Sequence[str] | None, *, limit: int = 25) -> list[str] | None:
    if values is None:
        return None
    values_list = list(values)
    if len(values_list) <= limit:
        return values_list
    return values_list[:limit] + [f"<{len(values_list) - limit} more>"]


def _initial_capital(manifest: Mapping[str, Any]) -> float:
    raw = manifest.get("initial_capital", 100000.0)
    return float(raw if raw not in (None, "") else 100000.0)


def _explicit_start_idx(manifest: Mapping[str, Any]) -> int:
    opts = manifest.get("engine_options")
    if not isinstance(opts, Mapping) or "start_idx" not in opts:
        return 0
    try:
        return max(0, int(opts.get("start_idx") or 0))
    except (TypeError, ValueError):
        return 0


def _stats_groups_from_imported_groups(imported_config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    stats_groups: dict[str, dict[str, Any]] = {}
    groups = imported_config.get("groups")
    if not isinstance(groups, list):
        return stats_groups
    known_strategies = {
        str(strategy.get("name") or "").strip()
        for strategy in (imported_config.get("strategies") or [])
        if isinstance(strategy, Mapping) and str(strategy.get("name") or "").strip()
    }
    risk_keys = {
        "max_same_symbol",
        "max_same_category",
        "max_positions",
        "max_new_positions",
        "max_entries",
        "max_invested",
        "max_long_invested",
        "max_short_invested",
        "max_long_exposure",
        "max_short_exposure",
        "max_net_exposure",
        "max_gross_exposure",
    }
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        group_id = str(group.get("id") or group.get("name") or "").strip()
        if not group_id:
            continue
        max_same_symbol = group.get("max_same_symbol")
        max_same_category = group.get("max_same_category")
        has_risk_rule = any(key in group for key in risk_keys)
        try:
            max_same_symbol_int = int(max_same_symbol) if max_same_symbol is not None else 0
        except (TypeError, ValueError):
            max_same_symbol_int = 0
        membership_key = "strategies" if "strategies" in group else "members"
        members_raw = group.get(membership_key)
        if isinstance(members_raw, str):
            members: str | list[str] = members_raw.strip()
        elif isinstance(members_raw, list):
            members = [str(member).strip() for member in members_raw if str(member).strip()]
            if not has_risk_rule:
                # A formula-only RealTest group may name strategies outside the
                # imported slice. They contribute no positions here; cap-bearing
                # groups remain fail-closed in the compiler.
                members = [member for member in members if member in known_strategies]
        else:
            continue
        if not members and has_risk_rule:
            continue
        group_config: dict[str, Any] = {membership_key: members}
        if max_same_symbol_int > 0:
            group_config["max_same_symbol"] = max_same_symbol_int
        if max_same_category is not None:
            group_config["max_same_category"] = int(max_same_category)
        for cap_name in (
            "max_positions",
            "max_new_positions",
            "max_entries",
            "max_invested",
            "max_long_invested",
            "max_short_invested",
            "max_long_exposure",
            "max_short_exposure",
            "max_net_exposure",
            "max_gross_exposure",
        ):
            if cap_name in group:
                group_config[cap_name] = group[cap_name]
        stats_groups[group_id] = group_config
    return stats_groups


def _with_script_columns(script_options: Mapping[str, Any] | None, given: Mapping[str, Any] | None) -> dict[str, Any]:
    """``given`` engine options to lay over a script's; given ``feature_providers`` are added after the script's
    ``Column(...)`` items (``photontest.columns``) instead of replacing them. A given ``None`` or ``""`` adds none."""
    from photontest.columns import is_script_column_spec

    given = dict(given or {})
    script = [spec for spec in (script_options or {}).get("feature_providers") or [] if is_script_column_spec(spec)]
    if script and "feature_providers" in given:
        extra = given["feature_providers"]
        extra = ([] if extra is None or extra == "" else [extra] if isinstance(extra, (str, Mapping))
                 else list(extra))
        given["feature_providers"] = [*script, *(spec for spec in extra if spec not in script)]
    return given


def _causal_check_off_lines(results: Sequence[Mapping[str, Any]], *, learn: bool = True) -> tuple[str, ...]:
    """The engine's info lines for the RTS notes the CLI and MCP summaries show: the look-ahead check off or passed and,
    unless ``learn`` is False, the Learn step's notes (handlers named ``learn_...``, for example a row cap or pending
    labels), what a weights book asked for and the account did not hold (``weights_...``), entries lost for want of a
    next bar, and an EntrySkip that could not be read."""
    unread = 'EntrySkip of {strategy} could not be read, so its entries were skipped: {message}'
    said = tuple(dict.fromkeys(unread.format_map(detail) if detail.get('handler') == 'entry_skip_eval' else str(detail.get('message', ''))
                               for result in results
                               for detail in result.get('build_warning_details') or ()
                               if detail.get('handler') in ('causal_check_off', 'causal_check_passed', 'entry_skip_eval')
                               or learn and str(detail.get('handler') or '').startswith(('learn_', 'weights_', 'dropped_entries', 'data_notice'))))
    return said + tuple(dict.fromkeys(result['tests_only'] for result in results if result.get('tests_only')))


def _learn_optimize_lines(config: Mapping[str, Any]) -> tuple[str, ...]:
    """The -optimize run note of a script with Learn items: every candidate fits its models again."""
    from photontest.learn.spec import learn_aliases

    aliases = learn_aliases(config.get('engine_options'))
    if not aliases:
        return ()
    return ("Learn " + ", ".join(f"'{alias}'" for alias in aliases) + " trains for every candidate and window; "
            "fits with the same training rows are reused from the fit store",)


def _engine_options(imported_config: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    opts = dict(imported_config.get("engine_options") or {})
    opts.update(_with_script_columns(opts, manifest.get("engine_options")))
    for key in ("data_definitions", "sessions", "include_lists"):
        if imported_config.get(key):
            opts.setdefault(key, dict(imported_config[key]))
    opts["engine"] = "photon"
    opts.setdefault("allocator_mode", "realtest")
    opts.setdefault("selector_mode", "realtest")
    opts.setdefault("shared_cash", True)
    opts.setdefault("liquidate_on_end", True)
    opts.setdefault("exit_time", "next_open")
    if bool(opts.get("include_allocator_debug", False)) and not opts.get("trace_strategies"):
        strategy_names = [str(s.get("name")) for s in imported_config.get("strategies", []) if isinstance(s, Mapping)]
        opts["trace_strategies"] = strategy_names
    if imported_config.get("library"):
        opts["library"] = dict(imported_config.get("library") or {})
    if imported_config.get("parameters"):
        opts["parameters"] = dict(imported_config.get("parameters") or {})
    manifest_opts = manifest.get("engine_options") or {}
    if "rt_use_available_bars" not in manifest_opts and "use_available_bars" not in manifest_opts:
        realtest_source = imported_config.get("realtest_source")
        realtest_source = realtest_source if isinstance(realtest_source, Mapping) else {}
        import_settings = realtest_source.get("import_settings")
        source_use_available_bars = (
            import_settings.get("use_available_bars")
            if isinstance(import_settings, Mapping)
            else None
        )
        execution_settings = realtest_source.get("execution_settings")
        raw_settings = (execution_settings.get("raw_fields") if isinstance(execution_settings, Mapping) else None) or {}
        settings_authored = any(str(key).casefold() == "useavailablebars" for key in raw_settings)
        if "rt_use_available_bars" not in opts and "use_available_bars" not in opts:
            # Omitted UseAvailableBars means False (RealTest's default) for
            # base and Library windows alike, as rts_import resolves it.
            use_available_bars = bool(source_use_available_bars)
            opts["rt_use_available_bars"] = use_available_bars
            opts["use_available_bars"] = use_available_bars
            opts["rt_library_use_available_bars"] = use_available_bars
            opts.setdefault("rt_execution_warmup", False)
        if not settings_authored:
            opts.setdefault("rt_library_nan_if_condition", source_use_available_bars is None)
    imported_stats_groups = _stats_groups_from_imported_groups(imported_config)
    opts.setdefault("stats_groups", imported_stats_groups)
    if not opts["stats_groups"]:
        opts.pop("stats_groups", None)
    if any(
        any(key in group for key in (
            "max_positions", "max_new_positions", "max_invested",
            "max_long_invested", "max_short_invested", "max_long_exposure",
            "max_short_exposure", "max_net_exposure", "max_gross_exposure",
        ))
        for group in imported_stats_groups.values()
    ):
        opts.setdefault("rt_group_caps", True)
    return opts


_SEPARATE_ACTION_POLICIES = {"separate_actions", "separate_cash_actions", "raw_with_separate_actions"}


def _merged_engine_options(
    imported_config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    options = _engine_options(imported_config, manifest)
    authored = (imported_config.get("engine_options") or {}).get("calendar")
    for given in (manifest.get("engine_options") or {}, overrides or {}):
        if authored is not None and given.get("calendar") not in (None, authored):
            raise ValueError(f"Settings Calendar is {authored!r} but engine option calendar is "
                             f"{given['calendar']!r}; give one value or the same value both ways")
    raw_settings = ((imported_config.get("realtest_source") or {}).get("execution_settings") or {}).get("raw_fields") or {}
    dividends = next((value for key, value in raw_settings.items() if str(key).casefold() == "dividends"), None)
    if str(dividends).strip().casefold() == "true":
        for given in (manifest.get("engine_options") or {}, overrides or {}):
            policy = given.get("corporate_action_policy")
            if policy is not None and str(policy).strip().casefold() not in _SEPARATE_ACTION_POLICIES:
                raise ValueError(f"Settings Dividends is True but engine option corporate_action_policy is "
                                 f"{policy!r}; remove one of them")
    if overrides:
        options.update(_with_script_columns(imported_config.get("engine_options"), overrides))
    return options


def _json_public_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_public_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_public_safe(item) for item in value]
    return repr(value)


def _strategy_from_dict(payload: Mapping[str, Any], *, parameters: Mapping[str, Any]) -> AdvancedStrategy:
    # Every public init field of the strategy class passes through, so a new field cannot be dropped silently
    # (W5 #22b: a hand list lost qty_final). ``parameters`` is bound explicitly below; importer metadata such as
    # ``strategy_type`` is not a field and stays out.
    fields = {item.name for item in dataclass_fields(AdvancedStrategy)
              if item.init and item.name != "parameters" and not item.name.startswith("_")}
    kwargs = {key: payload[key] for key in fields if key in payload}
    kwargs = {**({"entry_setup": "", "exit_rule": ""} if payload.get("position_mode") == "target" else {}), **kwargs}
    kwargs.setdefault("entry_setup", "False")
    kwargs.setdefault("exit_rule", "False")
    kwargs.setdefault("side", "long")
    kwargs.setdefault("qty_type", "percent")
    kwargs.setdefault("quantity", 0.2)
    if (
        kwargs["quantity"] == 0
        and str(kwargs.get("position_mode") or "orders").strip().lower() == "orders"
    ):
        kwargs["quantity"] = 1.0
        if not str(kwargs.get("quantity_expr") or "").strip():
            kwargs["quantity_expr"] = "0"
    kwargs["parameters"] = dict(parameters)
    return AdvancedStrategy(**kwargs)


def _engine_call_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """The engine's options without the FlexData loader keys (``flexdata_market``, ``flexdata_kwargs``, ...),
    which stay on the load request. Other keys the engine does not know (``symbols_exclude``) still reach it and are
    refused there, since a secondary timeframe source would not apply them."""
    from photontest.app_services.adapters.photontest_adapter import _ADAPTER_ONLY_ENGINE_OPTION_KEYS
    from photontest.engine.options import _PHOTON_ALLOWED_KEYS

    return {key: value for key, value in options.items()
            if not (key.startswith("flexdata_") and key in _ADAPTER_ONLY_ENGINE_OPTION_KEYS)
            or key in _PHOTON_ALLOWED_KEYS}


def _run_photon(
    imported_config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    data: pd.DataFrame,
    *,
    engine_option_overrides: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    parameters = imported_config.get("parameters") if isinstance(imported_config.get("parameters"), Mapping) else {}
    strategies = [
        _strategy_from_dict(strategy, parameters=parameters)
        for strategy in _rts_bind_cash_in_out(imported_config, data)
        if isinstance(strategy, Mapping)
    ]
    options = _photon_options(imported_config, manifest, engine_option_overrides)
    raw = run_backtest_advanced_fast(
        strategies[0] if len(strategies) == 1 else strategies,
        data,
        initial_capital=_initial_capital(manifest),
        options=options,
    )
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    if isinstance(raw, Mapping):
        return [dict(raw)]
    raise ArtifactValidationError("Photon engine returned an unsupported result shape")


def _photon_options(imported_config: Mapping[str, Any], manifest: Mapping[str, Any],
                    engine_option_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """The engine options ``_run_photon`` runs an imported config with."""
    options = _merged_engine_options(imported_config, manifest, engine_option_overrides)
    if options.get("tf_data"):
        from photontest.app_services.adapters.photontest_adapter import load_timeframe_sources
        from photontest.app_services.domain.models import RunSpec
        source_spec = RunSpec(
            portfolio_name=str(imported_config.get("name") or "ImportedRTS"),
            data_source=str(imported_config.get("data_source") or ""),
            start_date=str(imported_config.get("start_date") or ""),
            end_date=str(imported_config.get("end_date") or ""),
            engine_options={"tf_data": options["tf_data"]},
        )
        options["tf_data"] = load_timeframe_sources(source_spec)
    return _engine_call_options(options)


def _date_strings(data: pd.DataFrame) -> list[str]:
    dates = pd.Index(data.index.get_level_values("date")).unique().sort_values()
    return [pd.Timestamp(date).date().isoformat() for date in dates]


def _strategy_results(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(result) for result in results if str(result.get("strategy_name") or result.get("name")) != "PORTFOLIO"]
    if out:
        return out
    return [dict(result) for result in results]


def _allocator_trace_records(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result in results:
        for record in list(result.get("allocator_trace") or []):
            if not isinstance(record, Mapping):
                continue
            key = json.dumps(record, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            records.append(dict(record))
    return records


def _write_trades(path: Path, strategy_results: Sequence[Mapping[str, Any]], date_strings: Sequence[str]) -> Path:
    rows: list[dict[str, Any]] = []
    for result in strategy_results:
        strategy = str(result.get("strategy_name") or result.get("name") or "")
        for trade in list(result.get("trades") or []):
            if not isinstance(trade, Mapping):
                continue
            rows.append(
                {
                    "SchemaVersion": SOURCE_TRADES_SCHEMA_VERSION,
                    "strategy": strategy,
                    "symbol": trade.get("symbol", ""),
                    "side": trade.get("side", ""),
                    "entry_date": _date_from_index(trade.get("entry_date"), date_strings),
                    "exit_date": _date_from_index(trade.get("exit_date"), date_strings),
                    "entry_price": _round(float(trade.get("entry_price", 0.0) or 0.0), 6),
                    "exit_price": _round(float(trade.get("exit_price", 0.0) or 0.0), 6),
                    "shares": _round(float(trade.get("shares", 0.0) or 0.0), 6),
                    "pnl": _round(float(trade.get("pnl", 0.0) or 0.0), 6),
                    "bars_held": int(float(trade.get("bars_held", 0) or trade.get("bars", 0) or 0)),
                }
            )
    frame = pd.DataFrame(rows, columns=TRADE_COLUMNS)
    frame.to_csv(path, index=False)
    return path


def _write_stats(
    path: Path,
    strategy_results: Sequence[Mapping[str, Any]],
    date_strings: Sequence[str],
    data: pd.DataFrame,
    *,
    initial_capital: float,
    start_idx: int = 0,
) -> Path:
    rows: list[dict[str, Any]] = []
    close = data["C"].unstack("symbol").sort_index()
    close_values = close.to_numpy(dtype=np.float64, copy=False)
    close_column_index = {str(symbol): i for i, symbol in enumerate(close.columns)}
    start_idx = max(0, min(int(start_idx), len(date_strings)))
    output_dates = list(date_strings[start_idx:])
    max_bar_idx = len(date_strings) - 1
    for result in strategy_results:
        strategy = str(result.get("strategy_name") or result.get("name") or "")
        equity = list(result.get("equity_curve") or [])
        if not equity:
            equity = [initial_capital] * len(output_dates)
        trades = [dict(t) for t in list(result.get("trades") or []) if isinstance(t, Mapping)]
        trade_meta: list[dict[str, Any]] = []
        entry_events: dict[int, list[int]] = {}
        exit_events: dict[int, list[int]] = {}
        active_indices: list[int] = []
        realized_pnl = 0.0
        closed_trades = 0
        for trade_idx, trade in enumerate(trades):
            entry_idx = _coerce_index(trade.get("entry_date"))
            exit_idx = _coerce_index(trade.get("exit_date"))
            symbol = str(trade.get("symbol", ""))
            meta = {
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "symbol_col": close_column_index.get(symbol),
                "entry_price": float(trade.get("entry_price", 0.0) or 0.0),
                "shares": float(trade.get("shares", 0.0) or 0.0),
                "side": -1.0
                if str(trade.get("side", "long")).lower() == "short"
                else 1.0,
                "pnl": float(trade.get("pnl", 0.0) or 0.0),
            }
            trade_meta.append(meta)
            if entry_idx <= start_idx < exit_idx:
                active_indices.append(trade_idx)
            elif start_idx < entry_idx <= max_bar_idx:
                entry_events.setdefault(entry_idx, []).append(trade_idx)
            if exit_idx <= start_idx:
                realized_pnl += float(meta["pnl"])
                closed_trades += 1
            elif start_idx < exit_idx <= max_bar_idx:
                exit_events.setdefault(exit_idx, []).append(trade_idx)
        for output_idx, date_text in enumerate(output_dates):
            bar_idx = start_idx + output_idx
            if output_idx > 0:
                exiting = exit_events.get(bar_idx)
                if exiting:
                    exiting_set = set(exiting)
                    active_indices = [
                        trade_idx
                        for trade_idx in active_indices
                        if trade_idx not in exiting_set
                    ]
                    for trade_idx in exiting:
                        realized_pnl += float(trade_meta[trade_idx]["pnl"])
                        closed_trades += 1
                entering = entry_events.get(bar_idx)
                if entering:
                    for trade_idx in entering:
                        if int(trade_meta[trade_idx]["exit_idx"]) > bar_idx:
                            active_indices.append(trade_idx)
                    active_indices.sort()
            equity_lookup_idx = bar_idx if len(equity) == len(date_strings) else output_idx
            equity_value = float(equity[min(equity_lookup_idx, len(equity) - 1)])
            invested = 0.0
            net_invested = 0.0
            for trade_idx in active_indices:
                meta = trade_meta[trade_idx]
                symbol_col = meta["symbol_col"]
                if (
                    symbol_col is not None
                    and 0 <= bar_idx < close_values.shape[0]
                ):
                    px = float(close_values[bar_idx, int(symbol_col)])
                else:
                    px = float(meta["entry_price"])
                shares = float(meta["shares"])
                side = float(meta["side"])
                value = shares * px
                invested += abs(value)
                net_invested += side * value
            rows.append(
                {
                    "SchemaVersion": SOURCE_STATS_SCHEMA_VERSION,
                    "Date": date_text,
                    "Strategy": strategy,
                    "Equity": _round(equity_value, 2),
                    "RealizedBalance": _round(initial_capital + realized_pnl, 2),
                    "Positions": len({str(trades[trade_idx].get("symbol", "")) for trade_idx in active_indices}),
                    "Invested": _round(invested, 2),
                    "Exposure": _round((invested / equity_value) * 100.0 if equity_value else 0.0, 2),
                    "NetExposure": _round((net_invested / equity_value) * 100.0 if equity_value else 0.0, 2),
                    "ClosedTrades": closed_trades,
                }
            )
    frame = pd.DataFrame(rows, columns=STATS_COLUMNS)
    frame.to_csv(path, index=False)
    return path


def _write_testlist(path: Path, strategy_results: Sequence[Mapping[str, Any]], *, initial_capital: float) -> Path:
    rows: list[dict[str, Any]] = []
    portfolio_final = 0.0
    portfolio_net = 0.0
    portfolio_trades = 0
    for result in strategy_results:
        strategy = str(result.get("strategy_name") or result.get("name") or "")
        trades = [dict(t) for t in list(result.get("trades") or []) if isinstance(t, Mapping)]
        net = sum(float(t.get("pnl", 0.0) or 0.0) for t in trades)
        final = float(result.get("final_equity", initial_capital + net) or initial_capital + net)
        rows.append(
            {
                "SchemaVersion": SOURCE_TESTLIST_SCHEMA_VERSION,
                "Strategy": strategy,
                "Trades": len(trades),
                "NetProfit": _round(net, 6),
                "FinalEquity": _round(final, 6),
            }
        )
        if not result.get("is_tracker", False):
            portfolio_final += final
            portfolio_net += net
            portfolio_trades += len(trades)
    if len(rows) > 1:
        rows.append(
            {
                "SchemaVersion": SOURCE_TESTLIST_SCHEMA_VERSION,
                "Strategy": "PORTFOLIO",
                "Trades": portfolio_trades,
                "NetProfit": _round(portfolio_net, 6),
                "FinalEquity": _round(portfolio_final, 6),
            }
        )
    frame = pd.DataFrame(rows, columns=TESTLIST_COLUMNS)
    frame.to_csv(path, index=False)
    return path


def _write_allocator_trace(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    imported_config: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> Path:
    rows: list[dict[str, Any]] = []
    strategy_specs = {
        str(strategy.get("name") or ""): dict(strategy)
        for strategy in imported_config.get("strategies", [])
        if isinstance(strategy, Mapping)
    }
    opts = dict(manifest.get("engine_options") or {})
    initial_capital = _initial_capital(manifest)
    for record in records:
        event_type = str(record.get("event_type") or record.get("EventType") or "")
        strategy_name = str(record.get("strategy", ""))
        sizing = _trace_sizing_fields(
            record,
            strategy_specs.get(strategy_name, {}),
            initial_capital=initial_capital,
            round_mode=str(opts.get("qty_round_mode") or ""),
            round_step=opts.get("qty_round_step"),
        )
        rows.append(
            {
                "SchemaVersion": SOURCE_ALLOCATOR_TRACE_SCHEMA_VERSION,
                "EventType": event_type,
                "Outcome": record.get("outcome") or ("filled" if event_type == "fill" else record.get("reason", "")),
                "Strategy": strategy_name,
                "Symbol": record.get("symbol", ""),
                "BarDate": record.get("bar_date_key") or record.get("fill_evaluation_date_key") or "",
                "SourceSetupDate": record.get("source_setup_date_key", ""),
                "FillEvaluationDate": record.get("fill_evaluation_date_key", ""),
                "SizingQtyType": sizing["qty_type"],
                "SizingQuantity": sizing["quantity"],
                "SizingEquityBase": sizing["equity_base"],
                "SizingCashBase": sizing["cash_base"],
                "SizingBudgetClipApplied": sizing["budget_clip_applied"],
                "SizingRoundMode": sizing["round_mode"],
                "SizingRoundStep": sizing["round_step"],
                "SizingFinalShares": sizing["final_shares"],
                "Raw": json.dumps(dict(record), sort_keys=True, default=str),
            }
        )
    frame = pd.DataFrame(rows, columns=ALLOCATOR_TRACE_COLUMNS)
    frame.to_csv(path, index=False)
    return path


def _trace_sizing_fields(
    record: Mapping[str, Any],
    strategy: Mapping[str, Any],
    *,
    initial_capital: float,
    round_mode: str,
    round_step: Any,
) -> dict[str, Any]:
    qty_type = str(record.get("sizing_qty_type") or strategy.get("qty_type") or "")
    quantity = _optional_float(record.get("sizing_quantity", strategy.get("quantity", "")))
    final_shares = _optional_float(
        record.get("sizing_final_shares", record.get("filled_shares", record.get("scheduled_shares")))
    )
    has_record_cash_base = record.get("sizing_cash_base") not in (None, "")
    equity_base: float | str = _optional_float(record.get("sizing_equity_base", initial_capital))
    cash_base: float | str = _optional_float(record.get("sizing_cash_base", initial_capital))
    budget_clip = bool(record.get("sizing_budget_clip_applied", False))
    clip_budget = _optional_float(record.get("sizing_clip_budget"))
    if budget_clip and isinstance(clip_budget, float):
        cash_base = min(float(cash_base), clip_budget) if isinstance(cash_base, float) else clip_budget
    if str(record.get("event_type") or "") == "fill" and not has_record_cash_base:
        try:
            shares = float(record.get("filled_shares", 0.0) or 0.0)
            price = float(record.get("exec_price", record.get("raw_price", 0.0)) or 0.0)
            qty = float(quantity)
            desired_value = initial_capital * qty if qty_type in {"percent", "fraction"} else 0.0
            actual_value = shares * price
            if qty_type in {"percent", "fraction"} and qty > 0.0:
                cash_base = min(initial_capital, actual_value / qty)
                budget_clip = actual_value + max(1e-9, desired_value * 1e-6) < desired_value
        except Exception:
            pass
    return {
        "qty_type": qty_type,
        "quantity": quantity,
        "equity_base": equity_base,
        "cash_base": cash_base,
        "budget_clip_applied": budget_clip,
        "round_mode": str(record.get("sizing_round_mode") or round_mode),
        "round_step": _optional_float(record.get("sizing_round_step", round_step)),
        "final_shares": final_shares,
    }


def _coerce_index(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 10**9


def _date_from_index(value: Any, date_strings: Sequence[str]) -> str:
    idx = _coerce_index(value)
    if 0 <= idx < len(date_strings):
        return str(date_strings[idx])
    return ""


def _round(value: float, ndigits: int) -> float:
    if not np.isfinite(value):
        return 0.0
    return round(float(value), ndigits)


def _optional_float(value: Any) -> float | str:
    if value in (None, ""):
        return ""
    try:
        return float(value)
    except Exception:
        return ""


def _bind_data_value_files(
    data: pd.DataFrame,
    source_path: Path,
    data_section: Mapping[str, str],
    data_items: Sequence[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    from photontest.data_value_files import (
        read_data_value_file, align_data_value_file, parse_data_value_tags,
    )

    out = data.copy(deep=False)
    out.attrs = dict(data.attrs)
    dates = pd.DatetimeIndex(out.index.get_level_values("date").unique()).sort_values()
    symbols = list(out.index.get_level_values("symbol").unique())
    # Each row's flat slot on the date x symbol grid, found once and shared by the valid mask and every field.
    # A missing label (code -1) takes the grid's own NaT/NaN entry, as the grid reindex this replaces did.
    index, level = out.index, out.index.names.index

    def axis_slot(labels, name):
        labels = pd.Index(labels)
        positions = labels.get_indexer(index.levels[level(name)])
        missing = np.flatnonzero(labels.isna())
        return np.append(positions, missing[0] if missing.size else -1)[index.codes[level(name)]]
    slot = axis_slot(dates, "date").astype(np.int64) * len(symbols) + axis_slot(symbols, "symbol")
    if len(slot) > 1:
        if not bool(np.all(slot[:-1] < slot[1:])):
            sorted_slot = np.sort(slot)
            if bool(np.any(sorted_slot[:-1] == sorted_slot[1:])):
                # The grid reindex this replaces refused repeated rows the same way.
                raise ValueError("cannot handle a non-unique multi-index!")
            del sorted_slot
    valid = np.zeros(len(dates) * len(symbols), dtype=bool)
    valid[slot] = np.isfinite(out["C"].to_numpy(dtype=np.float64))
    valid = valid.reshape(len(dates), len(symbols))
    current_path = None
    loaded = {}
    findings = []
    for key, value in data_items or data_section.items():
        if str(key).casefold() == "datavaluefile":
            path_text = str(value).strip().strip('"').replace("\\", "/")
            if path_text.lower().startswith("?scriptpath?/"):
                path_text = path_text[len("?scriptpath?/"):]
            current_path = source_path.parent / path_text
            continue
        if "#datavaluefile" not in str(value).casefold():
            continue
        if current_path is None:
            raise ValueError(f"DataValueFile item {key!r} requires a preceding file declaration")
        if current_path not in loaded:
            raw = read_data_value_file(current_path)
            columns = {str(name).casefold() for name in raw.columns}
            modes = {parse_data_value_tags(str(expression))["align"]
                     for name, expression in data_items or data_section.items()
                     if str(name).casefold() in columns and "#datavaluefile" in str(expression).casefold()}
            raw.attrs["mixed_alignment"] = len(modes) > 1
            loaded[current_path] = raw
        values = align_data_value_file(
            loaded[current_path], str(key), dates, symbols, valid,
            intraday=data.attrs.get("timeframe", "1d") not in {"1d", "daily", "1w", "weekly", "1mo", "monthly"},
            **parse_data_value_tags(str(value)),
        )
        out[key] = values.reshape(-1)[slot]
        findings.append(_finding(
            "translated", f"_portfolio.data.{key}", "DataValueFile",
            "DataValueFile field was bound through the shared CSV alignment implementation.", key,
        ))
    return out, findings


def _apply_execution_config_overrides(
    imported_config: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
    data_columns: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fixture-manifest adjustments of the library (DataValueFile items, a profile-backed rank).

    Strategy formulas are never rewritten: rt-run runs the same imported SetupSkip as run_rts (the
    engine evaluates Combined/PositionSum/OrderSum NetExp aliases natively; L4.4, 2026-11-17)."""
    cfg = json.loads(json.dumps(imported_config))
    findings: list[dict[str, Any]] = []
    library = dict(cfg.get("library") or {})
    for name, expr in list(library.items()):
        if str(name).lower() == "datavaluefile" or "#DataValueFile" in str(expr):
            library.pop(name, None)
    if manifest.get("profile_audit") and "MarketCapRank_full" in data_columns:
        if "MarketCapRank" in library:
            library["MarketCapRank"] = "MarketCapRank_full"
            findings.append(
                _finding(
                    "translated",
                    "_portfolio.data.MarketCapRank",
                    "profile-backed rank",
                    "Profile audit manifest and data columns provide MarketCapRank_full for execution.",
                    "MarketCapRank_full",
                )
            )
    if library:
        cfg["library"] = library
    elif "library" in cfg:
        cfg.pop("library", None)

    return cfg, findings


def _build_data_requirements(
    *,
    source_path: Path,
    script: Any,
    data: pd.DataFrame,
    imported_config: Mapping[str, Any],
) -> dict[str, Any]:
    source_refs = _source_reference_map(source_path)
    data_columns = sorted(str(column) for column in data.columns)
    data_column_lookup = {column.lower(): column for column in data_columns}
    library = {
        str(key): str(value)
        for key, value in (imported_config.get("library") or {}).items()
        if str(value).strip()
    }
    library_lookup = {key.lower(): key for key in library}
    parameters = {str(key).lower() for key in (imported_config.get("parameters") or {})}
    data_keys = {str(key).lower() for key in getattr(script, "data", {})}
    groups = {
        str(group.get("id") or "").lower()
        for group in imported_config.get("groups", [])
        if isinstance(group, Mapping)
    }
    groups.update(str(group.name).lower() for group in getattr(script, "stats_groups", []))

    requirements: dict[str, dict[str, Any]] = {}
    parse_fallbacks: list[dict[str, Any]] = []

    def add_requirement(identifier: str, ref_chain: Sequence[Mapping[str, Any]]) -> None:
        normalized = str(identifier).strip().lower()
        if not normalized:
            return
        available_column = data_column_lookup.get(normalized)
        display_name = available_column or str(identifier).strip()
        item = requirements.setdefault(
            normalized,
            {
                "name": display_name,
                "status": "present" if available_column else "missing",
                "matched_data_column": available_column,
                "source_refs": [],
            },
        )
        if available_column:
            item["status"] = "present"
            item["matched_data_column"] = available_column
            item["name"] = available_column
        for ref in ref_chain:
            _append_unique_ref(item["source_refs"], ref)

    def visit_expression(
        expr: str,
        ref_chain: Sequence[Mapping[str, Any]],
        library_stack: frozenset[str] = frozenset(),
    ) -> None:
        identifiers, fallback_reason = _expression_identifiers(str(expr))
        if fallback_reason:
            parse_fallbacks.append(
                {
                    "expression": str(expr),
                    "reason": fallback_reason,
                    "source_refs": _dedupe_refs(ref_chain),
                }
            )
        for identifier in sorted(identifiers, key=str.lower):
            normalized = identifier.strip().lower()
            if _ignore_data_requirement_identifier(
                normalized,
                parameters=parameters,
                groups=groups,
            ):
                continue
            library_key = library_lookup.get(normalized)
            if library_key is not None:
                if normalized in library_stack:
                    parse_fallbacks.append(
                        {
                            "expression": str(expr),
                            "reason": f"library cycle at {library_key}",
                            "source_refs": _dedupe_refs(ref_chain),
                        }
                    )
                    continue
                visit_expression(
                    library[library_key],
                    [
                        *ref_chain,
                        _source_ref(
                            _library_source_path(library_key, data_keys=data_keys),
                            source_refs,
                        ),
                    ],
                    library_stack | {normalized},
                )
                continue
            add_requirement(identifier, ref_chain)

    for strategy in imported_config.get("strategies", []):
        if not isinstance(strategy, Mapping):
            continue
        strategy_name = str(strategy.get("name") or "")
        for field_name in RT_EXPRESSION_FIELDS:
            expr = strategy.get(field_name)
            if expr is None or str(expr).strip() == "":
                continue
            visit_expression(
                str(expr),
                [_source_ref_for_strategy_field(strategy_name, field_name, source_refs)],
            )

    required_columns = sorted(requirements.values(), key=lambda item: str(item["name"]).lower())
    missing_columns = [item["name"] for item in required_columns if item["status"] == "missing"]
    present_columns = [item["name"] for item in required_columns if item["status"] == "present"]
    status = "missing_required_columns" if missing_columns else "satisfied"
    if parse_fallbacks and status == "satisfied":
        status = "satisfied_with_parse_fallback"
    return {
        "schema_version": DATA_REQUIREMENTS_SCHEMA_VERSION,
        "status": status,
        "available_columns": data_columns,
        "core_columns": ["O", "H", "L", "C", "V"],
        "present_columns": present_columns,
        "missing_columns": missing_columns,
        "required_columns": required_columns,
        "parse_fallbacks": parse_fallbacks,
    }


def _data_requirement_findings(data_requirements: Mapping[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for column in data_requirements.get("missing_columns") or []:
        column_name = str(column)
        findings.append(
            _finding(
                "recipe-required",
                f"_portfolio.data_requirements.{column_name}",
                "data_profile",
                "RTS references a non-OHLCV data column that is absent from the Photon input profile; reconciliation must bucket resulting drift as data_profile_mismatch.",
                column_name,
            )
        )
    return findings


def _expression_identifiers(expr: str) -> tuple[set[str], str | None]:
    try:
        parsed = parse_expression(expr)
    except Exception as exc:
        sanitized = re.sub(
            r"(?i)\bExtern\s*\(\s*[$@]?[A-Za-z_]\w*\s*,",
            "Extern(",
            str(expr),
        )
        identifiers = set(re.findall(r"\b[A-Za-z_]\w*\b", sanitized))
        return identifiers, f"{type(exc).__name__}: {exc}"
    return _variable_identifiers(parsed), None


def _variable_identifiers(node: Expr) -> set[str]:
    identifiers: set[str] = set()

    def visit(item: Expr) -> None:
        match item:
            case Variable(name):
                identifiers.add(str(name))
            case FuncCall(name, args):
                start = 1 if str(name).lower() == "extern" and args else 0
                for arg in args[start:]:
                    visit(arg)
            case CrossAgg(_, args):
                for arg in args:
                    visit(arg)
            case BinOp(_, left, right) | Compare(_, left, right):
                visit(left)
                visit(right)
            case UnaryOp(_, operand):
                visit(operand)
            case Offset(inner, n):
                visit(inner)
                visit(n)
            case String() | Number():
                return

    visit(node)
    return identifiers


def _ignore_data_requirement_identifier(
    normalized: str,
    *,
    parameters: set[str],
    groups: set[str],
) -> bool:
    name = normalized.strip().lower().lstrip("@$")
    if not name:
        return True
    if name in CORE_DATA_IDENTIFIERS:
        return True
    if name in STATIC_EXPRESSION_IDENTIFIERS:
        return True
    if name in REALTEST_RUNTIME_LIBRARY_IDENTIFIERS:
        return True
    if name in FALLBACK_FUNCTION_IDENTIFIERS:
        return True
    if any(pattern.match(name) for pattern in GENERATED_INDICATOR_IDENTIFIER_PATTERNS):
        return True
    if name in parameters:
        return True
    if name in groups:
        return True
    return is_runtime_identifier(name)


def _source_reference_map(source_path: Path) -> dict[str, dict[str, Any]]:
    lines = source_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    current_section: str | None = None
    current_strategy: str | None = None
    out: dict[str, dict[str, Any]] = {}
    for idx, line in enumerate(lines, start=1):
        top = re.match(r"^([A-Za-z_]\w*)\s*:\s*(.*?)\s*$", line)
        if top:
            section = top.group(1)
            rest = top.group(2).strip()
            lower = section.lower()
            current_section = lower
            current_strategy = rest if lower == "strategy" else None
            if lower == "strategy" and rest:
                out[f"{rest}.__section__"] = {"line": idx, "text": line.strip()}
            continue
        field = re.match(r"^\s+([A-Za-z_]\w*)\s*:\s*(.*?)\s*$", line)
        if not field or current_section is None:
            continue
        key = field.group(1).strip()
        ref = {"line": idx, "text": field.group(0).strip()}
        if current_section == "data":
            out[f"_portfolio.data.{key}"] = ref
        elif current_section == "library":
            out[f"_portfolio.library.{key}"] = ref
        elif current_section == "template":
            canonical = SOURCE_FIELD_ALIASES.get(key.lower(), key)
            out[f"_portfolio.template.{canonical}"] = ref
        elif current_section == "strategy" and current_strategy:
            canonical = SOURCE_FIELD_ALIASES.get(key.lower(), key)
            out[f"{current_strategy}.{canonical}"] = ref
    return out


def _source_ref(path: str, source_refs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    ref = {"path": path}
    details = source_refs.get(path)
    if details is None:
        lowered = path.lower()
        details = next(
            (value for key, value in source_refs.items() if key.lower() == lowered),
            None,
        )
    if details:
        ref.update(details)
    return ref


def _source_ref_for_strategy_field(
    strategy_name: str,
    field_name: str,
    source_refs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    path = f"{strategy_name}.{field_name}"
    if path not in source_refs and f"_portfolio.template.{field_name}" in source_refs:
        path = f"_portfolio.template.{field_name}"
    return _source_ref(path, source_refs)


def _library_source_path(key: str, *, data_keys: set[str]) -> str:
    section = "data" if str(key).lower() in data_keys else "library"
    return f"_portfolio.{section}.{key}"


def _append_unique_ref(refs: list[dict[str, Any]], ref: Mapping[str, Any]) -> None:
    candidate = dict(ref)
    if candidate not in refs:
        refs.append(candidate)


def _dedupe_refs(refs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ref in refs:
        _append_unique_ref(out, ref)
    return out


def _apply_audit_overrides(
    findings: list[dict[str, Any]],
    *,
    manifest: Mapping[str, Any],
    data_value_findings: Sequence[dict[str, Any]],
    config_findings: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    has_profile = bool(manifest.get("profile_audit"))
    has_fixture_data = bool(manifest.get("data"))
    for finding in findings:
        manifest_coverage = _manifest_execution_setting_coverage(finding, manifest)
        if manifest_coverage is not None:
            path = str(finding.get("path") or "")
            message = str(finding.get("message") or "")
            acknowledged = _finding(
                "translated",
                path,
                "Import",
                (
                    f"Fixture manifest supplies the {manifest_coverage} required for "
                    f"RealTest {path.rsplit('.', 1)[-1]}; the import note is acknowledged "
                    "for this audited manifest-bound execution."
                ),
                (
                    f"manifest_coverage={manifest_coverage}; "
                    f"original_import_note={message}"
                ),
            )
            acknowledged["status"] = "acknowledged"
            out.append(acknowledged)
            continue
        if has_fixture_data and finding.get("compatibility_class") == "unsupported":
            path = str(finding.get("path") or "")
            message = str(finding.get("message") or "")
            if path.startswith("_portfolio.import.") and "source-data mapping" in message:
                out.append(
                    _finding(
                        "translated",
                        path,
                        "Import",
                        "Fixture manifest supplies the source-data mapping for Photon execution.",
                        str(finding.get("evidence") or ""),
                    )
                )
                continue
        if has_profile and finding.get("compatibility_class") == "recipe-required":
            construct = str(finding.get("construct") or "")
            path = str(finding.get("path") or "")
            if construct in {"Import", "MarketCapRank", "CanTrade"} or path.endswith((".MarketCapRank", ".CanTrade")):
                continue
        if finding.get("compatibility_class") == "recipe-required":
            # working orders count from creation (the only mode), so OrderSum runs exactly
            text = f"{finding.get('message', '')} {finding.get('evidence', '')}"
            if "OrderSum" in text:
                continue
        out.append(finding)
    out.extend(dict(item) for item in data_value_findings)
    out.extend(dict(item) for item in config_findings)
    return _dedupe_findings(out)


def _manifest_execution_setting_coverage(
    finding: Mapping[str, Any], manifest: Mapping[str, Any]
) -> str | None:
    """Return the manifest contract that acknowledges one import execution note.

    This is deliberately limited to error-level import execution settings. Ordinary
    ``import_rts`` loading still returns the original error note and refuses to run;
    only the audited route may bind the preserved setting to an explicit fixture
    manifest.
    """
    if finding.get("compatibility_class") != "unsupported":
        return None
    path = str(finding.get("path") or "")
    subject = path.rsplit(".", 1)[-1]
    if finding.get("construct") != "rts_import" and not (
        path.startswith("_portfolio.settings.")
        and path.count(".") == 2
        and finding.get("construct") == subject
    ):
        return None
    subject = subject.casefold()
    # Valid local CSV source fields are parsed and lowered before this audit
    # stage, so they do not produce import errors.  Keep unknown providers and
    # malformed source clocks as blockers even when a fixture is present.
    # The per-setting audit wraps the same importer error after '; '. Only
    # an unmapped placeholder is covered; explicit source conflicts stay errors.
    message = str(finding.get("message") or "")
    reason = message.split("; ", 1)[-1] if message.startswith("RealTest Settings.") else message
    if (subject == "datafile" and manifest.get("data")
            and reason.casefold() in {
                "realtest datafile cannot be mapped to an existing photon csv or parquet source",
                "realtest import control 'datafile' has no settled local source mapping; refusing execution",
            }):
        return "fixture data source execution input"
    if subject == "accountsize" and manifest.get("initial_capital") not in (None, ""):
        return "fixture initial_capital"
    if subject == "startdate" and manifest.get("start_date") not in (None, ""):
        return "fixture start_date"
    if subject == "enddate" and manifest.get("end_date") not in (None, ""):
        return "fixture end_date"
    return None


def _manifest_import_note_coverage(note: Any, manifest: Mapping[str, Any]) -> str | None:
    return _manifest_execution_setting_coverage(
        {
            "compatibility_class": "unsupported",
            "construct": "rts_import",
            "path": str(note.path),
            "message": str(note.message),
        },
        manifest,
    )


def _finding(
    compatibility_class: str,
    path: str,
    construct: str,
    message: str,
    evidence: str = "",
) -> dict[str, Any]:
    return asdict(AuditFinding(compatibility_class, path, construct, message, evidence))


def _dedupe_findings(findings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for finding in findings:
        key = (
            finding.get("compatibility_class"),
            finding.get("path"),
            finding.get("construct"),
            finding.get("message"),
            finding.get("evidence"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(finding))
    return out


def _summarize_findings(findings: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    classes = ["first-class", "translated", "recipe-required", "live-rejected", "unsupported"]
    summary = {name: 0 for name in classes}
    for finding in findings:
        cls = str(finding.get("compatibility_class") or "")
        if cls in summary:
            summary[cls] += 1
    return summary


def _build_source_ir(
    source_path: Path,
    script: Any,
    imported_config: Mapping[str, Any],
    *,
    status: str,
    blocked_reasons: Sequence[str],
) -> dict[str, Any]:
    source_map = _source_line_map(source_path)
    strategies = []
    for strategy in imported_config.get("strategies", []):
        if not isinstance(strategy, Mapping):
            continue
        name = str(strategy.get("name") or "")
        strategies.append(
            {
                "name": name,
                "fields": {
                    key: value
                    for key, value in strategy.items()
                    if key not in {"name", "strategy_type", "indicators"}
                },
                "source_map": source_map.get(name, {}),
            }
        )
    return {
        "schema_version": SOURCE_IR_SCHEMA_VERSION,
        "status": status,
        "source": file_identity(source_path, base_dir=ROOT).to_dict(),
        "source_logic_sha256": source_logic_sha256(script),
        "strategies": strategies,
        "portfolio_library_keys": sorted((imported_config.get("library") or {}).keys()),
        "blocked_reasons": list(blocked_reasons),
    }


def _source_line_map(source_path: Path) -> dict[str, Any]:
    lines = source_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    current_strategy: str | None = None
    out: dict[str, Any] = {}
    for idx, line in enumerate(lines, start=1):
        match = re.match(r"^\s*Strategy\s*:\s*(.*?)\s*$", line, flags=re.I)
        if match:
            current_strategy = match.group(1).strip()
            out[current_strategy] = {"section_line": idx, "fields": {}}
            continue
        if current_strategy:
            field = re.match(r"^\s+([A-Za-z_]\w*)\s*:\s*(.*?)\s*$", line)
            if field:
                out[current_strategy]["fields"][field.group(1)] = {
                    "line": idx,
                    "text": field.group(0).strip(),
                }
    return out


def _build_profile_manifest(
    *,
    manifest: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    data_identity: Mapping[str, Any],
    data: pd.DataFrame,
    source_logic_sha256: str,
    imported_config: Mapping[str, Any],
    data_requirements: Mapping[str, Any],
    data_profile_filter: Mapping[str, Any] | None,
) -> dict[str, Any]:
    dates = _date_strings(data)
    symbols = [str(s) for s in pd.Index(data.index.get_level_values("symbol")).unique().sort_values()]
    rank_sources = []
    for strategy in imported_config.get("strategies", []):
        if not isinstance(strategy, Mapping):
            continue
        setup_score = str(strategy.get("setup_score") or "").strip()
        if setup_score:
            rank_sources.append(
                {
                    "strategy": str(strategy.get("name") or ""),
                    "field": "setup_score",
                    "expression": setup_score,
                }
            )
    return {
        "schema_version": "photontest.realtest.profile-manifest.v1",
        "fixture_id": manifest.get("fixture_id"),
        "source": dict(source_identity),
        "data": dict(data_identity),
        "lineage": {
            "schema_version": PROFILE_LINEAGE_SCHEMA_VERSION,
            "effective_source_sha256": source_identity.get("sha256"),
            "effective_source_logic_sha256": source_logic_sha256,
            "imported_config_sha256": stable_json_sha256(imported_config),
            "data_coverage": {
                "symbols": symbols,
                "start_date": dates[0] if dates else None,
                "end_date": dates[-1] if dates else None,
            },
            "symbol_normalization_policy": "literal",
            "timezone": "date_only",
            "date_interpretation": "daily_bar_date",
            "data_derivation": data_derivation_from_fixture_manifest(manifest),
            "data_profile_filter": dict(data_profile_filter) if data_profile_filter else None,
            "rank_sources": rank_sources,
            "data_requirements": dict(data_requirements),
            "effective_settings": {
                **_engine_options(imported_config, manifest),
                "initial_capital": _initial_capital(manifest),
            },
        },
    }


@dataclass(frozen=True)
class RTSRunResult:
    mode: str
    results: list[dict[str, Any]]
    tables: dict[str, pd.DataFrame]
    artifact_paths: dict[str, Path]
    optimization: Any = None
    #: The data the run read: source, origin (script or default), rows, symbols,
    #: first/last bar, and file size/mtime for a local file.
    data_used: dict[str, Any] = field(default_factory=dict)
    pnl_attribution: dict[str, Any] | None = None
    refused_entries: list[dict[str, Any]] | None = None
    core_path: str | None = None
    core_fallback: dict[str, Any] | None = None
    #: Test and Optimize: registry_key, n_trials, n_sharpes, history, n_comparable, sharpe, years, luck_sharpe,
    #: holdout_start, holdout_opened, holdout_opening, holdout_viewed, holdout_note (``research.tries``, ``.holdout``).
    trial_log: dict[str, Any] | None = None
    notes: tuple[str, ...] = ()
    #: Test: SPY's closes by bar when the data hold SPY, for the comparison in report.html.
    spy: pd.Series | None = None
    #: Optimize only (``cli_results.optimize_report``): plan, tests, score_column and the top rows of ``tables['trials']``.
    optimize: dict[str, Any] | None = None
    #: Test only: whether the script or its options set an execution cost other than a plain 0.
    has_costs: bool | None = None


_NO_BARS = 'The data have no bars between StartDate and EndDate. Change these dates, or use data that reach them'
_RTS_DATE_VARIABLES = {'bardate', 'datemonth', 'dateyear', 'day', 'dayofweek'}


def rts_cash_in_out_values(raw: str, days: pd.DatetimeIndex) -> np.ndarray:
    """A strategy's CashInOut formula on each session of ``days``: date-only terms (BarDate, Year, Month,
    Day, DayOfWeek, nonnegative [n] lags), constants, arithmetic, comparisons, and/or/not, If/Min/Max/Abs.
    Anything that needs a symbol or the run's state is refused (it has no settled context here)."""
    from photontest.rts_import import normalize_imported_rts_expression
    days = pd.DatetimeIndex(days)
    base = {'bardate': days.strftime('%Y%m%d').astype(float).to_numpy(),
            'datemonth': days.month.to_numpy(dtype=float), 'dateyear': days.year.to_numpy(dtype=float),
            'day': days.day.to_numpy(dtype=float), 'dayofweek': days.day_of_week.to_numpy(dtype=float) + 1}

    def refuse(what):
        raise ValueError(f'CashInOut supports only date terms, constants and If/Min/Max/Abs; {what} is not supported')

    def value(node):
        if isinstance(node, Number):
            return np.full(len(days), float(node.value))
        if isinstance(node, Variable):
            if node.name.casefold() not in _RTS_DATE_VARIABLES:
                refuse(repr(node.name))
            return base[node.name.casefold()]
        if isinstance(node, Offset):
            if not isinstance(node.n, Number) or node.n.value < 0 or node.n.value != int(node.n.value):
                refuse('a negative or formula lag (look-ahead)')
            shift = int(node.n.value)
            inner = value(node.expr)
            return np.r_[np.full(min(shift, len(days)), np.nan), inner[:len(days) - shift]] if shift else inner
        if isinstance(node, UnaryOp) and node.op in {'-', '~'}:
            inner = value(node.operand)
            return -inner if node.op == '-' else (inner == 0).astype(float)
        if isinstance(node, Compare):
            left, right = value(node.left), value(node.right)
            with np.errstate(invalid='ignore'):
                return {'==': left == right, '!=': left != right, '<': left < right, '<=': left <= right,
                        '>': left > right, '>=': left >= right}[node.op].astype(float)
        if isinstance(node, BinOp):
            left, right = value(node.left), value(node.right)
            if node.op in {'&', '|'}:
                a, b = np.nan_to_num(left) != 0, np.nan_to_num(right) != 0
                return (a & b if node.op == '&' else a | b).astype(float)
            if node.op in {'+', '-', '*'}:
                return {'+': left + right, '-': left - right, '*': left * right}[node.op]
            refuse(f'the operator {node.op!r}')
        if isinstance(node, FuncCall) and node.name.casefold() in {'if', 'min', 'max', 'abs'}:
            args = [value(arg) for arg in node.args]
            name = node.name.casefold()
            if name == 'if' and len(args) == 3:
                return np.where(np.nan_to_num(args[0]) != 0, args[1], args[2])
            if name in {'min', 'max'} and len(args) == 2:
                return (np.fmin if name == 'min' else np.fmax)(args[0], args[1])
            if name == 'abs' and len(args) == 1:
                return np.abs(args[0])
            refuse(f'{node.name} with {len(args)} arguments')
        refuse(type(node).__name__)

    from photontest.expr_ast import walk
    node = parse_expression(normalize_imported_rts_expression(str(raw), resolve_functions=True))
    result = np.nan_to_num(value(node), nan=0.0)
    # A session whose lag reaches before the first session has no value: it books nothing.
    lag = max((int(item.n.value) for item in walk(node) if isinstance(item, Offset)), default=0)
    result[:min(lag, len(result))] = 0.0
    return result


def _rts_bind_cash_in_out(config: Mapping[str, Any], data: pd.DataFrame) -> list[dict[str, Any]]:
    """The run's strategy dicts with CashInOut lowered to dated owner cash flows (CashList's path).

    Native (control wave_v/cashinout): the formula is evaluated once per day at the start of the day on the
    previous session's bar, so a value true on one session books on the next session's start."""
    authored = {s['name']: s['fields'] for s in config.get('realtest_source', {}).get('strategies', [])}
    index = data.index
    if isinstance(index, pd.MultiIndex) and index.names.count('date') == 1:
        level = index.names.index('date')
        labels = index.levels[level]
        dates = (labels.take(pd.unique(index.codes[level]), fill_value=pd.NaT) if isinstance(labels, pd.DatetimeIndex)
                 else index.get_level_values('date'))
    else:
        dates = index.get_level_values('date')
    days = pd.DatetimeIndex(pd.Index(dates).normalize().unique()).sort_values()
    out = []
    for strategy in config.get('strategies', []):
        raw = _rts_value(authored.get(strategy.get('name'), {}), 'CashInOut')
        if raw is None or not str(raw).strip():
            out.append(strategy)
            continue
        values = rts_cash_in_out_values(str(raw), days)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{strategy['name']}: CashInOut requires finite amounts")
        flows = [[day.date().isoformat(), float(amount)] for day, amount in zip(days[1:], values[:-1]) if amount]
        out.append({**strategy, 'owner_cash_in_out': list(strategy.get('owner_cash_in_out') or []) + flows})
    return out


def _rts_bind_funding(config: dict[str, Any], data: pd.DataFrame,
                      default_data: Mapping[str, Any] | None) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Settings ``Funding``: the engine's per-bar ``funding_rate`` column (rate x held notional).

    The formula is what a long pays per share on a bar, so the rate
    is formula / C; ``FundingFee`` is the data's funding rate x C, and the bare
    ``Funding: FundingFee`` uses the rate column unchanged. Which bar a settlement
    belongs to is the data's (and the engine's) timing rule. A direct ``StoreValue(name, field)``
    reads its cash column (the events settled during the bar, bound at load,
    ``data_sources.datasets``); such a formula divides by the price the engine values the
    position at, the last real close on a bar without one (its ``FundingFee`` too), so the
    cash is shares x amount, and charges nothing outside the symbol's first to last real trade
    bar (where the cash column is missing).
    """
    from photontest.data_sources.datasets import DatasetBinding
    from photontest.rts_import import lower_funding_store_values, rts_funding_expression

    config.setdefault('engine_options', {})
    if config['engine_options'].get('accrue_funding') is False or config.get('commission_charges_funding'):
        # Funding: 0 and authored commission funding leave the input rates available to formulas.
        return data, ()
    columns = {str(column).casefold(): column for column in data.columns}
    custom = str((default_data or {}).get('funding_column') or '').casefold()
    rate_column = next((columns[name] for name in (custom, 'funding_rate', 'funding') if name in columns), None)
    raw = _rts_value(_rts_fields(config), 'Funding')
    notes = ()
    if raw is None:
        if rate_column is None:
            return data, notes
        raw = 'FundingFee'
        notes = ('Funding is charged by default from the data. Set `Funding: 0` to turn it off.',)
        config['engine_options'].update(accrue_funding=True, attribute_funding_per_trade=True)
    from photontest.engine.expression_preparation import _expand_library_aliases
    from photontest.engine.library import substitute_scalars
    from photontest.expr_ast import BinOp, Number, UnaryOp, Variable, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    # The prepared formula: Data/Library items inlined and Parameters as literals,
    # as for strategy formulas (the importer refused position and portfolio state).
    definitions = {**(config.get('library') or {}), **{
        name: item.get('expression') for name, item in (config.get('data_definitions') or {}).items()}}
    alias_asts = {}
    for name, value in definitions.items():
        if isinstance(value, str):
            try:
                alias_asts[str(name)] = parse_expression(value)
            except ExpressionSyntaxError:
                continue  # the importer reported it; only reachable items matter here
    scalars = {str(name).lower(): value for name, value in (config.get('parameters') or {}).items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)}
    tree = substitute_scalars(_expand_library_aliases(
        rts_funding_expression(lower_funding_store_values(raw)[0]), alias_asts), scalars)
    cash = {name.casefold() for name in DatasetBinding.from_dict(config.get('datasets')).cash_columns}
    reads_cash = {node.name.casefold() for node in walk(tree) if isinstance(node, Variable)} & cash
    if reads_cash - set(columns):
        raise ValueError(f"Settings Funding: the data has no {sorted(reads_cash - set(columns))[0]} column; it is "
                         "bound when the run loads its data (load the data again)")
    if any(isinstance(node, Variable) and node.name.casefold() == 'fundingfee' for node in walk(tree)) and rate_column is None:
        raise ValueError('Settings Funding: FundingFee needs a funding_rate or funding column in the data '
                         '(funding is never silently zero)')
    data = data.copy(deep=False)
    data.attrs = dict(data.attrs)
    if tree == Variable('fundingfee'):
        data['funding_rate'] = pd.to_numeric(data[rate_column], errors='coerce').astype('float64')
        return data, notes
    from photontest.engine.library import _eval_full_matrix
    names = {node.name.casefold() for node in walk(tree) if isinstance(node, Variable)}
    if (all(isinstance(node, (BinOp, Number, UnaryOp, Variable)) for node in walk(tree))
            and names <= set(columns) | {'fundingfee'} and 'c' in columns):
        # Arithmetic on one bar's columns needs no date-by-symbol grid: evaluate the rows as one column.
        read = lambda name: pd.to_numeric(data[columns[name]], errors='coerce').to_numpy(dtype=np.float64)[:, None]
        matrices = {name: read(name) for name in (names - {'fundingfee'}) | {'c'}}
        close = matrices['c']
        if reads_cash:  # the engine values a position on a bar without a close at its last close
            level = data.index.names.index('symbol') if 'symbol' in data.index.names else 1
            held = pd.Series(close.ravel(), index=data.index)
            close = held.sort_index(level=[level, 1 - level]).groupby(level=level).ffill().reindex(
                data.index).to_numpy(dtype=np.float64)[:, None]
        if 'fundingfee' in names:
            matrices['fundingfee'] = read(str(rate_column).casefold()) * close
        amount = np.broadcast_to(np.asarray(_eval_full_matrix(tree, matrices, symbols=['_'], rank_mode='default',
                                                              dtype=np.float64), dtype=np.float64), close.shape)
        with np.errstate(divide='ignore', invalid='ignore'):
            rates = amount / close
        if reads_cash:  # a cash column is missing outside the symbol's first to last real trade bar: no charge
            rates = np.where(np.logical_and.reduce([np.isfinite(read(name)) for name in reads_cash]), rates, 0.0)
        data['funding_rate'] = rates.ravel()
        return data, notes
    from photontest.shared_cache import SharedDataCache
    cache = SharedDataCache.from_df(data, dtype='float64', validation_mode='warn')
    matrices = {name: np.asarray(getattr(cache, name), dtype=np.float64) for name in ('O', 'H', 'L', 'C', 'V')}
    for name, value in (cache.extra_matrices or {}).items():
        if isinstance(value, np.ndarray) and value.ndim == 2:
            matrices[str(name)] = matrices[str(name).casefold()] = np.asarray(value, dtype=np.float64)
    # A formula reading a cash column values the position as the engine does: at the last close on a bar without one.
    close = pd.DataFrame(matrices['C']).ffill().to_numpy() if reads_cash else matrices['C']
    if rate_column is not None:
        matrices['fundingfee'] = matrices[str(rate_column).casefold()] * close
    amount = np.asarray(_eval_full_matrix(tree, matrices, symbols=list(cache.symbols), rank_mode='default',
                                          dtype=np.float64), dtype=np.float64)
    amount = np.broadcast_to(amount, matrices['C'].shape)
    with np.errstate(divide='ignore', invalid='ignore'):
        rates = amount / close
    if reads_cash:  # a cash column is missing outside the symbol's first to last real trade bar: no charge
        rates = np.where(np.logical_and.reduce([np.isfinite(matrices[name]) for name in reads_cash]), rates, 0.0)
    frame = pd.DataFrame(rates, index=pd.DatetimeIndex(cache.all_dates), columns=list(cache.symbols))
    stacked = frame.stack(future_stack=True)
    data['funding_rate'] = stacked.reindex(data.index).to_numpy(dtype=np.float64)
    return data, notes


def _rts_funding_options(config: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    options = config['engine_options']
    merged = {**(overrides or {}), **{key: options[key] for key in ('accrue_funding', 'attribute_funding_per_trade')
                                    if key in options}}
    if config.get('commission_charges_funding'):  # for this run only, so Binance data cannot charge it twice
        merged.update(accrue_funding=False, attribute_funding_per_trade=False)
    return merged


def _rts_warnings(notes: Sequence[Any], engine_options: Mapping[str, Any] | None,
                  data: pd.DataFrame) -> tuple[str, ...]:
    """The importer's warnings, for the run's notes; a ``calendar`` given to the run answers the period-end one.
    Then the Yahoo symbols whose last close is missing, and what is simulated history."""
    from photontest.data import mixed_currency_note, stale_yahoo_note
    from photontest.long_history import simulated_history

    said = filter(None, (stale_yahoo_note(data), (simulated_history(data) or {}).get('note'),
                         None if _converts(notes) else mixed_currency_note(data)))
    return (*(note.message for note in notes if note.level == 'warning'
              and not ((engine_options or {}).get('calendar') and 'Calendar:' in note.message)),
            *said)


def _rts_default_data_used(notes: Sequence[Any], default_data: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The default dataset spec when the importer used it (the script authored no source)."""
    used = any(note.path == '_portfolio.data_source' and note.level == 'info' for note in notes)
    return default_data if used else None


def _rts_data_used(config: Mapping[str, Any], data: pd.DataFrame,
                   default_data: Mapping[str, Any] | None) -> dict[str, Any]:
    from photontest.data import yahoo_symbols
    from photontest.long_history import simulated_history

    source = str(config.get('data_source'))
    origin = f"default ({default_data['origin']})" if default_data else 'script'
    if len(data) and isinstance(data.index, pd.MultiIndex):
        # Distinct codes are distinct level values: no 14M-row label materialization (research batches).
        def used_level(k):
            codes = np.asarray(data.index.codes[k])
            mark = np.zeros(len(data.index.levels[k]), dtype=bool)
            mark[codes[codes >= 0]] = True
            return data.index.levels[k][mark]
        dates, symbol_count = pd.DatetimeIndex(used_level(0)), len(used_level(1))
    else:
        dates = pd.DatetimeIndex(data.index.get_level_values(0)) if len(data) else pd.DatetimeIndex([])
        symbol_count = int(data.index.get_level_values(1).nunique()) if len(data) else 0
    used = {'source': source, 'origin': origin, 'rows': int(len(data)),
            **({'prices': 'adjusted for splits and dividends'} if yahoo_symbols(source) else {}),
            'symbols': int(symbol_count),
            'first_bar': str(dates.min()) if len(dates) else None,
            'last_bar': str(dates.max()) if len(dates) else None}
    if simulated := simulated_history(data):
        used['simulated'] = simulated
    if config.get('datasets'):
        used['datasets'] = dict(config['datasets'])
    if (config.get('datasets') or {}).get('prices'):
        # Prices: the real bars without an exact dataset record, made missing bars (data_sources.datasets).
        # Counted over the rows the run keeps (after a sealed holdout is cut), from the binder's list.
        bars = (dict(data.attrs.get('prices_missing') or {})).get('bars') or ()
        first, last = (dates.min().value, dates.max().value) if len(dates) else (0, -1)
        by_symbol: dict[str, int] = {}
        for symbol, label in bars:
            if first <= label <= last:
                by_symbol[symbol] = by_symbol.get(symbol, 0) + 1
        used['prices_missing'] = {'total': sum(by_symbol.values()), 'by_symbol': dict(sorted(by_symbol.items()))}
    if os.path.isfile(source):  # False for a long symbol list, where Path.is_file raises
        stat = os.stat(source)
        used.update(size=stat.st_size, mtime=pd.Timestamp(stat.st_mtime, unit='s', tz='UTC').isoformat())
    return used


def _rts_fields(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return config.get('realtest_source', {}).get('execution_settings', {}).get('raw_fields', {})


def _rts_value(fields: Mapping[str, Any], name: str, default: Any = None) -> Any:
    return next((v for k, v in fields.items() if k.casefold() == name.casefold()), default)


def _rts_flag(fields: Mapping[str, Any], name: str) -> bool:
    value = str(_rts_value(fields, name, 'False')).strip().casefold()
    if value not in {'true', 'false', '1', '0', 'yes', 'no'}:
        raise ValueError(f'{name} requires True or False')
    return value in {'true', '1', 'yes'}


def _rts_output_path(raw: str, source: Path, output_dir: str | Path | None,
                     bindings: Mapping[str, str | Path]) -> Path:
    raw = str(raw).strip().strip('"')
    bound = next((v for k, v in bindings.items() if str(k).casefold() == raw.casefold()), None)
    if bound is not None:
        return Path(bound).expanduser().resolve()
    if re.match(r'^[A-Za-z]:', raw) or '\\' in raw or raw.startswith('//'):
        raise ValueError(f'Output {raw!r} needs an explicit local file binding')
    if re.search(r'\{[^}]+\}|\?(?:script|data|results)', raw, re.I):
        raise ValueError(f'Output path expansion {raw!r} is not supported; use a local file binding')
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else ((Path(output_dir) if output_dir else source.parent) / path).resolve()


def _rts_replace_only_exports(exports: Iterable[tuple[str, Path]], config: Mapping[str, Any],
                              template: Path | None = None) -> None:
    """The one rule for every file a script names to write: it replaces only its like, a file that begins as that export
    does. Checked before anything runs; ``exports`` are (setting, path). A broker file begins as its ``template`` does, but is
    never the template: that one's second line holds the placeholders."""
    header, placeholders = template.read_bytes().decode('utf-8-sig').splitlines()[:2] if template else ('', '')
    names = [name for name, _ in (config.get('scan') or {}).get('columns') or () if not str(name).startswith('_')]
    # A scan's header or, without one, a row of it: a date, a symbol and numbers. Its settings may leave out the first two.
    comma, some = (',', '?') if names else ('', '')
    header_of_scan = re.escape(pd.DataFrame(columns=names).to_csv(index=False).strip()) if names else ''
    row = ','.join([r'(?:n/a|True|False|-?inf|-?\d[-+.\de]*)'] * len(names))
    scan = rf'(?:(?:Date,Symbol{comma}){some}{header_of_scan}|(?:\d+/\d+/\d\d[ \d:]*,[^,]+{comma}){some}{row})$'
    # The columns after these are the script's own, and a test list has more after -optimize.
    begins = {'SaveTradesAs': ','.join(_RTS_TRADE_COLUMNS) + '|' + ','.join(_RTS_COMPACT_TRADE_COLUMNS),
              'SavePositionsAs': ','.join(_RTS_POSITION_COLUMNS), 'SaveStatsAs': 'Date,Strategy,', 'SaveTestListAs': 'Test,Name,Dates,',
              'SaveScanAs': scan, 'OrdersBasket': f'{re.escape(header)}$(?!\n{re.escape(placeholders)}$)',
              'OrdersText': r'(?:.*\n)*?\*\*\* ORDERS TO PLACE BEFORE THE OPEN OF '}  # its warnings come first
    for name, path in exports:
        if path.exists():
            head = path.read_bytes()[:65536].decode('utf-8', 'replace').replace('\r\n', '\n') if path.is_file() else ' '
            if head and not re.match(begins[name], head, re.M):
                raise ValueError(f'{path} is there already and is not a file that {name} writes, so it is left alone. Move it '
                                 'away or choose another name')


def _rts_export_paths(source: Path, config: Mapping[str, Any], names: Sequence[str], output_dir,
                      bindings: Mapping[str, str | Path], numbered: bool = False) -> dict[str, Path]:
    """Where the script's own exports go, each checked before anything runs. ``numbered``: stats and trades go to one
    file per test, which is checked once the number of tests is known."""
    settings = _rts_fields(config)
    paths = {name: _rts_output_path(_rts_value(settings, name), source, output_dir, bindings)
             for name in names if _rts_value(settings, name)}
    if len(set(paths.values())) != len(paths):
        raise ValueError('Requested RTS exports must use distinct paths')
    _rts_replace_only_exports([(name, path) for name, path in paths.items()
                               if not (numbered and name in {'SaveStatsAs', 'SaveTradesAs'})], config)
    if str(_rts_value(settings, 'SaveTradesType', 'Full')).casefold() not in {'full', 'compact'}:
        raise ValueError('SaveTradesType must be Full or Compact')
    return paths


def _rts_date(value: Any) -> str:
    stamp = pd.Timestamp(value)
    date = f'{stamp.month}/{stamp.day}/{stamp.year % 100:02d}'
    return date if stamp == stamp.normalize() else date + stamp.strftime(' %H:%M:%S')


_RTS_REPORT_STATS = {
    'equity', 'startequity', 'number', 'first', 'exits', 'entries', 'wins', 'losses',
    'netdlr', 'netpct', 'ddpct', 'maxddpct', 'tradepct', 'winpct', 'losspct',
    'tradebars', 'winbars', 'lossbars', 'winamt', 'lossamt', 'bpy', 'compounded',
    'positions', 'invested', 'longinv', 'shortinv', 'dividends', 'futuresmargin', 'rollcosts', 'exposure', 'tweq', 'dddlr', 'ddbars', 'maxdddlr', 'maxddbars',
}
_REPORT_NUMBER = Variable('stat_number')
_REPORT_FIRST = Variable('stat_first')
_REPORT_PERIODS = BinOp('+', BinOp('-', _REPORT_NUMBER, _REPORT_FIRST), Number(1.0))


# Read from the native futures cash view (engine capture), only for runs that have it.
_RTS_FUTURES_CASH_STATS = {'freecash', 'interest'}


def _rts_native_futures_cash(config: Mapping[str, Any]) -> bool:
    """The engine's native futures cash view applies (driver.native_futures_cash)."""
    options = config.get('engine_options') or {}
    return any(strategy.get('futures_margin') not in (None, '') for strategy in config['strategies']) or (
        bool((options.get('realtest_data_bindings') or {}).get('economics')) and any(
            str(facts.get('asset_class', facts.get('type', ''))).lower().startswith('fut')
            for facts in (options.get('instrument_metadata_by_symbol') or {}).values()))


def _rts_compounded(config: Mapping[str, Any], members: Sequence[str] | None = None) -> bool:
    return any(bool(strategy.get('realtest_compounded'))
               for strategy in config.get('strategies', [])
               if (strategy['name'] in members if members is not None
                   else not strategy.get('is_tracker', False)))



_RTS_TRADESTAT = re.compile(r'\bTradeStat(Sum|Avg|Min|Max|StdDev)\s*\(', re.I)
# Fields a report TradeStat may read that the engine leaves out when they are zero.
_RTS_TRADESTAT_ZERO_DEFAULT = {'t_value_in', 't_value_out', 't_roll_costs'}


def _rts_report_tradestats(formula, config, section, name):
    """Replace each TradeStat call by a per-row statistic over the scope's closed trades
    (``stat_tradestat<k>``, filled by _rts_stat_series)."""
    calls = config.setdefault('realtest_source', {}).setdefault('report_tradestats', [])
    out, start = [], 0
    while match := _RTS_TRADESTAT.search(formula, start):
        depth, end, args, arg_start = 1, match.end(), [], match.end()
        while end < len(formula) and depth:
            char = formula[end]
            depth += (char == '(') - (char == ')')
            if char == ',' and depth == 1:
                args.append(formula[arg_start:end])
                arg_start = end + 1
            end += 1
        if depth:
            raise ValueError(f'{section} formula {name!r} has an unbalanced TradeStat call')
        args.append(formula[arg_start:end - 1])
        if len(args) > 2:
            raise ValueError(f'{section} formula {name!r}: a TradeStat symbol argument is not supported in reports')
        count = None
        if len(args) == 2:
            count = float(args[1]) if re.fullmatch(r'\s*\d+(?:\.0*)?\s*', args[1]) else 0.0
            if count < 1:
                raise ValueError(f'{section} formula {name!r}: a report TradeStat count must be a positive whole number')
        value = parse_expression(args[0].strip())
        list(_walk_report_trade_value(value, section, name))
        key = (match.group(1).casefold(), args[0].strip().casefold(), count)
        keys = [tuple(call[:3]) for call in calls]
        if key not in keys:
            calls.append([*key, args[0].strip()])  # JSON-safe: the run config is serialized
            keys.append(key)
        out.append(formula[start:match.start()] + f'stat_tradestat{keys.index(key)}')
        start = end
    out.append(formula[start:])
    return ''.join(out)


def _walk_report_trade_value(node, section, name):
    from photontest.realtest_trade_aliases import TRADE_ALIASES
    if isinstance(node, Number):
        yield node
    elif isinstance(node, Variable):
        if not any(node.name.casefold() == alias.canonical_name.casefold() for alias in TRADE_ALIASES):
            raise ValueError(f'{section} formula {name!r}: TradeStat reads {node.name!r}, not a trade field')
        yield node
    elif isinstance(node, BinOp) and node.op in {'+', '-', '*', '/'}:
        yield from _walk_report_trade_value(node.left, section, name)
        yield from _walk_report_trade_value(node.right, section, name)
    elif isinstance(node, UnaryOp) and node.op == '-':
        yield from _walk_report_trade_value(node.operand, section, name)
    else:
        raise ValueError(f'{section} formula {name!r}: a report TradeStat value may only combine T. fields and numbers')


def _rts_trade_value(node, trade, dates):
    from photontest.realtest_trade_aliases import TRADE_ALIASES, value_for_alias
    if isinstance(node, Number):
        return float(node.value)
    if isinstance(node, Variable):
        alias = next(a for a in TRADE_ALIASES if a.canonical_name.casefold() == node.name.casefold())
        keys = [k for k in (alias.trade_record_key, *alias.fallback_trade_record_keys) if k]
        if not any(k in trade for k in keys) and alias.id not in _RTS_TRADESTAT_ZERO_DEFAULT:
            raise ValueError(f'Report TradeStat field {alias.canonical_name} is not carried on the trade records')
        if alias.value_type == 'date_yyyymmdd_float':
            # Trade records hold report-row indices (sessions on intraday); the field is the row's date.
            index = int(trade[alias.trade_record_key])
            if not 0 <= index < len(dates):
                raise ValueError(f'Report TradeStat field {alias.canonical_name} is outside the reporting window')
            return float(dates[index].strftime('%Y%m%d'))
        return value_for_alias(alias, trade)
    if isinstance(node, UnaryOp):
        return -_rts_trade_value(node.operand, trade, dates)
    left, right = _rts_trade_value(node.left, trade, dates), _rts_trade_value(node.right, trade, dates)
    if node.op == '/':
        return left / right if right else 0.0  # RealTest x/0 = 0
    return left + right if node.op == '+' else left - right if node.op == '-' else left * right


def _rts_money_in(trade, price, quantity):
    """What ``quantity`` units cost at ``price`` at the entry, in the account's money: scaled from the core's own number
    when it converted currencies."""
    if 'entry_value' in trade:
        return trade['entry_value'] * (price / float(trade['entry_price'])) * (quantity / abs(float(trade['shares'])))
    return price * quantity * float(trade.get('point_value', 1))


def _rts_tradestat_rows(calls, trades, dates):
    """Each call per report row: its trade value over the closed trades that exited on or
    before the row (the most recent ``n`` when a count is given; none gives 0)."""
    if not calls:
        return {}
    from photontest.engine.driver_runtime import aggregate_runtime_trade_stat
    count = len(dates)
    closed = sorted((t for t in trades if not t.get('open')), key=lambda t: int(t['exit_date']))
    exits = np.array([int(t['exit_date']) for t in closed], dtype=np.int64)
    # Native T.NetPct is the trade's PctGain (p1_17/met_04); results trades carry pnl, not net_pct.
    closed = [t if 'net_pct' in t else {**t, 'net_pct': float(t['pnl']) / (
        _rts_money_in(t, float(t['entry_price']), abs(float(t['shares']))) or np.inf)}
        for t in closed]
    arrays = {}
    for index, (function, _, limit, value) in enumerate(calls):
        value = parse_expression(value)
        values = [_rts_trade_value(value, t, dates) for t in closed]
        ends = np.searchsorted(exits, np.arange(count), side='right')
        arrays[f'tradestat{index}'] = np.array(
            [aggregate_runtime_trade_stat('tradestat' + function, values[:end][-int(limit):] if limit else values[:end])
             for end in ends], dtype=float)
    return arrays


def _rts_report_formulas(config: Mapping[str, Any]) -> dict[str, list[tuple[str, str]]]:
    from photontest.rts_import import normalize_imported_rts_expression, _rts_minmax_ast
    sections = {'Results': [], 'Graphs': []}
    for item in config.get('realtest_source', {}).get('output_formulas', []):
        section = item['section']
        if section not in sections:
            # Trades columns and TestScan output change no trade; the importer warns that they are ignored.
            continue
        # A leading {format} or {"title"} only styles the column; the importer warns that it is ignored.
        formula = re.sub(r'^\s*(?:\{[^{}]*\}\s*)+', '', item['formula'])
        if '{' in formula or '}' in formula:
            raise ValueError(f'{section} custom column formatting/titles are not supported')
        def statistic(match):
            name = match.group(1).casefold()
            if name in _RTS_FUTURES_CASH_STATS:
                # S.Interest is the account's posted cash credit and margin debit on stocks too (native
                # sole_stock_pct_comp, sole_stock_runtime_c); S.FreeCash needs the futures cash view.
                if name == 'freecash' and not _rts_native_futures_cash(config):
                    raise ValueError(f'{section} statistic S.{match.group(1)} has an exact reporting history only '
                                     'with native futures economics (imported futures or FuturesMargin)')
                if any(not group.startswith('__strategy_caps_') for group in _stats_groups_from_imported_groups(config)):
                    raise ValueError(f'{section} statistic S.{match.group(1)} for a StatsGroup scope is not settled')
                if name == 'freecash' and any(s.get('is_tracker') and s.get('realtest_compounded')
                                              for s in config['strategies']):
                    raise ValueError(f'{section} statistic S.{match.group(1)} for a compounded Benchmark is not settled')
            elif name not in _RTS_REPORT_STATS:
                raise ValueError(f'{section} statistic S.{match.group(1)} has no exact reporting history')
            return 'stat_' + name
        formula = re.sub(r'\bS\.([A-Za-z]\w*)', statistic, formula, flags=re.I)
        formula = re.sub(r'(?<![\w.])BarNum\b', 'stat_number', formula, flags=re.I)
        formula = _rts_report_tradestats(formula, config, section, item['name'])
        if re.search(r'\b(?:T\.|TradeStat)', formula, re.I):
            raise ValueError(f'{section} formula {item["name"]!r} requires an unsupported reporting context')
        expression = normalize_imported_rts_expression(formula, resolve_functions=True)
        from photontest.expr_ast import ast_to_string, walk
        expression = ast_to_string(_rts_minmax_ast(parse_expression(expression)))
        available = {'stat_' + key for key in _RTS_REPORT_STATS | _RTS_FUTURES_CASH_STATS} | {'true', 'false', 'nan'}
        available.update(f'stat_tradestat{k}' for k in range(len(config['realtest_source'].get('report_tradestats', []))))
        available.update(key.casefold() for key in config.get('parameters', {}))
        available.update(name.casefold() for name, _ in sections[section])
        aliases = {name.casefold() for name, _ in sections[section]}
        scope_names = {'combined'} | {s['name'].casefold() for s in config['strategies']} | {
            name.casefold() for name in _stats_groups_from_imported_groups(config)}
        available.update('@' + name for name in scope_names)
        for node in walk(parse_expression(expression)):
            if isinstance(node, FuncCall) and node.name.casefold() in {'extern', 'combined'} and node.args:
                if any(isinstance(inner, Variable) and inner.name.casefold() in aliases
                       for inner in walk(node.args[-1])):
                    raise ValueError(f'{section} aliases inside scoped calls are deferred: native does not recalculate the alias in that scope')
            if isinstance(node, FuncCall) and node.name.casefold() == 'combined' and len(node.args) != 1:
                raise ValueError(f'{section} Combined requires one reporting expression')
            if isinstance(node, FuncCall) and node.name.casefold() == 'extern':
                if len(node.args) != 2 or not isinstance(node.args[0], Variable) or not node.args[0].name.startswith('@'):
                    raise ValueError(f'{section} Extern requires a named strategy/StatsGroup reporting scope')
                if node.args[0].name[1:].casefold() not in scope_names:
                    raise ValueError(f'{section} reporting scope {node.args[0].name!r} is unavailable')
            if isinstance(node, Variable) and node.name.casefold() not in available:
                raise ValueError(f'{section} formula {item["name"]!r} references unavailable {node.name!r}')
            if isinstance(node, FuncCall) and node.name.casefold() not in {
                'sum', 'rt_sum', 'min', 'max', 'rt_min', 'rt_max', 'if', 'abs', 'round', 'rt_round', 'sqrt', 'log', 'pow', 'sqr', 'nonan', 'isnan',
                'combined', 'extern',
            }:
                raise ValueError(f'{section} function {node.name!r} is not supported in reporting')
            if isinstance(node, FuncCall) and node.name.casefold() in {'sum', 'rt_sum'}:
                if len(node.args) != 2 or (
                    not isinstance(node.args[1], Number) and node.args[1] not in (_REPORT_NUMBER, _REPORT_PERIODS)
                ):
                    raise ValueError(f'{section} Sum supports a constant window, S.Number, or S.Number - S.First + 1')
            if isinstance(node, Offset) and (not isinstance(node.n, Number) or node.n.value < 0):
                raise ValueError(f'{section} offsets require nonnegative constant lookbacks')
        sections[section].append((item['name'], expression))
    return sections


def _rts_scopes(results: Sequence[Mapping[str, Any]], config: Mapping[str, Any], capital: float):
    strategies = {s['name']: s for s in config['strategies']}
    scopes = []
    for result in results:
        name = str(result.get('strategy_name') or result.get('name'))
        if name not in strategies:
            continue
        payload = strategies[name]
        start = capital * float(payload.get('allocation') if payload.get('allocation') is not None else 1)
        if start == 0:
            start = capital
        net = np.asarray(result.get('equity_curve_alloc_net', result['equity_curve']), dtype=float)
        curve = net - float(result.get('initial_capital', capital)) + start
        scopes.append((name, curve, start, list(result.get('trades') or []), [name]))
    real = [scope for scope in scopes if not strategies[scope[0]].get('is_tracker', False)]
    if (len(real) == 1 and len([s for s in config['strategies'] if not s.get('is_tracker')]) == 1
            and real[0][2] == capital):
        # The sole real strategy owns the account: its row is the account curve, including
        # account-owned interest (native interest_margin, sole_stock_pct_comp).
        account = np.asarray(results[0]['portfolio_equity_curve'], dtype=float)
        index = scopes.index(real[0])
        real[0] = scopes[index] = (real[0][0], account, *real[0][2:])
    for name, group in _stats_groups_from_imported_groups(config).items():
        if name.startswith('__strategy_caps_'):
            continue  # Photon's lowering of strategy-level caps (MinFreeCash, ...), not a native reporting scope
        member_names = group.get('members', group.get('strategies', []))
        if isinstance(member_names, str):
            member_names = [part.strip() for part in member_names.split(',')]
        members = [scope for scope in scopes if scope[0] in member_names]
        if members:
            group_start = capital
            curve = group_start + sum((scope[1] - scope[2] for scope in members))
            scopes.append((name, curve, group_start, [t for scope in members for t in scope[3]], [scope[0] for scope in members]))
    # A sole real strategy remains the native Combined context even with StatsGroups.
    if len(real) > 1 or any((group.get('id') or group.get('name', '')).casefold() == 'combined'
                            for group in config.get('groups', [])):
        portfolio = next((r for r in results if r.get('strategy_name') == 'PORTFOLIO'), None)
        curve = np.asarray(portfolio['equity_curve'] if portfolio else results[0]['portfolio_equity_curve'], dtype=float)
        scopes.append(('Combined', curve, capital, [t for scope in real for t in scope[3]], [scope[0] for scope in real]))
    return scopes


def _rts_stat_series(scope, dates: pd.DatetimeIndex, data: pd.DataFrame,
                     config: Mapping[str, Any], result_metadata=None, capture=None,
                     session_high=None, account=None) -> dict[str, np.ndarray]:
    """Daily report statistics; ``session_high`` is each intraday session's highest
    within-session profit, which raises the drawdown peaks.
    ``account`` is the Combined equity curve when the report has a Combined scope."""
    name, equity, start, trades, members = scope
    count = len(equity)
    arrays = {key: np.zeros(count, dtype=float) for key in _RTS_REPORT_STATS}
    arrays['equity'] = equity
    arrays['startequity'][:] = start
    arrays['number'] = np.arange(1, count + 1, dtype=float)
    from photontest.metrics.calculator import bar_returns, calendar_periods_per_year
    # One periods-per-year rule for every metric surface (Wave D2): weekend-trading data is 365.
    arrays['bpy'][:] = calendar_periods_per_year(dates, config.get('engine_options', {}).get('trading_days_per_year', 252))
    compounded = _rts_compounded(config, members)
    arrays['compounded'][:] = int(compounded)
    previous = np.r_[start, equity[:-1]]
    metadata = (result_metadata or {}).get(name)
    if metadata is None and len(members) == 1:
        metadata = (result_metadata or {}).get(members[0])
    if metadata is not None and 'realtest_period_profit' in metadata:
        profit = np.asarray(metadata['realtest_period_profit'], dtype=float)
        allocation = np.asarray(metadata['realtest_period_allocation'], dtype=float)
    else:
        member_metadata = [(result_metadata or {}).get(member, {}) for member in members]
        profit = (sum(np.asarray(item['realtest_period_profit'], dtype=float) for item in member_metadata)
                  if member_metadata and all('realtest_period_profit' in item for item in member_metadata)
                  else equity - previous)
        allocation = np.r_[start, start + np.cumsum(profit)[:-1]] if compounded else np.full(count, start)
    arrays['netdlr'] = profit
    arrays['netpct'] = bar_returns(profit, allocation)
    arrays['tweq'] = np.cumprod(1 + arrays['netpct']) * start / float(config.get('initial_capital', 100000)) if compounded else start + np.cumsum(profit)
    own_equity = start + np.cumsum(profit)
    if compounded and np.array_equal(allocation, np.r_[start, own_equity[:-1]]):
        # Own-equity returns telescope; avoid cumulative-product drift at a
        # native statistic rounding boundary (99166.05 -> TWEQ .991661).
        arrays['tweq'] = own_equity / float(config.get('initial_capital', 100000))
    strategies = {strategy['name']: strategy for strategy in config['strategies']}
    dd_compounded = any(strategies[member].get('realtest_drawdown_compounded', compounded) for member in members)
    tw_start = start / float(config.get('initial_capital', 100000)) if compounded else start
    tw_high = arrays['tweq']
    dollar_equity = start + np.cumsum(profit)
    dollar_high = dollar_equity
    if session_high is not None:
        # A session's highest bar mark: its partial profit over the session's fixed allocation.
        high = np.maximum(session_high, profit)
        dollar_high = np.r_[start, dollar_equity[:-1]] + high
        tw_high = (np.r_[tw_start, arrays['tweq'][:-1]] * (1 + bar_returns(high, allocation))
                   if compounded else dollar_high)
        tw_high = np.maximum(tw_high, arrays['tweq'])
    tw_peak = np.maximum.accumulate(np.r_[tw_start, tw_high])[1:]
    dollar_peak = np.maximum.accumulate(np.r_[start, dollar_high])[1:]
    arrays['dddlr'] = dollar_peak - dollar_equity
    arrays['ddpct'] = np.divide(tw_peak - arrays['tweq'], tw_peak, out=np.zeros(count), where=tw_peak != 0) if dd_compounded else arrays['dddlr'] / start
    for i in range(count):
        arrays['ddbars'][i] = (arrays['ddbars'][i-1] + 1 if i else 1) if arrays['dddlr'][i] > 0 else 0
    for key in ('ddpct', 'dddlr', 'ddbars'):
        arrays['max' + key] = np.maximum.accumulate(arrays[key])
    # The captured investment book replaces the trade-based estimate below.
    traded_investment = not (capture and 'investment' in capture)
    close = data.C.unstack('symbol').reindex(dates) if traded_investment else None
    opened = (metadata or {}).get('realtest_first_entry_date') if (metadata or {}).get('target') else None
    first = min([int(t['entry_date']) for t in trades]  # a target strategy's first purchase may still be open
                + ([int(dates.searchsorted(pd.Timestamp(opened)))] if opened else []), default=-1)
    arrays['first'][:] = first + 1
    for trade in trades:
        entry, exit = int(trade['entry_date']), int(trade['exit_date'])
        pnl = float(trade['pnl'])
        size = abs(_rts_money_in(trade, float(trade['entry_price']), abs(float(trade['shares']))))
        pct = pnl / size if size else 0
        bars = float(trade.get('bars_held', exit - entry))
        if 0 <= entry < count:
            arrays['entries'][entry] += 1
        if 0 <= exit < count and not trade.get('open'):
            arrays['rollcosts'][exit] += float(trade.get('roll_costs', 0.0))
        # Native counts each partial exit as its own trade (margin_partial, partial5: Trades 2).
        if 0 <= exit < count and not trade.get('open'):
            arrays['exits'][exit] += 1
            arrays['tradepct'][exit] += pct
            arrays['tradebars'][exit] += bars
            if pnl > 0:
                arrays['wins'][exit] += 1
                arrays['winpct'][exit] += pct
                arrays['winamt'][exit] += pnl
                arrays['winbars'][exit] += bars
            elif pnl < 0:
                arrays['losses'][exit] += 1
                arrays['losspct'][exit] -= pct
                arrays['lossamt'][exit] -= pnl
                arrays['lossbars'][exit] += bars
        lo, hi = max(0, entry), min(count, exit)
        if hi > lo:
            # A partial exit's lots leave a position that the final record spans: count it once.
            arrays['positions'][lo:hi] += not trade.get('partial')
            if traded_investment:
                arrays['invested'][lo:hi] += trade['entry_value'] if 'entry_value' in trade else (close[str(trade['symbol'])].to_numpy()[lo:hi]
                    * abs(float(trade['shares'])) * float(trade.get('point_value', 1)))
    if capture and 'investment' in capture:
        indices = [capture['strategy_names'].index(member) for member in members]
        book = capture['investment'][-count:, indices, :]
        arrays['longinv'] = np.sum(book[:, :, 0], axis=1)
        arrays['shortinv'] = np.sum(book[:, :, 1], axis=1)
        arrays['invested'] = arrays['longinv'] + arrays['shortinv']
        if 'dividends' in capture:
            arrays['dividends'] = np.sum(capture['dividends'][-count:, indices], axis=1)
    if capture and 'futures_margin' in capture:
        indices = [capture['strategy_names'].index(member) for member in members]
        arrays['futuresmargin'] = np.sum(capture['futures_margin'][-count:, indices], axis=1)
    if capture and 'free_cash' in capture:
        # Combined is the view's last column; a strategy or Benchmark row reads its own scope.
        column = len(capture['strategy_names']) if name == 'Combined' else capture['strategy_names'].index(members[0])
        arrays['freecash'] = capture['free_cash'][-count:, column]
    if capture and 'interest' in capture:
        # Native posts interest to Combined; a strategy row carries it only as the account's single real strategy.
        real = [s['name'] for s in config['strategies'] if not s.get('is_tracker')]
        arrays['interest'] = (capture['interest'][-count:] if name == 'Combined' or real == [name]
                              else np.zeros(count))
    exposure_allocation = equity if compounded else np.full(count, start)
    authored = {item['name']: item['fields'] for item in config.get('realtest_source', {}).get('strategies', [])}
    if compounded and account is not None and name != 'Combined' and not any(
            _rts_value(authored.get(member, {}), 'Allocation') or strategies[member].get('is_tracker')
            for member in members):
        # A default-basis compounded strategy sizes from the account, so its exposure is
        # relative to the Combined equity it compounds in (native stats_comp, stats_comp_daily).
        # A Benchmark has its own account and keeps its own equity.
        exposure_allocation = np.asarray(account, dtype=float)
    if compounded and metadata is not None and strategies.get(name, {}).get('is_tracker'):
        # A tracker trades on its own capital, not on the account start its equity is shown from.
        exposure_allocation = equity - start + float(metadata.get('realtest_start_equity', start))
    if name in strategies and strategies[name].get('allocation_basis') == 'start':
        exposure_allocation = np.full(count, start * float(strategies[name].get('allocation_scale', 1)))
    arrays['exposure'] = np.divide(arrays['invested'], exposure_allocation,
                                   out=np.full(count, np.nan), where=exposure_allocation != 0)
    arrays.update(_rts_tradestat_rows(config.get('realtest_source', {}).get('report_tradestats', []), trades, dates))
    # Native rounds statistics half away from zero, then multiplies by the
    # decimal step. Dividing by 1e6 instead changes percent display at ties.
    return {'stat_' + key: (np.copysign(np.floor(np.abs(value) * 1e6 + .5), value) * 1e-6)[:, None]
            for key, value in arrays.items()}


def _rts_eval_report(formulas, matrices, scoped_stats=None):
    from photontest.engine.library import _eval_full_matrix
    from photontest.expr_ast import Variable, walk
    columns = {}
    count = len(matrices['stat_equity'])
    scopes = {name.casefold(): dict(stats) for name, stats in (scoped_stats or {}).items()}
    def evaluate(ast, context):
        inputs = dict(context)
        # The report calendar has one physical row per date; rt_sum uses C as its row mask.
        inputs.setdefault('C', np.ones((count, 1)))
        def cumulative(node):
            if isinstance(node, FuncCall):
                function = node.name.casefold()
                if function in {'combined', 'extern'}:
                    scope = 'combined' if function == 'combined' else node.args[0].name[1:].casefold()
                    if scope not in scopes:
                        raise ValueError(f'Reporting scope {scope!r} is unavailable')
                    values = evaluate(node.args[-1], scopes[scope])
                    name = f'__report_scope_{len(inputs)}'
                    inputs[name] = values
                    return Variable(name)
                args = tuple(cumulative(arg) for arg in node.args)
                if function in {'sum', 'rt_sum'} and args[1] == _REPORT_NUMBER:
                    args = (args[0], Number(float(count)))
                elif function in {'sum', 'rt_sum'} and args[1] == _REPORT_PERIODS:
                    since_first = FuncCall('if', (Compare('>=', _REPORT_NUMBER, _REPORT_FIRST), args[0], Number(0.0)))
                    args = (since_first, Number(float(count)))
                return FuncCall(node.name, args)
            if isinstance(node, (BinOp, Compare)):
                return type(node)(node.op, cumulative(node.left), cumulative(node.right))
            if isinstance(node, UnaryOp):
                return UnaryOp(node.op, cumulative(node.operand))
            if isinstance(node, Offset):
                return Offset(cumulative(node.expr), node.n)
            return node
        lowered = cumulative(ast)
        for node in walk(lowered):
            if isinstance(node, Variable) and node.name.casefold() not in inputs and node.name.casefold() not in {'true', 'false', 'nan'}:
                raise ValueError(f'Report formula references unavailable {node.name!r}')
        values = np.asarray(_eval_full_matrix(lowered, inputs, symbols=['__stats__'], rank_mode='default', dtype=np.float64, use_available_bars=True))
        if values.ndim == 0:
            values = np.full((count, 1), float(values))
        return np.broadcast_to(values, (count, 1))
    for name, expression in formulas:
        ast = parse_expression(expression)
        values = evaluate(ast, matrices)
        matrices[name.casefold()] = np.round(values, 6)
        if not name.startswith('_'):
            columns[name] = values[:, 0]
    return columns


def _rts_testlist_row(scope, stats, dates, config, custom, scoped_stats=None):
    from photontest.metrics.risk_metrics import realtest_sharpe
    name, equity, start, trades, _ = scope
    row = {'Test': '0001', 'Name': str(_rts_value(_rts_fields(config), 'TestName', config['name'])).strip('"'),
           'Dates': f'{_rts_date(dates[0])} - {_rts_date(dates[-1])}'}
    if custom:
        row.update({key: float(values[-1]) for key, values in _rts_eval_report(custom, dict(stats), scoped_stats).items()})
        return row
    first = int(stats['stat_first'][0, 0]) - 1
    periods = len(dates) - first
    # The native default _years intermediate is stored to six decimals.
    years = round((dates[-1] - dates[first]).total_seconds() / (86400 * 365.25), 6) if first >= 0 else 0
    compounded = bool(stats['stat_compounded'][-1, 0])
    net = float(np.sum(stats['stat_netdlr']))
    growth = float(stats['stat_tweq'][-1, 0] / stats['stat_tweq'][first, 0]) if first >= 0 and stats['stat_tweq'][first, 0] else 0.
    ror = (growth ** (1 / years) - 1 if compounded and growth > 0
           else -1. if compounded else float(np.sum(stats['stat_netdlr'][first:])) / start / years) if years > 0 and start else (0. if years == 0 else np.nan)
    ror = round(ror, 6)
    def total(key):
        return float(stats['stat_' + key].sum())
    def ratio(a, b):
        return a / b if b else 0.
    exits, wins, losses = total('exits'), total('wins'), total('losses')
    returns = stats['stat_netpct'][first:, 0] if first >= 0 else np.array([], dtype=float)
    dd = float(stats['stat_maxddpct'][-1, 0])
    row.update(Periods=periods, NetProfit=net, Comp=compounded, ROR=ror, MaxDD=-dd,
        MAR=ratio(ror, dd), Trades=int(exits), PctWins=ratio(wins, exits),
        Expectancy=ratio(total('tradepct'), exits), AvgWin=ratio(total('winpct'), wins),
        AvgLoss=ratio(total('losspct'), losses), WinLen=ratio(total('winbars'), wins),
        LossLen=ratio(total('lossbars'), losses), ProfitFactor=ratio(total('winamt'), total('lossamt')),
        Sharpe=realtest_sharpe(returns, float(stats['stat_bpy'][-1, 0])),
        AvgExp=float(np.mean(stats['stat_exposure'][first:, 0])) if first >= 0 else np.nan,
        MaxExp=float(np.max(stats['stat_exposure'][first:, 0])) if first >= 0 else np.nan)
    return row


_RTS_TRADE_COLUMNS = ['Trade', 'Strategy', 'Symbol', 'Side', 'DateIn', 'TimeIn',
    'QtyIn', 'PriceIn', 'DateOut', 'TimeOut', 'QtyOut', 'PriceOut', 'Reason']
_RTS_TRADE_EXTRAS = ['Bars', 'PctGain', 'Profit', 'PctMFE', 'PctMAE', 'Fraction', 'Size', 'Dividends']
_RTS_COMPACT_TRADE_COLUMNS = ['Strategy', 'Symbol', 'Side', 'DateIn', 'QtyIn',
    'PriceIn', 'FeesIn', 'DateOut', 'QtyOut', 'PriceOut', 'FeesOut', 'TimeIn',
    'TimeOut', 'ValueIn', 'ValueOut']
_RTS_POSITION_COLUMNS = ['Strategy', 'Side', 'Symbol', 'DateIn', 'QtyIn', 'PriceIn', 'PriceNow', 'AllocIn', 'AllocNow']


def _rts_csv_table(name, table, custom=False, custom_columns=()):
    table = table.copy()
    def money(value, decimals):
        return f'(${abs(value):.{decimals}f})' if value < 0 else f'${value:.{decimals}f}'
    def shown(formatter):  # a value that is not available reads n/a, as an empty cell does
        return lambda value: formatter(value) if np.isfinite(value) else 'n/a'
    if name == 'SaveTradesAs' and 'PctGain' in table:
        for key in ['PctGain', 'PctMFE', 'PctMAE', 'Fraction']:
            table[key] = table[key].map(shown(lambda v: f'{v * 100:.2f}%'))
        for key in ['Profit', 'Dividends']:
            table[key] = table[key].map(shown(lambda v: money(v, 2)))
        table['Size'] = table['Size'].map(shown(lambda v: money(v, 0)))
    elif name == 'SaveTradesAs':
        for key in ['QtyIn', 'PriceIn', 'FeesIn', 'QtyOut', 'PriceOut', 'FeesOut', 'ValueIn', 'ValueOut']:
            table[key] = table[key].map(shown(lambda v: format(v, '.6g')))
    elif name == 'SaveStatsAs':
        formats = {'Equity': lambda v: money(v, 2),
                   'Drawdown': lambda v: f'{v * 100:.2f}%',
                   # Saved native controls use two decimals at >=1%, otherwise
                   # four, for the default omitted-precision percent format.
                   'Daily': lambda v: format(v * 100, '.2f' if abs(v * 100) >= 1 else '.4f').rstrip('0').rstrip('.') + '%'}
        for column, formatter in formats.items():
            if column in table and (not custom or column not in custom_columns):
                table[column] = table[column].map(shown(formatter))
    elif name == 'SaveTestListAs' and not custom:
        table['NetProfit'] = table['NetProfit'].map(shown(lambda v: money(v, 0)))
        for key in ['ROR', 'MaxDD', 'PctWins', 'Expectancy', 'AvgWin', 'AvgLoss', 'AvgExp', 'MaxExp']:
            table[key] = table[key].map(shown(lambda v: f'{v * 100:.2f}%'))
        for key in ['MAR', 'WinLen', 'LossLen', 'ProfitFactor', 'Sharpe']:
            table[key] = table[key].map(shown(lambda v: f'{v:.2f}'))
    return table


class _RtsTradeBars:
    """Traded symbols' bars by report row, indexed once. A row where a symbol has no bar reads as NaN."""

    def __init__(self, data, dates, symbols):
        symbol_level, date_level = data.index.names.index('symbol'), data.index.names.index('date')
        self.code = {symbol: i for i, symbol in enumerate(data.index.levels[symbol_level])}
        self.rows, self.data, self.values = len(dates), data, {}
        symbol_codes = np.asarray(data.index.codes[symbol_level], dtype=np.int64)
        report_rows = dates.get_indexer(data.index.levels[date_level])[np.asarray(data.index.codes[date_level])]
        traded = [self.code[symbol] for symbol in symbols]
        self.positions = np.flatnonzero((report_rows >= 0) & np.isin(symbol_codes, traded))
        keys = symbol_codes[self.positions] * self.rows + report_rows[self.positions]
        order = np.argsort(keys)
        self.keys, self.positions = keys[order], self.positions[order]

    def _column(self, field):
        if field not in self.values:
            self.values[field] = self.data[field].to_numpy(dtype=float)[self.positions]
        return self.values[field]

    def at(self, field, symbol, row):
        if not 0 <= row < self.rows:
            raise IndexError(f'report row {row} is outside the calendar')
        key = self.code[symbol] * self.rows + row
        place = int(np.searchsorted(self.keys, key))
        return float(self._column(field)[place]) if place < len(self.keys) and self.keys[place] == key else np.nan

    def span(self, field, symbol, first, last):
        base = self.code[symbol] * self.rows
        return self._column(field)[np.searchsorted(self.keys, base + first):np.searchsorted(self.keys, base + last)]


def _rts_trade_table(results, config, data, dates):
    rows = []
    compact = str(_rts_value(_rts_fields(config), 'SaveTradesType', 'Full')).casefold() == 'compact'
    strategies = {s['name']: s for s in config['strategies']}
    source_fields = {s['name']: s['fields'] for s in config['realtest_source']['strategies']}
    reason_names = {'eod': 'end of test', 'market': 'exit rule', 'limit': 'exit limit',
                    'stop': 'exit stop', 'end_of_data': 'end of data', 'data_ended': 'end of data'}
    stamp = lambda index, time: (_rts_date(dates[index]), time)
    # A dynamic explicit Allocation (S.Equity, Combined(S.Equity), times a constant): native Fraction is the
    # ordered size over S.Alloc at the order (control wave_v/alloc_dynamic_trades); the engine's fraction
    # uses its own sleeve basis, so the report rebuilds S.Alloc from the decision close's equity.
    dynamic = {s['name'] for s in config['strategies']
               if _rts_value(source_fields.get(s['name'], {}), 'Allocation') and s.get('allocation_basis') != 'start'}
    # A resting entry with the default QtyPrice (OrderPrice): native Fraction uses its order level (cheap2_exports
    # full_limit_entry, full_stop_entry, full_short_limit_entry); an intraday fill happens at that level.
    default_resting = {s['name'] for s in config['strategies']
                       if (s.get('entry_limit') or s.get('entry_stop')) and 'qty_price' not in s}
    curves = {}
    if (dynamic or default_resting) and not compact:
        curves = {scope[0]: np.asarray(scope[1], dtype=float)
                  for scope in _rts_scopes(results, config, float(config.get('initial_capital', 100000)))}
        account = next((r for r in results if r.get('strategy_name') == 'PORTFOLIO'), results[0])
        curves.setdefault('Combined', np.asarray(account.get('equity_curve') if account.get('strategy_name') == 'PORTFOLIO'
                                                 else account['portfolio_equity_curve'], dtype=float))
    if any(r.get('is_intraday') for r in results):
        from photontest.bar_context import _intraday_minutes
        options = config.get('engine_options') or {}
        minutes = _intraday_minutes(options.get('timeframe'))
        if not minutes:
            raise ValueError('SaveTradesAs on intraday bars requires a fixed bar size')
        width = pd.Timedelta(minutes=minutes)
        start_labels = str(options.get('bar_label') or data.attrs.get('bar_label') or 'end').casefold() in {'start', 'open'}

        def stamp(index, time):
            # Native intraday rows show the fill's clock time: an open fill at the bar's
            # start, a close or intraday fill at its end (BarTimes End: the bar's label).
            label = pd.Timestamp(dates[index])
            clock = label - width * int(time == 'open') if not start_labels else label + width * int(time != 'open')
            return _rts_date(clock.normalize()), clock.strftime('%H:%M')
    bars = _RtsTradeBars(data, dates, {trade['symbol'] for result in results if result.get('strategy_name') in strategies
                                       for trade in result.get('trades') or []})
    for result in results:
        name = result.get('strategy_name')
        if name not in strategies:
            continue
        strategy = strategies[name]
        for trade in result.get('trades') or []:
            entry, exit = int(trade['entry_date']), int(trade['exit_date'])
            open_position = bool(trade.get('open'))
            if compact and open_position:
                continue
            exit = min(exit, len(dates) - 1)
            entry_time = strategy.get('entry_time', 'next_open')
            exit_time = strategy.get('exit_time', 'next_open')
            kind = trade.get('exit_kind')
            if kind not in reason_names and not open_position:
                raise ValueError(f'SaveTradesAs cannot map exit reason {kind!r}')
            time_in = 'close' if entry_time in {'this_close', 'next_close'} else 'open'
            time_out = 'close' if kind in {'eod', 'end_of_data', 'data_ended'} or exit_time in {'this_close', 'next_close'} else 'open'
            symbol = trade['symbol']
            side = -1 if trade['side'] == 'short' else 1
            price = float(trade['entry_price'])
            # Native split trades carry the exited lot's size in both quantity columns.
            quantity = abs(float(trade['shares']))
            resting_entry = bool(strategy.get('entry_limit') or strategy.get('entry_stop'))
            if resting_entry and time_in != 'close':
                if open_position and 'raw_entry_price' not in trade:
                    raise ValueError('Full SaveTradesAs open resting entry timing is unavailable in the position capture')
                time_in = 'open' if float(trade.get('raw_entry_price', price)) == bars.at('O', symbol, entry) else 'intraday'
                if time_in == 'intraday' and not compact and exit == entry and not open_position:
                    raise ValueError('Full SaveTradesAs excursions for same-bar intraday resting entry and exit are not settled')
            if kind in {'limit', 'stop'} and strategy.get(f'exit_{kind}_time') in {'this_close', 'next_close'}:
                # A close-timed target or stop exits at the bar's close (native wave_v/close_exits).
                time_out = 'close'
            elif kind in {'limit', 'stop'}:
                time_out = ('open' if exit != entry and
                            float(trade.get('raw_exit_price', trade['exit_price'])) == bars.at('O', symbol, exit)
                            else 'intraday')
            (date_in, clock_in), (date_out, clock_out) = stamp(entry, time_in), stamp(exit, time_out)
            if compact:
                row = dict(Strategy=name, Symbol=symbol, Side=side,
                    DateIn=date_in, QtyIn=quantity, PriceIn=price,
                    FeesIn=float(trade.get('entry_commission', 0.)),
                    DateOut=date_out, QtyOut=float(trade.get('qty_out', trade['shares'])),
                    PriceOut=float(trade['exit_price']), FeesOut=float(trade.get('exit_commission', 0.)),
                    TimeIn=clock_in, TimeOut=clock_out,
                    ValueIn=float(trade.get('value_in', 0.)), ValueOut=float(trade.get('value_out', 0.)))
                rows.append((exit, 0 if kind != 'eod' else 1,
                             0 if kind == 'eod' and strategy.get('is_tracker') else 1, row))
                continue
            size = _rts_money_in(trade, price, quantity)
            intraday_entry = resting_entry and time_in == 'intraday'
            first_range = entry + int(time_in in {'close', 'intraday'} if intraday_entry else time_in == 'close')
            last_range = exit + int(time_out == 'close' or open_position)
            fill_out = price if open_position else float(trade['exit_price'])
            high = max(price, fill_out, float(np.fmax.reduce(bars.span('H', symbol, first_range, last_range), initial=price)))
            low = min(price, fill_out, float(np.fmin.reduce(bars.span('L', symbol, first_range, last_range), initial=price)))
            if intraday_entry:
                # Guide 16.10: a long stop or short limit fill keeps the entry bar's high and starts
                # the low at the fill; a long limit or short stop keeps the low and starts the high at the fill.
                stop_entry = bool(strategy.get('entry_stop'))
                if stop_entry == (side == 1):
                    high = max(high, bars.at('H', symbol, entry))
                else:
                    low = min(low, bars.at('L', symbol, entry))
            if time_out == 'intraday':
                # Native daily exits include the adverse side of a target bar
                # or the favorable side of a stop bar, capped at the exit fill.
                if (kind == 'limit') == (side > 0):
                    low = min(low, bars.at('L', symbol, exit))
                else:
                    high = max(high, bars.at('H', symbol, exit))
            fraction = float(trade.get('fraction', 0))
            if not trade.get('open') and strategy.get('qty_price') == 'order_price':
                fraction *= quantity / float(trade.get('qty_in', quantity))
            if 'qty_price' not in strategy and entry_time != 'this_close':
                if entry > 0:
                    fraction *= bars.at('C', symbol, entry - 1) / price
            order_level = None
            if name in default_resting:
                if time_in != 'intraday':
                    # A gap (open) or close fill does not reveal the order level, which the trade does not carry.
                    raise ValueError('Full SaveTradesAs default order-price Fraction for resting entries requires an '
                                     'unavailable original order-price anchor (an entry filled at the open or close)')
                order_level = float(trade.get('raw_entry_price', price))
            start_basis = strategy.get('allocation_basis') == 'start' or (
                not _rts_compounded(config, [name]) and not _rts_value(source_fields[name], 'Allocation'))
            if not (resting_entry and strategy.get('qty_price') == 'order_price') and start_basis:
                start = float(config.get('initial_capital', 100000)) * float(strategy.get('allocation') or 1)
                if strategy.get('allocation_basis') == 'start':
                    start *= float(strategy.get('allocation_scale', 1))
                reference = price
                if strategy.get('qty_price') != 'fill_price' and entry_time != 'this_close' and entry > 0:
                    reference = bars.at('C', symbol, entry - 1)
                if order_level is not None:
                    reference = order_level
                fraction = _rts_money_in(trade, reference, quantity) / start
            elif order_level is not None and name not in dynamic:
                # The engine's ordered fraction: the order's size over the allocation captured when it was
                # sized; an intraday Day order rests while the account moves, so the bar before the fill is
                # not its decision (8a F4). A partial exit row carries its lot's share.
                if 'fraction' not in trade:
                    raise ValueError('Full SaveTradesAs resting-entry Fraction requires the ordered allocation')
                fraction = float(trade['fraction']) * quantity / float(trade.get('qty_in', quantity) or quantity)
            elif name in dynamic:
                basis = strategy.get('allocation_basis') or (
                    'own' if _rts_value(source_fields[name], 'StartPercent') else 'combined')
                curve = curves['Combined' if basis == 'combined' else name][-len(dates):]
                decision = max(0, entry if entry_time == 'this_close' else entry - 1)
                allocation = float(strategy.get('allocation_scale', 1)) * float(curve[decision])
                reference = price
                if strategy.get('qty_price') != 'fill_price' and entry_time != 'this_close' and entry > 0:
                    reference = bars.at('C', symbol, entry - 1)
                if order_level is not None:
                    reference = order_level
                fraction = _rts_money_in(trade, reference, quantity) / allocation if allocation else 0.
            row = dict(Strategy=name, Symbol=symbol, Side=('Open ' if open_position else '') + ('Long' if side > 0 else 'Short'),
                DateIn=date_in, TimeIn=clock_in, QtyIn=quantity,
                PriceIn=price, DateOut='n/a' if open_position else date_out, TimeOut='n/a' if open_position else clock_out,
                QtyOut='n/a' if open_position else float(trade.get('qty_out', trade['shares'])), PriceOut='n/a' if open_position else float(trade['exit_price']),
                Reason='open position' if open_position else reason_names[kind], Bars=trade['bars_held'],
                PctGain=float(trade['pnl']) / _rts_money_in(trade, price, abs(float(trade['shares']))),
                Profit=float(trade['pnl']), PctMFE=(high-price if side > 0 else price-low)/price,
                PctMAE=(low-price if side > 0 else price-high)/price,
                Fraction=fraction, Size=size, Dividends=float(trade.get('dividends', 0.)))
            rows.append((exit, 0 if kind != 'eod' else 1,
                         0 if kind == 'eod' and strategy.get('is_tracker') else 1, row))
    rows.sort(key=lambda item: item[:3])
    if compact:
        return pd.DataFrame([row for *_, row in rows], columns=_RTS_COMPACT_TRADE_COLUMNS)
    numbered = [{'Trade': f'{i:05d}', **row} for i, (*_, row) in enumerate(rows, 1)]
    return pd.DataFrame(numbered, columns=_RTS_TRADE_COLUMNS + _RTS_TRADE_EXTRAS)


def _rts_prepare_test(config, authored, paths):
    settings = _rts_fields(config)
    formulas = _rts_report_formulas(config)
    from photontest.rts_import import _resolve_effective_strategies
    # Reporting needs inherited Compounded/Quantity semantics, not authored provenance.
    config['realtest_source']['strategies'] = [
        {'name': s.name, 'fields': dict(s.fields)} for s in _resolve_effective_strategies(authored, [])]
    for s in list(config['realtest_source']['strategies']):
        tracker = str(_rts_value(s['fields'], 'Tracker', '')).casefold()
        if tracker in {'visible', 'hidden'}:
            config['realtest_source']['strategies'].append({
                'name': ('_' if tracker == 'hidden' else '') + s['name'] + '_track', 'fields': s['fields']})
    source_fields = {s['name']: s['fields'] for s in config['realtest_source']['strategies']}
    _rts_check_closed_equity(config)
    if paths or any(formulas.values()):
        if 'SavePositionsAs' in paths and config.get('engine_options', {}).get('timeframe', '1d') not in {'1d', 'daily'}:
            raise ValueError('SavePositionsAs on intraday histories is not supported (DateIn has no time column)')
        dynamic = [s for s in config['strategies']
                   if _rts_value(source_fields[s['name']], 'Allocation') and s.get('allocation_basis') != 'start']
        # SaveTradesAs Fraction is settled for market entries (wave_v/alloc_dynamic_trades); SavePositionsAs
        # AllocIn/AllocNow cannot be collected through the native service, and a resting entry's order price is
        # not carried on the trade.
        if dynamic and ('SavePositionsAs' in paths or 'SaveTradesAs' in paths and any(
                s.get('entry_limit') or s.get('entry_stop') for s in dynamic)):
            raise ValueError('SavePositionsAs/SaveTradesAs entry allocation for dynamic explicit Allocation is not yet settled')
    if any(strategy.get('owner_fees_in_out') is not None for strategy in config['strategies']) and any(
            re.search(r'\bstat_(?:dddlr|maxdddlr)\b', expression)
            for section in formulas.values() for _, expression in section):
        raise ValueError('RealTest dollar drawdown with owner FeesList is unsettled: native fees_true differs from net-equity dollar drawdown; percentage DD and TWEQ remain supported')
    # Allocation refusals belong to source conversion. Settled lowerable bases retain
    # native allocation and reporting provenance through engine result metadata.
    if re.search(r'[{}]|\?\w+\?', str(_rts_value(settings, 'TestName', ''))):
        raise ValueError('TestName substitution is not supported')
    return formulas, source_fields


def _rts_capture(config, paths, formulas, source_fields, capital):
    has_reports = any(formulas.values()) or 'SaveStatsAs' in paths or 'SaveTestListAs' in paths
    need_open = not config.get('engine_options', {}).get('liquidate_on_end', True) and (has_reports or 'SaveTradesAs' in paths)
    capture = {'positions_requested': 'SavePositionsAs' in paths or need_open,
               'native_starts': {s['name']: capital * float(s.get('allocation') or 1) *
                   (float(s.get('allocation_scale', 1)) if s.get('allocation_basis') == 'start' else 1)
                                 for s in config['strategies']},
               'compounded_by_strategy': {s['name']: s.get('allocation_basis') != 'start' and
                   bool(_rts_compounded(config, [s['name']]) or _rts_value(source_fields[s['name']], 'Allocation'))
                   for s in config['strategies']}}
    capture['futures_margin_requested'] = any(
        re.search(r'\bstat_futuresmargin\b', expression)
        for section in formulas.values() for _, expression in section)
    capture['free_cash_requested'] = any(
        re.search(r'\bstat_freecash\b', expression)
        for section in formulas.values() for _, expression in section)
    capture['interest_requested'] = any(
        re.search(r'\bstat_interest\b', expression)
        for section in formulas.values() for _, expression in section)
    capture['investment_requested'] = has_reports
    capture['dividends_requested'] = any(
        re.search(r'\bstat_dividends\b', expression)
        for section in formulas.values() for _, expression in section) or bool(_rts_closed_equity_strategies(config))
    overrides = {'_rts_output_capture': capture} if (capture['positions_requested'] or
        capture['investment_requested'] or capture['dividends_requested'] or capture['futures_margin_requested']
        or capture['free_cash_requested'] or capture['interest_requested']) else None
    return capture, overrides


def _rts_session_days(results, capture, dates, data):
    """Native intraday reports are daily: one row per engine session (wave H labels).

    Levels (equity curves, invested, margin, free cash) read the session's last bar; flows
    (interest, dividends) sum over it; trade rows move to their bars' sessions and keep
    their bar counts (native WinLen/Bars count bars). Reports read completed sessions only.
    """
    sessions = np.asarray(results[0].get('session_labels') or [], dtype=np.int64)
    count = len(dates)
    if len(sessions) != count:
        raise ValueError('RTS intraday reports require one engine session label per bar')
    first = np.r_[True, sessions[1:] != sessions[:-1]]
    last = np.r_[first[1:], True]
    starts = np.flatnonzero(first)
    day = np.cumsum(first) - 1
    days = pd.DatetimeIndex(pd.to_datetime(sessions[first].astype(str), format='%Y%m%d'))

    def session(index):
        index = int(index)
        return int(day[index]) if 0 <= index < count else (len(days) if index >= count else index)
    daily_results = []
    for result in results:
        daily = dict(result)
        for key in ('equity_curve', 'equity_curve_alloc_net', 'portfolio_equity_curve'):
            if result.get(key) is not None:
                daily[key] = np.asarray(result[key], dtype=float)[-count:][last]
        daily['trades'] = [{**trade, 'entry_date': session(trade['entry_date']), 'exit_date': session(trade['exit_date'])}
                           for trade in result.get('trades') or []]
        periods = (capture or {}).get('realtest_periods', {}).get(result.get('strategy_name'))
        if periods is not None:
            # A session's profit is its bars' sum; its allocation is the one its first bar used
            # (the previous session's closing equity on a compounded basis).
            daily['realtest_period_profit'] = np.add.reduceat(
                np.asarray(periods['realtest_period_profit'], dtype=float)[-count:], starts)
            daily['realtest_period_allocation'] = np.asarray(periods['realtest_period_allocation'], dtype=float)[-count:][first]
        daily_results.append(daily)
    daily_capture = dict(capture or {})
    for key in ('investment', 'futures_margin', 'free_cash'):
        if key in daily_capture:
            daily_capture[key] = np.asarray(daily_capture[key])[-count:][last]
    for key in ('interest', 'dividends'):
        if key in daily_capture:
            daily_capture[key] = np.add.reduceat(np.asarray(daily_capture[key], dtype=float)[-count:], starts, axis=0)
    daily_data = pd.DataFrame({'C': []}, index=pd.MultiIndex.from_arrays([[], []], names=['date', 'symbol']))
    if 'investment' not in daily_capture:
        # Marks for the trade-based invested estimate: each symbol's last known close at the session's end.
        # (data.C.unstack('symbol').reindex(dates).ffill().iloc[last].stack(future_stack=True), on arrays: the
        # pandas reshapes dominated this on large panels)
        series = data.C
        index = series.index.remove_unused_levels()
        level = index.names.index('symbol')
        symbols = index.levels[level]
        rows = pd.DatetimeIndex(dates).get_indexer(index.get_level_values('date'))
        values = series.to_numpy()
        if not np.issubdtype(values.dtype, np.floating):
            values = values.astype(float)
        dense = np.full((count, len(symbols)), np.nan, dtype=values.dtype)
        inside = rows >= 0
        dense[rows[inside], index.codes[level][inside]] = values[inside]
        latest = np.maximum.accumulate(np.where(np.isnan(dense), 0, np.arange(count)[:, None]), axis=0)
        marks = np.take_along_axis(dense, latest[last], axis=0)
        frame_index = pd.MultiIndex.from_product([days.rename('date'), symbols.rename('symbol')])
        daily_data = pd.DataFrame({'C': marks.ravel()}, index=frame_index)
    return daily_results, daily_capture, days, daily_data, starts


def _rts_session_highs(bar_scope, capture, starts, count):
    """Each session's highest within-session cumulative profit, from the scope's bar periods.

    The bar profit follows _rts_stat_series: the engine's RealTest periods when captured
    (scope, sole member or member sum), else the scope curve's change.
    """
    name, curve, start, _, members = bar_scope
    # One scope reads one or a few members: convert only those, not every strategy's whole curve.
    captured = {key if key != 'PORTFOLIO' else 'Combined': value
                for key, value in (capture or {}).get('realtest_periods', {}).items()}
    def period(key):
        return np.asarray(captured[key]['realtest_period_profit'], dtype=float)[-count:]
    profit = period(name) if name in captured else None
    if profit is None and len(members) == 1 and members[0] in captured:
        profit = period(members[0])
    if profit is None and members and all(member in captured for member in members):
        profit = sum(period(member) for member in members)
    if profit is None:
        curve = np.asarray(curve, dtype=float)
        profit = np.diff(np.r_[start, curve])[-count:]
    cumulative = np.cumsum(profit)
    before = np.r_[0., cumulative[starts[1:] - 1]]
    within = cumulative - np.repeat(before, np.diff(np.r_[starts, count]))
    return np.maximum.reduceat(within, starts)


def _rts_closed_equity_strategies(config) -> set[str]:
    """Strategies authored with MarkToMarket: False (closed-trade equity in the reports)."""
    from photontest.rts_import import _parse_bool_or_none
    return {s['name'] for s in config.get('realtest_source', {}).get('strategies', [])
            if _parse_bool_or_none(_rts_value(s.get('fields', {}), 'MarkToMarket')) is False}


def _rts_check_closed_equity(config) -> None:
    """Report-side bounds of MarkToMarket: False (the importer refuses the trade-side ones)."""
    names = _rts_closed_equity_strategies(config)
    if not names:
        return
    options = config.get('engine_options', {})
    if str(options.get('timeframe', '1d')) not in {'1d', 'daily'}:
        raise ValueError('MarkToMarket: False reports on intraday bars are not settled')
    if options.get('idle_cash') is not None or any(
            float(options.get(key, 0.0) or 0.0) for key in ('cash_interest_rate_annual', 'margin_interest_rate_annual')):
        raise ValueError('MarkToMarket: False with account interest is not settled')
    if _rts_native_futures_cash(config):
        raise ValueError('MarkToMarket: False with futures economics is not settled')
    if not options.get('liquidate_on_end', True):
        raise ValueError('MarkToMarket: False with positions open at the end of the test is not settled')
    for strategy in config['strategies']:
        if strategy['name'] not in names:
            continue
        for key in ('owner_fees_in_out', 'owner_cash_in_out', 'slippage', 'open_slip', 'close_slip', 'limit_slip',
                    'stop_slip'):
            if strategy.get(key):
                raise ValueError(f"{strategy['name']}: MarkToMarket: False with {key} is not settled")
        if _rts_value(next(s['fields'] for s in config['realtest_source']['strategies']
                           if s['name'] == strategy['name']), 'CashInOut'):
            raise ValueError(f"{strategy['name']}: MarkToMarket: False with CashInOut is not settled")


def _rts_closed_equity_reports(config, data, results, capture, dates):
    """MarkToMarket: False: each such strategy's report equity is closed-trade equity (its marked net curve less
    its open positions' unrealized P&L and the dividends they hold) and its S.Invested is at cost; Combined and
    StatsGroups sum the members (native investment_graphs_false, wave_v/mtm_false_costs). Trades are unchanged."""
    names = _rts_closed_equity_strategies(config)
    if not names:
        return results, capture
    count = len(dates)
    close = data.C.unstack('symbol').reindex(dates).ffill()
    capture = dict(capture or {})
    investment = np.array(capture['investment'], dtype=float, copy=True) if 'investment' in capture else None
    strategy_names = list(capture.get('strategy_names') or [])
    out, total = [], np.zeros(count)
    for result in results:
        name = result.get('strategy_name')
        if name not in names:
            out.append(result)
            continue
        held, cost, closed_dividends = np.zeros(count), np.zeros((count, 2)), np.zeros(count)
        for trade in result.get('trades') or []:
            entry = int(trade['entry_date'])
            exit = count if trade.get('open') else int(trade['exit_date'])
            side = -1.0 if trade['side'] == 'short' else 1.0
            shares, price = abs(float(trade['shares'])), float(trade['entry_price'])
            value = float(trade.get('point_value', 1.0))
            bars = slice(max(entry, 0), min(exit, count))
            if 'open_books' not in capture:
                held[bars] += side * shares * value * (close[trade['symbol']].to_numpy(dtype=float)[bars] - price)
                cost[bars, 0 if side > 0 else 1] += shares * price * value
            if not trade.get('open') and 0 <= exit < count:
                closed_dividends[exit:] += float(trade.get('dividends', 0.0))
        index = strategy_names.index(name)
        if 'open_books' in capture:
            books = np.asarray(capture['open_books'], dtype=float)[-count:, index]
            held, cost = books[:, 0], books[:, 1:]
        received = np.cumsum(np.asarray(capture['dividends'], dtype=float)[-count:, index])
        contribution = held + received - closed_dividends
        total += contribution
        change = np.diff(np.r_[0.0, contribution])
        adjusted = dict(result)
        for key in ('equity_curve', 'equity_curve_alloc_net'):
            if key in result:
                adjusted[key] = list(np.asarray(result[key], dtype=float) - contribution)
        if 'realtest_period_profit' in result:
            adjusted['realtest_period_profit'] = list(np.asarray(result['realtest_period_profit'], dtype=float) - change)
        if investment is not None:
            investment[-count:, index, :] = cost
        out.append(adjusted)
    change = np.diff(np.r_[0.0, total])
    for i, result in enumerate(out):
        adjusted = dict(result)
        if 'portfolio_equity_curve' in result:
            adjusted['portfolio_equity_curve'] = list(np.asarray(result['portfolio_equity_curve'], dtype=float) - total)
        if result.get('strategy_name') == 'PORTFOLIO':
            adjusted['equity_curve'] = list(np.asarray(result['equity_curve'], dtype=float) - total)
            if 'realtest_period_profit' in result:
                adjusted['realtest_period_profit'] = list(np.asarray(result['realtest_period_profit'], dtype=float) - change)
        out[i] = adjusted
    if investment is not None:
        capture['investment'] = investment
    return out, capture


def _rts_test_tables(config, data, results, capture, paths, formulas, capital):
    tables = {}
    need_open = not config.get('engine_options', {}).get('liquidate_on_end', True) and (
        any(formulas.values()) or 'SaveStatsAs' in paths or 'SaveTestListAs' in paths or 'SaveTradesAs' in paths)
    dates = pd.DatetimeIndex(pd.to_datetime(results[0]['bar_dates']))
    offset = int(results[0].get('source_bar_offset') or 0)
    windowed = {}

    def window():
        """The source rows inside the reporting window, filtered only for the tables that read source bars."""
        if not offset:
            return data
        if 'frame' not in windowed:
            windowed['frame'] = data.loc[data.index.get_level_values('date') >= dates[0]]
        return windowed['frame']
    report_results = [{**result, 'trades': list(result.get('trades') or [])} for result in results]
    report_results, capture = _rts_closed_equity_reports(config, window(), report_results, capture, dates)
    if need_open:
        from photontest.engine.options import resolve_backtest_point_value
        positions = capture.get('positions', [])
        options = config.get('engine_options') or {}
        point_values = (resolve_backtest_point_value(options, options.get('instrument_metadata_by_symbol'),
                                                    [position['Symbol'] for position in positions]) if positions else 1.)
        for position, point_value in zip(positions, np.broadcast_to(point_values, (len(positions),))):
            result = next(r for r in report_results if r.get('strategy_name') == position['Strategy'])
            entry = int(dates.get_indexer([pd.Timestamp(position['DateIn'])])[0])
            if entry < 0:
                raise ValueError('Open position entry precedes the reporting calendar')
            strategy = next(s for s in config['strategies'] if s['name'] == position['Strategy'])
            action_policy = str(options.get('corporate_action_policy') or options.get('dividend_policy') or 'none').strip().lower()
            if ('SaveTradesAs' in paths and str(_rts_value(_rts_fields(config), 'SaveTradesType', 'Full')).casefold() == 'full'
                    and not strategy.get('ignore_dividends') and 'dividend' in data
                    and action_policy in {'separate_actions', 'separate_cash_actions', 'raw_with_separate_actions'}):
                symbol_data = window().xs(position['Symbol'], level='symbol')
                if symbol_data.loc[symbol_data.index >= dates[entry], 'dividend'].fillna(0).ne(0).any():
                    raise ValueError('Full SaveTradesAs open-position Dividends are unavailable in the position capture')
            qty, price = position['QtyIn'], position['PriceIn']
            result['trades'].append(dict(entry_date=entry, exit_date=len(dates), symbol=position['Symbol'],
                side='long' if position['Side'] > 0 else 'short', entry_price=price, exit_price=0,
                shares=qty, qty_in=qty, pnl=0, bars_held=len(dates)-1-entry, open=True,
                exit_kind='', fraction=position['_Fraction'], point_value=float(point_value),
                **({'entry_value': qty * price * float(point_value) * position['_Rate'], 'exit_value': 0.0,
                    'entry_rate': position['_Rate'], 'exit_rate': 1.0} if '_Rate' in position else {})))
    if 'SaveTradesAs' in paths:
        tables['trades'] = _rts_trade_table(report_results, config, window(), dates)
    if 'SavePositionsAs' in paths:
        trackers = {s['name'] for s in config['strategies'] if s.get('is_tracker')}
        positions = pd.DataFrame([p for p in capture.get('positions', []) if p['Strategy'] not in trackers], columns=_RTS_POSITION_COLUMNS)
        positions['DateIn'] = positions['DateIn'].map(_rts_date)
        tables['positions'] = positions
    if 'SaveStatsAs' in paths or 'SaveTestListAs' in paths or any(formulas.values()):
        report_results = [{**result, 'trades': closed_trades(result)} for result in report_results]
        stat_results, stat_capture, stat_dates = report_results, capture, dates
        stat_data, highs = window, {}
        if any(r.get('is_intraday') for r in results):
            stat_results, stat_capture, stat_dates, daily_data, starts = _rts_session_days(
                report_results, capture, dates, window())
            stat_data = lambda: daily_data
            highs = {scope[0]: _rts_session_highs(scope, capture, starts, len(dates))
                     for scope in _rts_scopes(report_results, config, capital)}
        scopes = _rts_scopes(stat_results, config, capital)
        account = next((s[1] for s in scopes if s[0] == 'Combined'), None)
        summary_name = 'Combined' if any(s[0] == 'Combined' for s in scopes) else next(
            (s['name'] for s in config['strategies'] if not s.get('is_tracker')), config['strategies'][0]['name'])
        metadata = {result.get('strategy_name'): result for result in stat_results}
        if 'PORTFOLIO' in metadata:
            metadata['Combined'] = metadata['PORTFOLIO']
        def statistics(scope):
            stats = _rts_stat_series(scope, stat_dates, stat_data(), config, metadata, stat_capture,
                                     highs.get(scope[0]), account)
            stats.update({name.casefold(): np.full((len(stat_dates), 1), value, dtype=float)
                          for name, value in config.get('parameters', {}).items()
                          if isinstance(value, (int, float))})
            return stats
        scoped_stats = None
        if any(re.search(r'\b(?:combined|extern)\s*\(', expression, re.I)
               for section in formulas.values() for _, expression in section):
            scoped_stats = {scope[0].casefold(): statistics(scope) for scope in scopes}
            scoped_stats.setdefault('combined', scoped_stats[summary_name.casefold()])
        stats_rows = []
        show_stats = 'SaveStatsAs' in paths or bool(formulas['Graphs'])
        date_strings = [_rts_date(d) for d in stat_dates] if show_stats else []
        for scope in scopes:
            stats = scoped_stats[scope[0].casefold()] if scoped_stats is not None else statistics(scope)
            graph_formulas = list(formulas['Graphs'])
            names = {name.casefold() for name, _ in graph_formulas}
            graph_formulas.extend((name, expression) for name, expression in
                [('Equity', 'stat_equity'), ('Drawdown', '-stat_ddpct'), ('Daily', 'stat_netpct')]
                if name.casefold() not in names)
            graphs = _rts_eval_report(graph_formulas, dict(stats), scoped_stats)
            if show_stats:
                stats_rows.append(pd.DataFrame({'Date': date_strings, 'Strategy': scope[0], **graphs,
                                                '_date': pd.DatetimeIndex(stat_dates)}))
            if scope[0] == summary_name:
                if 'SaveTestListAs' in paths or formulas['Results']:
                    tables['testlist'] = pd.DataFrame([_rts_testlist_row(scope, stats, stat_dates, config, formulas['Results'], scoped_stats)])
        if stats_rows:
            table = pd.concat(stats_rows)  # sorted on real dates: the display year has two digits
            tables['stats'] = table.sort_values('_date', kind='stable').drop(columns='_date').reset_index(drop=True)
    return tables


def _rts_after_tax(results, rates, config, positions):
    """Settings TaxRates: the results after tax as ``after_tax`` on the account's row."""
    from photontest.cli_results import _book_row
    from photontest.engine.options import resolve_backtest_point_value
    from photontest.metrics.after_tax import after_tax, tax_rates

    trackers = {s['name'] for s in config['strategies'] if s.get('is_tracker')}
    held = [p for p in positions if p['Strategy'] not in trackers]
    options = config.get('engine_options') or {}
    points = resolve_backtest_point_value(options, options.get('instrument_metadata_by_symbol'), [p['Symbol'] for p in held]) if held else 1.0
    book = _book_row(results)
    money = (book or {}).get('currency')

    def gain(p, point):
        now = 1.0 if money is None else money['rates'].get(money['symbols'][p['Symbol']], [1.0])[-1]
        paid = now if money is None or p['Symbol'] in money['futures'] else p['_Rate']  # the account paid at the rate of the purchase
        return (p['PriceNow'] * now - p['PriceIn'] * paid) * p['QtyIn'] * p['Side'] * float(point)

    found = None if book is None else after_tax(book, tax_rates(rates), [
        {'side': 'long' if p['Side'] > 0 else 'short', 'bought': p['DateIn'], 'gain': gain(p, point)}
        for p, point in zip(held, np.broadcast_to(points, (len(held),)))])
    if found:
        book['after_tax'] = found


def _rts_opt_integer(settings, name, default, *, positive=False):
    raw = _rts_value(settings, name, default)
    try:
        value = float(raw)
    except (ValueError, TypeError):
        raise ValueError(f'{name} requires an integer') from None
    if not np.isfinite(value) or value != int(value) or value < int(positive):
        raise ValueError(f'{name} requires {"a positive" if positive else "a nonnegative"} integer')
    return int(value)


def _rts_opt_windows(config, data, settings):
    dates = pd.DatetimeIndex(data.index.get_level_values('date').unique()).sort_values()
    options = config.get('engine_options', {})
    dates = dates[build_period_selected_mask(
        dates, analysis_start=options.get('analysis_start') or config.get('start_date'),
        analysis_end=options.get('analysis_end') or config.get('end_date'))]
    if dates.empty:
        raise ValueError('RTS Optimize has no dates in the execution window')
    unit = str(_rts_value(settings, 'OptTimeUnit', 'None')).casefold()
    if unit == 'none':
        return [(dates[0], dates[-1])]
    if unit != 'days':
        raise ValueError(f'OptTimeUnit {unit!r} calendar windows are not yet native-settled')
    anchor = str(_rts_value(settings, 'OptAnchor', 'None')).casefold()
    if anchor not in {'none', 'start', 'end'}:
        raise ValueError('OptAnchor requires None, Start or End')
    length = _rts_opt_integer(settings, 'OptTestLength', 1, positive=True)
    step = _rts_opt_integer(settings, 'OptTestInterval', length, positive=True)
    # Native counts days with bars by calendar date, on Daily and intraday clocks alike.
    day = dates.normalize()
    changed = day[1:] != day[:-1]
    first, last = dates[np.r_[True, changed]], dates[np.r_[changed, True]]
    return [(first[0] if anchor == 'start' else first[i],
             last[-1] if anchor == 'end' else last[min(i + length, len(last)) - 1])
            for i in range(0, len(first), step)]


def _rts_holdout_request(mode, trial_log, holdout_start, open_holdout, reopen, new_project):
    """Refuse trial-log and holdout options that do not go together, before any work."""
    from photontest.research.trial_registry import default_registry_path
    if mode not in {'test', 'optimize'} and (trial_log or holdout_start is not None or open_holdout or reopen or new_project):
        raise ValueError('trial_log and the holdout options apply to Test and Optimize only')
    if reopen and not open_holdout:
        raise ValueError('reopen needs open_holdout="reason"')
    if open_holdout and mode == 'optimize':
        raise ValueError('open_holdout shows the days set aside to one setup, and Optimize runs many: pick one, then Test it')
    if open_holdout and trial_log is False:
        raise ValueError('open_holdout needs trial_log: the opening is recorded there')
    if open_holdout and default_registry_path() is None:
        raise ValueError('open_holdout records the opening in the count file, which PHOTONTEST_TRIAL_REGISTRY_PATH=off switches off')


def _rts_trial_start(index, authored, source, trial_log=None, *, data=None, bindings=None, engine_options=None, book=None):
    """What a run tries (``rts_variants.research_identity``), the file it counts in (None: no count) and the ``keys`` of its
    project: the rules of the whole ``book`` when this text is a part of one, its path and its own rules."""
    from photontest.research.tries import registry_file, script_key
    from photontest.rts_variants import research_identity
    identity = research_identity(index, authored, data=data, bindings=bindings, engine_options=engine_options)
    return {'path': registry_file(trial_log), **identity,
            'keys': list(dict.fromkeys(filter(None, (book or identity['family'], script_key(source), identity['family']))))}


def _rts_project_holdout(trial, *, start, open_holdout, reopen, new_project):
    """The days this run leaves out, by its request and its project's record; None when there are none."""
    from photontest.research.holdout import project_holdout
    found = project_holdout(trial['keys'], start=start, keep=trial['path'] is not None, new_project=new_project)
    if open_holdout and found['start'] is None:
        raise ValueError('Nothing is set aside for this script yet. Set them aside first.')
    if open_holdout and found['opened'] and not reopen:
        raise ValueError(f"the days from {found['start']} on were already opened: {'; '.join(found['opened'])}. They are shown "
                         "again only when that is asked for; that opening is recorded too")
    if found['start'] is None and found['note'] is None:
        return None
    return {**found, 'open_holdout': open_holdout, 'reopen': bool(reopen)}


def _rts_sealed_holdout(holdout):
    """The start of a sealed (not opened) holdout: the load cuts it before binding datasets, so a funding month not
    published yet inside the sealed span neither refuses the run nor shows its dates."""
    return holdout['start'] if holdout is not None and not holdout.get('open_holdout') else None


def _rts_apply_holdout(data, holdout, log):
    """Cut (or once open) the days set aside on the loaded frame, before any preparation; the info says so in words."""
    if holdout is None:
        return data, {}
    if holdout['start'] is None:
        return data, {'holdout_note': holdout['note']}
    from photontest.research.holdout import apply_holdout
    start, opened = holdout['start'], holdout['open_holdout']
    if opened:  # recorded once the result is ready (run_rts)
        info = {'holdout_start': start, 'holdout_opened': True, 'holdout_opening': len(holdout['opened']) + 1}
    else:
        data, info = apply_holdout(data, start)
    last = data.index.get_level_values(0).max().date().isoformat()
    if opened:
        text = f'This test shows the held-out days alone, {start} to {last}, for this one setup (opening {info["holdout_opening"]}, recorded).'
    else:
        text = f'This test stops on {last}: the days from {start} on are set aside.'
        if holdout['kept'] == start:
            text += ' They can be opened once, with a reason.'
            if log['path'] is None:
                text += ' A run that is not counted stops there too.'
    if holdout['viewed']:
        text += f' Already viewed: an earlier run of this script showed days up to {holdout["viewed"]}.'
    return data, {**info, 'holdout_viewed': holdout['viewed'],
                  'holdout_note': ' '.join(filter(None, (text, holdout['note'])))}


def _rts_trial_log(log, holdout_info, tried, finished, book, data=None):
    """The run's tries: its family's counts, and beside ``book``'s Sharpe what luck alone is expected to reach after that
    many finished tries over comparable days (at least half of the run's trading days in ``data``). ``tried`` are setups, ``finished`` maps each finished one to its book line.
    Returns (info, note)."""
    from photontest.research.tries import log_tries, luck_sharpe
    info = {'registry_key': None, 'n_trials': None, 'n_sharpes': None, 'history': None, 'n_comparable': None, 'sharpe': None,
            'years': None, 'luck_sharpe': None, 'holdout_start': holdout_info.get('holdout_start'),
            'holdout_opened': bool(holdout_info.get('holdout_opened')),
            **{key: holdout_info.get(key) for key in ('holdout_opening', 'holdout_viewed', 'holdout_note')}}
    if log is None:
        return info, None
    counts, note = log_tries(log['path'], log['family'], tried, {
        setup: {key: line.get(key) for key in ('sharpe', 'first_day', 'last_day')} for setup, line in finished.items()},
        keys=log['keys'], last_day=max((line.get('last_day') or '' for line in finished.values()), default=''),
        days=[day for day in np.datetime_as_string(np.unique(data.index.levels[0].to_numpy().astype('datetime64[D]')))
              if book['first_day'] <= day <= book['last_day']] if data is not None and book and book['first_day'] else ())
    if counts:
        info.update(counts, registry_key=log['family'], sharpe=book and book['sharpe'], years=book and book['years'])
        info['luck_sharpe'] = luck_sharpe(info['n_comparable'] or 0, book['years']) if book else None
    info['count_note'] = note
    return info, note


def _rts_check_learn_candidates(source, authored, index, bindings, defaults, candidates, default_data):
    """``-check`` of an Optimize: the Learn items of each of its ``candidates``, as that candidate imports them.

    A parameter can fold away a Learn input's read of ``?StartDate`` or ``?EndDate`` (``IF(UseDate, ...)`` with the
    default 0), so the default import alone passes a grid whose other candidates Optimize refuses. Candidates that agree
    on the parameters that Learn, Library, Data or Column text names are read once; the first one refused raises.
    """
    if not authored.learns:
        return
    texts = [*authored.learns.values(), *authored.library.values(), *authored.data.values(),
             *authored.columns.values()]
    read = [name for name in defaults if any(re.search(rf'(?<![\w.$?@#]){re.escape(name)}(?!\w)', str(text), re.I)
                                             for text in texts)]
    programs = {}
    for candidate in candidates:
        programs.setdefault(tuple(candidate[name] for name in read), candidate)
    programs.pop(tuple(defaults[name] for name in read), None)  # the default import already checked it
    for values, candidate in programs.items():
        try:
            prepare(source, authored, index, mode='optimize', data=default_data, bindings=bindings, parameters=candidate,
                    read_bars=False)
        except ValueError as exc:
            shown = ', '.join(f'{name} = {value}' for name, value in zip(read, values) if value != defaults[name])
            raise ValueError(f'Optimize candidate {shown}: {exc}') from exc


def _rts_optimize_choices(authored, mode, *, split):
    """(defaults, choices) of an Optimize: every parameter's default, and the values of those that vary.

    RealTest varies the parameters marked ``{x}``. So does PhotonTest when the script uses ``{x}`` anywhere, also on
    a line that a later section replaces. A script that never uses it varies every parameter with several values
    (a PhotonTest rule); with none, only an Optimize ``split`` by date, strategy or symbol has something to run."""
    from photontest.rts_import import _parse_rt_parameter_values, _strip_comments
    marked = '\0' in _strip_comments(re.sub(r'\{\s*x\s*\}', '\0', authored.effective_source, flags=re.I),
                                     notes_sections=True)
    defaults, choices = {}, {}
    # A named Ensemble axis (B26) is spread over copies at import; it is not an optimizer parameter.
    named_axes = {label.casefold() for ensemble in authored.ensembles for label, _ in ensemble.axes
                  if not label.startswith('Ensemble(')}
    for name, declaration in authored.parameters.items():
        if name.casefold() in named_axes:
            continue
        selected = mode != 'defaults' and (not marked or bool(re.search(r'\{x\}', declaration, re.I)))
        values, defaults[name] = _parse_rt_parameter_values(declaration, expand=selected)
        if selected and (marked or len(values) > 1):
            choices[name] = values
    if not (choices or marked or split or mode == 'defaults'):
        raise ValueError('Nothing to optimize: every parameter has one value. List the values to try in the '
                         'Parameters section, for example "Len: 5, 10, 20"')
    return defaults, choices


def _rts_optimize_plan(mode, choices, tests, skipped, *, windows, strategies, symbols):
    """What an Optimize is about to run, in one line: "9 tests: Len 3 values x Level 3 values"."""
    def count(number, noun):
        return f'{number:,} {noun}' + ('' if number == 1 else 's')
    parts = [f'{name} {count(len(values), "value")}' for name, values in choices.items()]
    splits = [count(number, noun) for number, noun in (
        (windows, 'date window'), (strategies, 'strategy block'), (symbols, 'symbol')) if number > 1]
    how = {'random': 'random picks from ', 'sequential': 'one parameter at a time, '}.get(mode, '') if parts else ''
    return (f'{count(tests, "test")}: ' + how + (' x '.join(parts) or "the script's own values")
            + (f', for each of {" x ".join(splits)}' if splits else '')
            + (f' ({count(skipped, "test")} left out by SkipTestIf)' if skipped else ''))


_RTS_TRIAL_COLUMNS = ('rank', 'name', 'strategy', 'symbol', 'dates', 'score', 'net_profit', 'annual_return_pct', 'max_drawdown_pct', 'mar',
                      'sharpe', 'trades', 'defaults', 'listed')


def _rts_score(column, row, book, own):
    """What a test is judged by: the numbers its line in the trials table shows. A test without a loss or a fall is the
    best there is, where RealTest's list, and so ``SaveTestListAs``, has 0. ``own``: the script's formula is the score."""
    value, annual, fall = float(row[column]), book.get('annual_return_pct'), book.get('max_drawdown_pct')
    if own or column not in {'ProfitFactor', 'ROR', 'MaxDD', 'MAR'}:
        return value
    if column == 'ProfitFactor':
        return np.inf if value == 0 and row['AvgWin'] > 0 else value
    if annual is None or fall is None:
        return value
    return {'ROR': annual / 100, 'MaxDD': -fall / 100, 'MAR': annual / fall if fall else np.inf if annual > 0 else 0.}[column]


def _rts_trials_table(ranked, defaults, choices, *, strategies, symbols, dated, listed):
    """Every test an Optimize ran, best score first. ``defaults`` marks a test of the script's own values; ``listed``
    is its place in the result list when the script itself sets how that list is sorted or kept."""
    records = []
    for rank, (row, score, _, order, book, trial) in enumerate(ranked, 1):
        annual, drawdown = book.get('annual_return_pct'), book.get('max_drawdown_pct')
        split = ({'strategy': strategies[order[2]][0], 'symbol': symbols[order[3]]} if len(strategies) > 1 < len(symbols)
                 else {'name': row['Name']} if len(strategies) * len(symbols) > 1 else {})
        records.append({
            'rank': rank, **split, **({'dates': row['Dates']} if dated else {}),
            **{(f'Parameters.{name}' if name.casefold() in _RTS_TRIAL_COLUMNS else name): trial.config[name]
               for name in choices},
            'score': score, 'net_profit': book.get('net_profit'), 'annual_return_pct': annual,
            'max_drawdown_pct': drawdown, 'mar': annual / drawdown if annual is not None and drawdown else None,
            'sharpe': book.get('sharpe'), 'trades': book.get('trades'),
            'defaults': all(trial.config[name] == defaults[name] for name in choices),
            **({} if listed is None else {'listed': listed.get(order)})})
    table = pd.DataFrame(records)
    return table if listed is None else table.astype({'listed': 'Int64'})


def _run_rts_optimize(source, authored, config, bindings, output_dir, *, index, default_data=None,
                      check_only=False, engine_options=None, trial_log=None, holdout=None, announce=None):
    """RTS Optimize. ``check_only`` (``photontest -check``) stops after the script checks, before any data."""
    from dataclasses import replace
    from itertools import product
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.cli_results import book_line, optimize_report
    from photontest.rts_import import _safe_eval_numeric, _safe_numeric_dependencies
    from photontest.engine.rust.dispatch import slow_sweep_line
    from photontest.rts_variants import setup_hash
    from photontest.research.optimizer import optimize, optimize_configs, OptimizeResult, OptimizationWorkItem
    from photontest.research.search import SequentialSearcher
    from photontest.research.optimizer import _random_configs

    settings = _rts_fields(config)
    if authored.source_model.optimization.parameters:
        raise ValueError('Optimize parameter declarations are not native RTS syntax; use Parameters with {x} selectors')
    if _rts_flag(settings, 'OptWalkForward'):
        raise ValueError('OptWalkForward is deferred: native generates continuous full-span WalkForward IS/OOS replay; independent Python WFO windows cannot reproduce its position/capital and parameter-dependent indicator state cheaply; from Python, photontest.research.rts_walk_forward.walk_forward_script runs a walk-forward in one continuous run that carries positions')
    for name in ('ResultsFile', 'SaveChartsTo', 'SavePositionsAs'):
        if _rts_value(settings, name):
            raise ValueError(f'{name} is unsupported in RTS Optimize')
    mode = str(_rts_value(settings, 'OptimizeMode', 'Combinatorial')).casefold()
    if mode not in {'combinatorial', 'random', 'defaults', 'sequential'}:
        raise ValueError(f'OptimizeMode {_rts_value(settings, "OptimizeMode")!r} is unsupported. Use Combinatorial '
                         '(every combination, the usual choice), Random (OptIterations random picks), Sequential '
                         "(one parameter at a time) or Defaults (one test of the script's own values)")
    iterations = _rts_opt_integer(settings, 'OptIterations', 1, positive=True)
    keep = _rts_opt_integer(settings, 'OptKeepBest', 0)
    flags = {name: _rts_flag(settings, name) for name in (
        'OptByStrategy', 'OptBySymbol', 'OptKeepNoTrades', 'OptMultiSaveAs',
        'OptSortResults', 'OptKeepByDate', 'OptKeepBySymbol', 'OptClearResults',
        'OptNoDialog', 'OptSummaryLog')}
    defaults, choices = _rts_optimize_choices(authored, mode, split=(
        flags['OptByStrategy'] or flags['OptBySymbol']
        or str(_rts_value(settings, 'OptTimeUnit', 'None')).casefold() != 'none'))
    if keep and not flags['OptSortResults']:
        raise ValueError('OptKeepBest requires OptSortResults=True; unsorted native retention is not settled')
    config, notes, _ = prepare(source, authored, index, mode='optimize', data=default_data, bindings=bindings,
                               engine_options=engine_options, parameters=defaults, read_bars=not check_only,
                               holdout_start=_rts_sealed_holdout(holdout))
    paths = _rts_export_paths(source, config, ('SaveStatsAs', 'SaveTradesAs', 'SaveTestListAs'), output_dir, bindings,
                              numbered=flags['OptMultiSaveAs'])
    report_paths = {'SaveTestListAs': paths.get('SaveTestListAs')}
    if flags['OptMultiSaveAs']:
        report_paths.update({k: v for k, v in paths.items() if k != 'SaveTestListAs'})
    formulas, _ = _rts_prepare_test(config, authored, report_paths)
    score_name = str(_rts_value(settings, 'OptScoreCol', 'NetProfit')).strip('"')
    columns = [name for name, _ in formulas['Results'] if not name.startswith('_')] if formulas['Results'] else [
        'Periods', 'NetProfit', 'Comp', 'ROR', 'MaxDD', 'MAR', 'Trades', 'PctWins', 'Expectancy',
        'AvgWin', 'AvgLoss', 'WinLen', 'LossLen', 'ProfitFactor', 'Sharpe', 'AvgExp', 'MaxExp']
    score_column = next((name for name in columns if name.casefold() == score_name.casefold()), None)
    if score_column is None:
        raise ValueError(f'OptScoreCol {score_name!r} is not an available Results column')
    lower = not formulas['Results'] and score_column in {'AvgLoss', 'LossLen'}  # the smallest is the best
    better = lambda score: -score if lower else score
    skip = _rts_value(settings, 'SkipTestIf')
    if skip is not None:
        dependencies = _safe_numeric_dependencies(skip)
        if dependencies is None or not {name.casefold() for name in dependencies} <= {name.casefold() for name in defaults}:
            raise ValueError('SkipTestIf requires a parameter-only numeric/Boolean expression')
        skip = f'if({skip},1,0)'
    def skip_candidate(candidate):
        if skip is None:
            return False
        value = _safe_eval_numeric(skip, candidate)
        if value is None:
            raise ValueError(f'SkipTestIf is unavailable for parameters {candidate}')
        return bool(value)
    skip_candidate(defaults)
    if skip is not None and mode == 'sequential':
        raise ValueError('Sequential SkipTestIf proposal/score semantics are not yet settled')
    count = (int(np.prod([len(v) for v in choices.values()], dtype=object)) if choices else 1)
    if mode == 'random':
        count = iterations
    if mode == 'sequential' and choices:
        count = iterations * (sum(map(len, choices.values())) - len(choices) + 1)
    def within_bound(tests):
        if tests > 5000:
            raise ValueError(f'RTS Optimize exceeds the 5000-trial bound ({tests:,} tests), so nothing was run. List '
                             'fewer values, or mark only the parameters to vary with {x}')
    within_bound(count)
    if mode == 'random':
        candidates = [dict(defaults)] + [{**defaults, **c} for c in _random_configs(choices, iterations - 1, 0)]
    elif mode != 'sequential' and choices:
        names = list(choices)
        candidates = [{**defaults, **dict(zip(reversed(names), values))}
                      for values in product(*(choices[n] for n in reversed(names)))]
    else:  # a sequential search tries each value of its first parameter first; what follows depends on the scores
        candidates = [{**defaults, name: value} for name, values in [*choices.items()][:1] for value in values] or [dict(defaults)]
    work = [OptimizationWorkItem(i, c) for i, c in enumerate(candidates) if not skip_candidate(c)]
    if check_only:
        _rts_check_learn_candidates(source, authored, index, bindings, defaults, [item.config for item in work], default_data)
        return None
    spec = _rts_data_spec(config, engine_options)
    capital = spec.initial_capital
    data = load_data(spec, holdout_start=_rts_sealed_holdout(holdout))
    data, holdout_info = _rts_apply_holdout(data, holdout, trial_log)
    log = trial_log if trial_log['path'] else None
    tried, finished = [], {}
    funding_source = data
    used_default = _rts_default_data_used(notes, default_data)
    rebind_funding = _rts_value(settings, 'Funding') is not None and config['engine_options'].get('accrue_funding')
    said = import_lines(notes, data)
    data, run_notes = _rts_bind_funding(config, data, used_default)
    run_notes = (*said, *run_notes)
    engine_options = _rts_funding_options(config, engine_options)
    windows = _rts_opt_windows(config, data, settings)
    # OptByStrategy runs each authored block: an Ensemble block's copies run together (B26).
    strategies = ([(name, [s for s in authored.strategies if (s.ensemble.block if s.ensemble else s.name) == name])
                   for name in dict.fromkeys(s.ensemble.block if s.ensemble else s.name for s in authored.strategies)]
                  if flags['OptByStrategy'] else [None])
    symbols = sorted(data.index.get_level_values('symbol').unique()) if flags['OptBySymbol'] else [None]
    total_count = count * len(windows) * len(strategies) * len(symbols)
    within_bound(total_count)
    split_count, skipped = total_count // count, len(candidates) - len(work)
    plan = _rts_optimize_plan(mode, choices, (count - skipped) * split_count, skipped * split_count,
                              windows=len(windows), strategies=len(strategies), symbols=len(symbols))
    if announce is not None:
        announce(plan)
    if flags['OptMultiSaveAs']:
        destinations = [(name, base.with_name(f'{base.stem}_{ordinal:04d}{base.suffix}'))
                        for name, base in paths.items() if name != 'SaveTestListAs'
                        for ordinal in range(1, total_count + 1)]
        if len({paths.get('SaveTestListAs'), *(path for _, path in destinations)}) != len(destinations) + 1:
            raise ValueError('Generated Multi Save destinations collide with another export')
        _rts_replace_only_exports(destinations, config)
    if output_dir is not None and paths:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    trials, rows, written = [], [], {}
    first_test: float | None = None  # when the first test began, until its time is said
    core_paths, fallback_reasons, off_lines = set(), set(), dict.fromkeys(_learn_optimize_lines(config))
    for wi, (start, end) in enumerate(windows):
        # Each IS/date batch gets all admitted preceding history and execution starts at
        # the scored boundary. Python WFO's window contract is unchanged.
        window_data = data.loc[data.index.get_level_values('date') <= end]
        from photontest.futures_identity import preserve_roll_costs_on_frame_filter
        preserve_roll_costs_on_frame_filter(data, window_data, authored=any(
            strategy.get("roll_cost") is not None and str(strategy["roll_cost"]).strip()
            for strategy in config.get("strategies", [])))
        symbol_rows = {}
        if flags['OptBySymbol']:
            # One pass over the window's rows, instead of comparing every row again for each symbol.
            level = window_data.index.names.index('symbol')
            codes = np.asarray(window_data.index.codes[level])
            order = np.argsort(codes, kind='stable')
            found, starts = np.unique(codes[order], return_index=True)
            names = window_data.index.levels[level][found]
            symbol_rows = dict(zip(names, np.split(order, starts[1:])))
        for si, strategy in enumerate(strategies):
            for yi, symbol in enumerate(symbols):
                cache = window_data if symbol is None else window_data.iloc[symbol_rows.get(symbol, np.empty(0, dtype=np.int64))]
                if symbol is not None:
                    preserve_roll_costs_on_frame_filter(window_data, cache, authored=any(
                        strategy.get("roll_cost") is not None and str(strategy["roll_cost"]).strip()
                        for strategy in config.get("strategies", [])))
                if rebind_funding:
                    cache = cache.copy()
                # An Ensemble block keeps the StatsGroup of its copies (Extern(@block, ...) reads it).
                script = authored if strategy is None else replace(authored, strategies=strategy[1], stats_groups=[
                    group for group in authored.stats_groups
                    if group.name == strategy[0] and any(e.block == strategy[0] for e in authored.ensembles)])
                current = {}
                local_rows = []

                def identity(candidate):
                    changed = {name: float(value) for name, value in candidate.items() if value != defaults.get(name)}
                    return setup_hash(log, parameters=changed,
                                      window=[start.isoformat(), end.isoformat()] if len(windows) > 1 else None,
                                      strategy=strategy[0] if strategy is not None else None, symbol=symbol)
                def build(candidate):
                    nonlocal first_test
                    if first_test is None:
                        first_test = time.perf_counter()
                    candidate_config, _, _ = prepare(source, script, index, mode='optimize', data=default_data, bindings=bindings,
                                                     engine_options=engine_options, parameters=candidate,
                                                     holdout_start=_rts_sealed_holdout(holdout))
                    if rebind_funding:
                        # This optimizer lane is serial. Rebind its private trial frame from the
                        # original rates so FundingFee never compounds across candidates.
                        funded, _ = _rts_bind_funding(candidate_config, funding_source, used_default)
                        cache['funding_rate'] = funded['funding_rate'].reindex(cache.index)
                    candidate_config.setdefault('engine_options', {}).update(analysis_start=start.isoformat(), analysis_end=end.isoformat())
                    # Capture and report tables read the same effective options the run uses.
                    candidate_config['engine_options'].update(
                        _with_script_columns(candidate_config['engine_options'], engine_options))
                    trial_formulas, fields = _rts_prepare_test(candidate_config, script, report_paths)
                    capture, overrides = _rts_capture(candidate_config, report_paths, trial_formulas, fields, capital)
                    current.update(config=candidate_config, formulas=trial_formulas, capture=capture)
                    parameters = candidate_config.get('parameters', {})
                    built = [_strategy_from_dict(s, parameters=parameters) for s in _rts_bind_cash_in_out(candidate_config, cache)]
                    return built, _engine_call_options(_merged_engine_options(
                        candidate_config, {'initial_capital': capital}, {**(engine_options or {}), **overrides}))

                def consume(candidate, raw, port):
                    raw = [raw] if isinstance(raw, Mapping) else raw
                    if not core_paths and announce is not None and (
                            line := slow_sweep_line(raw, time.perf_counter() - first_test, (count - skipped) * split_count - 1)):
                        announce(line)
                    core_paths.add(raw[0].get('core_path', 'python'))
                    # A candidate's Learn report notes do not name the candidate; the one line that every
                    # candidate fits again stands for them.
                    off_lines.update(dict.fromkeys(_causal_check_off_lines(raw, learn=False)))
                    fallback = raw[0].get('core_fallback')
                    if fallback:
                        fallback_reasons.add(fallback['reason'])
                    tables = _rts_test_tables(current['config'], cache, raw, current['capture'], report_paths, current['formulas'], capital)
                    row = tables['testlist'].iloc[0].to_dict()
                    if strategy is not None or symbol is not None:
                        row['Name'] = str(symbol or strategy[0])
                    book = book_line(raw)
                    score = _rts_score(score_column, row, book, bool(formulas['Results']))
                    listed_by, taken = float(row[score_column]), {name.casefold() for name in row}
                    row.update({f'Parameters.{name}' if name.casefold() in taken else name:
                                current['config']['parameters'][name] for name in defaults})
                    has_trades = any(closed_trades(r) for r in raw if r.get('strategy_name') != 'PORTFOLIO')
                    order = (wi, len(local_rows), si, yi, listed_by)
                    local_rows.append((row, score, has_trades, order, book))
                    if log is not None:
                        finished[identity(candidate)] = local_rows[-1][4]
                    ordinal = len(trials) + len(local_rows)
                    if flags['OptMultiSaveAs']:
                        for name in ('SaveStatsAs', 'SaveTradesAs'):
                            if name not in paths:
                                continue
                            base = paths[name]
                            target = base.with_name(f'{base.stem}_{ordinal:04d}{base.suffix}')
                            try:
                                table = tables['stats' if name == 'SaveStatsAs' else 'trades']
                                custom = bool(current['formulas']['Graphs']) if name == 'SaveStatsAs' else False
                                _rts_csv_table(name, table, custom,
                                    [key for key, _ in current['formulas']['Graphs']]).to_csv(target, index=False, na_rep='n/a')
                            except OSError as exc:
                                raise OSError(f'{name} export failed: {exc}; written paths: {list(map(str, written.values()))}') from exc
                            written[f'{name}:{ordinal:04d}'] = target
                    return {**port, '_rts_score': float(np.clip(better(score), -1e300, 1e300))}

                objective = lambda metrics, view: view['_rts_score']
                if mode == 'sequential' and choices:
                    searcher = SequentialSearcher(choices, defaults, iterations)
                    result = optimize(build, cache, choices, objective=objective, method='sequential',
                                      searcher=searcher, initial_capital=capital, result_consumer=consume)
                else:
                    result = optimize_configs(build, cache, work, objective=objective,
                        method='random' if mode == 'random' else 'grid', initial_capital=capital, result_consumer=consume)
                if log is not None:
                    tried.extend(identity(t.config) for t in result.trials)
                if result.cancelled or result.truncated or any(t.status != 'ok' for t in result.trials):
                    errors = [t.error for t in result.trials if t.status != 'ok']
                    _rts_trial_log(log, {}, tried, finished, None)  # what ran before the failure was tried too
                    raise RuntimeError(f'RTS Optimize incomplete: {errors}')
                trial_offset = ((wi * len(strategies) + si) * len(symbols) + yi) * count
                for trial, record in zip(result.trials, local_rows):
                    trial.trial_id += trial_offset
                    trial.objective = record[1]
                    trials.append(trial)
                    rows.append((*record, trial))
    if not trials:
        raise ValueError('RTS Optimize has no evaluated trials: all configurations were skipped')
    ranked = sorted(rows, key=lambda record: np.inf if np.isnan(record[1]) else -better(record[1]))
    best = ranked[0][5]
    if np.isnan(best.objective):
        raise ValueError('RTS Optimize produced no valid score')
    rows.sort(key=lambda record: record[3])
    counted = [record for record in rows if record[2] or flags['OptKeepNoTrades']]
    for number, record in enumerate(counted, 1):
        record[0]['Test'] = f'{number:04d}'

    def kept(records):
        """The tests the script's own settings leave: at most OptKeepBest of each date range and symbol."""
        seen = Counter()
        for record in records:
            part = (record[0]['Dates'] if flags['OptKeepByDate'] else '', record[0]['Name'] if flags['OptKeepBySymbol'] else '')
            seen[part] += 1
            if not keep or seen[part] <= keep:
                yield record

    exported = counted[::-1]  # RealTest's list: the newest first, or by its own numbers, where a test without losses has 0
    if flags['OptSortResults']:
        exported.sort(key=lambda record: record[3][4] if np.isfinite(record[3][4]) else -np.inf, reverse=True)
    table = pd.DataFrame([record[0] for record in kept(exported)], columns=list(rows[0][0]))
    own_list = any(_rts_value(settings, name) is not None for name in ('OptSortResults', 'OptKeepBest', 'OptKeepNoTrades'))
    chosen = [record for record in ranked if record[2] or flags['OptKeepNoTrades']] if flags['OptSortResults'] else exported
    trials_table = _rts_trials_table(
        ranked, defaults, choices, strategies=strategies, symbols=symbols, dated=len(windows) > 1,
        listed={record[3]: place for place, record in enumerate(kept(chosen), 1)} if own_list else None)
    if 'SaveTestListAs' in paths:
        try:
            _rts_csv_table('SaveTestListAs', table, bool(formulas['Results'])).to_csv(paths['SaveTestListAs'], index=False, na_rep='n/a')
        except OSError as exc:
            raise OSError(f'SaveTestListAs export failed: {exc}; written paths: {list(map(str, written.values()))}') from exc
        written['SaveTestListAs'] = paths['SaveTestListAs']
    optimization = OptimizeResult(best=best, trials=trials, n_trials=len(trials), direction='max',
                                   method=mode, seed=0, truncated=False, cancelled=False)
    trial_info = None
    if log is not None or holdout is not None:
        trial_info, count_note = _rts_trial_log(log, holdout_info, tried, finished,
                                                next(row[4] for row in rows if row[5] is best), funding_source)
        run_notes = (*filter(None, (trial_info['holdout_note'],)), *run_notes, *filter(None, (count_note,)))
    return RTSRunResult(mode='optimize', results=[], tables={'testlist': table, 'trials': trials_table},
                        artifact_paths=written, optimization=optimization,
                        optimize=optimize_report(trials_table, plan=plan, score_column=score_column,
                                                 own_score=bool(formulas['Results']), books=[row[4] for row in rows],
                                                 by_score=_rts_value(settings, 'OptSortResults') is None or flags['OptSortResults']),
                        data_used=_rts_data_used(config, funding_source, used_default),
                        core_path=' + '.join(sorted(core_paths)),
                        core_fallback={'requested': 'rust', 'reason': '; '.join(sorted(fallback_reasons))}
                        if fallback_reasons else None, trial_log=trial_info, notes=(*run_notes, *_rts_warnings(notes, engine_options, data), *off_lines))


# Settings whose Orders-mode effect is not reproduced: refused when set.
_RTS_ORDERS_REFUSED_SETTINGS = (
    'OrderClerkFolder', 'OrdersLiveData', 'OrdersNetLiq', 'OrdersFreeCash', 'SymChangeList', 'FuturesMargin',
)
# Strategy elements the importer blocks for Test runs that only Orders runs use.
_RTS_ORDERS_STRATEGY_ELEMENTS = {'holidaylist', 'ordersmktaslmtpct', *(f'orderextra{n}' for n in range(1, 10))}


def _rts_orders_day_trade(strategy: Mapping[str, Any]) -> bool:
    """Manual 15.2 special case: a limit entry exited the same day by ExitRule true at ThisClose only."""
    return (bool(strategy.get('entry_limit')) and not strategy.get('entry_stop')
            and str(strategy.get('entry_time') or 'intraday') == 'intraday'
            and str(strategy.get('exit_rule') or '').strip().casefold() in {'1', 'true'}
            and strategy.get('exit_time') == 'this_close'
            and not strategy.get('exit_limit') and not strategy.get('exit_stop'))


def _rts_needs_rust(strategies: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> bool:
    """The script uses something only the Rust core runs."""
    from photontest.engine.rust.dispatch import fill_cap_groups
    return bool(options.get('shrink_to_fit') is not None or fill_cap_groups(options)
                or any(s.get('target_events') for s in strategies))


def _rts_close_decisions(strategy: Mapping[str, Any]) -> tuple[set[str], bool]:
    """What a strategy decides at the close it trades at (entry, exit, target), and whether it decides nothing else."""
    if strategy.get('position_mode') == 'target':
        events = set(strategy.get('target_events') or {strategy.get('entry_time') or 'next_open'})
        return {'target'} if 'this_close' in events else set(), events == {'this_close'}
    exits = {strategy.get(when) for rule, when in (('exit_rule', 'exit_time'), ('exit_limit', 'exit_limit_time'),
                                                   ('exit_stop', 'exit_stop_time'))
             if str(strategy.get(rule) or '0').strip().casefold() not in {'0', 'false'}}
    decides = {'entry'} if strategy.get('entry_time') == 'this_close' else set()
    only = bool(decides) and exits <= {'this_close'}
    if 'this_close' in exits and not _rts_orders_day_trade(strategy):
        decides.add('exit')
    return decides, only


def _rts_orders_calendar(spec: Any) -> str:
    """The exchange whose sessions date a sheet: the script's Calendar for its own files, the NYSE for Yahoo prices
    (a sheet from them is for US stocks) and without a Calendar."""
    from photontest.data import yahoo_symbols

    return 'NYSE' if yahoo_symbols(spec.data_source) else spec.engine_options.get('calendar') or 'NYSE'


def _rts_old_prices(data: pd.DataFrame, spec: Any, end_date: Any) -> tuple[dict[str, pd.Timestamp], pd.Timestamp, pd.Series]:
    """Symbols without a bar for the last session, with their last dates, and that session: the last completed one with
    Yahoo prices or a Calendar, else the file's last day. ``end_date`` is the script's own EndDate. The dates are those
    of the bars the run sees (RemoveLatest may drop the last ones). A symbol that has ended has no old price: its last day is
    in the third answer."""
    from photontest import data as prices

    now = prices._utc_now()
    if str(end_date or 'latest').strip().casefold() != 'latest':  # spec.end_date; for Latest it is the data's last day
        now = min(now, (pd.Timestamp(spec.end_date) + pd.Timedelta(days=1)).tz_localize('UTC'))
    last, ended = prices.symbol_ends(data)
    due = (prices.completed_sessions((now - pd.Timedelta(days=15)).date(), now, _rts_orders_calendar(spec))[-1]
           if prices.yahoo_symbols(spec.data_source) or spec.engine_options.get('calendar') else last.max())
    return {str(symbol): day for symbol, day in last[~ended & (last < due)].items()}, due, last[ended]


def _run_rts_orders(source, authored, bindings, output_dir, *, index, default_data=None, check_only=False,
                    engine_options=None, account=None):
    """RTS Orders: the RTS Test run plus one synthetic next bar (``engine.orders_mode``),
    written as the native text order list and, with OrdersMode Template, a CSV basket.
    Every refusal is raised before any file is written. ``check_only`` (``photontest
    -check``) stops after the script checks, before any data."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.data import _utc_now, close_settles, yahoo_symbols
    from photontest.data_sources.symbol_info import read_sym_info_files
    from photontest.engine.orders_mode import next_bar_orders
    from photontest.engine.rust.dispatch import RustFallbackRefused, WrongCore, python_run_line
    from photontest.orders import realtest_basket as basket
    from photontest.rts_import import _resolve_effective_strategies

    settings = authored.source_model.execution_settings.raw_fields
    outputs = {str(value).strip().strip('"').casefold() for key, value in settings.items()
               if key.casefold() in {'ordersfile', 'orderstemplate'}
               or (key.casefold().startswith('save') and key.casefold().endswith('as'))}
    input_bindings = {key: value for key, value in bindings.items() if str(key).casefold() not in outputs}
    config, notes, _ = prepare(source, authored, index, mode='orders', data=default_data, bindings=input_bindings,
                               engine_options=engine_options, read_bars=not check_only)
    orders_mode = str(_rts_value(settings, 'OrdersMode', 'Text')).strip()
    if orders_mode.casefold() not in {'text', 'template'}:
        raise ValueError(f'RTS Orders: OrdersMode {orders_mode} is not supported (Text or Template)')
    for name in _RTS_ORDERS_REFUSED_SETTINGS:
        if str(_rts_value(settings, name, '')).strip().casefold() not in {'', '0', 'false'}:
            raise ValueError(f'RTS Orders: {name} is not supported')
    if config.get('engine_options', {}).get('timeframe', '1d') not in {'1d', 'daily'}:
        raise ValueError('RTS Orders supports Daily histories only')
    strategies = [s for s in config['strategies'] if not s.get('is_tracker')]
    names = [s['name'] for s in strategies]
    fields = {s.name: s.fields for s in _resolve_effective_strategies(authored, [])}
    own = {name: fields.get(name, {}) for name in names}
    metadata = config.get('engine_options', {}).get('instrument_metadata_by_symbol', {})
    if (any(str(facts.get('type', '')).casefold().startswith('fut') for facts in metadata.values())
            or any(s.get('futures_margin') is not None for s in config['strategies'])):
        raise ValueError('RTS Orders: futures are not supported (orders would be written as stocks)')
    learns = [spec.get('alias') for spec in config.get('engine_options', {}).get('learn') or ()]
    if learns:
        raise ValueError(f"RTS Orders: Learn '{learns[0]}' is not available in -orders yet (its models would be "
                         "fitted again on every run); run the script with -test")
    day_trade = {s['name'] for s in strategies if _rts_orders_day_trade(s)}
    targets = {s['name'] for s in strategies if s.get('position_mode') == 'target'}
    decides, close_only = {}, set()  # decisions no sheet can know before the coming close
    for s in strategies:
        decides[s['name']], only = _rts_close_decisions(s)
        if only:
            close_only.add(s['name'])
        if 'next_close' in {s.get('exit_limit_time'), s.get('exit_stop_time')}:
            raise ValueError(f"RTS Orders: NextClose ExitLimit/ExitStop orders are not produced by the "
                             f"Orders engine ({s['name']})")
    skips = [s['name'] for s in strategies if s.get('entry_time') == 'next_close' and s.get('entry_skip')]
    if skips and any(decides.values()):  # EntrySkip runs after that close's exits
        raise ValueError(f"RTS Orders: {skips[0]} enters at the next close and its EntrySkip may depend on what "
                         f"{next(name for name in decides if decides[name])} does at that same close")
    template = orders_mode.casefold() == 'template'
    if template:
        if not _rts_value(settings, 'OrdersTemplate'):
            raise ValueError('RTS Orders: OrdersMode Template requires OrdersTemplate')
        template_path = basket.resolve_template(_rts_value(settings, 'OrdersTemplate'), source.parent, bindings)
        header, cells = basket.read_template(template_path)
    max_entries = {name: basket.max_entries_value(_rts_value(own[name], 'MaxEntries')) for name in names}
    note = {name: basket.constant_text('OrderNote', _rts_value(own[name], 'OrderNote')) for name in names}
    extras = {name: {'note': note[name], **{f'extra{n}': basket.constant_text(
        f'OrderExtra{n}', _rts_value(own[name], f'OrderExtra{n}')) for n in range(1, 10)}} for name in names}
    if any(',' in value for values in extras.values() for value in values.values()):
        # native writes no order file at all (note_extra_custom control)
        raise ValueError('RTS Orders: OrderNote/OrderExtra values containing a comma are not supported')
    comment = basket.constant_text('OrdersComment', _rts_value(settings, 'OrdersComment'))
    mkt_as_lmt = {name: basket.constant_number('OrdersMktAsLmtPct', _rts_value(
        own[name], 'OrdersMktAsLmtPct', _rts_value(settings, 'OrdersMktAsLmtPct'))) for name in names}
    holiday_lists = {str(_rts_value(own[name], 'HolidayList', _rts_value(settings, 'HolidayList')) or '').strip().strip('"')
                     for name in names}
    if len(holiday_lists) > 1:
        raise ValueError('RTS Orders: strategies with different HolidayLists are not supported (one order date)')
    holiday_list = next(iter(holiday_lists), '')
    exchange_map = basket.read_exchange_map(
        basket.input_path(str(_rts_value(settings, 'ExchangeMap')).strip().strip('"'), source.parent,
                           input_bindings, 'ExchangeMap') if _rts_value(settings, 'ExchangeMap') else None)
    raw_file = _rts_value(settings, 'OrdersFile')
    if raw_file and re.search(r'\?\w+\?', str(raw_file)):
        raise ValueError(f'RTS Orders: OrdersFile macro in {raw_file!r} is not supported')
    if check_only:
        return None

    spec = _rts_data_spec(config, engine_options)
    data = load_data(spec)
    if data.empty:
        raise ValueError(_NO_BARS)
    used_default = _rts_default_data_used(notes, default_data)
    data_used = _rts_data_used(config, data, used_default)
    old_prices, due, ended = _rts_old_prices(data, spec, _rts_value(settings, 'EndDate'))
    said = import_lines(notes, data)
    data, run_notes = _rts_bind_funding(config, data, used_default)
    run_notes = (*said, *run_notes)
    if config['engine_options'].pop('idle_cash', None) is not None:
        run_notes = (*run_notes, 'IdleCash counts in tests only: this sheet sizes without it, because the broker pays its own interest.')
    engine_options = _rts_funding_options(config, engine_options)
    last = pd.Timestamp(data.index.get_level_values(0).max())
    if last.weekday() >= 5:  # another market's bars: every stock would look as if it had no orders
        raise ValueError(f'RTS Orders: the prices end on a weekend day, {basket.title_date(last)}, when US stocks have '
                         'no bar, so their orders cannot be known. Set EndDate to the last session')
    order_date, early = basket.next_order_date(last, holiday_list, source.parent, input_bindings,
                                               _rts_orders_calendar(spec))
    next_timestamp = last + (order_date - last.tz_localize(None).normalize())
    if account is not None:  # orders.evening: a real account instead of the simulated one
        engine_options = {**(engine_options or {}), 'seed': account.start(
            data, strategies, authored.effective_source, last=last, now=_utc_now(), due=due, order_date=order_date,
            old_prices=old_prices, account_size=spec.initial_capital)}
        old_prices = {}  # it waits for them, or names them itself

    if raw_file:
        target = _rts_output_path(raw_file, source, output_dir, bindings)
    else:
        folder = Path(output_dir) if output_dir is not None else source.parent / 'Output' / 'Orders'
        target = (folder / f'{source.stem}_{order_date:%Y%m%d}_orders.txt').resolve()
    written = {'OrdersText': target.with_suffix('.txt')}
    if template:
        written['OrdersBasket'] = target.with_suffix('.csv')
    _rts_replace_only_exports(written.items(), config, template_path if template else None)

    def run(core, why=None):
        if core == 'python':
            print('note:', python_run_line(why, 'sheet'), file=sys.stderr, flush=True)
        with next_bar_orders(next_timestamp=next_timestamp, price_entry_children=True) as capture:
            return capture, _run_photon(config, {'initial_capital': spec.initial_capital}, data,
                                        engine_option_overrides={**(engine_options or {}), 'core': core})

    core, core_fallback = str(spec.engine_options.get('core') or 'rust').strip().lower(), None
    try:
        try:
            capture, results = run('rust_only' if core == 'rust' else core)
        except RustFallbackRefused as exc:  # only the Rust core's own refusal goes to Python
            if core != 'rust' or isinstance(exc, WrongCore) or _rts_needs_rust(strategies, spec.engine_options):
                raise
            reason = str(exc).partition('cannot run this backtest: ')[2] or str(exc)
            core_fallback = {'requested': 'rust', 'reason': reason}
            capture, results = run('python', reason)
    except ValueError as exc:
        if str(exc).startswith('Orders: '):  # the engine's child-pricing refusal
            raise ValueError(f'RTS {exc}') from exc
        raise
    orders = capture.orders(results)
    undetermined = {name: why for name, why in orders.undetermined.items() if name not in close_only}
    if undetermined:
        raise ValueError(f'RTS Orders: undetermined strategies {undetermined}')
    if silent := sorted({*orders.without_bar['symbol']} - (account.halted if account is not None else set())):
        raise ValueError(f"RTS Orders: positions or working orders on symbols without a last bar: {', '.join(silent)}")
    if _rts_flag(settings, 'OrdersUseQtyIn'):
        # A no-op unless a held symbol had a split (CSV imports carry none).
        splits = next((c for c in data.columns if str(c).casefold() in {'split_ratio', 'split'}), None)
        held = data.index.get_level_values(1).isin(set(orders.positions['symbol']))
        if splits is not None and (data.loc[held, splits].fillna(1) != 1).any():
            raise ValueError('RTS Orders: OrdersUseQtyIn with a split in a held symbol is not supported')
    # Why each market exit sells: the Python engine says it with the exit, the Rust core on the trade it closes.
    closed: dict[tuple[str, str], set[str]] = {}
    for result in results:
        final = len(result.get('bar_dates') or ()) - 1
        for trade in result.get('trades') or ():
            if trade['exit_date'] == final:
                closed.setdefault((result.get('strategy_name'), trade['symbol']), set()).add(str(trade['exit_kind']))
    exit_kinds = {}
    for e in capture.events:
        if e['action'] == 'exit' and e['order_type'] == 'market' and not e['synthetic']:
            kinds = {str(e['exit_kind'])} if e.get('exit_kind') else closed.get((e['strategy'], e['symbol']), set())
            exit_kinds[e['strategy'], e['symbol'], e['boundary']] = next(iter(kinds)) if len(kinds) == 1 else ''
    # What the engine did at the made-up close is a guess, not an order. Known orders do not depend on it: the
    # engine admits and sizes them before that close.
    known = orders.orders.loc[[
        row.determined or row.boundary != 'close' or not {row.action, 'target'} & decides.get(row.strategy, set())
        for row in orders.orders.itertuples()]]
    if account is not None:
        known = account.finish(known, exit_kinds)
    undecided = basket.undecided_at_close(known, orders.targets, strategy_order=names, decides=decides)
    provisional = basket.weights_at_last_close(strategies, orders)
    rows = basket.native_orders(
        known, strategy_order=names, exit_kinds=exit_kinds, max_entries=max_entries,
        positions=orders.positions, day_trade=day_trade, targets=targets, mkt_as_lmt=mkt_as_lmt)
    sym_info = {}
    if template:
        paths = [_resolve_import_recipe_path(value, source) for source_block in authored.source_model.import_sources
                 for key, values in source_block.items() if key.casefold() in {'syminfo', 'syminfofile'}
                 for value in (values if isinstance(values, list) else [values])]
        sym_info = read_sym_info_files(paths) if paths else {}
    exchanges = {}
    for symbol in sorted({row['symbol'] for row in rows}):
        facts = sym_info.get(symbol, {})
        exchange, currency = (str(facts.get(k) or '').strip() for k in ('Exchange', 'Currency'))
        if currency.upper() not in {'', 'USD'}:
            raise ValueError(f'RTS Orders: {symbol} trades in {currency}; only US stocks are supported')
        exchanges[symbol] = (basket.exchange_row(exchange_map, symbol, exchange), currency)
    basket.shape_orders(rows, order_date, exchanges=exchanges, early=early)
    table = basket.order_table(rows, order_date, account=spec.initial_capital, extras=extras,
                               first=cells if template else ())
    # RealTest's controls settle a fixed quantity: % of AccountSize, whatever the account is worth. One that follows
    # the account's equity shows % of the account at the last close (the made-up bar is the last row).
    whole = next((r for r in results if r.get('strategy_name') == 'PORTFOLIO'), results[0])
    bases = {name: float(whole['equity_curve'][-2]) if _rts_compounded(config, [name]) else spec.initial_capital
             for name in names}
    if account is not None:
        account.rows = rows
    warned = basket.why_no_broker_file(
        rows, order_date, now=_utc_now(), old_prices=old_prices, due=due, undecided=undecided,
        groups=config.get('engine_options', {}).get('stats_groups') or {}, cells=cells if template else None)
    if warned and template:
        warned[-1] += ' No broker CSV file was written.'
    gone = basket.held_when_prices_ended(results, ended)
    if yahoo_symbols(spec.data_source) and (settles := close_settles(last.tz_localize(None).normalize())) and _utc_now() < settles:
        gone = [*gone, f"Yahoo's closes of {last:%m/%d/%y} may still move until {settles.to_pydatetime().astimezone():%H:%M} here, so make this sheet again then."]
    buys = [row for row in rows if row['action'] == 'entry' and row['side'] == 'long' and row['boundary'] != 'close']
    if config['engine_options'].get('account_type') == 'cash' and not whole.get('currency') and any(row['order_type'] != 'market' for row in buys):
        cost = sum(map(basket._entry_value, buys))
        left = whole['equity_curve'][-2] * (1 - whole['long_exposure_frac'][-2]) + sum(
            basket._entry_value(row) for row in rows if (row['action'], row['side'], row['order_type'], row['boundary']) == ('exit', 'long', 'market', 'open'))
        if cost > 1.01 * left:
            gone = [*gone, f"CASH: these {len(buys)} buys cost ${cost:,.0f} and the account has about ${max(left, 0):,.0f} for them. "
                           "When the money is used, cancel the rest; the test does so too."]
    if money := whole.get('currency'):  # the last row is the made-up bar: its rate is the last known one
        gone = [*gone, f"The account counts in {money['account']}, the prices here are in each stock's own currency. Sizes use the rates of {last:%m/%d/%y}: "
                       + ', '.join(f"1 {code} = {rates[-2]:.5g} {money['account']}" for code, rates in money['rates'].items())]
    run_notes = (*run_notes, *warned, *gone)
    text = basket.render_text(rows, order_date, strategy_order=names, account=bases, max_entries=max_entries,
                              notes=note, comment=comment, undecided=undecided, warnings=[*warned, *gone],
                              simulated=(float(whole['equity_curve'][-2]), last, account is None),
                              provisional=provisional)
    csv_text = basket.render_basket(header, cells, table) if template else None
    target.parent.mkdir(parents=True, exist_ok=True)
    written['OrdersText'].write_bytes(text.encode('utf-8'))
    if template and warned:  # a basket could be uploaded as complete, and so could the earlier one it would replace
        written.pop('OrdersBasket').unlink(missing_ok=True)
    elif template:
        written['OrdersBasket'].write_bytes(csv_text.encode('utf-8'))
    tables = {'orders': table, **({'undecided_at_close': undecided} if len(undecided) else {}),
              **({'weights_at_last_close': provisional} if len(provisional) else {})}
    return RTSRunResult(mode='orders', results=results, tables=tables, artifact_paths=written,
                        data_used=data_used, core_path=results[0].get('core_path', 'python'),
                        core_fallback=core_fallback,
                        notes=(*run_notes, *_rts_warnings(notes, engine_options, data), *_causal_check_off_lines(results)))


def _parse_rts_located(source: Path, *, mode: str, file_bindings: Mapping[str, str | Path] | None,
                       source_text: str | None):
    """Parse an RTS script for a run; refusals carry the script line."""
    from photontest.expr_parser import ExpressionSyntaxError
    from photontest.rts_check import SourceIndex, refusal_from_exception
    try:
        # Output destinations need not exist, while the importer binds existing inputs.
        if source_text is None:
            authored = parse_rts_file(source, mode=mode, _file_bindings=dict(file_bindings or {}))
        else:
            authored = parse_rts_text(source_text, mode=mode, source_path=source,
                                      _file_bindings=dict(file_bindings or {}))
    except (ValueError, ExpressionSyntaxError, FileNotFoundError) as exc:  # a missing Include is a diagnostic
        raise refusal_from_exception(None, exc, file=str(source)) from exc
    index = SourceIndex(authored, root_text=source_text)
    return authored, index


def _rts_input_bindings(authored, file_bindings: Mapping[str, str | Path] | None) -> dict[str, str | Path]:
    """File bindings for inputs: Save*As export destinations are outputs, not inputs."""
    export_sources = {str(value).strip().strip('"').casefold() for key, value in
                      authored.source_model.execution_settings.raw_fields.items()
                      if key.casefold().startswith('save') and key.casefold().endswith('as')}
    return {key: value for key, value in (file_bindings or {}).items()
            if str(key).casefold() not in export_sources}


def prepare(source: Path, authored, index, *, mode: str = 'test', data: Mapping[str, Any] | None = None,
            bindings: Mapping[str, str | Path] | None = None, engine_options: Mapping[str, Any] | None = None,
            parameters: Mapping[str, int | float] | None = None, holdout_start: str | None = None,
            account_size: float | None = None, read_bars: bool = True, read_times: bool | None = None,
            refuse: bool = True, notes_only: Sequence[str] = ()) -> tuple[dict[str, Any], list[Any], list[Any]]:
    """A script that was read (``authored`` with its lines in ``index``) as the engine takes it: its config, the import's
    notes and what is wrong with it (``rts_check.script_diagnostics``). Everybody who runs or checks a script comes here.

    An error is raised as ``RtsRefusal``, all of them at once. With ``refuse=False`` only a script that cannot be imported
    is raised, and the caller reads the errors. ``data`` is the default dataset of a script that names none
    (``rts_check.script_default_data``). ``notes_only``: strategy fields that
    change no order for this caller, so they may read a bar to come."""
    from photontest.expr_parser import ExpressionSyntaxError
    from photontest.learn.spec import learn_aliases
    from photontest.rts_check import RtsRefusal, diagnostics_from_notes, refusal_from_exception, script_diagnostics
    from photontest.rts_import import _source_note
    sources = authored.source_model.import_sources
    simulated = mode == 'orders' and any(str(_rts_value(source, 'LongHistory')).strip().casefold() == 'true' for source in sources)
    if simulated:  # no order comes from a simulated price
        authored = replace(authored, source_model=replace(authored.source_model, import_sources=[
            {key: value for key, value in source.items() if key.casefold() != 'longhistory'} for source in sources]))
    try:
        config, notes = import_rts(
            source, _script=authored, mode='test' if mode == 'orders' else mode, default_data=data,
            file_bindings=_rts_input_bindings(authored, bindings), parameter_overrides=parameters,
            holdout_start=holdout_start, _account_size=account_size, read_bars=read_bars, read_times=read_times)
    except RtsRefusal:
        raise
    except (ValueError, ExpressionSyntaxError) as exc:
        refusal = refusal_from_exception(index, exc, file=str(source))
        # What the reader found is the cause to repair first: a Strategy without its colon, then "No Strategy blocks".
        found = diagnostics_from_notes(index, authored.source_notes, levels=("error",))
        raise (RtsRefusal(found) if found else refusal) from exc
    if simulated:
        notes.append(_source_note('info', '_portfolio.import.LongHistory',
                                  'LongHistory counts in tests only: this order sheet uses real prices alone', 'True'))
    # The script is judged as it is written. What the caller lays over it later can only add names.
    own = config.get('engine_options') or {}
    given = _with_script_columns(own, engine_options)
    names = [*(name for part in ('library', 'parameters', 'data_definitions') for name in given.get(part) or ()), *learn_aliases(given)]
    judged = {**config, 'engine_options': {**own, 'feature_providers': given.get('feature_providers', own.get('feature_providers'))}}
    said = [item for item in script_diagnostics(index, notes, judged, data, mode=mode, given=names) if not (
        item.code == 'script.later_bar' and item.message.partition(': ')[0].rpartition('.')[2] in notes_only)]
    errors = [item for item in said if item.severity == 'error']
    if refuse and errors:
        raise RtsRefusal(errors)
    return config, notes, said


def _rts_operation_checks(source: Path, authored, config: dict[str, Any], *, mode: str,
                          file_bindings: Mapping[str, str | Path] | None, output_dir: str | Path | None):
    """Script-level checks of a Test/Scan operation after import; they read no data.

    ``photontest -check`` runs the same function, so a script that checks clean
    is not refused here by ``run_rts``.
    """
    settings = _rts_fields(config)
    requests = ['SaveScanAs'] if mode == 'scan' else ['SaveTradesAs', 'SaveStatsAs', 'SavePositionsAs', 'SaveTestListAs']
    paths = _rts_export_paths(source, config, requests, output_dir, file_bindings or {})
    for name in ('ResultsFile', 'SaveChartsTo'):
        if _rts_value(settings, name):
            raise ValueError(f'{name} is not supported by the standalone RTS operation')
    formulas = source_fields = None
    if mode == 'test':
        formulas, source_fields = _rts_prepare_test(config, authored, paths)
    return settings, paths, formulas, source_fields


def _rts_data_spec(config, engine_options=None):
    from photontest.app_services.domain.models import RunSpec

    options = _merged_engine_options(config, {}, engine_options)
    options.update(use_portfolio_config=True, portfolio_config_json=json.dumps(config))
    return RunSpec(portfolio_name=config['name'], data_source=config['data_source'],
                   start_date=config.get('start_date') or '1900-01-01',
                   end_date=config.get('end_date') or '2100-01-01',
                   initial_capital=float(config.get('initial_capital', 100000)), engine_options=options)


def _rts_learn_first_pass(source: Path, text: str, *, mode: str, file_bindings: Any, default_data: Any,
                          holdout: Any, data: pd.DataFrame, manifest: Mapping[str, Any],
                          overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``learn compare``: the full script ``text``'s Learn trade-target primaries (strategy objects, or the Template
    dicts of ``learn_primaries``) and the options it runs with, for each variant's first pass
    (``options["learn_first_pass"]``, ``learn.prepass.primary_trades``). A variant leaves out strategies and groups;
    its labels still come from the full script's primary, groups and options."""
    from photontest.learn.prepass import trade_primaries

    authored, index = _parse_rts_located(source, mode=mode, file_bindings=file_bindings, source_text=text)
    config, _, _ = prepare(source, authored, index, mode=mode, data=default_data, bindings=file_bindings,
                           holdout_start=_rts_sealed_holdout(holdout))
    options = _photon_options(config, manifest, overrides)
    names = {name.casefold() for name in trade_primaries(options.get('learn') or ())}
    parameters = config.get('parameters') if isinstance(config.get('parameters'), Mapping) else {}
    strategies: dict[str, Any] = {
        str(strategy.get('name')): _strategy_from_dict(strategy, parameters=parameters)
        for strategy in _rts_bind_cash_in_out(config, data)
        if isinstance(strategy, Mapping) and str(strategy.get('name', '')).casefold() in names}
    for name, payload in dict(options.get('learn_primaries') or {}).items():
        strategies.setdefault(str(name), payload)
    return {'strategies': strategies, 'options': options}


def _check_rts_engine_options(engine_options: Mapping[str, Any]) -> None:
    """Refuse an option no mode reads, before any data is read (the engine would only see it in a Test)."""
    from photontest.app_services.adapters.photontest_adapter import _ADAPTER_ONLY_ENGINE_OPTION_KEYS
    from photontest.engine.options import drop_removed_engine_options, reject_unknown_photon_options

    kept, _ = drop_removed_engine_options(dict(engine_options))
    reject_unknown_photon_options({key: value for key, value in kept.items()
                                   if key not in _ADAPTER_ONLY_ENGINE_OPTION_KEYS})


def run_rts(path: str | Path, *, mode: str = 'test',
            file_bindings: Mapping[str, str | Path] | None = None,
            output_dir: str | Path | None = None,
            source_text: str | None = None,
            data: str | Mapping[str, Any] | None = None,
            engine_options: Mapping[str, Any] | None = None,
            options: Mapping[str, Any] | None = None,
            include_refused_entries: bool = False,
            include_pnl_attribution: bool = False,
            slim_result: bool = False,
            trial_log: str | Path | bool | None = None,
            holdout_start: str | None = None,
            open_holdout: str | None = None,
            reopen: bool = False,
            new_project: bool = False,
            offset: str | int | None = None,
            announce: Callable[[str], None] | None = None,
            _loaded_data: pd.DataFrame | None = None,
            _account_size: float | None = None,
            _parameter_overrides: Mapping[str, int | float] | None = None,
            _book: str | None = None,
            _costs: Mapping[str, float] | None = None,
            _account: Any = None, _follow: Any = None) -> RTSRunResult:
    """Execute an authored RTS research operation; loading alone never writes exports.

    ``source_text`` runs that text as if it were the file at ``path``: relative
    data, Include and export paths still resolve from ``path``. ``data`` is the
    dataset for a script without an Import (see ``rts_check.resolve_default_data``
    for the precedence); a script's own source always wins.
    ``engine_options`` overrides imported engine options; ``options``, its name in ``pt.run_backtest``, means the same.
    ``_loaded_data`` is the sweep executor's private, binding-checked managed frame, before per-run Funding.

    Test and Optimize count what they try (each Optimize trial) under the script's family in this computer's trial
    registry, and ``result.trial_log`` says how many tries are recorded and what luck alone is expected to reach after
    them (``research.tries``). ``trial_log`` is another registry path, or False for a run that is no try of its own.
    Counting never changes, slows or fails a run.

    ``slim_result=True`` (Test only, on the Rust core alone) is for optimisation and batch runs that read profits and trades: it
    skips the rest, which takes most of a run's time. Each strategy's row, trackers too, then holds only ``name``; ``bar_dates``,
    one DatetimeIndex of the run's bars, shared by the rows; ``realtest_period_profit``, an array of the dollars earned at each of these
    bars after costs, as in the full result (intraday it has one value a bar too: add up a session's bars for its day); ``trades``, a dict of
    arrays ``pd.DataFrame`` takes as it is (``entry_date`` and ``exit_date`` are positions in ``bar_dates``, prices are in the
    symbol's own currency, per point); and ``core_path``. There is no PORTFOLIO row, no ``tables`` and no warning about the data or
    the rules, so run what you keep once in full. A Weights strategy has no trades, as in the full result. The try is counted
    without its Sharpe. A script with Results, Graphs, a Save... file, TaxRates or Offsets is refused.

    ``holdout_start`` sets the days from that date on aside for the script's project (``research.holdout``): this and every
    later Test, Optimize and research run ends the bar before it, before any preparation, also after a rename or an edit.
    ``open_holdout="reason"`` (Test only) shows those days alone, once, for this one setup, and records it; a second
    opening needs ``reopen=True``. ``new_project=True`` starts a project of its own for new rules saved under an old
    name. There is one date per project, wherever a run counts; with ``trial_log=False`` ``holdout_start`` cuts this run
    only. Orders and Scan read today's bars and say so.

    A script with an ``Offsets:`` section runs as an offset set, and ``offset="m20"`` runs that one offset alone
    (``photontest.rts_offsets``). Each offset's child run comes back here with its private ``_account_size`` and
    ``_parameter_overrides``.

    ``announce`` (Optimize) is called with one line saying what is about to run, before the first test starts.
    """
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.engine.rust.dispatch import fall_back, requested, with_backtest_default
    if options is not None:
        engine_options = {**(engine_options or {}), **options}
    first_pass_text = None
    if engine_options and 'learn_first_pass_source' in engine_options:   # learn compare (rts_variants.prepare_alone)
        engine_options = dict(engine_options)
        first_pass_text = engine_options.pop('learn_first_pass_source')
    if engine_options:
        _check_rts_engine_options(engine_options)
        include_refused_entries = include_refused_entries or bool(engine_options.get('include_refused_entries'))
        include_pnl_attribution = include_pnl_attribution or bool(engine_options.get('include_pnl_attribution'))
    if slim_result:
        asked = [name for name, on in (('include_refused_entries', include_refused_entries), ('include_pnl_attribution', include_pnl_attribution),
                                       ('return_portfolio', (engine_options or {}).get('return_portfolio'))) if on]
        if mode != 'test' or asked:
            raise ValueError('slim_result holds profits and trades of a Test alone: leave it out with '
                             + (' and '.join(asked) or f'mode={mode!r}'))
        if (engine_options or {}).get('core') == 'python':
            raise ValueError("slim_result runs on the Rust core alone: leave out core='python'")
        engine_options = {**(engine_options or {}), 'core': 'rust_only'}
    if mode in {'test', 'optimize'}:
        engine_options = with_backtest_default(engine_options)
    rust_requested = requested(engine_options)  # Validate even for Scan and Orders.
    if mode == 'scan' and rust_requested:
        fall_back(engine_options, 'the fast engine runs no scans', 'scan')
    source = Path(path).resolve()
    if mode not in {'test', 'scan', 'optimize', 'orders'}:
        raise ValueError('RTS mode must be test, scan, optimize or orders')
    _rts_holdout_request(mode, trial_log, holdout_start, open_holdout, reopen, new_project)
    authored, index = _parse_rts_located(source, mode=mode, file_bindings=file_bindings,
                                         source_text=source_text)
    if _account_size is None and (offset is not None or authored.offsets is not None):
        from photontest.rts_offsets import run_rts_offsets
        if slim_result:
            raise ValueError('slim_result cannot run an offset set, which joins full results: leave it out')
        return run_rts_offsets(source, authored, index, mode=mode, offset=offset, file_bindings=file_bindings,
                               output_dir=output_dir, source_text=source_text, data=data,
                               engine_options=engine_options, include_refused_entries=include_refused_entries,
                               include_pnl_attribution=include_pnl_attribution,
                               holdout_flags=bool(trial_log or holdout_start or open_holdout or new_project))
    from photontest.rts_check import RtsRefusal, refusal_at, refusal_from_exception, script_default_data
    try:
        default_data = script_default_data(authored, data)
    except ValueError as exc:
        raise refusal_from_exception(index, exc, file=str(source), code='data.default') from exc
    todays_bars = ()
    if mode in {'orders', 'scan'}:
        from photontest.rts_variants import script_holdout
        if aside := script_holdout(source, index, authored, default_data):
            todays_bars = (f"This {'order sheet' if mode == 'orders' else 'scan'} reads today's bars, also the days from {aside} on "
                           "that are set aside for the script's tests.",)
    if mode == 'orders':
        sheet = _run_rts_orders(source, authored, dict(file_bindings or {}), output_dir, index=index,
                                default_data=default_data, engine_options=engine_options, account=_account)
        return replace(sheet, notes=(*todays_bars, *sheet.notes)) if todays_bars else sheet
    input_bindings = _rts_input_bindings(authored, file_bindings)
    trial = holdout = None
    if open_holdout and output_dir is not None:  # before anything runs: an opening whose files cannot be kept is no opening
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=output_dir):
            pass
    if mode in {'test', 'optimize'}:
        trial = _rts_trial_start(index, authored, source, trial_log, data=default_data, bindings=input_bindings,
                                 engine_options=engine_options, book=_book)
        if _follow is None:  # research.follow opens days set aside itself, for good
            holdout = _rts_project_holdout(trial, start=holdout_start, open_holdout=open_holdout, reopen=reopen,
                                           new_project=new_project)
    with _shared_csv_reads():  # the test-window projection and the bar load read a CSV once
        config, notes, _ = prepare(source, authored, index, mode=mode, data=default_data, bindings=file_bindings,
                                   engine_options=engine_options, parameters=_parameter_overrides,
                                   holdout_start=_rts_sealed_holdout(holdout), account_size=_account_size)
        if _costs:
            from photontest.research.cost_ladder import stress_script_costs
            config, engine_options = stress_script_costs(config, engine_options, **_costs)
        if open_holdout and holdout['start'] > str((config.get('engine_options') or {}).get('analysis_start') or ''):
            # Warm indicators, a flat start and statistics of the held-out days alone.
            engine_options = {**(engine_options or {}), 'analysis_start': holdout['start']}
        if holdout and holdout['start'] and {**(config.get('engine_options') or {}), **(engine_options or {})}.get('tf_data'):
            raise ValueError('Days set aside (holdout_start) cannot be cut from a Parent (tf_data) timeframe source yet')
        if mode != 'optimize':
            try:
                settings, paths, formulas, source_fields = _rts_operation_checks(
                    source, authored, config, mode=mode, file_bindings=file_bindings, output_dir=output_dir)
            except RtsRefusal:
                raise
            except ValueError as exc:
                raise refusal_from_exception(index, exc, file=str(source)) from exc
            if slim_result:
                needs = [*paths, *(name for name, items in formulas.items() if items),
                         *(['TaxRates'] if _rts_value(settings, 'TaxRates') is not None else [])]
                if needs:
                    raise ValueError(f"slim_result cannot give what the script asks for in {', '.join(needs)}: leave out one of the two")
            # An opened holdout is one logged look, not another development trial.
            log = trial if trial and trial['path'] and not open_holdout else None
            spec = _rts_data_spec(config, engine_options)
            try:
                # Data problems the run finds only by reading bars are data refusals (-check cannot see them).
                data = (load_data(spec, holdout_start=_rts_sealed_holdout(holdout)) if _loaded_data is None
                        else _loaded_data.copy(deep=False))
            except ValueError as exc:
                raise refusal_at(index, '', str(exc), 'data.load') from exc
    if mode == 'optimize':
        return _run_rts_optimize(source, authored, config, file_bindings or {}, output_dir, index=index,
                                 default_data=default_data, engine_options=engine_options,
                                 trial_log=trial, holdout=holdout, announce=announce)
    data, holdout_info = _rts_apply_holdout(data, holdout, trial)
    if _follow is not None and not data.empty:
        data = _follow(data, *_rts_old_prices(data, spec, None)[:2])
    no_data = _NO_BARS + (
        f': the days from {holdout["start"]} on are set aside' if holdout and holdout['start'] and not open_holdout else '')
    if data.empty:
        raise refusal_at(index, '', no_data, 'data.no_bars')
    used_default = _rts_default_data_used(notes, default_data)
    data_used = _rts_data_used(config, data, used_default)
    run_notes = (*import_lines(notes, data), *todays_bars)
    if mode == 'test' and _loaded_data is None and _costs is None:  # a Test someone starts, no repeat (run_variant)
        from photontest.app_services.services.data_quality import prices_note
        run_notes = (*filter(None, (prices_note(data),)), *run_notes)
    if mode == 'test' or _rts_value(settings, 'Funding') is not None:
        try:
            data, funding_notes = _rts_bind_funding(config, data, used_default)
            run_notes = (*run_notes, *funding_notes)
        except ValueError as exc:
            raise refusal_at(index, '_portfolio.settings.Funding', str(exc), 'data.funding') from exc
        engine_options = _rts_funding_options(config, engine_options)
    tables = {}
    if mode == 'scan':
        from photontest.research.scan import run_rts_scan
        frame = run_rts_scan(config, data).frame.rename(columns={'date': 'Date', 'symbol': 'Symbol'})
        frame['Date'] = frame['Date'].map(_rts_date)
        if _rts_flag(settings, 'ScanNoDefCols'):
            frame = frame.drop(columns=['Date', 'Symbol'])
        tables['scan'] = frame
        results = []
    else:
        # Every Test also builds RealTest's results window (the testlist row and the stats
        # history; one row per session on intraday bars) as tables; only the requested
        # exports are written below.
        reports = dict(paths)
        reports.setdefault('SaveStatsAs', None)
        reports.setdefault('SaveTestListAs', None)
        if engine_options:
            # Capture and report tables read the same effective options the run uses.
            config = {**config, 'engine_options': {
                **(config.get('engine_options') or {}),
                **_with_script_columns(config.get('engine_options'), engine_options)}}
        capture, overrides = (None, {'_slim_result': True}) if slim_result else _rts_capture(
            config, reports, formulas, source_fields, spec.initial_capital)
        overrides = {**(engine_options or {}), **(overrides or {})}
        overrides.update(
            include_refused_entries=include_refused_entries,
            include_pnl_attribution=include_pnl_attribution,
        )
        if first_pass_text is not None and (config.get('engine_options') or {}).get('learn'):
            overrides['learn_first_pass'] = _rts_learn_first_pass(
                source, first_pass_text, mode=mode, file_bindings=file_bindings, default_data=default_data,
                holdout=holdout, data=data, manifest={'initial_capital': spec.initial_capital}, overrides=overrides)
        from photontest.rts_variants import setup_hash
        setup = [] if log is None else [setup_hash(log)]
        try:
            results = _run_photon(config, {'initial_capital': spec.initial_capital}, data, engine_option_overrides=overrides)
        except Exception:
            _rts_trial_log(log, {}, setup, {}, None)  # a run the engine stopped was tried too
            raise
        if not results:
            raise RuntimeError('Photon returned no RTS results')
        from photontest.long_history import mark_simulated
        if not slim_result:
            mark_simulated(results, data)
        if 'simulated' in data_used and not slim_result:
            from photontest.cli_results import _book_row, simulated_days
            data_used['simulated'] = {**data_used['simulated'], 'real': (simulated_days(_book_row(results)) or {}).get('real')}
        dates = pd.DatetimeIndex(pd.to_datetime(results[0]['bar_dates']))
        if dates.empty:
            raise refusal_at(index, '', no_data, 'data.no_bars')
        if not any(r.get('is_intraday') for r in results) and (dates != dates.normalize()).any():
            reports = paths  # timed rows on a Daily clock: no settled daily statistics history
        # With return_portfolio a one-strategy book also returns its PORTFOLIO row; the report tables still read the
        # strategy's own row (with an explicit Combined StatsGroup the PORTFOLIO metadata would change its statistics).
        own = [r for r in results if r.get('strategy_name') != 'PORTFOLIO']
        tables = {} if slim_result else _rts_test_tables(config, data, own if len(own) == 1 else results, capture, reports,
                                                         formulas, spec.initial_capital)
    written, opening = {}, bool(holdout_info.get('holdout_opened'))
    table_names = {'SaveTradesAs': 'trades', 'SaveStatsAs': 'stats', 'SavePositionsAs': 'positions',
                   'SaveTestListAs': 'testlist', 'SaveScanAs': 'scan'}
    if output_dir is not None and paths:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    # An opening is recorded once every export lies ready beside its place; only then do they get their names.
    ready = {name: Path(target).with_name(f'.opening-{Path(target).name}') if opening else target for name, target in paths.items()}
    try:
        for name, target in paths.items():
            try:
                custom = mode == 'test' and bool(formulas['Graphs' if name == 'SaveStatsAs' else 'Results'])
                _rts_csv_table(name, tables[table_names[name]], custom,
                    [key for key, _ in formulas['Graphs']] if mode == 'test' else ()).to_csv(ready[name], index=False, na_rep='n/a',
                    header=not (mode == 'scan' and _rts_flag(settings, 'ScanNoHeader')))
            except OSError as exc:
                done = [] if opening else list(map(str, written.values()))
                raise OSError(f'{name} export failed: {exc}; written paths: {done}') from exc
            written[name] = target
        if opening:
            from photontest.research.holdout import record_opening
            record_opening(holdout['project'], holdout['start'], str(data.index.get_level_values(0).max()), setup_hash(trial),
                           open_holdout, reopen)
            for name, target in written.items():
                os.replace(ready[name], target)
    finally:
        if opening:
            for file in ready.values():
                file.unlink(missing_ok=True)
    if mode == 'test' and (rates := _rts_value(settings, 'TaxRates')) is not None:
        _rts_after_tax(results, rates, config, capture.get('positions') or ())
    from photontest.research.cost_ladder import script_has_costs
    result_authority = next(
        (result for result in results if result.get('strategy_name') == 'PORTFOLIO'),
        results[0] if results else {},
    )
    core_fallback = result_authority.get('core_fallback')
    if mode == 'scan' and rust_requested:
        core_fallback = {'requested': 'rust', 'reason': 'the fast engine runs no scans'}
    from photontest.metrics.trade_metrics import in_account_money
    trial_info = None
    if log is not None or holdout is not None:
        from photontest.cli_results import book_line
        book = book_line(results) if log is not None and not slim_result else None
        trial_info, count_note = _rts_trial_log(log, holdout_info, setup, {} if slim_result else dict.fromkeys(setup, book), book, data)
        run_notes = (*filter(None, (trial_info['holdout_note'],)), *run_notes, *filter(None, (count_note,)))
    return RTSRunResult(
        mode=mode, results=results, tables=tables, artifact_paths=written, data_used=data_used,
        pnl_attribution=result_authority.get('pnl_attribution'),
        refused_entries=result_authority.get('refused_entries'),
        core_path=result_authority.get('core_path', 'python'),
        core_fallback=core_fallback,
        trial_log=trial_info,
        has_costs=script_has_costs(config, engine_options) if mode == 'test' else None,
        spy=in_account_money(data['C'].xs('SPY', level='symbol').rename('SPY'), results[0].get('currency') if results else None)
            if mode == 'test' and not slim_result and 'SPY' in data.index.unique('symbol') else None,
        notes=(*run_notes, *_rts_warnings(notes, engine_options, data), *_causal_check_off_lines(results)),
    )
