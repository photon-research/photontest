"""Small, deterministic reader and logical-grid aligner for DataValueFile CSV and parquet files."""

from __future__ import annotations

import csv
import os
import threading
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit


_TAG_NAMES = {
    "#datavaluefile": "marker",
    "#dvfalign": "align",
    "#dvffill": "fill",
    "#fill": "fill",
    "#dvfpad": "pad",
    "#pad": "pad",
}


@njit(cache=True, nogil=True)
def _fill_valid_forward(output: np.ndarray, valid: np.ndarray) -> None:
    for column in range(output.shape[1]):
        last = np.nan
        for position in range(output.shape[0]):
            if not valid[position, column]:
                continue
            value = output[position, column]
            if np.isnan(value):
                if not np.isnan(last):
                    output[position, column] = last
            else:
                last = value


@njit(cache=True, nogil=True)
def _next_valid_positions(valid: np.ndarray, positions: np.ndarray, columns: np.ndarray) -> np.ndarray:
    n_dates = valid.shape[0]
    out = np.empty(positions.shape[0], dtype=np.int64)
    for k in range(positions.shape[0]):
        p = positions[k]
        if p < 0:
            p = 0
        elif p >= n_dates:
            p = n_dates - 1
        c = columns[k]
        while p < n_dates and not valid[p, c]:
            p += 1
        out[k] = p
    return out


@njit(cache=True, nogil=True)
def _prev_valid_positions(valid: np.ndarray, positions: np.ndarray, columns: np.ndarray) -> np.ndarray:
    n_dates = valid.shape[0]
    out = np.empty(positions.shape[0], dtype=np.int64)
    for k in range(positions.shape[0]):
        p = positions[k]
        if p < 0:
            p = 0
        elif p >= n_dates:
            p = n_dates - 1
        c = columns[k]
        while p >= 0 and not valid[p, c]:
            p -= 1
        out[k] = p
    return out


def parse_data_value_tags(expression: str) -> dict[str, bool]:
    """Parse the deliberately small marker/tag expression accepted for a DVF.

    A DataValueFile item is a marker expression, rather than a general formula.
    Keeping this parser strict prevents an unsupported formula from becoming an
    all-NaN external column by accident.  The two spellings of Fill and Pad are
    accepted because they are both used in the published RealTest examples.
    """

    if not isinstance(expression, str):
        raise ValueError("DataValueFile expression must be a string of tags")
    tokens = expression.split()
    if not tokens:
        raise ValueError("DataValueFile expression is empty")

    result = {"align": False, "fill": False, "pad": False}
    seen: set[str] = set()
    for token in tokens:
        kind = _TAG_NAMES.get(token.lower())
        if kind is None:
            raise ValueError(
                f"unsupported DataValueFile tag or formula token {token!r}"
            )
        if token.lower() in seen:
            raise ValueError(f"duplicate DataValueFile tag {token!r}")
        seen.add(token.lower())
        if kind != "marker":
            result[kind] = True
        else:
            result["_marker"] = True

    if not result.pop("_marker", False):
        raise ValueError("DataValueFile expression must include #DataValueFile")
    return result


def _header(path: str | Path) -> list[str]:
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            values = next(csv.reader(handle))
    except StopIteration as exc:
        raise ValueError("DataValueFile CSV has no header") from exc
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read DataValueFile CSV {path!s}: {exc}") from exc
    return _check_header(values, "CSV")


def _check_header(values: list[str], kind: str) -> list[str]:
    prefix = [name.casefold() for name in values[:3]]
    if prefix[:2] != ["date", "symbol"] and prefix != ["date", "time", "symbol"]:
        raise ValueError(f"DataValueFile {kind} must begin with Date,Symbol or Date,Time,Symbol headers")
    if any(not name for name in values):
        raise ValueError(f"DataValueFile {kind} headers must be non-empty")
    if len({name.casefold() for name in values}) != len(values):
        raise ValueError(f"DataValueFile {kind} headers must be unique")
    return values


_PARQUET_SUFFIXES = {".parquet", ".pq"}
# The delisting columns the RTS importer reads from a value file (rts_import._map_value_file_delistings).
_DELISTING_METADATA = {"delistdate", "delist_date", "currency", "pointvalue"}


def _read_parquet_value_file(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Read a parquet value file in the CSV's long layout, with Date as text for the shared checks."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError(f"DataValueFile {path!s} is a parquet file; reading it needs pyarrow: "
                         "pip install 'photontest[parquet]'") from exc
    try:
        frame = pq.read_table(path).to_pandas()
    except (pa.ArrowException, OSError) as exc:
        raise ValueError(f"cannot read DataValueFile parquet {path!s}: {exc}") from exc
    # A named pandas index, such as (Date, Symbol), becomes the leading columns; an unnamed one is bookkeeping.
    frame = frame.reset_index(drop=all(name is None for name in frame.index.names))
    names = _check_header([str(name) for name in frame.columns], "parquet")
    frame.columns = names
    labels = ["Date", "Time", "Symbol"] if names[1].casefold() == "time" else ["Date", "Symbol"]
    for label, name in zip(labels, names):
        missing = frame[name].isna().to_numpy()
        if missing.any():
            raise ValueError(f"DataValueFile {label} is empty at parquet row {int(np.flatnonzero(missing)[0]) + 1}")
    codes, days = pd.factorize(frame[names[0]])
    if isinstance(days, pd.DatetimeIndex):
        if days.tz is not None:
            raise ValueError(f"DataValueFile parquet Date values must be naive local wall times, not {days.tz} times")
        # Date-only text when every value is midnight, else the full time, which the shared check refuses.
        days = days.astype(str)
    frame[names[0]] = np.asarray([str(day) for day in days], dtype=object)[codes]
    for name in names[len(labels):]:
        dtype = frame[name].dtype
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            if name.strip().casefold() in _DELISTING_METADATA:
                # A date or text delisting column is import metadata, not a value field: leave it out.
                frame = frame.drop(columns=name)
                continue
            raise ValueError(f"DataValueFile field {name!r} in parquet must be a number column, not {dtype}")
        frame[name] = frame[name].to_numpy(dtype=np.float64, na_value=np.nan)
    return frame, list(frame.columns)


def _is_empty(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    missing = pd.isna(value)
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def _numeric_column(values: pd.Series, name: str) -> pd.Series:
    if isinstance(values.dtype, np.dtype) and values.dtype.kind == "f":
        # The reader already parsed this field: a float column has no text cells left to reject.
        return values.astype(np.float64)
    empty = values.map(_is_empty)
    converted = pd.to_numeric(values.mask(empty, np.nan), errors="coerce")
    bad = (~empty) & converted.isna()
    if bool(bad.any()):
        row = int(np.flatnonzero(bad.to_numpy())[0]) + 2
        raise ValueError(f"DataValueFile field {name!r} has non-numeric value at CSV row {row}")
    return converted.astype(np.float64)


def _numeric_csv_column(values: pd.Series, name: str) -> pd.Series:
    """Convert a CSV column read with dtype=str and na_filter=False."""
    empty = values.eq("") | values.str.isspace()
    converted = pd.to_numeric(values.mask(empty, np.nan), errors="coerce")
    bad = (~empty) & converted.isna()
    if bool(bad.any()):
        row = int(np.flatnonzero(bad.to_numpy())[0]) + 2
        raise ValueError(f"DataValueFile field {name!r} has non-numeric value at CSV row {row}")
    return converted.astype(np.float64)


def _parse_dates(values: pd.Series, *, date_only: bool = False, day_first: bool = False) -> pd.Series:
    # ``format="mixed"`` keeps a valid date-only row and a valid timestamp row
    # in the same CSV usable on pandas versions that otherwise infer one format
    # from the first row.
    try:
        dates = pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=day_first)
    except (TypeError, ValueError):  # pandas versions before format=mixed
        dates = pd.to_datetime(values, errors="coerce", dayfirst=day_first)
    if date_only:
        # Already-parsed timestamps carry their time in the value itself; the text check is for strings.
        has_time = False
        if not pd.api.types.is_datetime64_any_dtype(values):
            distinct = pd.Series(values.astype(str).unique())
            has_time = bool(distinct.str.contains(r"[T\s]\d{1,2}:\d{2}", regex=True).any())
        timed = dates.notna() & (dates != dates.dt.normalize())
        if has_time or bool(timed.any()):
            raise ValueError(
                "DataValueFile timed Date values are refused: native RealTest discards "
                "the time and can expose a record before its timestamp; use a separate Time column"
            )
    return dates


# Parsed files per process, keyed by path, modification time and size: a live step or a sweep re-reads
# the same unchanged files on every run. Callers get their own copy (they set attrs on it).
_PARSED: dict[tuple[str, int, int], pd.DataFrame] = {}
_PARSED_LIMIT = 8
_PARSED_LOCK = threading.Lock()


def clear_cache() -> None:
    """Release all cached parsed DataValueFile frames."""
    with _PARSED_LOCK:
        _PARSED.clear()


def _dvf_cache_enabled() -> bool:
    raw = os.environ.get("PHOTON_RUST_CACHE_GB")
    if raw is None or not raw.strip():
        return True
    try:
        return float(raw) > 0.0
    except ValueError:
        return True


def read_data_value_file(path: str | Path) -> pd.DataFrame:
    """Read and validate a DataValueFile CSV, or a ``.parquet``/``.pq`` file in the same long layout.

    The returned frame retains the authored column names and row order.  Date
    and Symbol are required first columns; every following named column is
    validated as numeric, with empty cells represented as NaN.  In a parquet
    file, a date or text delisting column (DelistDate, Currency ...) is left
    out: it is import metadata, read by the RTS importer.
    """

    if not _dvf_cache_enabled():
        return _read_data_value_file(path)
    status = os.stat(path)
    key = (str(Path(path).resolve()), status.st_mtime_ns, status.st_size)
    with _PARSED_LOCK:
        parsed = _PARSED.get(key)
    if parsed is None:
        parsed = _read_data_value_file(path)
        with _PARSED_LOCK:
            _PARSED[key] = parsed
            while len(_PARSED) > _PARSED_LIMIT:
                del _PARSED[next(iter(_PARSED))]
    copy = parsed.copy(deep=False)
    copy.attrs = dict(parsed.attrs)
    return copy


def _read_clean_value_file(path: str | Path, names: list[str]) -> pd.DataFrame | None:
    """A multi-threaded read of a file whose number cells are finite or empty, or None for the general reader."""
    try:
        import pyarrow as pa
        from pyarrow import compute, csv as arrow_csv
    except ImportError:
        return None
    labels = names[:3] if names[1].casefold() == "time" else names[:2]
    fields = names[len(labels):]
    try:
        table = arrow_csv.read_csv(
            path,
            read_options=arrow_csv.ReadOptions(column_names=names, skip_rows=1, block_size=1 << 24),
            convert_options=arrow_csv.ConvertOptions(
                null_values=[""], strings_can_be_null=False,
                column_types={**{name: pa.dictionary(pa.int32(), pa.string()) for name in labels},
                              **{name: pa.float64() for name in fields}}))
    except (pa.ArrowException, OSError):
        return None
    if any(compute.all(compute.is_finite(table[name])).as_py() is False for name in fields):
        return None
    return table.to_pandas(self_destruct=True)


def _read_data_value_file(path: str | Path) -> pd.DataFrame:
    if Path(path).suffix.casefold() in _PARQUET_SUFFIXES:
        frame, names = _read_parquet_value_file(path)
        kind, first_row = "parquet", 1
    else:
        names = _header(path)
        kind, first_row = "CSV", 2  # row 1 is the header
        frame = _read_clean_value_file(path, names)
        if frame is None:
            try:
                frame = pd.read_csv(
                    path,
                    dtype=str,
                    keep_default_na=False,
                    na_filter=False,
                    encoding="utf-8-sig",
                )
            except (pd.errors.ParserError, OSError, UnicodeError, ValueError) as exc:
                raise ValueError(f"invalid DataValueFile CSV {path!s}: {exc}") from exc
    if list(frame.columns) != names:
        raise ValueError("DataValueFile CSV header could not be parsed exactly")

    # RealTest accepts the structural headers without regard to case.  Keep
    # one canonical in-memory spelling for the public alignment boundary.
    has_time = names[1].casefold() == "time"
    symbol_index = 2 if has_time else 1
    frame.rename(columns={names[0]: "Date", names[symbol_index]: "Symbol"}, inplace=True)
    # Parse each distinct date and time once: a long file repeats a few thousand of them.
    day_codes, days = pd.factorize(frame["Date"])
    days = pd.Series(np.asarray(days, dtype=object), dtype=object)
    from photontest.realtest_execution import _normalize_csv_time, _undeclared_csv_day_first
    day_first = _undeclared_csv_day_first(days)  # one order for the whole file
    if has_time:
        frame.rename(columns={names[1]: "Time"}, inplace=True)
        time_codes, times = pd.factorize(frame["Time"])
        times = pd.Series(np.asarray(times, dtype=object), dtype=object)
        stamp_codes, stamps = pd.factorize(day_codes.astype(np.int64) * max(len(times), 1) + time_codes)
        text = (days.str.strip().to_numpy(dtype=object)[stamps // max(len(times), 1)] + " "
                + times.map(_normalize_csv_time).to_numpy(dtype=object)[stamps % max(len(times), 1)])
        dates = pd.Series(_parse_dates(pd.Series(text, dtype=object), day_first=day_first).to_numpy()[stamp_codes], index=frame.index)
        if bool((dates.notna() & (dates != dates.dt.floor("min"))).any()):
            raise ValueError(
                "DataValueFile subminute Time values are refused: native RealTest truncates "
                "seconds and can expose a record before its timestamp"
            )
    else:
        dates = pd.Series(_parse_dates(days, date_only=True, day_first=day_first).to_numpy()[day_codes], index=frame.index)
    if bool(dates.isna().any()):
        row = int(np.flatnonzero(dates.isna().to_numpy())[0]) + first_row
        raise ValueError(f"DataValueFile Date is malformed at {kind} row {row}")
    symbols = frame["Symbol"] if isinstance(frame["Symbol"].dtype, pd.CategoricalDtype) else frame["Symbol"].astype(str)
    blank_symbols = {value for value in symbols.unique() if not value.strip()}
    if blank_symbols:
        row = int(np.flatnonzero(symbols.isin(blank_symbols).to_numpy())[0]) + first_row
        raise ValueError(f"DataValueFile Symbol is empty at {kind} row {row}")

    frame["Date"] = dates
    frame["Symbol"] = symbols
    frame.attrs["has_time"] = has_time
    for name in names[symbol_index + 1:]:
        if frame[name].dtype != np.float64:
            frame[name] = _numeric_csv_column(frame[name], name)
    return frame


def align_data_value_file(
    raw: pd.DataFrame,
    field: str,
    dates: pd.DatetimeIndex,
    symbols: Sequence[str],
    valid: np.ndarray,
    *,
    align: bool = False,
    fill: bool = False,
    pad: bool = False,
    intraday: bool | None = None,
) -> np.ndarray:
    """Place one named DVF field on the caller-supplied producer clock grid.

    Callers with a declared clock pass intraday explicitly: a midnight-only
    intraday prefix cannot be distinguished from completed Daily keys by dates.
    """

    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw DataValueFile input must be a pandas DataFrame")
    if "Date" not in raw.columns or "Symbol" not in raw.columns:
        raise ValueError("DataValueFile frame must contain Date and Symbol columns")
    if not isinstance(field, str) or not field:
        raise ValueError(f"DataValueFile field {field!r} is absent")
    field_matches = [
        name for name in raw.columns
        if isinstance(name, str) and name.casefold() == field.casefold()
    ]
    if len(field_matches) != 1:
        raise ValueError(f"DataValueFile field {field!r} is absent or ambiguous")
    field_name = field_matches[0]
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError("DataValueFile dates must be a pandas DatetimeIndex")
    if dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("DataValueFile date grid must be unique, increasing and non-null")

    symbols = list(symbols)
    if len(set(symbols)) != len(symbols):
        raise ValueError("DataValueFile symbol grid must be unique")
    valid_array = np.asarray(valid)
    if valid_array.dtype != np.bool_:
        raise TypeError("DataValueFile valid mask must be boolean")
    if valid_array.shape != (len(dates), len(symbols)):
        raise ValueError("DataValueFile valid mask does not match date/symbol grid")

    output = np.full((len(dates), len(symbols)), np.nan, dtype=np.float64)
    if len(dates) == 0:
        return output

    date_only = not raw.attrs.get("has_time", "Time" in raw.columns)
    raw_dates = _parse_dates(raw["Date"], date_only=date_only)
    if bool(raw_dates.isna().any()):
        raise ValueError("DataValueFile Date is malformed")
    if isinstance(raw["Symbol"].dtype, pd.CategoricalDtype):
        symbol_codes, raw_symbols = raw["Symbol"].cat.codes.to_numpy(), raw["Symbol"].cat.categories.astype(str)
    else:
        symbol_codes, raw_symbols = pd.factorize(raw["Symbol"].astype(str))
    if bool(pd.Series(raw_symbols, dtype=object).str.strip().eq("").any()):
        raise ValueError("DataValueFile Symbol is empty")
    values = _numeric_column(raw[field_name], field_name).to_numpy(dtype=np.float64)

    # Native ignores blank duplicate cells; the last numeric cell wins.
    columns = np.append(pd.Index(symbols, dtype=object).get_indexer(pd.Index(raw_symbols, dtype=object)), -1)[symbol_codes]
    rows = np.flatnonzero(columns >= 0)
    columns = columns[rows]
    # Interpret the CSV's naive timestamps as local wall time on the grid.
    timestamps = pd.DatetimeIndex(raw_dates.iloc[rows])
    if timestamps.tz is not None:
        if len(rows):
            if dates.tz is not None:
                raise ValueError("DataValueFile CSV dates must be naive local wall times")
            raise ValueError("timezone-aware CSV dates require a timezone-aware date grid")
        timestamps = timestamps.tz_localize(None)
    if dates.tz is not None:
        timestamps = timestamps.tz_localize(dates.tz)
    grid = dates.as_unit("ns").asi8
    stamps = timestamps.as_unit("ns").asi8

    if intraday is None:
        intraday = bool((dates != dates.normalize()).any())
    intraday_date_only = date_only and intraday
    if date_only:
        # Daily producer grids already certify the owning completed day.
        # Intraday grids need an observed bar at or beyond next midnight.
        grid = dates.normalize().as_unit("ns").asi8
        stamps = timestamps.normalize().as_unit("ns").asi8

    n_dates = len(dates)
    has_valid = valid_array.any(axis=0)
    first_valid = np.argmax(valid_array, axis=0)
    last_valid = n_dates - 1 - np.argmax(valid_array[::-1], axis=0)
    keep = has_valid[columns]
    # Native still drops pre-history when raw and Align fields share a file.
    # Preserve that observed coupling separately from ordinary Align inputs.
    if not align or raw.attrs.get("mixed_alignment", False):
        keep &= stamps >= grid[first_valid[columns]]
    keep &= stamps <= grid[last_valid[columns]]
    keep &= np.isfinite(values[rows])
    rows, columns, stamps = rows[keep], columns[keep], stamps[keep]
    positions = np.searchsorted(grid, stamps, side="left")
    if date_only:
        positions = np.searchsorted(grid, stamps, side="right") - 1
    # Align admits known pre-history at inception, even before the union grid.
    # Interior gaps still require an authored timestamp on the union calendar.
    prehistory = stamps < grid[first_valid[columns]]
    exact = grid[np.clip(positions, 0, n_dates - 1)] == stamps
    exact &= (positions >= 0) & (positions < n_dates)
    if align:
        exact |= prehistory
    if intraday_date_only:
        completion = timestamps.normalize()[keep] + pd.DateOffset(days=1)
        positions = dates.searchsorted(completion, side="left")
        exact &= positions < n_dates
    if align and raw.attrs.get("mixed_alignment", False) and bool(
        np.any(exact & ~valid_array[np.clip(positions, 0, n_dates - 1), columns])
    ):
        raise ValueError(
            "DataValueFile mixed raw/Align declarations across a symbol gap are unsettled: "
            "native drops the gap value in both declaration orders and separate files "
            "that contain both field names; CSV-column/file coupling remains unresolved"
        )
    if align:
        positions = _next_valid_positions(valid_array, positions.astype(np.int64, copy=False), columns.astype(np.int64, copy=False))
        exact &= positions < n_dates
    if date_only and not intraday_date_only and not align:
        # The union's last bar can be absent for a symbol. Find that symbol's
        # last physical slot without spilling into the preceding day.
        positions = _prev_valid_positions(valid_array, positions.astype(np.int64, copy=False), columns.astype(np.int64, copy=False))
        exact &= positions >= 0
        exact &= grid[np.clip(positions, 0, n_dates - 1)] == stamps
    exact[exact] &= valid_array[positions[exact], columns[exact]]
    rows, columns, positions, stamps = rows[exact], columns[exact], positions[exact], stamps[exact]
    if align:
        # Inception uses the newest known timestamp; equal timestamps retain
        # the ordinary last-numeric-CSV-row precedence below.
        at_inception = positions == first_valid[columns]
        latest = np.full(len(symbols), np.iinfo(np.int64).min, dtype=np.int64)
        np.maximum.at(latest, columns[at_inception], stamps[at_inception])
        keep = ~at_inception | (stamps == latest[columns])
        rows, columns, positions = rows[keep], columns[keep], positions[keep]
    # Last CSV row wins for each grid slot: the rows are in file order and NumPy assigns in order.
    output[positions, columns] = values[rows]

    if fill:
        _fill_valid_forward(output, valid_array)
    elif pad:
        missing = valid_array & np.isnan(output)
        # Wave Q9: Pad turns a symbol's absence into 0, which as a QtyRound/PriceRound step means "no rounding";
        # name symbols that have bars but no authored value before that happens. Authored zeros stay valid.
        absent = [str(symbols[k]) for k in np.flatnonzero(valid_array.any(axis=0) & np.all(missing | ~valid_array, axis=0))]
        if absent:
            import warnings
            warnings.warn(f"DataValueFile {field}: no value for {', '.join(absent[:10])}"
                          f"{f' and {len(absent) - 10} more' if len(absent) > 10 else ''}; Pad sets them to 0 "
                          "(a QtyRound/PriceRound step of 0 does not round)", UserWarning, stacklevel=2)
        output[missing] = 0.0
    return output


__all__ = [
    "align_data_value_file",
    "parse_data_value_tags",
    "read_data_value_file",
]
