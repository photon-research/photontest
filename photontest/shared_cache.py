"""
SharedDataCache: fast, array-first data container for engines

Builds contiguous numpy matrices for OHLCV with symbol/date mappings.
Designed for use by engine_advanced_fast and other fast paths.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from numbers import Real
import os
import pickle
import sys
from typing import Any, Collection, Dict, Iterable, List, Optional
import warnings

import numpy as np
import pandas as pd

from .data_validation import validate_ohlcv_frame
from .realtest_normalize import FLOAT64_METADATA_COLUMNS
from .user_frame import read_frame


# Input columns converted and written together while building the matrices.
_COLUMN_GROUP = 8


def _unique_two_level_codes(idx: pd.MultiIndex) -> bool:
    """True when every (level 0, level 1) code pair is distinct, so the pairs are unique (levels hold distinct
    values). A missing label (code -1) or a duplicate pair returns False and leaves the answer to pandas."""
    first = np.asarray(idx.codes[0], dtype=np.int64)
    second = np.asarray(idx.codes[1], dtype=np.int64)
    if len(first) < 2:
        return True
    if first.min() < 0 or second.min() < 0:
        return False
    key = first * len(idx.levels[1]) + second
    if not bool(np.all(key[1:] > key[:-1])):
        key = np.sort(key)
        if bool(np.any(key[1:] == key[:-1])):
            return False
    return True


def _index_axes(index: pd.MultiIndex) -> tuple[pd.Index, list, np.ndarray, np.ndarray]:
    """The cache axes of a (date, symbol) MultiIndex: sorted distinct dates, symbols in first-seen order, and each
    row's date row and symbol column.

    The usual panel (datetime dates, string symbols, distinct level values, no missing label, some date on several
    rows) reads them from the index codes (small integers) instead of every row's labels. The label path below
    stays the definition; the code path gives the same values, and the same ``freq`` (None: a date that repeats
    leaves the label path's dates without one)."""
    if index.nlevels == 2 and all(len(c) and c.min() >= 0 for c in index.codes):
        date_level, symbol_level = index.names.index("date"), index.names.index("symbol")
        dates, symbols = index.levels[date_level], index.levels[symbol_level]
        date_codes, symbol_codes = np.asarray(index.codes[date_level]), np.asarray(index.codes[symbol_level])
        plain = (isinstance(dates, pd.DatetimeIndex) and symbols.inferred_type == "string" and dates.is_unique
                 and symbols.is_unique)
        used = pd.unique(date_codes) if plain else None
        if plain and len(used) < len(date_codes):
            all_dates = pd.DatetimeIndex(dates.take(used).sort_values(), freq=None)
            date_rows = all_dates.get_indexer(dates)[date_codes]
            first_seen = pd.unique(symbol_codes)
            column_of_code = np.full(len(symbols), -1, dtype=np.intp)
            column_of_code[first_seen] = np.arange(len(first_seen), dtype=np.intp)
            return all_dates, symbols.take(first_seen).tolist(), date_rows, column_of_code[symbol_codes]
    all_dates = index.get_level_values("date").unique().sort_values()
    symbols = index.get_level_values("symbol").unique().tolist()
    date_rows = all_dates.get_indexer(index.get_level_values("date"))
    symbol_cols = pd.Index(symbols).get_indexer(index.get_level_values("symbol"))
    return all_dates, symbols, date_rows, symbol_cols


def _materialize_symbol(
    targets: Dict[str, np.ndarray],
    values: Dict[str, np.ndarray],
    date_rows: np.ndarray,
    positions: np.ndarray,
    column: int,
) -> None:
    """Write one symbol's rows (frame positions ``positions``) into column ``column``."""
    rows = date_rows[positions]
    keep = rows >= 0
    if not keep.all():
        rows, positions = rows[keep], positions[keep]
    for name, matrix in targets.items():
        matrix[rows, column] = values[name][positions]


def _number_values(series: pd.Series) -> pd.Series:
    return series.map(lambda value: np.nan if pd.isna(value) else float(value)).astype(np.float64)


def encode_categorical_column(series: pd.Series) -> tuple[pd.Series | None, dict[str, Any] | None]:
    """The float64 values the cache stores for an input column of bools (0/1), of numbers in an object column (as they
    are) or of text (codes 1..n of its sorted labels, with the labels and codes), or (None, None) for a numeric or an
    all-missing column, kept as given. The Rust glue encodes its input columns with the same function."""
    if pd.api.types.is_bool_dtype(series):
        return _number_values(series), None
    if pd.api.types.is_numeric_dtype(series):
        return None, None
    non_null = series.dropna()
    if non_null.empty:
        return None, None
    if non_null.map(lambda value: isinstance(value, (Real, Decimal, np.bool_))).all():
        return _number_values(series), None
    labels = sorted({str(value) for value in non_null.tolist()})
    code_map = {label: float(idx + 1) for idx, label in enumerate(labels)}
    encoded = pd.Series(np.nan, index=series.index, dtype=np.float64)
    encoded.loc[non_null.index] = non_null.astype(str).map(code_map).astype(np.float64)
    if encoded.dtype != np.float64:
        encoded = encoded.astype(np.float64)
    return encoded, {"labels": labels, "codes": code_map}


def _open_matrix_file(path: str) -> np.ndarray:
    """A read-only array mapped from ``path`` (pages shared by every process that maps it)."""
    return np.asarray(np.load(path, mmap_mode="r"))


class _MatrixFile:
    """Pickles as a reference to a ``.npy`` file; unpickles as that file mapped read-only."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self):
        return (_open_matrix_file, (self.path,))


def file_backed_cache_pickle(cache: "SharedDataCache", directory: str) -> bytes:
    """Pickle ``cache`` with each numeric matrix written once to ``directory``.

    Every process that unpickles the result maps the same files read-only, so worker processes
    share one copy of the data instead of each holding its own. ``directory`` must outlive them.
    """
    def stored(value: Any, name: str) -> Any:
        if not (isinstance(value, np.ndarray) and value.ndim == 2 and value.dtype.kind in "biuf"):
            return value
        path = os.path.join(directory, f"{name}.npy")
        np.save(path, value, allow_pickle=False)
        return _MatrixFile(path)

    extra = cache.extra_matrices
    lean = replace(
        cache,
        **{key: stored(getattr(cache, key), key) for key in ("O", "H", "L", "C", "V")},
        extra_matrices=None if extra is None else {
            name: stored(value, f"extra_{index}") for index, (name, value) in enumerate(extra.items())
        },
    )
    return pickle.dumps(lean, protocol=pickle.HIGHEST_PROTOCOL)


def single_symbol_panel(df: pd.DataFrame) -> pd.DataFrame:
    """A frame of one symbol, indexed by date only (``load_yfinance("SPY")``), as the ``(date, symbol)`` frame both engines
    run on. The name comes from its ``symbol`` column, else it is SINGLE. The rows keep their order."""
    named = df.get("symbol")
    panel = df.copy()
    for column in ("O", "H", "L", "C"):
        if column not in panel.columns:
            raise ValueError(f"Missing required column '{column}' in single-symbol DataFrame")
    if "V" not in panel.columns:
        panel["V"] = 0.0
    panel["symbol"] = str(named.iloc[0]) if named is not None else "SINGLE"
    panel = panel.reset_index().rename(columns={panel.index.name or "index": "date"})
    return panel.set_index(["date", "symbol"])


@dataclass
class SharedDataCache:
    """Contiguous OHLCV matrices and mappings for fast engines.

    Shapes:
      - O, H, L, C, V: (D, N) float32/float64
      - all_dates: (D,) pandas.DatetimeIndex-like array
      - symbols: List[str]
      - date_to_row: Dict[pd.Timestamp, int]
      - symbol_to_col: Dict[str, int]
    """

    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    all_dates: np.ndarray  # stored as pandas.DatetimeIndex for stable types
    symbols: List[str]
    date_to_row: Dict[pd.Timestamp, int]
    symbol_to_col: Dict[str, int]
    dtype: str = "float32"
    # Optional additional precomputed matrices aligned D×N (e.g., indicators)
    extra_matrices: Optional[Dict[str, np.ndarray]] = None
    build_metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def from_df(
        cls,
        df: pd.DataFrame,
        dtype: str = "float32",
        validation_mode: str = "strict",
        symbol_skip_mode: str = "off",
        symbol_skip_threshold: Optional[float] = None,
        max_skipped_symbols: Optional[int] = None,
        max_estimated_bytes: Optional[int] = None,
        memory_guard_mode: str = "strict",
        price_round_field: Optional[str] = None,
        columns: Optional[Collection[str]] = None,
    ) -> "SharedDataCache":
        """Build cache from a DataFrame.

        Accepts either a MultiIndex (date, symbol) DataFrame or a single-index
        per-symbol DataFrame. In the single-symbol case, N=1.

        Args:
            df: Input DataFrame (MultiIndex ``(date, symbol)`` or single-index).
            dtype: NumPy dtype for OHLCV arrays (``"float32"`` default).
            price_round_field: Extra column used for execution price steps;
                retained as float64 regardless of the OHLCV storage dtype.
            validation_mode: OHLCV validation strictness.
                - ``"strict"`` (default for direct calls): raise ``ValueError``
                  on invalid rows.
                - ``"warn"``: emit ``UserWarning`` and continue; this is the
                  **engine pipeline default** as of v1.x.
                - ``"off"``: skip all OHLCV validation.
            symbol_skip_mode: How to handle symbols that fail during loading
                (``"strict"``, ``"warn"``, or ``"off"``).
            symbol_skip_threshold: Fraction of symbols that may be skipped
                before raising (``warn`` mode only).
            max_skipped_symbols: Absolute cap on skipped symbols (``warn`` mode).
            max_estimated_bytes: Memory guard threshold in bytes.
            memory_guard_mode: Memory guard strictness.
            columns: Non-OHLCV columns to build matrices for (None: every column).
        """
        if memory_guard_mode not in {"strict", "warn", "off"}:
            memory_guard_mode = "strict"
        if symbol_skip_mode not in {"strict", "warn", "off"}:
            symbol_skip_mode = "off"
        df = read_frame(df)
        if hasattr(df.index, "levels") and "symbol" in df.index.names:
            return cls._from_multiindex(
                df,
                dtype=dtype,
                validation_mode=validation_mode,
                symbol_skip_mode=symbol_skip_mode,
                symbol_skip_threshold=symbol_skip_threshold,
                max_skipped_symbols=max_skipped_symbols,
                max_estimated_bytes=max_estimated_bytes,
                memory_guard_mode=memory_guard_mode,
                price_round_field=price_round_field,
                columns=columns,
            )
        else:
            return cls._from_multiindex(
                single_symbol_panel(df).sort_index(),
                dtype=dtype,
                validation_mode=validation_mode,
                symbol_skip_mode=symbol_skip_mode,
                symbol_skip_threshold=symbol_skip_threshold,
                max_skipped_symbols=max_skipped_symbols,
                max_estimated_bytes=max_estimated_bytes,
                memory_guard_mode=memory_guard_mode,
                price_round_field=price_round_field,
            )

    @classmethod
    def _from_multiindex(
        cls,
        df: pd.DataFrame,
        dtype: str = "float32",
        validation_mode: str = "strict",
        symbol_skip_mode: str = "off",
        symbol_skip_threshold: Optional[float] = None,
        max_skipped_symbols: Optional[int] = None,
        max_estimated_bytes: Optional[int] = None,
        memory_guard_mode: str = "strict",
        price_round_field: Optional[str] = None,
        columns: Optional[Collection[str]] = None,
    ) -> "SharedDataCache":
        # Validate index
        if not (hasattr(df.index, "levels") and set(df.index.names) >= {"date", "symbol"}):
            raise ValueError("Expected MultiIndex with ('date','symbol')")

        # A cache has one cell per semantic (date, symbol) bar.  Additional index
        # levels do not make two rows for that cell distinct, and the matrix writes
        # below would otherwise silently leave the last row as the effective bar.
        # With exactly these two levels, index uniqueness is semantic uniqueness.
        # Reuse its cached check instead of expanding every bar into object rows.
        unique = df.index.nlevels == 2 and (_unique_two_level_codes(df.index) or df.index.is_unique)
        if not unique:
            semantic_index = df.index.to_frame(index=False)[["date", "symbol"]]
            duplicate_mask = semantic_index.duplicated(keep=False)
        if not unique and duplicate_mask.any():
            examples = semantic_index.loc[duplicate_mask].drop_duplicates().head(5)
            rendered = ", ".join(
                f"({row.date!r}, {row.symbol!r})" for row in examples.itertuples(index=False)
            )
            raise ValueError(
                "duplicate semantic (date, symbol) rows cannot construct a shared cache: "
                f"{rendered}"
            )

        roll_bindings = None
        if "futures_roll_provenance" in df.attrs:
            from photontest.futures_identity import attached_roll_costs_from_frame
            roll_bindings = attached_roll_costs_from_frame(df)

        # Normalize columns
        cols = df.columns
        for c in ("O", "H", "L", "C"):
            if c not in cols:
                raise ValueError(f"Missing OHLC column: {c}")
        if "V" not in cols:
            # Create volume if absent
            df = df.copy()
            df["V"] = 0.0
        if validation_mode != "off":
            validate_ohlcv_frame(
                df.reset_index(drop=False),
                context="SharedDataCache.from_df",
                mode=validation_mode,
            )

        # A parquet/Arrow read leaves freed buffers in Arrow's pool; hand them back before allocating the matrices.
        if (pa := sys.modules.get("pyarrow")) is not None:
            pa.default_memory_pool().release_unused()
        # Extract axes
        all_dates, symbols, date_rows, symbol_cols = _index_axes(df.index)
        D = len(all_dates)
        N = len(symbols)
        core_cols = {"O", "H", "L", "C", "V"}
        wanted = None if columns is None else set(columns)
        extra_cols = [c for c in df.columns if c not in core_cols and (wanted is None or c in wanted)]
        estimated_bytes = cls._estimate_cache_bytes(extra_cols, D, N, dtype, price_round_field)
        if max_estimated_bytes is not None and estimated_bytes > int(max_estimated_bytes):
            message = (
                "estimated shared cache size "
                f"{estimated_bytes} bytes exceeds limit {int(max_estimated_bytes)} bytes"
            )
            if memory_guard_mode == "strict":
                raise MemoryError(message)
            if memory_guard_mode == "warn":
                warnings.warn(message, UserWarning, stacklevel=2)
        date_to_row = {d: i for i, d in enumerate(all_dates)}
        symbol_to_col = {s: j for j, s in enumerate(symbols)}

        # Allocate core OHLCV matrices
        np_dtype = np.float32 if dtype == "float32" else np.float64
        O = np.full((D, N), np.nan, dtype=np_dtype)
        H = np.full((D, N), np.nan, dtype=np_dtype)
        L = np.full((D, N), np.nan, dtype=np_dtype)
        C = np.full((D, N), np.nan, dtype=np_dtype)
        V = np.full((D, N), np.nan, dtype=np_dtype)

        # Identify any non-OHLCV columns (e.g., Extra, Extra2, other RealTest-style
        # auxiliary fields) and pre-allocate aligned matrices for them. These are
        # exposed via extra_matrices so that fast engines and expression evaluators
        # can reference them directly in formulas (including #rank/#sum/#avg).
        # Categorical extras (for example sector / industry metadata) are encoded
        # into stable numeric group codes so grouped cross-sectional ops can reuse
        # the same aligned matrix substrate as numeric extras.
        categorical_columns: Dict[str, Any] = {}
        for col in extra_cols:
            series = df[col]
            if not isinstance(series, pd.Series):  # a repeated column name
                continue
            encoded, category = encode_categorical_column(series)
            if encoded is None:
                continue
            if "_categorical_copy" not in categorical_columns:
                df = df.copy()
                categorical_columns["_categorical_copy"] = True
            df[col] = encoded
            if category is not None:
                categorical_columns[col] = category
        extra_mats: Dict[str, np.ndarray] = {}
        for col in extra_cols:
            # Classification IDs and decimal price grids survive float32 prices.
            extra_dtype = np.float64 if (
                str(col).lower() in FLOAT64_METADATA_COLUMNS
                or str(col) == "futures_roll_cost"
                or str(col).casefold() == str(price_round_field or "").strip().casefold()
            ) else np_dtype
            extra_mats[col] = np.full((D, N), np.nan, dtype=extra_dtype)

        skipped_symbols: list[str] = []
        skipped_symbol_errors: dict[str, str] = {}

        # Materialize symbol by symbol (a failure skips only that symbol), but
        # find each symbol's rows with one stable sort instead of an index scan
        # per symbol. (date, symbol) pairs are unique (checked above), so every
        # cell is written at most once.
        by_symbol = np.argsort(symbol_cols, kind="stable")
        bounds = np.searchsorted(symbol_cols[by_symbol], np.arange(N + 1))
        targets = {"O": O, "H": H, "L": L, "C": C, "V": V, **extra_mats}
        # Columns go in small groups so only a group's dtype-converted copies are alive at once
        # (converting every column up front held a second copy of the whole frame).
        names = list(targets)
        failed: dict[int, str] = {}
        for first in range(0, len(names), _COLUMN_GROUP):
            group = {name: targets[name] for name in names[first:first + _COLUMN_GROUP]}
            values = {
                name: df[name].to_numpy(dtype=matrix.dtype, copy=False) for name, matrix in group.items()
            }
            for j in range(N):
                if j in failed:
                    continue
                positions = by_symbol[bounds[j]:bounds[j + 1]]
                try:
                    _materialize_symbol(group, values, date_rows, positions, j)
                except Exception as exc:
                    failed[j] = str(exc)
            del values
        for j in sorted(failed):
            for mat in targets.values():
                mat[:, j] = np.nan
            skipped_symbols.append(str(symbols[j]))
            skipped_symbol_errors[str(symbols[j])] = failed[j]

        if roll_bindings is not None:
            # Missing non-event OHLC cells are not missing money: retain the
            # validated prepared zero cells instead of cache padding with NaN.
            extra_mats["futures_roll_cost"] = roll_bindings["futures_roll_cost"]

        build_metadata = {
            "skipped_symbols": skipped_symbols,
            "skipped_symbol_count": int(len(skipped_symbols)),
            "skipped_symbol_errors": skipped_symbol_errors,
        }
        if "adjusted" in df.attrs:
            # the price basis of a load_flexdata equity load: a flexdata tf_data load reads the same (run.py)
            build_metadata["adjusted"] = bool(df.attrs["adjusted"])
        if df.attrs.get("symbol_currency"):
            build_metadata["symbol_currency"] = dict(df.attrs["symbol_currency"])
        if df.attrs.get("dataset_columns"):
            # The bound StoreValue columns stay known only at the close when the run gets the cache.
            build_metadata["dataset_columns"] = list(df.attrs["dataset_columns"])
            # The binding: a coarser clock finds its event columns there (data_sources.datasets.event_columns).
            build_metadata["datasets"] = df.attrs.get("datasets")
        if "funding_rate" in extra_mats and "data_provenance" in df.attrs:
            build_metadata["data_provenance"] = df.attrs["data_provenance"]
        if any(key in df.attrs for key in ("futures_roll_provenance", "futures_roll_cost_basis", "roll_cost_policy", "roll_cost_source")):
            from photontest.futures_identity import ROLL_COST_METADATA_KEYS
            if roll_bindings is not None:
                build_metadata.update({key: roll_bindings[key] for key in ROLL_COST_METADATA_KEYS if key in roll_bindings})
            else:
                build_metadata.update({key: df.attrs[key] for key in ROLL_COST_METADATA_KEYS if key in df.attrs})
        if categorical_columns:
            categorical_columns.pop("_categorical_copy", None)
            if categorical_columns:
                build_metadata["categorical_columns"] = categorical_columns
        if skipped_symbols:
            skipped_message = ", ".join(skipped_symbols)
            if max_skipped_symbols is not None and len(skipped_symbols) > int(max_skipped_symbols):
                raise ValueError(
                    f"max_skipped_symbols={int(max_skipped_symbols)} exceeded: {skipped_message}"
                )
            if symbol_skip_threshold is not None:
                threshold = float(symbol_skip_threshold)
                skipped_fraction = float(len(skipped_symbols)) / float(max(1, len(symbols)))
                if skipped_fraction > threshold:
                    raise ValueError(
                        f"symbol_skip_threshold={threshold} exceeded: {skipped_message}"
                    )
            if symbol_skip_mode == "strict":
                raise ValueError(f"Skipped symbols: {skipped_message}")
            if symbol_skip_mode == "warn":
                warnings.warn(f"Skipped symbols: {skipped_message}", UserWarning, stacklevel=2)

        return cls(
            O=O,
            H=H,
            L=L,
            C=C,
            V=V,
            all_dates=all_dates,  # keep as DatetimeIndex; iterates as pd.Timestamp
            symbols=symbols,
            date_to_row=date_to_row,
            symbol_to_col=symbol_to_col,
            dtype=dtype,
            extra_matrices=extra_mats or None,
            build_metadata=build_metadata,
        )

    @staticmethod
    def _estimate_cache_bytes(columns: Iterable[Any], n_dates: int, n_symbols: int, dtype: str,
                              price_round_field: Optional[str] = None) -> int:
        """Bytes of the matrices built for ``columns`` (column names, or a frame's columns)."""
        np_dtype = np.float32 if dtype == "float32" else np.float64
        itemsize = int(np.dtype(np_dtype).itemsize)
        extra_cols = [c for c in columns if c not in {"O", "H", "L", "C", "V"}]
        matrix_count = 5 + len(extra_cols)
        metadata_bytes = sum(8-itemsize for col in extra_cols if (
            str(col).lower() in FLOAT64_METADATA_COLUMNS
            or str(col) == "futures_roll_cost"
            or str(col).casefold() == str(price_round_field or "").strip().casefold()
        ))
        return int(n_dates) * int(n_symbols) * (matrix_count * itemsize + metadata_bytes)

    def arrays(self) -> Dict[str, np.ndarray]:
        """Convenience accessor for OHLCV matrices as a dict."""
        return {"O": self.O, "H": self.H, "L": self.L, "C": self.C, "V": self.V}

    def get_matrix(self, name: str) -> Optional[np.ndarray]:
        """Get a matrix by name from OHLCV or extra matrices."""
        core = self.arrays().get(name)
        if core is not None:
            return core
        if self.extra_matrices is None:
            return None
        return self.extra_matrices.get(name)

    def with_extra(self, extra: Dict[str, np.ndarray]) -> "SharedDataCache":
        """Return a new cache with merged extra matrices.

        All extra arrays must be aligned to (D, N) exactly.
        """
        if not extra:
            return self
        D, N = self.C.shape
        for k, arr in extra.items():
            if arr.shape != (D, N):
                raise ValueError(f"Extra matrix '{k}' shape {arr.shape} does not match cache {(D, N)}")
        merged = dict(self.extra_matrices or {})
        merged.update(extra)
        # Create a shallow copy with updated extra_matrices
        return replace(self, extra_matrices=merged)




def decode_extra_matrix_value(
    matrices: Dict[str, np.ndarray] | None,
    build_metadata: Dict[str, Any] | None,
    name: str,
    row: int | None,
    col: int | None,
) -> Any | None:
    """Decode a cached extra-matrix value back to its logical payload."""
    if not isinstance(matrices, dict) or row is None or col is None:
        return None
    try:
        row_i = int(row)
        col_i = int(col)
    except Exception:
        return None
    if row_i < 0 or col_i < 0:
        return None
    matrix = matrices.get(name)
    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        return None
    if row_i >= matrix.shape[0] or col_i >= matrix.shape[1]:
        return None
    raw_value = matrix[row_i, col_i]
    try:
        numeric_value = float(raw_value)
    except Exception:
        return raw_value
    if not np.isfinite(numeric_value):
        return None

    categorical_columns = (build_metadata or {}).get("categorical_columns")
    if isinstance(categorical_columns, dict):
        column_meta = categorical_columns.get(name)
        if isinstance(column_meta, dict):
            labels = column_meta.get("labels")
            if isinstance(labels, list):
                code = int(round(numeric_value))
                if 1 <= code <= len(labels):
                    return str(labels[code - 1])
    return numeric_value


def decode_cache_extra_value(cache: SharedDataCache, name: str, row: int | None, col: int | None) -> Any | None:
    """Decode an extra column value from a SharedDataCache."""
    return decode_extra_matrix_value(
        getattr(cache, "extra_matrices", None),
        getattr(cache, "build_metadata", None),
        name,
        row,
        col,
    )
