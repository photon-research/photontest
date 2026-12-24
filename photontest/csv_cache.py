"""Transparent on-disk Arrow IPC cache for large OHLCV CSV loads.

Large raw CSV files (100 MB - 1 GB+) spend most of their load time parsing text,
normalizing dates, and sorting millions of rows into a ``(date, symbol)`` MultiIndex.
This cache stores the finalized sorted MultiIndex codes, levels, columns, and
metadata in LZ4-compressed Arrow IPC (Feather v2) files keyed by file identity
(resolved path, size, mtime_ns, inode), every loader setting, and the code
that builds the frame (the loader modules' source and the pandas, NumPy and
PyArrow versions, read at import) and the year (two-digit years), so an
upgrade or a loader fix never reads an older entry.

Design invariants:
- Files smaller than ``MIN_BYTES`` (32 MiB) bypass the cache so unit tests and small
  fixtures never write to disk.
- A read returns writable arrays of its own, never read-only views of Arrow memory.
- All writes are atomic (temp file + ``os.replace``); ``<key>.meta.json`` is
  written last as the commit marker, making concurrent readers/writers race-free.
  Leftovers of a write that never finished are deleted by a later write's pruning.
- Any read, schema, or I/O error silently falls back to the regular CSV loader.
- Controlled via environment variables:
  - ``PHOTONTEST_CSV_CACHE``: set to ``0``/``false``/``off`` to disable.
  - ``PHOTONTEST_CSV_CACHE_DIR``: override cache directory.
  - ``PHOTONTEST_CSV_CACHE_MAX_BYTES``: total cache size budget (default 4 GiB).
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
MIN_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_BYTES = 4 * 1024 * 1024 * 1024
_RESERVED_COLS = frozenset({"__date_code", "__symbol_code"})
# The modules whose code decides a cached frame: this cache, the CSV loader and what it calls to parse dates.
# SymInfo prices and the frame's attributes are applied after every load, so their code is not part of an entry.
_LOADER_MODULES = ("photontest.csv_cache", "photontest.realtest_execution", "photontest.rts_import")
# Every file this cache writes: <key>.feather, <key>.meta.feather, <key>.meta.json and their temp files.
_CACHE_FILE = re.compile(r"[0-9a-f]{64}(\.feather|\.meta\.feather|\.meta\.json|[._].*\.tmp)")
# A key without its commit marker, or a temp file, this old is a write that never finished (not one in progress).
_ABANDONED_AFTER_S = 3600.0


def enabled() -> bool:
    """False when ``PHOTONTEST_CSV_CACHE`` turns the cache off."""
    raw = os.environ.get("PHOTONTEST_CSV_CACHE", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _max_bytes() -> int:
    raw = os.environ.get("PHOTONTEST_CSV_CACHE_MAX_BYTES")
    if raw is not None and raw.strip():
        try:
            return max(0, int(raw.strip()))
        except ValueError:
            pass
    return DEFAULT_MAX_BYTES


def cache_dir() -> Path:
    """The cache folder (``PHOTONTEST_CSV_CACHE_DIR``, else the user cache folder)."""
    env_dir = os.environ.get("PHOTONTEST_CSV_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    try:
        import platformdirs
        return Path(platformdirs.user_cache_dir(appname="photontest", appauthor=False)) / "csv_cache"
    except ImportError:
        pass
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "photontest" / "csv_cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "photontest" / "csv_cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "photontest" / "csv_cache"


def _file_identity(path: Path) -> list[Any] | None:
    try:
        resolved = path.resolve()
        st = resolved.stat()
        if not resolved.is_file():
            return None
        return [str(resolved), int(st.st_size), int(st.st_mtime_ns), int(st.st_ino)]
    except OSError:
        return None


def _read_code_fingerprint() -> dict[str, Any] | None:
    """The loader modules' source digest, the library versions and the year, or None when one cannot be read.

    Read once, at import, so a running process never writes its older code's frames under a newer code's key. The year
    is there because pandas reads a two-digit year relative to the year its date parser was imported in.
    """
    try:
        digest = hashlib.sha256()
        for name in _LOADER_MODULES:
            spec = importlib.util.find_spec(name)
            digest.update(name.encode())
            digest.update(Path(spec.origin).read_bytes())
        pyarrow_version = importlib.metadata.version("pyarrow")
    except (ImportError, AttributeError, TypeError, OSError):
        return None
    return {"loader": digest.hexdigest(), "pandas": pd.__version__, "numpy": np.__version__,
            "pyarrow": pyarrow_version, "year": time.localtime().tm_year}


_CODE_FINGERPRINT = _read_code_fingerprint()


def make_cache_key(path: Path, options: Any) -> str | None:
    """A cache key hex digest if ``path`` is eligible for disk caching, else None.

    ``options`` holds every setting the frame depends on; it is serialized as sorted JSON (other values by ``str``).
    """
    if not enabled():
        return None
    ident = _file_identity(path)
    if ident is None or ident[1] < MIN_BYTES:
        return None
    if _CODE_FINGERPRINT is None:
        return None
    payload = {"v": SCHEMA_VERSION, "code": _CODE_FINGERPRINT, "file": ident, "options": options}
    try:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    except (TypeError, ValueError):  # a setting JSON cannot hold, such as a mapping with tuple keys
        return None
    return hashlib.sha256(encoded).hexdigest()


def _paths(key: str) -> tuple[Path, Path, Path]:
    root = cache_dir()
    return root / f"{key}.feather", root / f"{key}.meta.feather", root / f"{key}.meta.json"


def _touch_quiet(paths: tuple[Path, ...]) -> None:
    for p in paths:
        try:
            os.utime(p, None)
        except OSError:
            pass


def _reconstruct_dates(dates_i64: np.ndarray, unit: str, tz: str | None) -> pd.DatetimeIndex:
    arr = pd.array(dates_i64, dtype=f"datetime64[{unit}]")
    idx = pd.DatetimeIndex(arr)
    if tz:
        idx = idx.tz_localize("UTC").tz_convert(tz)
    return idx


def _column_to_numpy(col: Any) -> np.ndarray:
    """A writable array of an Arrow column (a single chunk converts to a read-only view of Arrow memory)."""
    arr = col.to_numpy()
    return arr if arr.flags.writeable else arr.copy()


def read_cached_frame(
    key: str,
    *,
    projection: bool = False,
    window_dates_only: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Read a cached OHLCV frame (or its compact window dates) if present and valid.

    Returns ``(frame, meta)`` on hit, or ``None`` on miss or any error.
    """
    data_path, idx_path, meta_path = _paths(key)
    if not meta_path.is_file():
        return None
    try:
        import pyarrow as pa
        import pyarrow.feather as pf
    except ImportError:
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("v") != SCHEMA_VERSION:
            return None
        if not idx_path.is_file():
            return None
        idx_table = pf.read_table(idx_path, memory_map=True)
        dates_i64 = _column_to_numpy(idx_table.column("dates"))
        del idx_table
        index_names = meta.get("index_names", ["date", "symbol"])
        dates = _reconstruct_dates(dates_i64, meta["date_unit"], meta.get("date_tz"))
        dates.name = index_names[0] if index_names else "date"

        # Only an intraday file's test-window projection is its distinct dates; a daily one keeps (date, symbol)
        if window_dates_only and projection and meta.get("has_time"):
            _touch_quiet((meta_path, idx_path, data_path))
            return pd.DataFrame(index=dates), meta

        if not data_path.is_file():
            return None
        # A projection reads only Date, Time and Symbol, so it has no columns
        wanted_cols = [] if projection else list(meta["columns"])
        read_cols = ["__date_code", "__symbol_code", *wanted_cols]
        table = pf.read_table(data_path, columns=read_cols, memory_map=True)
        date_codes = _column_to_numpy(table.column("__date_code"))
        table = table.drop(["__date_code"])
        symbol_codes = _column_to_numpy(table.column("__symbol_code"))
        table = table.drop(["__symbol_code"])
        sym_dtype = meta.get("symbol_dtype", "object")
        symbols = pd.Index(meta["symbols"], dtype=sym_dtype)
        index = pd.MultiIndex(
            levels=[dates, symbols],
            codes=[date_codes, symbol_codes],
            names=index_names,
            verify_integrity=False,
        )
        col_arrays: dict[str, Any] = {}
        dtypes = meta.get("dtypes", {})
        for col in wanted_cols:
            arr = _column_to_numpy(table.column(col))
            table = table.drop([col])
            target_dtype = dtypes.get(col)
            if target_dtype and str(arr.dtype) != target_dtype:
                try:
                    arr = arr.astype(target_dtype, copy=False)
                except (TypeError, ValueError):
                    pass
            col_arrays[col] = arr
        del table
        pa.default_memory_pool().release_unused()
        frame = pd.DataFrame(col_arrays, index=index, copy=False)
        _touch_quiet((meta_path, idx_path, data_path))
        return frame, meta
    except Exception:
        return None


_MAX_CHUNK_ROWS = 2_000_000


def _atomic_write_feather(path: Path, table: Any, *, compression: str = "lz4") -> None:
    import pyarrow.feather as pf

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=path.parent)
    os.close(fd)
    chunksize = max(1, min(len(table), _MAX_CHUNK_ROWS))
    try:
        pf.write_feather(table, tmp_name, compression=compression, chunksize=chunksize)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _prune_cache(root: Path, keep_key: str) -> None:
    """Delete abandoned writes, then the least recently used entries until the cache fits its budget."""
    budget = _max_bytes()
    now = time.time()
    try:
        entries: dict[str, list[tuple[Path, os.stat_result]]] = {}
        for path in root.iterdir():
            if not _CACHE_FILE.fullmatch(path.name):
                continue  # never touch a file this cache did not write
            try:
                entries.setdefault(path.name[:64], []).append((path, path.stat()))
            except OSError:
                pass
        kept: list[tuple[float, str, int, list[Path]]] = []
        for key, files in entries.items():
            committed = any(path.name == f"{key}.meta.json" for path, _ in files)
            live = []
            for path, st in files:
                abandoned = now - st.st_mtime > _ABANDONED_AFTER_S and (
                    path.name.endswith(".tmp") or not committed)
                if abandoned and key != keep_key:
                    _unlink_quiet(path)
                else:
                    live.append((path, st))
            if live:
                kept.append((max(st.st_mtime for _, st in live), key, sum(st.st_size for _, st in live),
                             [path for path, _ in live]))
        total = sum(size for _, _, size, _ in kept)
        if budget <= 0 or total <= budget:
            return
        for _, key, size, paths in sorted(kept):  # oldest first
            if total <= budget:
                break
            if key == keep_key:
                continue
            for path in paths:
                _unlink_quiet(path)
            total -= size
    except OSError:
        pass


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def write_cached_frame(
    key: str,
    frame: pd.DataFrame,
    *,
    has_time: bool,
    notes: Any = (),
) -> bool:
    """Atomically persist a finalized ``(date, symbol)`` MultiIndex DataFrame to cache."""
    if not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 2:
        return False
    if any(str(c) in _RESERVED_COLS for c in frame.columns):
        return False
    date_level = frame.index.levels[0]
    sym_level = frame.index.levels[1]
    if not isinstance(date_level, pd.DatetimeIndex) or sym_level.hasnans:
        return False
    try:
        import pyarrow as pa
    except ImportError:
        return False
    data_path, idx_path, meta_path = _paths(key)
    try:
        date_codes = np.asarray(frame.index.codes[0], dtype=np.int32)
        sym_codes = np.asarray(frame.index.codes[1], dtype=np.int32)
        arrays: dict[str, Any] = {
            "__date_code": pa.array(date_codes, type=pa.int32()),
            "__symbol_code": pa.array(sym_codes, type=pa.int32()),
        }
        columns = [str(c) for c in frame.columns]
        dtypes: dict[str, str] = {}
        for col in columns:
            series = frame[col]
            dtypes[col] = str(series.dtype)
            arrays[col] = pa.array(series.to_numpy(copy=False))
        data_table = pa.table(arrays)
        idx_table = pa.table({"dates": pa.array(np.asarray(date_level.asi8, dtype=np.int64), type=pa.int64())})
        meta = {
            "v": SCHEMA_VERSION,
            "columns": columns,
            "dtypes": dtypes,
            "index_names": [None if n is None else str(n) for n in frame.index.names],
            "date_unit": str(date_level.unit),
            "date_tz": str(date_level.tz) if date_level.tz is not None else None,
            "symbol_dtype": str(sym_level.dtype),
            "symbols": [str(s) for s in sym_level.tolist()],
            "has_time": bool(has_time),
            **({"notes": list(notes)} if notes else {}),
        }
        _atomic_write_feather(data_path, data_table, compression="lz4")
        del data_table, arrays
        _atomic_write_feather(idx_path, idx_table, compression="lz4")
        del idx_table
        _atomic_write_json(meta_path, meta)
        _prune_cache(meta_path.parent, keep_key=key)
        return True
    except Exception:
        return False
    finally:
        pa.default_memory_pool().release_unused()
