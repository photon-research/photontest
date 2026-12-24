"""Data catalog service for scanning and caching data file metadata."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional
from datetime import datetime
import os
import logging
import threading

from photontest.local_security import resolve_within_roots

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

@dataclass
class DataFileInfo:
    """Metadata about a data file."""
    path: str
    name: str
    format: str  # csv, parquet, etc.
    size_bytes: int
    modified_at: datetime
    # Lazy-loaded fields
    row_count: Optional[int] = None
    columns: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    date_range: Optional[tuple[str, str]] = None
    symbol_count: Optional[int] = None
    # True when symbols and dates come from the first rows only (file too large to scan).
    sampled: bool = False
    
    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)
    
    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "name": self.name,
            "format": self.format,
            "size_mb": round(self.size_mb, 2),
            "modified": self.modified_at.isoformat() if self.modified_at else None,
            "rows": self.row_count,
            "columns": self.columns,
            "symbols": self.symbols,
            "symbol_count": self.symbol_count,
            "date_range": self.date_range,
            "sampled": self.sampled,
        }

class DataCatalog:
    """Scans directories for data files and caches metadata."""
    SUPPORTED_FORMATS = {".csv", ".parquet", ".pq"}
    IGNORED_DIRECTORIES = frozenset({
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
    })
    
    def __init__(self, data_dirs: list[str] | None = None):
        # Default data directories
        if data_dirs is None:
            data_dirs = ["./data", "~/data"]
        self._data_dirs = [Path(d).expanduser().resolve() for d in data_dirs]
        self._cache: dict[str, DataFileInfo] = {}
        self._lock = threading.Lock()
    
    def add_directory(self, path: str):
        """Add a directory to scan for data files."""
        p = Path(path).expanduser().resolve()
        with self._lock:
            if p.exists() and p not in self._data_dirs:
                self._data_dirs.append(p)
                # Ensure next scan picks up the new directory even if cache was warm
                self._cache.clear()
    
    def remove_directory(self, path: str) -> bool:
        """Remove a directory from the scan list. Returns True if removed."""
        p = Path(path).expanduser().resolve()
        with self._lock:
            if p in self._data_dirs:
                self._data_dirs.remove(p)
                # Clear cached files from this directory (path-safe)
                def _keep(k: str) -> bool:
                    try:
                        return not Path(k).resolve().is_relative_to(p)
                    except Exception:
                        return True
                self._cache = {k: v for k, v in self._cache.items() if _keep(k)}
                return True
            return False
    
    def list_directories(self) -> list[str]:
        """List all registered directories."""
        with self._lock:
            return [str(d) for d in self._data_dirs]

    def _resolve_data_path(self, path: str | Path) -> Path:
        return resolve_within_roots(path, self._data_dirs)

    def iter_paths(self) -> Iterator[Path]:
        """Yield supported file paths using the catalog's canonical scan rules."""
        with self._lock:
            data_dirs = list(self._data_dirs)
        for data_dir in data_dirs:
            if not data_dir.exists():
                continue
            for root, dirs, files in os.walk(str(data_dir), topdown=True, followlinks=False):
                dirs[:] = [d for d in dirs if d not in self.IGNORED_DIRECTORIES]
                for filename in files:
                    if Path(filename).suffix.lower() in self.SUPPORTED_FORMATS:
                        yield Path(root) / filename
    
    def scan(self, force: bool = False) -> list[DataFileInfo]:
        """Scan all data directories for supported files."""
        with self._lock:
            if not force and self._cache:
                return list(self._cache.values())
        new_cache: dict[str, DataFileInfo] = {}
        for file_path in self.iter_paths():
            info = self._get_file_info(file_path)
            if info:
                new_cache[str(file_path)] = info
        # Atomic swap to avoid exposing a partially-built cache.
        with self._lock:
            self._cache = new_cache
            return list(self._cache.values())
    
    def get_file_info(self, path: str | Path) -> Optional[DataFileInfo]:
        """Return cached metadata or stat one file without caching browse results."""
        resolved = self._resolve_data_path(path)
        key = str(resolved)
        with self._lock:
            info = self._cache.get(key)
        if info is not None:
            return info
        return self._get_file_info(resolved)

    def _get_file_info(self, path: Path) -> Optional[DataFileInfo]:
        """Get basic file info (quick, no data loading)."""
        try:
            stat = path.stat()
            return DataFileInfo(
                path=str(path),
                name=path.name,
                format=path.suffix.lower().replace(".", ""),
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime),
            )
        except Exception:
            return None
    
    def get_detailed_info(self, path: str) -> DataFileInfo:
        """Load detailed metadata for a file (reads file headers)."""
        import pandas as pd
        path = str(self._resolve_data_path(path))
        with self._lock:
            info = self._cache.get(path)
        if info is None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"File not found: {path}")
            info = self.get_file_info(p)
            if not info:
                raise FileNotFoundError(f"Cannot read: {path}")
            with self._lock:
                self._cache[path] = info
        # If already loaded, return quickly
        if info.row_count is not None:
            return info
        try:
            if info.format == "csv":
                # Read just headers and count rows efficiently
                df = pd.read_csv(path, nrows=5)
                info.columns = list(df.columns)
                # Count rows without loading everything (fast binary newline count)
                total_lines = _count_lines_fast(Path(path))
                info.row_count = max(0, total_lines - 1)
            elif info.format in ("parquet", "pq"):
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(path)
                info.row_count = pf.metadata.num_rows
                info.columns = pf.schema.names
            # Try to detect symbols and date range
            self._detect_data_structure(path, info)
        except Exception as e:
            info.columns = [f"Error: {e}"]
        # Write back best-effort (thread-safe); info is the same object but keep this explicit.
        with self._lock:
            self._cache[path] = info
        return info
    
    # Above this size, symbols and dates come from the first rows and the result says sampled.
    FULL_SCAN_MAX_BYTES = 500 * 1024 * 1024

    def _detect_data_structure(self, path: str, info: DataFileInfo):
        """Symbols and date range from the whole symbol and date columns (or a labelled sample)."""
        import pandas as pd
        names = list(info.columns or [])
        symbol_col = next((c for c in names if str(c).lower() in ("symbol", "ticker")), None)
        date_col = next((c for c in names if "date" in str(c).lower()), None)
        if symbol_col is None and date_col is None:
            return
        usecols = [c for c in (symbol_col, date_col) if c is not None]
        sampled = info.size_bytes > self.FULL_SCAN_MAX_BYTES
        try:
            if info.format == "csv":
                chunks = pd.read_csv(path, usecols=usecols, nrows=1000 if sampled else None,
                                     chunksize=None if sampled else 1_000_000)
                chunks = [chunks] if sampled else chunks
            else:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(path)
                if sampled:
                    chunks = [next(pf.iter_batches(batch_size=1000, columns=usecols))]
                else:
                    chunks = [pf.read(columns=usecols)]
                # A saved (date, symbol) frame: its stored index would hide both columns.
                chunks = [chunk.to_pandas(ignore_metadata=True) for chunk in chunks]
            symbols: dict = {}
            first = last = None
            for df in chunks:
                if symbol_col is not None:
                    symbols.update(dict.fromkeys(df[symbol_col].dropna().astype(str).unique()))
                if date_col is not None:
                    # Dates repeat across symbols: parse each distinct value once.
                    distinct = pd.Series(df[date_col].dropna().unique()).astype(str)
                    dates = pd.to_datetime(distinct, errors="coerce").dropna()
                    if not dates.empty:
                        first = dates.min() if first is None else min(first, dates.min())
                        last = dates.max() if last is None else max(last, dates.max())
            if symbol_col is not None:
                info.symbols = sorted(symbols)[:50]  # Limit for display; symbol_count is the total
                info.symbol_count = len(symbols)
            if first is not None:
                info.date_range = (str(first)[:10], str(last)[:10])
            info.sampled = sampled
        except Exception:
            pass

    def load_data(self, path: str) -> "pd.DataFrame":
        """Load a data file without keeping a second in-memory copy."""
        import pandas as pd
        path = str(self._resolve_data_path(path))
        with self._lock:
            info = self._cache.get(path)
        if info is None:
            info = self._get_file_info(Path(path))
        if not info:
            raise FileNotFoundError(f"File not found: {path}")
        # Load based on format
        if info.format == "csv":
            df = pd.read_csv(path)
        elif info.format in ("parquet", "pq"):
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported format: {info.format}")
        return df
    
    def preview_data(self, path: str, n_rows: int = 10) -> "pd.DataFrame":
        """Get preview of data file (first n rows)."""
        import pandas as pd
        path = str(self._resolve_data_path(path))
        with self._lock:
            info = self._cache.get(path)
        fmt = info.format if info else Path(path).suffix.lower().replace(".", "")
        if fmt == "csv":
            return pd.read_csv(path, nrows=n_rows)
        elif fmt in ("parquet", "pq"):
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(path)
                batch = next(pf.iter_batches(batch_size=n_rows))
                return batch.to_pandas()
            except Exception:
                return pd.read_parquet(path).head(n_rows)
        raise ValueError(f"Unsupported format: {fmt}")


def _count_lines_fast(path: Path) -> int:
    """Count text lines quickly by counting newlines (best-effort)."""
    try:
        with path.open("rb") as f:
            total = 0
            last_chunk = b""
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                total += chunk.count(b"\n")
                last_chunk = chunk
        if not last_chunk:
            return 0
        # If file doesn't end with newline, count the last line.
        if not last_chunk.endswith(b"\n"):
            total += 1
        return int(total)
    except Exception as e:
        logger.warning("Failed to count lines for %s: %s", path, e)
        return 0

# Global singleton
_catalog: Optional[DataCatalog] = None

def get_catalog() -> DataCatalog:
    global _catalog
    if _catalog is None:
        _catalog = DataCatalog()
    return _catalog
