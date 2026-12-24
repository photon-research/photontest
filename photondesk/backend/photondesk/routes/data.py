"""Data catalog API endpoints."""

import importlib.util
import os
import sys
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from photondesk.models import (
    DataFileOut,
    DataPreviewOut,
    DataProviderOut,
    DataSymbolsOut,
)

router = APIRouter(prefix="/api/data", tags=["data"])

_catalog = None

# The local-file provider id (scanned via DataCatalog). Any other provider is a
# remote/computed data source the engine accepts but the catalog cannot
# enumerate as files.
LOCAL_PROVIDER = "local"

# L9: default cap on enumerated symbols (a flexdata universe can be thousands).
DEFAULT_SYMBOL_LIMIT = 500

# L9: flexdata markets we can drill into via its enumeration API
# (`fd.symbols(market=...)` / `fd.crypto_symbols()`). See FLEXDATA_PLAYBOOK.md.
FLEXDATA_MARKETS = ["equities", "futures", "crypto"]


def _module_available(name: str) -> bool:
    """True if a module is importable without importing it (cheap, side-effect free)."""
    # Already imported (or test-injected) — it's available regardless of spec.
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _provider_specs() -> list[DataProviderOut]:
    """The documented default providers (see docs/data/DATA_SOURCES.md).

    Capability flags are computed honestly for this environment:
      - `local` is always browsable (file scan).
      - flexdata/yfinance/binancevision are engine-accepted data sources but the
        catalog cannot enumerate their symbols here, so `browsable=False` and the
        UI offers a "type a symbol/universe" affordance. `available` reflects
        whether the backing library is importable.
    """
    flexdata_avail = _module_available("photondata")
    yfinance_avail = _module_available("yfinance")
    return [
        DataProviderOut(
            id="photontest_public_demo",
            label="Built-in synthetic examples",
            browsable=False,
            available=True,
            data_source_prefix="demo_",
            hint=(
                "Offline redistributable teaching fixtures; synthetic and never "
                "presented as market-performance evidence."
            ),
            symbol_enumerable=False,
        ),
        DataProviderOut(
            id=LOCAL_PROVIDER,
            label="Local Files",
            browsable=True,
            available=True,
            data_source_prefix=None,
            hint="CSV/Parquet files in scanned data directories.",
            # Local files are browsed as files, not enumerated as symbols.
            symbol_enumerable=False,
        ),
        DataProviderOut(
            id="flexdata",
            label="flexdata",
            browsable=False,
            available=flexdata_avail,
            data_source_prefix="flexdata:",
            hint=(
                "Local-first market store. Use a universe (engine_options.flexdata_universe) "
                "or inline symbols (flexdata:AAPL,MSFT)."
                + ("" if flexdata_avail else " PhotonData is not installed here: pip install photondata.")
            ),
            # L9: flexdata exposes fd.symbols()/fd.crypto_symbols(), so when the
            # library is importable here we can list its symbols.
            symbol_enumerable=flexdata_avail,
        ),
        DataProviderOut(
            id="yfinance",
            label="yfinance",
            browsable=False,
            available=yfinance_avail,
            data_source_prefix="yfinance:",
            hint=(
                "Quick demos. Type symbols, e.g. yfinance:SPY,QQQ."
                + ("" if yfinance_avail else " Library not installed in this environment.")
            ),
            # yfinance is a quote downloader with no offline symbol catalog, so
            # its symbols are never enumerable here (type a symbol instead).
            symbol_enumerable=False,
        ),
        DataProviderOut(
            id="binancevision",
            label="Binance Vision",
            browsable=False,
            # No dedicated importable module gate; treated as available plumbing
            # backed by the engine/agent tools and an on-disk cache.
            available=True,
            data_source_prefix="binancevision:",
            hint="Crypto daily cache. Use binancevision:um or binancevision:spot.",
            # No cheap symbol-listing API; use the engine/agent tools instead.
            symbol_enumerable=False,
        ),
    ]


@router.get("/examples")
def list_public_examples() -> list[dict]:
    """Return the canonical installed example catalog used by product clients."""
    from photontest.examples import example_catalog

    return example_catalog()


def _enumerate_flexdata_symbols(market: str | None) -> list[str]:
    """Enumerate flexdata symbols via its documented API (FLEXDATA_PLAYBOOK.md).

    `fd.symbols(market=...)` lists equities/futures; `fd.crypto_symbols()` lists
    crypto perps. Raises if the library is missing or the call fails — the
    caller turns that into an honest empty listing (never a 500).
    """
    import photondata as fd  # noqa: PLC0415 — optional, imported lazily on demand

    if market == "crypto":
        symbols = fd.crypto_symbols()
    elif market in (None, "equities"):
        # Default market is equities; flexdata's `symbols()` defaults to it too.
        symbols = fd.symbols() if market is None else fd.symbols(market="equities")
    else:
        symbols = fd.symbols(market=market)
    # Normalize to a de-duplicated, sorted list of plain strings.
    return sorted({str(s) for s in (symbols or [])})


def _enumerate_symbols(
    provider: str,
    market: str | None,
    query: str | None,
    limit: int,
) -> DataSymbolsOut:
    """Best-effort symbol enumeration for a provider.

    Only providers whose backing library is importable AND exposes an
    enumeration API (flexdata) return symbols. Everything else returns an honest
    empty payload with a `reason`, so the UI can degrade to a type-a-symbol
    affordance instead of erroring.
    """
    if provider == LOCAL_PROVIDER:
        return DataSymbolsOut(
            provider=provider,
            available=False,
            reason="Local files are browsed as files (see the catalog), not enumerated as symbols.",
        )

    if provider == "flexdata":
        if not _module_available("photondata"):
            return DataSymbolsOut(
                provider=provider,
                available=False,
                markets=FLEXDATA_MARKETS,
                reason="PhotonData is not installed in this environment (pip install photondata); "
                "type a symbol or universe instead.",
            )
        try:
            symbols = _enumerate_flexdata_symbols(market)
        except Exception as e:  # noqa: BLE001 — never let enumeration crash the API
            return DataSymbolsOut(
                provider=provider,
                available=False,
                markets=FLEXDATA_MARKETS,
                reason=f"Could not enumerate flexdata symbols: {e}",
            )
        if query:
            q = query.strip().lower()
            symbols = [s for s in symbols if q in s.lower()]
        total = len(symbols)
        truncated = total > limit
        return DataSymbolsOut(
            provider=provider,
            available=True,
            symbols=symbols[:limit],
            markets=FLEXDATA_MARKETS,
            truncated=truncated,
        )

    # Known but non-enumerable providers (yfinance/binancevision): honest empty.
    return DataSymbolsOut(
        provider=provider,
        available=False,
        reason="This provider has no offline symbol listing — type a symbol/universe instead.",
    )


def _get_catalog(force_new: bool = False):
    global _catalog
    if _catalog is None or force_new:
        try:
            from photontest.app_services.services.data_catalog import DataCatalog
        except ImportError as exc:
            # Names the package actually imported above. It used to say
            # "photontest_gui not installed", which survived the move to app_services and
            # would send a user to install the deprecated GUI, which cannot fix this.
            raise RuntimeError(
                "photontest.app_services is not importable — install photontest"
            ) from exc

        dirs_env = os.environ.get("PHOTONDESK_DATA_DIRS", "")
        if dirs_env:
            data_dirs = [d.strip() for d in dirs_env.split(",") if d.strip()]
        else:
            data_dirs = None  # Use DataCatalog defaults
        _catalog = DataCatalog(data_dirs=data_dirs)
    return _catalog


@router.get("/providers", response_model=list[DataProviderOut])
def list_providers():
    """List data source providers the engine accepts, with capability flags.

    Provider enumeration of remote/computed sources (flexdata/yfinance/
    binancevision) is environment-limited: the catalog cannot list their symbols
    here, so they report `browsable=False` and the UI offers a type-a-symbol
    affordance rather than a fabricated listing.
    """
    return _provider_specs()


@router.get("/symbols", response_model=DataSymbolsOut)
def list_symbols(
    provider: str = Query(..., description="Provider id (see /api/data/providers)"),
    market: str | None = Query(
        None,
        description="Optional market to narrow enumeration (flexdata: equities/futures/crypto)",
    ),
    query: str | None = Query(None, description="Optional case-insensitive substring filter"),
    limit: int = Query(
        DEFAULT_SYMBOL_LIMIT,
        ge=1,
        le=5000,
        description="Max symbols to return (caps large universes; truncated flag set when exceeded)",
    ),
):
    """L9: enumerate a provider's symbols when its backing library is installed.

    Only flexdata exposes an offline symbol-enumeration API; when it is
    importable we list its symbols (optionally per-market/filtered). For
    providers without a listing API (or libraries that are not installed) this
    returns an honest empty payload with a `reason` rather than a fabricated
    listing or a 500, so the UI degrades to the type-a-symbol affordance.
    """
    known = {p.id for p in _provider_specs()}
    if provider not in known:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")
    return _enumerate_symbols(provider, market, query, limit)


# B9: the catalog is browsed one directory at a time and searched in pages.
# A large data root (~/data: 166k files) used to be walked and returned whole
# on every call (38 MB, 4 s).
DEFAULT_CATALOG_LIMIT = 200
MAX_CATALOG_LIMIT = 1000
# Recursive searches reuse one path walk for this long (or until refresh=true).
_SCAN_TTL_S = 300.0
_scan_lock = threading.Lock()
_scan_state: dict = {"catalog": None, "at": 0.0, "paths": []}


class DataDirOut(BaseModel):
    path: str
    name: str


class DataCatalogPage(BaseModel):
    # Directory being browsed; None for the list of data roots.
    dir: str | None = None
    # Directory one level up, inside the data roots (None at a root).
    parent: str | None = None
    dirs: list[DataDirOut] = []
    files: list[DataFileOut] = []
    # Number of matching files across all pages.
    total: int = 0
    offset: int = 0
    limit: int = DEFAULT_CATALOG_LIMIT


def _file_out(info) -> DataFileOut:
    d = info.to_dict()
    dr = d.get("date_range")
    return DataFileOut(
        path=d["path"],
        name=d["name"],
        format=d["format"],
        size_mb=d.get("size_mb", 0),
        modified=d.get("modified"),
        rows=d.get("rows"),
        columns=d.get("columns", []),
        symbols=d.get("symbols", []),
        date_range=list(dr) if dr else None,
    )


def _sort_infos(infos: list, sort: str) -> list:
    if sort == "size":
        return sorted(infos, key=lambda i: i.size_bytes, reverse=True)
    if sort == "rows":
        return sorted(infos, key=lambda i: i.row_count or 0, reverse=True)
    if sort == "modified":
        return sorted(infos, key=lambda i: i.modified_at, reverse=True)
    return sorted(infos, key=lambda i: (i.name.lower(), i.path))


def _scanned_paths(catalog, roots: list[Path], refresh: bool) -> list[tuple[str, str]]:
    """(path, lower-cased path relative to its root) for every data file, by name.

    DataCatalog owns traversal and filtering. Collecting paths leaves file stats
    lazy so one paged search doesn't stat every item in a large data root.
    """
    with _scan_lock:
        stale = time.monotonic() - _scan_state["at"] > _SCAN_TTL_S
        if refresh or stale or _scan_state["catalog"] is not catalog:
            paths: list[tuple[str, str]] = []
            for path in catalog.iter_paths():
                root = next((r for r in roots if path.is_relative_to(r)), None)
                if root is not None:
                    paths.append((str(path), str(path.relative_to(root)).lower()))
            paths.sort(key=lambda p: (os.path.basename(p[1]), p[0]))
            _scan_state.update(catalog=catalog, at=time.monotonic(), paths=paths)
        return _scan_state["paths"]


def _page_infos(catalog, paths: list, sort: str, offset: int, limit: int) -> list:
    """Stat only the requested page when sorting by name (paths are pre-sorted)."""
    if sort == "name":
        infos = [catalog.get_file_info(p) for p in paths[offset:offset + limit]]
        return [i for i in infos if i]
    infos = [i for i in (catalog.get_file_info(p) for p in paths) if i]
    return _sort_infos(infos, sort)[offset:offset + limit]


def _list_directory(catalog, base: Path) -> tuple[list[DataDirOut], list[str]]:
    """One level of `base`: sub-directories and data-file paths sorted by name (no stat)."""
    dirs: list[DataDirOut] = []
    files: list[tuple[str, str]] = []
    with os.scandir(base) as it:
        for entry in it:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in catalog.IGNORED_DIRECTORIES:
                        dirs.append(DataDirOut(path=entry.path, name=entry.name))
                elif (
                    os.path.splitext(entry.name)[1].lower() in catalog.SUPPORTED_FORMATS
                    and entry.is_file()
                ):
                    files.append((entry.name.lower(), entry.path))
            except OSError:
                continue
    dirs.sort(key=lambda d: d.name.lower())
    files.sort()
    return dirs, [path for _, path in files]


@router.get("/catalog", response_model=DataCatalogPage)
def list_datasets(
    provider: str = Query(LOCAL_PROVIDER, description="Provider id (see /api/data/providers)"),
    dir_: str | None = Query(
        None,
        alias="dir",
        description="Directory to browse (inside a data root); omitted = data roots"
    ),
    query: str | None = Query(
        None, description="Case-insensitive substring; searches recursively under `dir`"
    ),
    recursive: bool = Query(
        False, description="List files recursively under `dir` (implied by `query`)"
    ),
    sort: Literal["name", "size", "rows", "modified"] = Query("name"),
    offset: int = Query(0, ge=0),
    limit: int = Query(DEFAULT_CATALOG_LIMIT, ge=1, le=MAX_CATALOG_LIMIT),
    refresh: bool = Query(
        False,
        description="Force a fresh disk rescan for recursive listings (browsing is always fresh)",
    ),
):
    """Browse or search local data files, one page at a time.

    Browsing (no `query`, `recursive=false`) lists one directory level with
    `os.scandir`, so it is fast at any data-root size. Searching or a recursive
    listing filters a full scan that is cached for a few minutes.
    """
    page = DataCatalogPage(offset=offset, limit=limit)
    # Only the local-file provider can be enumerated as files. Non-local
    # providers are valid engine data sources but not browsable here: return an
    # informative empty listing (never crash) so the UI can degrade gracefully.
    if provider != LOCAL_PROVIDER:
        known = {p.id for p in _provider_specs()}
        if provider not in known:
            raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")
        return page

    catalog = _get_catalog()
    roots = [Path(d) for d in catalog.list_directories() if Path(d).is_dir()]
    base: Path | None = None
    if dir_:
        base = Path(dir_).resolve()
        if not any(base.is_relative_to(r) for r in roots):
            raise HTTPException(
                status_code=403,
                detail="Access denied: directory is outside the catalog's data directories",
            )
        if not base.is_dir():
            raise HTTPException(status_code=404, detail="Directory not found")
    elif len(roots) == 1:
        base = roots[0]

    q = (query or "").strip().lower()
    if q or recursive:
        prefix = None if base is None else str(base) + os.sep
        # The query matches the path below the data root (folders + file name).
        matched = [
            p for p, rel in _scanned_paths(catalog, roots, refresh)
            if (prefix is None or p.startswith(prefix)) and q in rel
        ]
        page.dir = None if base is None else str(base)
        page.total = len(matched)
        page.files = [_file_out(i) for i in _page_infos(catalog, matched, sort, offset, limit)]
        return page

    if base is None:
        page.dirs = [DataDirOut(path=str(r), name=str(r)) for r in roots]
        return page

    try:
        page.dirs, paths = _list_directory(catalog, base)
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Cannot list directory: {e}")
    page.dir = str(base)
    if base not in roots and any(base.parent.is_relative_to(r) for r in roots):
        page.parent = str(base.parent)
    page.total = len(paths)
    page.files = [_file_out(i) for i in _page_infos(catalog, paths, sort, offset, limit)]
    return page


def _data_file(path: str) -> Path:
    """The data file at ``path``, only inside the catalog's data folders. Outside them the answer (403) does not say whether
    the file exists."""
    p, resolved = Path(path), Path(path).resolve()
    if not any(resolved.is_relative_to(Path(d).resolve()) for d in _get_catalog().list_directories()):
        raise HTTPException(status_code=403, detail="Access denied: path is outside the catalog's allowed data directories")
    if not p.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return p


@router.get("/preview", response_model=DataPreviewOut)
def preview_dataset(
    path: str = Query(..., description="Path to the dataset file"),
    rows: int = Query(10, ge=1, le=1000, description="Number of rows to preview"),
):
    _data_file(path)
    catalog = _get_catalog()
    try:
        df = catalog.preview_data(path, n_rows=rows)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    records = df.head(rows).to_dict(orient="records")
    # Convert values to strings for JSON safety
    safe_records = []
    for rec in records:
        safe_records.append({k: str(v) if v is not None else None for k, v in rec.items()})

    info = catalog.get_detailed_info(path) if hasattr(catalog, "get_detailed_info") else None
    row_count = info.row_count if info else None

    return DataPreviewOut(
        path=path,
        columns=list(df.columns),
        rows=safe_records,
        row_count=row_count,
    )


class YahooRequest(BaseModel):
    symbols: list[str]


class YahooPrices(BaseModel):
    symbols: list[str]
    # First and last day of the saved bars, over all symbols.
    start: str
    end: str
    folder: str
    # The last day of each symbol that lacks the last finished one.
    behind: dict[str, str]


@router.post("/yahoo", response_model=YahooPrices)
def get_yahoo_prices(body: YahooRequest):
    """Download free daily prices, or bring the saved ones up to date (``photontest.data.load_saved_yahoo``)."""
    from photontest.data import load_saved_yahoo, stale_yahoo, yahoo_folder

    symbols = list(dict.fromkeys(s.strip().upper() for s in body.symbols if s.strip()))
    if not symbols:
        raise HTTPException(status_code=422, detail="Type one or more symbols, for example SPY, QQQ")
    try:
        prices = load_saved_yahoo(symbols)
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    dates = prices.index.get_level_values("date")
    return YahooPrices(symbols=symbols, start=str(dates.min().date()), end=str(dates.max().date()),
                       folder=str(yahoo_folder()), behind=stale_yahoo(prices))


# The check reads the whole file, as a run would; the terminal is the place for a file that may not fit in memory.
MAX_CHECK_BYTES = 500_000_000


class QualityRequest(BaseModel):
    path: str
    calendar: str | None = None


@router.post("/quality")
def check_data_quality(body: QualityRequest):
    """What looks wrong in a data file's prices (``photontest.data_check``)."""
    p = _data_file(body.path)
    if p.stat().st_size > MAX_CHECK_BYTES:
        raise HTTPException(status_code=413, detail="This file is too large to check here. In a terminal: photontest data check FILE")
    from photontest import data_check

    try:
        return data_check(str(p), calendar=body.calendar)
    except Exception as exc:  # a file that holds no prices, or an unknown calendar
        raise HTTPException(status_code=400, detail=str(exc)) from exc
