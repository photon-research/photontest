"""Data scan and quality endpoints."""
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from photondesk.routes.data import _get_catalog

router = APIRouter(prefix="/api/data", tags=["data_quality"])

# Bound work and response size for pathologically wide files.
MAX_COLUMNS = 1_000


class QualityRequest(BaseModel):
    path: str
    # Bound the row cap so a crafted request can't ask the server to read an
    # unbounded number of rows into memory.
    max_rows: int = Field(default=100_000, ge=1, le=1_000_000)


def _read_parquet_capped(p: Path, max_rows: int):
    """Read at most ``max_rows`` rows of a parquet file without loading it whole.

    Reads row-groups in order and stops once the cap is reached, so a huge
    parquet never gets fully materialized. Falls back to a capped full read if
    pyarrow is unavailable (documented memory caveat).
    """
    import pandas as pd

    try:
        import pyarrow.parquet as pq
    except ImportError:
        # Caveat: without pyarrow we must read the whole file then head() — this
        # can use significant memory for very large parquet inputs.
        return pd.read_parquet(p).head(max_rows)

    pf = pq.ParquetFile(p)
    tables = []
    rows = 0
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i)
        tables.append(table)
        rows += table.num_rows
        if rows >= max_rows:
            break
    if not tables:
        return pf.read().to_pandas().head(max_rows)
    import pyarrow as pa

    return pa.concat_tables(tables).to_pandas().head(max_rows)


# OHLC column-name candidates (both common conventions; mirrors bars_service).
_OHLC_COLS: dict[str, tuple[str, ...]] = {
    "open": ("O", "open", "Open"),
    "high": ("H", "high", "High"),
    "low": ("L", "low", "Low"),
    "close": ("C", "close", "Close"),
}


def _pick_col(columns, candidates: tuple[str, ...]):
    """Return the first matching column from ``candidates`` present in ``columns``."""
    cols = {str(c): c for c in columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    return None


def _check_ohlc_sanity(df) -> dict:
    """Validate OHLC relationships row-wise.

    Detects O/H/L/C columns (either naming convention) and counts rows that
    violate the candle invariants: high must be the bar max, low the bar min,
    high >= low, and no negative prices. Returns ``detected=False`` (with zero
    counts) when the file isn't OHLC so callers can branch cleanly.
    """
    o = _pick_col(df.columns, _OHLC_COLS["open"])
    h = _pick_col(df.columns, _OHLC_COLS["high"])
    low_col = _pick_col(df.columns, _OHLC_COLS["low"])
    c = _pick_col(df.columns, _OHLC_COLS["close"])

    empty = {
        "detected": False,
        "high_lt_low": 0,
        "high_not_max": 0,
        "low_not_min": 0,
        "negative_prices": 0,
        "total_violations": 0,
    }
    if not (o and h and low_col and c):
        return empty

    import pandas as pd

    cols = {"open": o, "high": h, "low": low_col, "close": c}
    numeric = {}
    for key, src in cols.items():
        numeric[key] = pd.to_numeric(df[src], errors="coerce")

    # Only rows where all four prices are present can be sanity-checked.
    valid = pd.concat(numeric.values(), axis=1).notna().all(axis=1)
    if not valid.any():
        return empty

    op = numeric["open"][valid]
    hi = numeric["high"][valid]
    lo = numeric["low"][valid]
    cl = numeric["close"][valid]

    high_lt_low = int((hi < lo).sum())
    # High should be >= open, close, and low; low should be <= open, close, high.
    high_not_max = int(((hi < op) | (hi < cl)).sum())
    low_not_min = int(((lo > op) | (lo > cl)).sum())
    negative_prices = int(((op < 0) | (hi < 0) | (lo < 0) | (cl < 0)).sum())
    total = high_lt_low + high_not_max + low_not_min + negative_prices

    return {
        "detected": True,
        "high_lt_low": high_lt_low,
        "high_not_max": high_not_max,
        "low_not_min": low_not_min,
        "negative_prices": negative_prices,
        "total_violations": total,
    }


def _compute_date_gaps(dates) -> tuple[int, bool]:
    """Count gaps in a sorted datetime series, intraday-aware.

    Returns ``(gap_count, is_intraday)``. Intraday data (multiple timestamps per
    calendar day) is detected via a sub-day median spacing; gaps are then counted
    where the spacing between consecutive bars exceeds a few times the median
    cadence (interior holes). Daily/coarser data keeps the original calendar-day
    heuristic: a gap is any spacing greater than 3 days (covers weekends).
    """
    import pandas as pd

    n = len(dates)
    if n < 2:
        return 0, False

    deltas = dates.diff().dropna()
    if len(deltas) == 0:
        return 0, False

    median = deltas.median()
    one_day = pd.Timedelta(days=1)

    is_intraday = median < one_day and median > pd.Timedelta(0)
    if is_intraday:
        # Tolerate the overnight/weekend session boundary (no bars outside
        # market hours): only count interior holes that are much larger than the
        # bar cadence AND smaller than a full day, so day-to-day rollovers don't
        # count as gaps.
        threshold = median * 3
        gaps = int(((deltas > threshold) & (deltas < one_day)).sum())
        return gaps, True

    # Daily/weekly/coarser: original calendar-day heuristic on unique dates.
    unique_dates = sorted(set(dates.dt.date))
    gaps = 0
    for i in range(1, len(unique_dates)):
        if (unique_dates[i] - unique_dates[i - 1]).days > 3:
            gaps += 1
    return gaps, False


@router.post("/quality")
def check_data_quality(body: QualityRequest):
    """Analyze a data file for quality issues."""
    p = Path(body.path)

    # Security: constrain analysis to the catalog's allowed data directories to
    # prevent arbitrary-file-read / path-traversal via crafted `path` values
    # (mirrors /api/data/preview, routes/data.py). The allowlist (403) check
    # runs BEFORE the existence (404) check so an out-of-tree path can't be used
    # as a file-existence oracle.
    catalog = _get_catalog()
    resolved = p.resolve()
    allowed_dirs = (
        catalog.list_directories()
        if hasattr(catalog, "list_directories")
        else [str(d) for d in getattr(catalog, "_data_dirs", [])]
    )
    if not any(resolved.is_relative_to(Path(d).resolve()) for d in allowed_dirs):
        raise HTTPException(
            status_code=403,
            detail="Access denied: path is outside the catalog's allowed data directories",
        )

    if not p.exists():
        raise HTTPException(status_code=404, detail="File not found")

    try:
        import pandas as pd
    except ImportError:
        raise HTTPException(status_code=500, detail="pandas is required for data quality analysis")

    try:
        if p.suffix == ".parquet":
            # parquet has no `nrows`; read row-groups until the cap is hit so a
            # huge file is never fully loaded into memory.
            df = _read_parquet_capped(p, body.max_rows)
        else:
            df = pd.read_csv(p, nrows=body.max_rows)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}")

    # Column cap: bound work and response size for pathologically wide files.
    if len(df.columns) > MAX_COLUMNS:
        df = df.iloc[:, :MAX_COLUMNS]

    row_count = len(df)
    column_count = len(df.columns)
    columns = list(df.columns)

    # Missing values per column (NaN or empty string)
    missing_values = {}
    for col in df.columns:
        n_nan = int(df[col].isna().sum())
        n_empty = int((df[col].astype(str).str.strip() == "").sum()) if df[col].dtype == object else 0
        total = n_nan + n_empty
        if total > 0:
            missing_values[col] = total

    duplicate_rows = int(df.duplicated().sum())

    # Detect symbol column
    symbols = []
    for col_name in ["Symbol", "symbol", "ticker", "Ticker", "sym"]:
        if col_name in df.columns:
            symbols = sorted(df[col_name].dropna().unique().tolist())
            break

    # Detect date column. Intraday-aware: when bars repeat within a calendar day
    # we must not collapse to dates (which hides intraday holes) nor use the
    # daily >3-day heuristic (which is meaningless for minute/hour bars).
    date_range = None
    date_gaps = 0
    is_intraday = False
    for col_name in ["Date", "date", "datetime", "Datetime", "timestamp", "Timestamp"]:
        if col_name in df.columns:
            try:
                dates = pd.to_datetime(df[col_name], errors="coerce").dropna().sort_values()
                if len(dates) > 0:
                    date_range = [str(dates.min().date()), str(dates.max().date())]
                date_gaps, is_intraday = _compute_date_gaps(dates)
            except Exception:
                pass
            break

    # Numeric column stats
    numeric_stats = {}
    for col in df.select_dtypes(include=["number"]).columns:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        numeric_stats[col] = {
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "mean": round(float(series.mean()), 4),
            "zeros": int((series == 0).sum()),
            "negative": int((series < 0).sum()),
        }

    ohlc_sanity = _check_ohlc_sanity(df)

    return {
        "path": str(p),
        "row_count": row_count,
        "column_count": column_count,
        "columns": columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "symbols": symbols,
        "date_range": date_range,
        "date_gaps": date_gaps,
        "is_intraday": is_intraday,
        "ohlc_sanity": ohlc_sanity,
        "numeric_stats": numeric_stats,
    }
