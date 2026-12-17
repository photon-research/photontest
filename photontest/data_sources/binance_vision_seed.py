"""Bootstrap Binance Vision cache from an explicitly supplied or source-local seed.

Exchange-derived seed data is intentionally not distributed in PhotonTest artifacts.
Authorized source checkouts may keep a local seed under ``data/``; installed users
provide one explicitly or sync through the Binance Vision connector.

Seed source in this repo:
  data/binance_futures_daily_cmc.csv

This module is intentionally conservative:
- Only initializes when cache is empty (manifest has no symbols), unless force=True.
- Uses the same cache layout as BinanceVisionProvider.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from photontest.utils.atomic_io import atomic_write_json, atomic_write_parquet, load_json_safe
from photontest.utils.lockfile import file_lock
from photontest.utils.paths import get_cache_dir


def _cache_root(market: str, interval: str = "1d") -> Path:
    return get_cache_dir(f"binance_vision/{market}/{interval}")


def _manifest_path(market: str, interval: str = "1d") -> Path:
    return _cache_root(market, interval) / "manifest.json"


def _symbol_path(market: str, symbol: str, interval: str = "1d") -> Path:
    return _cache_root(market, interval) / "symbols" / f"{symbol}.parquet"


def _normalize_quote_volume_alias(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the accepted quote-volume spellings at the input boundary."""
    for alias in ("QV", "qv", "quote_volume"):
        if alias in df.columns:
            if alias != "QV":
                df = df.rename(columns={alias: "QV"})
            break
    return df


def _find_default_seed_csv() -> Optional[Path]:
    # 1) env override
    import os
    raw = os.environ.get("PHOTONTEST_BV_SEED_CSV")
    if raw:
        p = Path(raw).expanduser()
        if p.exists():
            return p.resolve()
    # 2) repo root (common when running from source)
    candidates = [
        Path.cwd() / "data" / "binance_futures_daily_cmc.csv",
        Path(__file__).resolve().parents[2] / "data" / "binance_futures_daily_cmc.csv",
        Path(__file__).resolve().parents[1] / "data" / "binance_futures_daily_cmc.csv",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def default_seed_available() -> bool:
    """Return True if the repo-installed default seed CSV is discoverable."""
    return (_find_default_seed_parquet() is not None) or (_find_default_seed_csv() is not None)


def _find_default_seed_parquet() -> Optional[Path]:
    # Prefer parquet if present (smaller/faster than CSV)
    import os
    raw = os.environ.get("PHOTONTEST_BV_SEED_PARQUET")
    if raw:
        p = Path(raw).expanduser()
        if p.exists():
            return p.resolve()
    candidates = [
        Path.cwd() / "data" / "binancevision_um_top200_5y.parquet",
        Path(__file__).resolve().parents[2] / "data" / "binancevision_um_top200_5y.parquet",
        Path(__file__).resolve().parents[1] / "data" / "binancevision_um_top200_5y.parquet",
        Path(__file__).resolve().parents[1] / "assets" / "binancevision_um_top200_5y.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def _load_seed_parquet(seed_parquet: Path) -> pd.DataFrame:
    df = pd.read_parquet(seed_parquet)
    if not isinstance(df.index, pd.MultiIndex) or set(df.index.names) < {"date", "symbol"}:
        raise ValueError("Seed parquet must have MultiIndex(date, symbol)")
    out = df.reset_index()
    out = _normalize_quote_volume_alias(out)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out["symbol"] = out["symbol"].astype(str)
    # Ensure required columns
    for col in ["O", "H", "L", "C"]:
        if col not in out.columns:
            raise ValueError(f"Seed parquet missing column {col}")
    if "V" not in out.columns:
        out["V"] = 0.0
    if "QV" not in out.columns:
        out["QV"] = out["C"].astype(float) * out["V"].astype(float)
    out = out.sort_values(["symbol", "date"])
    return out


def _load_seed_df(seed_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(seed_csv)
    if not {"date", "symbol", "open", "high", "low", "close"}.issubset(df.columns):
        raise ValueError("Seed CSV must contain date,symbol,open,high,low,close[,volume,...]")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["symbol"] = df["symbol"].astype(str)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    # Standardize OHLCV and keep extra fields
    df = df.rename(columns={"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V"})
    df = _normalize_quote_volume_alias(df)
    # Provide QV if missing: rough estimate C*V
    if "QV" not in df.columns:
        df["QV"] = df["C"].astype(float) * df["V"].astype(float)
    df = df.sort_values(["symbol", "date"])
    return df


def ensure_seed_cache_initialized(
    *,
    market: str = "um",
    interval: str = "1d",
    seed_csv_path: Optional[str | Path] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Initialize Binance Vision cache from a local seed CSV.

    Returns a report dict:
      - initialized: bool (whether we wrote anything)
      - symbols: int (symbols present after operation)
      - rows: int (rows loaded from seed)
      - seed_path: str|None
    """
    if market not in ("um", "spot"):
        raise ValueError("market must be 'um' or 'spot'")
    if interval != "1d":
        raise ValueError("Only 1d interval is supported in v1")

    seed_parquet = None
    seed_csv = None
    if seed_csv_path:
        seed_csv = Path(seed_csv_path).expanduser().resolve()
    else:
        seed_parquet = _find_default_seed_parquet()
        seed_csv = _find_default_seed_csv()
    if seed_parquet is None and (seed_csv is None or not seed_csv.exists()):
        raise FileNotFoundError("Seed not found. Provide seed_csv_path or set PHOTONTEST_BV_SEED_PARQUET/PHOTONTEST_BV_SEED_CSV.")

    manifest_path = _manifest_path(market, interval)
    lock_target = _cache_root(market, interval) / "seed_init"

    with file_lock(lock_target, timeout=60):
        manifest = load_json_safe(manifest_path, default={
            "schema_version": 1,
            "market": market,
            "interval": interval,
            "symbols": [],
            "symbol_ranges": {},
            "last_sync_at": None,
            "seed": None,
        })

        if manifest.get("symbols") and not force:
            return {
                "initialized": False,
                "symbols": len(manifest.get("symbols", [])),
                "rows": 0,
                "seed_path": str(seed_csv),
            }

        if seed_parquet is not None and isinstance(seed_parquet, Path) and seed_parquet.exists():
            df = _load_seed_parquet(seed_parquet)
            seed_source = {"type": "parquet", "path": str(seed_parquet)}
        else:
            df = _load_seed_df(seed_csv)  # type: ignore[arg-type]
            seed_source = {"type": "csv", "path": str(seed_csv)}
        if df.empty:
            raise ValueError("Seed CSV is empty")

        initialized = False
        symbols = sorted(df["symbol"].unique().tolist())
        symbols_dir = _cache_root(market, interval) / "symbols"
        symbols_dir.mkdir(parents=True, exist_ok=True)

        for sym in symbols:
            part = df[df["symbol"] == sym].drop(columns=["symbol"]).set_index("date")
            # Merge with existing if present
            out_path = _symbol_path(market, sym, interval)
            if out_path.exists() and not force:
                try:
                    existing = pd.read_parquet(out_path)
                except Exception as exc:
                    raise ValueError(
                        f"Refusing to overwrite unreadable cache {out_path}; "
                        "use force=True for an explicit operator replacement"
                    ) from exc
                if existing is not None and not existing.empty:
                    combined = pd.concat([existing, part])
                    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
                else:
                    combined = part.sort_index()
            else:
                combined = part.sort_index()
            atomic_write_parquet(out_path, combined)
            initialized = True
            manifest.setdefault("symbol_ranges", {})[sym] = {
                "start": str(combined.index.min()),
                "end": str(combined.index.max()),
            }

        manifest["symbols"] = symbols
        manifest["seed"] = {
            "source": seed_source,
            "seed_rows": int(len(df)),
            "seed_symbols": int(len(symbols)),
            "seed_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(manifest_path, manifest)

        return {
            "initialized": initialized,
            "symbols": len(symbols),
            "rows": int(len(df)),
            "seed_path": seed_source.get("path"),
        }
