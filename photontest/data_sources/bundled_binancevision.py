"""Build/update a bundled Binance Vision-style dataset inside repo `data/`.

Goal: ship a manageable, compressed daily dataset in the repo so users can run
crypto strategies immediately (GUI or agent) without waiting for downloads.

This is demo data, not a research universe: symbols are picked by their dollar
volume over the last `score_lookback_days` before the end date and then loaded
for `years` back, so delisted and once-small coins are missing (survivorship
bias). The build metadata records the selection date and method.

We keep it updateable: users can sync the Binance Vision cache and then rebuild
the bundled parquet from cache with the same canonical format.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd


DEFAULT_BUNDLED_UM_PARQUET = "binancevision_um_top200_5y.parquet"


def _normalize_quote_volume_alias(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the accepted quote-volume spellings at the input boundary."""
    for alias in ("QV", "qv", "quote_volume"):
        if alias in df.columns:
            if alias != "QV":
                df = df.rename(columns={alias: "QV"})
            break
    return df


def _repo_data_dir() -> Path:
    # project_root/data
    return Path(__file__).resolve().parents[2] / "data"


def _default_out_path(market: str) -> Path:
    if market != "um":
        return _repo_data_dir() / f"binancevision_{market}_top200_5y.parquet"
    return _repo_data_dir() / DEFAULT_BUNDLED_UM_PARQUET


def _selection_note(end_dt: date, score_lookback_days: int) -> dict[str, str]:
    return {
        "method": f"top_n by mean daily dollar volume over the {score_lookback_days} days before selection_date",
        "selection_date": end_dt.isoformat(),
        "note": "demo data: picked on recent volume, so not survivorship-free",
    }


def build_bundled_from_seed_csv(
    *,
    seed_csv_path: str | Path,
    out_path: Optional[str | Path] = None,
    top_n: int = 200,
    years: int = 5,
    score_lookback_days: int = 30,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Build a bundled parquet from a multi-symbol daily CSV snapshot."""
    seed_csv_path = Path(seed_csv_path).expanduser().resolve()
    if not seed_csv_path.exists():
        raise FileNotFoundError(f"Seed CSV not found: {seed_csv_path}")
    out_path = Path(out_path).expanduser().resolve() if out_path else _default_out_path("um")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    usecols = ["date", "symbol", "open", "high", "low", "close", "volume"]
    df = pd.read_csv(seed_csv_path, usecols=lambda c: c in set(usecols + ["QV", "qv", "quote_volume"]))
    if "date" not in df.columns or "symbol" not in df.columns:
        raise ValueError("Seed CSV must contain date and symbol columns")
    df = _normalize_quote_volume_alias(df)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["symbol"] = df["symbol"].astype(str)
    if "volume" not in df.columns:
        df["volume"] = 0.0

    df = df.rename(columns={"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V"})
    if "QV" not in df.columns:
        df["QV"] = df["C"].astype(float) * df["V"].astype(float)

    end = df["date"].max()
    if pd.isna(end):
        raise ValueError("Seed CSV has no valid dates")
    end_dt: date = end
    lookback_start = end_dt - timedelta(days=score_lookback_days)
    score_window = df[df["date"] >= lookback_start].copy()
    score_window["DV"] = score_window["C"].astype(float) * score_window["V"].astype(float)
    scores = score_window.groupby("symbol")["DV"].mean().sort_values(ascending=False)
    top_symbols = scores.head(top_n).index.tolist()

    start_dt = end_dt - timedelta(days=years * 365)
    out_df = df[df["symbol"].isin(top_symbols) & (df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()
    out_df = out_df.sort_values(["date", "symbol"]).set_index(["date", "symbol"])
    out_df.to_parquet(out_path, compression=compression, engine="pyarrow")

    meta = {
        "market": "um",
        "top_n": int(top_n),
        "years": int(years),
        "score_lookback_days": int(score_lookback_days),
        "symbols": int(len(top_symbols)),
        "rows": int(len(out_df)),
        "date_min": str(out_df.index.get_level_values("date").min()),
        "date_max": str(out_df.index.get_level_values("date").max()),
        "out_path": str(out_path),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "selection": _selection_note(end_dt, score_lookback_days),
        "source": str(seed_csv_path),
        "compression": compression,
    }
    return meta


def build_bundled_from_cache(
    *,
    market: str = "um",
    out_path: Optional[str | Path] = None,
    top_n: int = 200,
    years: int = 5,
    score_lookback_days: int = 30,
    min_coverage_pct: float = 0.6,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Build/update bundled parquet from the Binance Vision cache."""
    from photontest.data_sources.binance_vision import BinanceVisionProvider
    from photontest.universe import select_top_symbols_by_score

    out_path = Path(out_path).expanduser().resolve() if out_path else _default_out_path(market)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    provider = BinanceVisionProvider(market=market)
    info = provider.describe_cache()
    if not info.date_range:
        raise ValueError("Binance Vision cache is empty; sync or initialize seed cache first")
    cache_end = date.fromisoformat(info.date_range[1])
    end_dt = min(cache_end, datetime.now(timezone.utc).date() - timedelta(days=1))
    score_start = end_dt - timedelta(days=score_lookback_days)
    score_df = provider.load(score_start.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"), symbols=None)
    top_symbols, _ = select_top_symbols_by_score(
        score_df,
        score_by="avg_dollar_volume",
        top_n=top_n,
        min_coverage_pct=min_coverage_pct,
    )
    start_dt = end_dt - timedelta(days=years * 365)
    full_df = provider.load(start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"), symbols=top_symbols)
    full_df.to_parquet(out_path, compression=compression, engine="pyarrow")
    meta = {
        "market": market,
        "top_n": int(top_n),
        "years": int(years),
        "score_lookback_days": int(score_lookback_days),
        "min_coverage_pct": float(min_coverage_pct),
        "symbols": int(len(top_symbols)),
        "rows": int(len(full_df)),
        "date_min": str(full_df.index.get_level_values("date").min()),
        "date_max": str(full_df.index.get_level_values("date").max()),
        "out_path": str(out_path),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "selection": _selection_note(end_dt, score_lookback_days),
        "source": "binance_vision_cache",
        "compression": compression,
    }
    return meta








