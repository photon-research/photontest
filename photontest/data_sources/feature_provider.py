"""P4: feature provider — enrich an OHLCV (date, symbol) frame with point-in-time fundamentals,
event flags, and corporate-action features so strategies can reference them by name.

Pure df-in / df-out: the enriched frame is fed to ``SharedDataCache.from_df``, which encodes every
non-OHLCV column as an expression-referenceable extra matrix (numeric passthrough; categorical, e.g.
sector, -> stable group codes; PRE-1 plumbing). This is the connective tissue between the P4 data
builders (``build_pit_fundamentals`` / ``build_earnings_flags`` / ``build_action_matrices``) and the
engine's feature namespace — no engine edits, no external fetch (callers supply already-fetched,
normalized tables).

Recon-neutral: a backtest that passes no feature tables gets a byte-identical OHLCV frame back.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .corporate_actions import build_action_matrices, normalize_corporate_actions
from .events import build_earnings_flags
from .fundamentals import build_pit_fundamentals

_CORE_COLS = {"O", "H", "L", "C", "V"}


def _axes(df: pd.DataFrame):
    if not isinstance(df.index, pd.MultiIndex) or "date" not in df.index.names \
            or "symbol" not in df.index.names:
        raise ValueError("ohlcv df must have a (date, symbol) MultiIndex")
    dates = df.index.get_level_values("date").unique().sort_values()
    symbols = list(dict.fromkeys(df.index.get_level_values("symbol")))  # preserve order, unique
    return dates, symbols


def _matrices_to_frame(mats: dict, dates, symbols) -> pd.DataFrame:
    """{name: (len(dates) x len(symbols)) matrix} -> full-grid MultiIndex (date, symbol) DataFrame.
    The matrices are date-major (row=date, col=symbol), so a C-order reshape matches
    MultiIndex.from_product([dates, symbols])."""
    idx = pd.MultiIndex.from_product([list(dates), list(symbols)], names=["date", "symbol"])
    data = {name: np.asarray(m, dtype=np.float64).reshape(-1) for name, m in mats.items()}
    return pd.DataFrame(data, index=idx)


def _restore_numeric(series: pd.Series) -> pd.Series:
    """build_pit_fundamentals returns object-dtype columns; coerce a column back to numeric so a
    numeric field (market_cap, a ratio) is NOT mis-encoded as a categorical by from_df. A genuinely
    categorical column (sector) — where coercion would null real values — is left object so from_df
    codes it."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series
    coerced = pd.to_numeric(series, errors="coerce")
    non_null = int(series.notna().sum())
    if non_null > 0 and int(coerced.notna().sum()) < non_null:
        return series  # coercion dropped real (string) values => categorical; keep as-is
    return coerced


def enrich_ohlcv_df(
    df: pd.DataFrame,
    *,
    fundamentals: Optional[pd.DataFrame] = None,
    events: Optional[pd.DataFrame] = None,
    corporate_actions: Optional[pd.DataFrame] = None,
    fundamental_columns: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Return ``df`` with PIT feature columns joined on (date, symbol). Pass any subset of feature
    tables; with none, the input is returned unchanged. Feed the result to
    ``SharedDataCache.from_df`` to make the features expression-referenceable.

    - fundamentals: raw table with date/symbol + value columns (as-of forward-filled, PIT).
    - events: raw table with earnings_date/symbol -> ``has_earnings_today`` flag.
    - corporate_actions: raw table -> ``split_ratio`` / ``dividend`` matrices.

    Raises on a feature-name collision with an OHLCV column, or with an existing column unless
    ``overwrite=True``."""
    if fundamentals is None and events is None and corporate_actions is None:
        return df

    dates, symbols = _axes(df)
    add: list[pd.DataFrame] = []
    if fundamentals is not None:
        add.append(build_pit_fundamentals(fundamentals, dates, symbols,
                                          value_columns=fundamental_columns))
    if events is not None:
        add.append(_matrices_to_frame(build_earnings_flags(events, dates, symbols), dates, symbols))
    if corporate_actions is not None:
        clean, _report = normalize_corporate_actions(corporate_actions)
        add.append(_matrices_to_frame(build_action_matrices(clean, dates, symbols), dates, symbols))

    out = df.copy()
    for frame in add:
        for col in frame.columns:
            if col in _CORE_COLS:
                raise ValueError(f"feature column {col!r} collides with an OHLCV column")
            if col in out.columns and not overwrite:
                raise ValueError(f"feature column {col!r} already present (pass overwrite=True)")
            out[col] = _restore_numeric(frame[col].reindex(out.index))
    return out


def build_enriched_cache(df: pd.DataFrame, *, dtype: str = "float32", **enrich_kwargs):
    """Convenience: enrich ``df`` with feature tables then build a SharedDataCache in one call, so
    the features are immediately referenceable in strategy expressions."""
    from photontest.shared_cache import SharedDataCache
    enriched = enrich_ohlcv_df(df, **enrich_kwargs)
    return SharedDataCache.from_df(enriched, dtype=dtype)


def resolve_feature_tables(
    feature_tables: dict,
    symbols: Sequence[str],
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> dict:
    """Resolve a ``feature_tables`` config into raw DataFrames keyed by enrich_ohlcv_df's kwargs
    (``fundamentals`` / ``events`` / ``corporate_actions``). Each entry is either a DataFrame, or a
    dict ``{source: "csv:<path>" | "yfinance" | "inline", df?, data?, fields?}``. A declared table
    is part of the run's inputs, so a missing file, an unknown source, or a symbol the provider
    failed on raises instead of running with fewer features. Sources are intentionally minimal +
    offline-friendly (csv/inline) with yfinance as the live default."""
    out: dict = {}
    if not isinstance(feature_tables, dict):
        return out
    for kind in ("fundamentals", "events", "corporate_actions"):
        spec = feature_tables.get(kind)
        if spec is None:
            continue
        if isinstance(spec, pd.DataFrame):
            out[kind] = spec
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"feature_tables[{kind!r}] must be a DataFrame or a dict")
        if isinstance(spec.get("df"), pd.DataFrame):          # inline DataFrame
            out[kind] = spec["df"]
            continue
        src = str(spec.get("source", "") or "").strip()
        if src.startswith("csv:"):
            out[kind] = pd.read_csv(src[4:])
        elif src == "inline" and isinstance(spec.get("data"), list):
            out[kind] = pd.DataFrame(spec["data"])
        elif src in ("yfinance", "yf"):
            from photontest.data_sources import fetch as _f
            if kind == "fundamentals":
                fields = tuple(spec.get("fields", ("sector", "industry", "market_cap")))
                df_, rep = _f.YFinanceFundamentals().fetch(symbols, fields=fields)
            elif kind == "events":
                df_, rep = _f.YFinanceEvents().fetch(symbols, start=start, end=end)
            else:
                df_, rep = _f.YFinanceCorpActions().fetch(symbols, start=start, end=end)
            if rep.failed:
                detail = "; ".join(f"{sym}: {rep.errors.get(sym, '')}" for sym in rep.failed)
                raise ValueError(f"feature_tables[{kind!r}] yfinance failed for {detail}")
            out[kind] = df_
        else:
            raise ValueError(f"feature_tables[{kind!r}]: unknown source {src!r}")
    return out
