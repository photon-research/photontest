"""Universe selection utilities for top-N symbol filtering.

Provides deterministic, reusable functions for selecting symbols by various
scoring criteria (dollar volume, volume, coverage, etc.).
"""
from typing import List, Tuple, Optional, Literal, Any, Dict
import pandas as pd
import numpy as np

ScoreBy = Literal["avg_dollar_volume", "avg_volume", "coverage", "avg_qv"]


def select_top_symbols_by_score(
    df: pd.DataFrame,
    score_by: ScoreBy = "avg_dollar_volume",
    top_n: int = 50,
    min_coverage_pct: float = 0.8,
    exclude: Optional[List[str]] = None,
    close_col: str = "C",
    volume_col: str = "V",
    qv_col: Optional[str] = "QV",  # Quote volume if available
) -> Tuple[List[str], Dict[str, Any]]:
    """Select top N symbols from a panel DataFrame by scoring criteria.
    
    Args:
        df: DataFrame with MultiIndex(date, symbol) or 'symbol' column.
            Must have close and optionally volume columns.
        score_by: Scoring method:
            - "avg_dollar_volume": mean(close * volume)
            - "avg_volume": mean(volume)
            - "avg_qv": mean(quote_volume) if QV column available
            - "coverage": fraction of dates where symbol has data
        top_n: Maximum number of symbols to return
        min_coverage_pct: Minimum fraction of dates symbol must have data (0-1)
        exclude: List of symbols to exclude from selection
        close_col: Column name for close price (default "C")
        volume_col: Column name for volume (default "V")
        qv_col: Column name for quote volume (default "QV", optional)
    
    Returns:
        Tuple of:
            - List of selected symbols (sorted by score desc, then symbol asc for ties)
            - Dict with stats: total_symbols, selected_symbols, total_dates
    
    Raises:
        ValueError: If no symbols pass the coverage filter
        
    Example:
        symbols, stats = select_top_symbols_by_score(
            df, score_by="avg_dollar_volume", top_n=50, min_coverage_pct=0.8
        )
    """
    exclude_set = set(exclude or [])
    
    # Normalize to have symbol accessible
    if isinstance(df.index, pd.MultiIndex):
        # MultiIndex: (date, symbol)
        if 'symbol' in df.index.names:
            symbol_level = df.index.names.index('symbol')
            date_level = df.index.names.index('date') if 'date' in df.index.names else 0
        elif len(df.index.names) >= 2:
            symbol_level = 1  # Assume (date, symbol)
            date_level = 0
        else:
            raise ValueError("DataFrame must have a symbol index level or 'symbol' column")
        symbols_data = list(df.groupby(level=symbol_level))
    elif 'symbol' in df.columns:
        symbols_data = list(df.groupby('symbol'))
    else:
        raise ValueError("DataFrame must have 'symbol' column or MultiIndex with symbol level")
    
    # Determine total dates
    if isinstance(df.index, pd.MultiIndex):
        # MultiIndex is not guaranteed to be (date, symbol); respect detected date_level.
        n_total_dates = int(df.index.get_level_values(date_level).nunique())
    else:
        if 'date' in df.columns:
            date_col = 'date'
        elif 'Date' in df.columns:
            date_col = 'Date'
        else:
            dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
            date_col = dt_cols[0] if dt_cols else df.columns[0]
        n_total_dates = int(df[date_col].nunique())
    
    # Normalize column names (case-insensitive lookup)
    cols_lower = {c.lower(): c for c in df.columns}
    
    # Find actual column names
    actual_close = cols_lower.get(close_col.lower()) or cols_lower.get('close')
    actual_vol = cols_lower.get(volume_col.lower()) or cols_lower.get('volume')
    actual_qv = cols_lower.get(qv_col.lower()) if qv_col else None
    
    if actual_close is None:
        raise ValueError(f"Close column '{close_col}' not found in DataFrame")
    
    # Calculate scores per symbol
    scores = []
    for sym, grp in symbols_data:
        if sym in exclude_set:
            continue
            
        # Coverage must be based on unique dates, not row count, to avoid
        # double-counting duplicates or intraday bars.
        if n_total_dates > 0:
            if isinstance(df.index, pd.MultiIndex):
                n_sym_dates = int(grp.index.get_level_values(date_level).nunique())
            else:
                n_sym_dates = int(grp[date_col].nunique())
            coverage = n_sym_dates / n_total_dates
        else:
            coverage = 0.0
        if coverage < min_coverage_pct:
            continue
        
        close = grp[actual_close]
        
        if score_by == "avg_dollar_volume":
            if actual_vol is None:
                continue
            score = float((close * grp[actual_vol]).mean())
        elif score_by == "avg_volume":
            if actual_vol is None:
                continue
            score = float(grp[actual_vol].mean())
        elif score_by == "avg_qv":
            if actual_qv is None:
                # Fall back to dollar volume if QV not available
                if actual_vol is not None:
                    score = float((close * grp[actual_vol]).mean())
                else:
                    continue
            else:
                score = float(grp[actual_qv].mean())
        elif score_by == "coverage":
            score = coverage
        else:
            # Fallback: average close price
            score = float(close.mean())
        
        scores.append((sym, score, coverage))
    
    if not scores:
        raise ValueError(f"No symbols passed min_coverage_pct={min_coverage_pct}")
    
    # Sort by score desc, symbol asc for deterministic tie-breaking
    scores.sort(key=lambda x: (-x[1], x[0]))
    
    top_symbols = [s[0] for s in scores[:top_n]]
    
    stats = {
        "total_symbols": len(scores),
        "selected_symbols": len(top_symbols),
        "total_dates": n_total_dates,
        "score_by": score_by,
        "min_coverage_pct": min_coverage_pct,
    }
    
    return top_symbols, stats


def get_symbol_scores(
    df: pd.DataFrame,
    score_by: ScoreBy = "avg_dollar_volume",
    close_col: str = "C",
    volume_col: str = "V",
    qv_col: Optional[str] = "QV",
) -> pd.DataFrame:
    """Calculate scores for all symbols without filtering.
    
    Args:
        df: DataFrame with MultiIndex(date, symbol) or 'symbol' column
        score_by: Scoring method (same as select_top_symbols_by_score)
        close_col, volume_col, qv_col: Column names
    
    Returns:
        DataFrame with columns: symbol, score, coverage, bar_count
        Sorted by score descending
    """
    # Normalize to have symbol accessible
    if isinstance(df.index, pd.MultiIndex):
        if 'symbol' in df.index.names:
            symbol_level = df.index.names.index('symbol')
            date_level = df.index.names.index('date') if 'date' in df.index.names else 0
        else:
            symbol_level = 1
            date_level = 0
        symbols_data = list(df.groupby(level=symbol_level))
    elif 'symbol' in df.columns:
        symbols_data = list(df.groupby('symbol'))
    else:
        raise ValueError("DataFrame must have 'symbol' column or MultiIndex")
    
    # Total dates
    if isinstance(df.index, pd.MultiIndex):
        n_total_dates = int(df.index.get_level_values(date_level).nunique())
    else:
        if 'date' in df.columns:
            date_col = 'date'
        elif 'Date' in df.columns:
            date_col = 'Date'
        else:
            dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
            date_col = dt_cols[0] if dt_cols else df.columns[0]
        n_total_dates = int(df[date_col].nunique()) if date_col in df.columns else len(df)
    
    # Column lookup
    cols_lower = {c.lower(): c for c in df.columns}
    actual_close = cols_lower.get(close_col.lower()) or cols_lower.get('close')
    actual_vol = cols_lower.get(volume_col.lower()) or cols_lower.get('volume')
    actual_qv = cols_lower.get(qv_col.lower()) if qv_col else None
    
    rows = []
    for sym, grp in symbols_data:
        if n_total_dates > 0:
            if isinstance(df.index, pd.MultiIndex):
                n_sym_dates = int(grp.index.get_level_values(date_level).nunique())
            else:
                n_sym_dates = int(grp[date_col].nunique())
            coverage = n_sym_dates / n_total_dates
        else:
            coverage = 0.0
        close = grp[actual_close] if actual_close else None
        
        if close is None:
            score = 0.0
        elif score_by == "avg_dollar_volume" and actual_vol:
            score = float((close * grp[actual_vol]).mean())
        elif score_by == "avg_volume" and actual_vol:
            score = float(grp[actual_vol].mean())
        elif score_by == "avg_qv" and actual_qv:
            score = float(grp[actual_qv].mean())
        elif score_by == "coverage":
            score = coverage
        else:
            score = float(close.mean()) if close is not None else 0.0
        
        rows.append({
            "symbol": sym,
            "score": score,
            "coverage": coverage,
            "bar_count": len(grp),
        })
    
    result = pd.DataFrame(rows)
    return result.sort_values("score", ascending=False).reset_index(drop=True)








