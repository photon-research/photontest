"""Data quality analysis service."""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
from datetime import datetime, timedelta
from pathlib import Path


@dataclass
class DataGap:
    """Represents a gap in data."""
    symbol: str
    start_date: str
    end_date: str
    missing_days: int
    severity: str  # 'minor' (<3 days), 'moderate' (3-7 days), 'major' (>7 days)


@dataclass
class DataAnomaly:
    """Represents a data anomaly."""
    symbol: str
    date: str
    field: str
    value: float
    issue: str  # 'spike', 'zero', 'negative', 'outlier'
    severity: str


@dataclass
class SymbolCoverage:
    """Coverage statistics for a symbol."""
    symbol: str
    first_date: str
    last_date: str
    total_days: int
    trading_days: int
    coverage_pct: float
    gaps: List[DataGap]


@dataclass
class DataQualityReport:
    """Complete data quality report."""
    file_path: str
    total_symbols: int
    total_rows: int
    date_range: Tuple[str, str]
    gaps: List[DataGap]
    anomalies: List[DataAnomaly]
    coverage: Dict[str, SymbolCoverage]
    quality_score: float  # 0-100
    warnings: List[str]
    scan_date: str = field(default_factory=lambda: datetime.now().isoformat())
    
    @property
    def summary(self) -> Dict[str, any]:
        return {
            "symbols": self.total_symbols,
            "rows": self.total_rows,
            "date_range": f"{self.date_range[0]} → {self.date_range[1]}",
            "gaps": len(self.gaps),
            "anomalies": len(self.anomalies),
            "quality_score": f"{self.quality_score:.0f}%",
            "warnings": len(self.warnings),
        }


def analyze_data_quality(
    df: pd.DataFrame,
    file_path: str = "",
    date_col: str = "date",
    symbol_col: str = "symbol",
    price_cols: List[str] = None,
    volume_col: str = "V",
) -> DataQualityReport:
    """Analyze data quality for a DataFrame.
    
    Args:
        df: DataFrame with OHLCV data
        file_path: Source file path
        date_col: Name of date column
        symbol_col: Name of symbol column
        price_cols: Price columns to check (default: O, H, L, C)
        volume_col: Volume column name
    """
    if price_cols is None:
        price_cols = ['O', 'H', 'L', 'C']
    
    df = df.copy()
    # Normalize column names
    col_map = {'open': 'O', 'high': 'H', 'low': 'L', 'close': 'C', 'volume': 'V',
               'Open': 'O', 'High': 'H', 'Low': 'L', 'Close': 'C', 'Volume': 'V'}
    df = df.rename(columns=col_map)
    
    # Detect date column
    if date_col not in df.columns:
        for col in ['date', 'Date', 'DATE', 'timestamp', 'Timestamp']:
            if col in df.columns:
                date_col = col
                break
    
    # Parse dates
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    
    gaps = []
    anomalies = []
    coverage = {}
    warnings = []
    
    # Check if symbol column exists
    has_symbols = symbol_col in df.columns
    symbols = df[symbol_col].unique() if has_symbols else ['ALL']
    
    # Analyze each symbol
    for sym in symbols:
        sym_df = df[df[symbol_col] == sym] if has_symbols else df
        sym_df = sym_df.sort_values(date_col)
        
        if len(sym_df) < 2:
            continue
        
        # Coverage analysis
        first_date = sym_df[date_col].min()
        last_date = sym_df[date_col].max()
        total_days = (last_date - first_date).days + 1
        trading_days = len(sym_df)
        # Approximate trading days (252 per year)
        expected_trading = int(total_days * 252 / 365)
        coverage_pct = (trading_days / expected_trading * 100) if expected_trading > 0 else 100
        
        # Gap detection
        sym_gaps = _detect_gaps(sym_df, date_col, sym)
        gaps.extend(sym_gaps)
        
        # Anomaly detection
        sym_anomalies = _detect_anomalies(sym_df, sym, date_col, price_cols, volume_col)
        anomalies.extend(sym_anomalies)
        
        coverage[sym] = SymbolCoverage(
            symbol=sym,
            first_date=first_date.strftime("%Y-%m-%d"),
            last_date=last_date.strftime("%Y-%m-%d"),
            total_days=total_days,
            trading_days=trading_days,
            coverage_pct=min(coverage_pct, 100),
            gaps=sym_gaps,
        )
    
    # Calculate quality score
    quality_score = _calculate_quality_score(gaps, anomalies, len(symbols), len(df))
    
    # Generate warnings
    if len(gaps) > 10:
        warnings.append(f"Found {len(gaps)} data gaps across {len(set(g.symbol for g in gaps))} symbols")
    if len(anomalies) > 20:
        warnings.append(f"Found {len(anomalies)} data anomalies")
    
    major_gaps = [g for g in gaps if g.severity == 'major']
    if major_gaps:
        warnings.append(f"{len(major_gaps)} major gaps (>7 days) detected")
    
    # Date range
    if date_col in df.columns:
        date_range = (df[date_col].min().strftime("%Y-%m-%d"), 
                      df[date_col].max().strftime("%Y-%m-%d"))
    else:
        date_range = ("unknown", "unknown")
    
    return DataQualityReport(
        file_path=file_path,
        total_symbols=len(symbols),
        total_rows=len(df),
        date_range=date_range,
        gaps=gaps,
        anomalies=anomalies,
        coverage=coverage,
        quality_score=quality_score,
        warnings=warnings,
    )


def _detect_gaps(df: pd.DataFrame, date_col: str, symbol: str) -> List[DataGap]:
    """Detect gaps in time series data."""
    gaps = []
    if date_col not in df.columns or len(df) < 2:
        return gaps
    
    dates = df[date_col].sort_values()
    prev_date = None
    
    for curr_date in dates:
        if prev_date is not None:
            diff = (curr_date - prev_date).days
            # Allow 1-3 day gaps (weekends, holidays)
            if diff > 4:  # More than 4 days is a gap
                missing = diff - 1
                severity = 'minor' if missing < 3 else ('moderate' if missing <= 7 else 'major')
                gaps.append(DataGap(
                    symbol=symbol,
                    start_date=prev_date.strftime("%Y-%m-%d"),
                    end_date=curr_date.strftime("%Y-%m-%d"),
                    missing_days=missing,
                    severity=severity,
                ))
        prev_date = curr_date
    
    return gaps


def _detect_anomalies(
    df: pd.DataFrame,
    symbol: str,
    date_col: str,
    price_cols: List[str],
    volume_col: str,
) -> List[DataAnomaly]:
    """Detect price and volume anomalies."""
    anomalies = []
    
    for col in price_cols:
        if col not in df.columns:
            continue
        
        series = df[col]
        
        # Zero prices
        zeros = df[series == 0]
        for idx in zeros.index[:5]:  # Limit to 5 per type
            date = df.loc[idx, date_col] if date_col in df.columns else str(idx)
            anomalies.append(DataAnomaly(
                symbol=symbol,
                date=str(date)[:10],
                field=col,
                value=0,
                issue='zero',
                severity='major',
            ))
        
        # Negative prices
        negatives = df[series < 0]
        for idx in negatives.index[:5]:
            date = df.loc[idx, date_col] if date_col in df.columns else str(idx)
            anomalies.append(DataAnomaly(
                symbol=symbol,
                date=str(date)[:10],
                field=col,
                value=float(series[idx]),
                issue='negative',
                severity='major',
            ))
        
        # Price spikes (>50% daily change)
        if len(series) > 1:
            pct_change = series.pct_change().abs()
            spikes = df[pct_change > 0.5]
            for idx in spikes.index[:3]:
                date = df.loc[idx, date_col] if date_col in df.columns else str(idx)
                anomalies.append(DataAnomaly(
                    symbol=symbol,
                    date=str(date)[:10],
                    field=col,
                    value=float(series[idx]),
                    issue='spike',
                    severity='moderate',
                ))
    
    # Volume anomalies
    if volume_col in df.columns:
        vol = df[volume_col]
        if (vol < 0).any():
            for idx in df[vol < 0].index[:3]:
                date = df.loc[idx, date_col] if date_col in df.columns else str(idx)
                anomalies.append(DataAnomaly(
                    symbol=symbol,
                    date=str(date)[:10],
                    field=volume_col,
                    value=float(vol[idx]),
                    issue='negative',
                    severity='major',
                ))
    
    return anomalies


def _calculate_quality_score(
    gaps: List[DataGap],
    anomalies: List[DataAnomaly],
    n_symbols: int,
    n_rows: int,
) -> float:
    """Calculate overall quality score (0-100)."""
    score = 100.0
    
    # Penalize for gaps
    for gap in gaps:
        if gap.severity == 'major':
            score -= 2.0
        elif gap.severity == 'moderate':
            score -= 0.5
        else:
            score -= 0.1
    
    # Penalize for anomalies
    for anomaly in anomalies:
        if anomaly.severity == 'major':
            score -= 1.5
        else:
            score -= 0.3
    
    return max(0, min(100, score))


@dataclass 
class SymbolUniverse:
    """A named group of symbols."""
    name: str
    description: str
    symbols: Set[str]
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "symbols": list(self.symbols),
            "created_at": self.created_at,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "SymbolUniverse":
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            symbols=set(data["symbols"]),
            created_at=data.get("created_at", datetime.now().isoformat()),
        )


class UniverseStore:
    """Persistence for symbol universes."""
    
    def __init__(self, storage_dir: Optional[Path] = None):
        if storage_dir is None:
            storage_dir = Path.home() / ".photontest_gui" / "universes"
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, SymbolUniverse] = {}
    
    def save(self, universe: SymbolUniverse) -> None:
        """Save a universe."""
        from .io_utils import atomic_write_json
        path = self.storage_dir / f"{universe.name}.json"
        atomic_write_json(path, universe.to_dict(), indent=2)
        self._cache[universe.name] = universe
    
    def load(self, name: str) -> Optional[SymbolUniverse]:
        """Load a universe by name."""
        if name in self._cache:
            return self._cache[name]
        import json
        path = self.storage_dir / f"{name}.json"
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        universe = SymbolUniverse.from_dict(data)
        self._cache[name] = universe
        return universe
    
    def delete(self, name: str) -> bool:
        """Delete a universe."""
        path = self.storage_dir / f"{name}.json"
        if path.exists():
            path.unlink()
        self._cache.pop(name, None)
        return True
    
    def list_all(self) -> List[Dict]:
        """List all universes."""
        import json
        universes = []
        for path in self.storage_dir.glob("*.json"):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                universes.append({
                    "name": data["name"],
                    "description": data.get("description", ""),
                    "count": len(data["symbols"]),
                    "created_at": data.get("created_at", ""),
                })
            except Exception:
                continue
        return sorted(universes, key=lambda x: x["name"])

