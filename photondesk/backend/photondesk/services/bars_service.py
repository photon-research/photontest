"""OHLC bars service -- loads per-symbol price data for a completed run.

Reconstructs the engine RunSpec from a run's frozen portfolio_config (mirroring
RunManager._run_core), calls the photontest adapter's load_data, slices the
MultiIndex (date, symbol) DataFrame for one symbol + date range, and maps the
columns to lightweight-charts candlestick rows.

SPIKE-VERIFIED (demo_etf, symbol QQQ):
  - adapter.load_data(spec) -> pandas.DataFrame, MultiIndex names ['date','symbol']
  - columns: ['O','H','L','C','V', ...extras]  (UPPERCASE OHLCV for the
    yfinance/demo/parquet paths; flexdata may differ -> we handle lower-case too)
  - the 'date' level can be tz-aware -> we normalise to plain 'YYYY-MM-DD' strings

Returned bar `time` is an ISO date string ('YYYY-MM-DD'), which lightweight-charts
v5 accepts directly as a (business-day) time for daily candlestick data.
"""

from __future__ import annotations

import warnings

# Column-name candidates for both naming conventions seen in the engine.
_COL_MAP: dict[str, tuple[str, ...]] = {
    "open": ("O", "open", "Open"),
    "high": ("H", "high", "High"),
    "low": ("L", "low", "Low"),
    "close": ("C", "close", "Close"),
    "volume": ("V", "volume", "Volume"),
}


def _import_adapter():
    """Import the photontest adapter bits we need. Raises ImportError if absent."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE

    return load_data, PortfolioConfig, RunSpec, DEFAULT_ENGINE


def _pick(columns, candidates: tuple[str, ...]) -> str | None:
    cols = {str(c): c for c in columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    return None


def load_run_bars(
    run_portfolio_config: dict,
    data_source: str | None,
    symbol: str,
    start: str | None = None,
    end: str | None = None,
) -> list[dict]:
    """Load OHLC bars for one symbol from a run's frozen config.

    Mirrors RunManager._run_core spec construction so we load exactly the data
    the backtest saw. Returns a list of dicts:
        {time: 'YYYY-MM-DD', open, high, low, close, volume}
    Returns [] when the symbol/range yields no rows.
    """
    if not run_portfolio_config or not symbol:
        return []

    load_data, PortfolioConfig, RunSpec, DEFAULT_ENGINE = _import_adapter()

    config = dict(run_portfolio_config)
    if data_source:
        config.setdefault("data_source", data_source)
    pc = PortfolioConfig.from_dict(config)
    from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
    data_provenance, _provenance_warnings = check_portfolio_data_provenance(pc)
    for message in _provenance_warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    # --- mirror RunManager._run_core lines 109-126 ---
    engine_options = dict(config.get("engine_options", {}))
    engine_options["use_portfolio_config"] = True
    engine_options["portfolio_config_json"] = pc.to_json()
    engine_options.setdefault("engine", DEFAULT_ENGINE)
    benchmark = config.get("benchmark_source")
    if benchmark:
        engine_options["benchmark_source"] = benchmark

    spec = RunSpec(
        portfolio_name=pc.name,
        data_source=pc.data_source,
        start_date=start or pc.start_date,
        end_date=end or pc.end_date,
        initial_capital=pc.initial_capital,
        engine_options=engine_options,
        data_provenance=data_provenance,
    )

    df = load_data(spec)
    if df is None or getattr(df, "empty", True):
        return []

    # Slice the requested symbol off the MultiIndex (date, symbol).
    level_names = list(df.index.names)
    sym_level = "symbol" if "symbol" in level_names else (
        level_names[1] if len(level_names) > 1 else None
    )
    if sym_level is None:
        return []
    try:
        symbols_available = set(df.index.get_level_values(sym_level))
    except (KeyError, IndexError):
        return []
    if symbol not in symbols_available:
        return []

    sub = df.xs(symbol, level=sym_level)
    if sub.empty:
        return []
    sub = sub.sort_index()

    o = _pick(sub.columns, _COL_MAP["open"])
    h = _pick(sub.columns, _COL_MAP["high"])
    low_col = _pick(sub.columns, _COL_MAP["low"])
    c = _pick(sub.columns, _COL_MAP["close"])
    v = _pick(sub.columns, _COL_MAP["volume"])
    if not all((o, h, low_col, c)):
        return []

    bars: list[dict] = []
    for idx, row in sub.iterrows():
        # idx is the remaining 'date' level value; may be tz-aware Timestamp.
        time_str = _to_date_str(idx)
        if time_str is None:
            continue
        try:
            bar = {
                "time": time_str,
                "open": float(row[o]),
                "high": float(row[h]),
                "low": float(row[low_col]),
                "close": float(row[c]),
                "volume": float(row[v]) if v is not None else 0.0,
            }
        except (TypeError, ValueError):
            continue
        bars.append(bar)
    return bars


def _to_date_str(value) -> str | None:
    """Normalise a (possibly tz-aware) Timestamp/index value to 'YYYY-MM-DD'."""
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    s = str(value)
    # 'YYYY-MM-DD HH:MM:SS-05:00' -> take the date portion.
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return s or None
