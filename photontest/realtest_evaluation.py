"""
Helpers for comparing PhotonTest results with RealTest exports.

The goal of this module is *evaluation-only*: it does not affect any
engine logic.  It provides small, reusable utilities that:

- Load RealTest CSV exports (TWEQ, PnL, exposure).
- Build PhotonTest-style results dicts from RealTest equity series.
- Compute metrics using the same MetricsCalculator / PortfolioReport
  stack that we use for PhotonTest runs.

This makes it possible to compare RT vs PT in a like-for-like way
without duplicating metric formulas.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .metrics.reporting import calculate_stats


PathLike = Union[str, Path]


def _load_realtest_csv(
    path: PathLike,
    value_has_dollar: bool = True,
) -> pd.DataFrame:
    """
    Load a RealTest-style CSV (TWEQ / PnL / exposure) into a DataFrame.

    The expected layout is:
        Date,<series1>,<series2>,...,<seriesN>

    For TWEQ / PnL exports the values are strings like ``"$1.00"`` or
    ``"$100000.00"``; for exposure they are percentages like ``"12.34%"``.
    This helper normalizes the numeric columns to float.
    """
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"RealTest CSV at {path} must contain a 'Date' column")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")

    # Normalize all remaining columns to float
    for col in df.columns:
        # Skip obviously non-numeric helper columns if any appear later
        series = df[col].astype(str)
        if value_has_dollar:
            # Strip leading '$' and optional commas
            series = series.str.replace(r"[\$,]", "", regex=True)
        # Also drop trailing '%' if present (exposure CSVs)
        series = series.str.replace(r"%", "", regex=True)
        df[col] = pd.to_numeric(series, errors="coerce")
    return df


def load_realtest_tweq(path: PathLike) -> pd.DataFrame:
    """
    Load ``book2.1.1_tweq.CSV`` style export.

    Returns a DataFrame indexed by Date with float-valued columns for
    all systems and the Combined series.
    """
    return _load_realtest_csv(path, value_has_dollar=True)


def load_realtest_pnls(path: PathLike) -> pd.DataFrame:
    """
    Load ``book2.1.1_pnls.CSV`` style export.

    The numeric columns are account equity values in dollars.
    """
    return _load_realtest_csv(path, value_has_dollar=True)


def load_realtest_exposure(path: PathLike) -> pd.DataFrame:
    """
    Load ``book2.1.1_exposure.CSV`` style export.

    The numeric columns are percentage exposures (e.g. ``12.34`` for
    ``12.34%``).
    """
    # exposure CSVs contain percentages like "12.34%"; strip '%' but not '$'
    return _load_realtest_csv(path, value_has_dollar=False)


def derive_trading_period_from_trades(
    trades: Union[pd.DataFrame, PathLike],
    *,
    datein_col: str = "DateIn",
    dateout_col: str = "DateOut",
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Derive the trading period (first entry, last exit) from a RealTest tradelist.

    Parameters
    ----------
    trades:
        Either a ``pandas.DataFrame`` with RealTest-style columns or a path
        to a CSV file (e.g. ``book2.1.1_tradelist.CSV``).
    datein_col, dateout_col:
        Column names for entry/exit dates.  By default we expect the
        standard RealTest headers ``DateIn`` and ``DateOut``.

    Returns
    -------
    (start, end):
        A pair of ``Timestamp`` objects giving the first non-NaN entry
        date and the last non-NaN exit date.  These are intended to be
        used as the calendar window when computing investor-style
        metrics (same start/end for RT and PT).
    """
    if not isinstance(trades, pd.DataFrame):
        trades = pd.read_csv(trades)

    if datein_col not in trades.columns or dateout_col not in trades.columns:
        raise ValueError(
            f"trades must contain '{datein_col}' and '{dateout_col}' columns"
        )

    entry_dates = pd.to_datetime(trades[datein_col], errors="coerce")
    exit_dates = pd.to_datetime(trades[dateout_col], errors="coerce")

    if entry_dates.notna().any():
        start = entry_dates.min()
    else:
        start = pd.Timestamp.min

    if exit_dates.notna().any():
        end = exit_dates.max()
    else:
        end = pd.Timestamp.max

    return start.normalize(), end.normalize()


def _results_from_equity(
    equity: Union[pd.Series, Sequence[float]],
    name: str,
) -> Dict[str, Any]:
    """
    Build a minimal PhotonTest ``results`` dict from a single equity curve.

    This is used to feed RealTest equity series into the standard
    metrics stack so RT vs PT comparisons use identical formulas.
    """
    if isinstance(equity, pd.Series):
        eq = equity.to_numpy(dtype=float)
    else:
        eq = np.asarray(equity, dtype=float)

    if eq.size == 0:
        eq = np.asarray([1.0], dtype=float)

    initial = float(eq[0])
    final = float(eq[-1])

    return {
        "strategy_name": name,
        "equity_curve": eq.tolist(),
        "initial_capital": initial,
        "final_equity": final,
        # Trades / histories are unknown for RT equity; keep empty so that
        # trade-related metrics are simply omitted.
        "trades": [],
        "position_history": [],
        "order_history": [],
    }


def compute_realtest_stats_from_equity_df(
    equity_df: pd.DataFrame,
    periods_per_year: int = 365,
    metric_keys: Optional[Sequence[str]] = None,
    include_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Compute PT-style metrics for each column in a RealTest equity DataFrame.

    Parameters
    ----------
    equity_df:
        DataFrame indexed by Date.  Each column is an equity series
        (TWEQ or PnL) for one system and/or the Combined portfolio.
    periods_per_year:
        Annualisation base passed to MetricsCalculator (365 for crypto).
    metric_keys:
        Optional subset of metric names to keep.  When omitted, uses the
        default set from ``metrics.reporting.calculate_stats``.
    include_columns:
        Optional list of column names to process.  When omitted, all
        columns are used.
    """
    cols: List[str]
    if include_columns is not None:
        cols = [c for c in include_columns if c in equity_df.columns]
    else:
        cols = list(equity_df.columns)

    rows: List[pd.Series] = []
    index: List[str] = []
    for col in cols:
        series = equity_df[col].dropna()
        if series.empty:
            continue
        res = _results_from_equity(series, name=col)
        stats = calculate_stats(
            res,
            periods_per_year=periods_per_year,
            metric_keys=metric_keys,
        )
        rows.append(stats)
        index.append(col)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows, index=index)


def compute_equity_stats_with_exposure(
    equity: Union[pd.Series, Sequence[float]],
    exposure: Optional[Union[pd.Series, Sequence[float]]] = None,
    *,
    name: str = "PORTFOLIO",
    base_periods_per_year: float = 365.0,
) -> Dict[str, pd.Series]:
    """
    Convenience helper to compute both calendar-based and
    exposure-adjusted stats for a single equity series.

    Parameters
    ----------
    equity:
        Equity curve in dollars.
    exposure:
        Optional exposure series (e.g. Combined exposure in % from
        RealTest exports). When provided, the helper computes an
        "effective" periods_per_year based on the fraction of days
        where |exposure| > 0 and uses that for the second stats view.
    name:
        Strategy/portfolio name to tag the synthetic results dict.
    base_periods_per_year:
        Calendar periods per year (default 365.0).

    Returns
    -------
    dict
        A dict with:
            - "calendar": stats Series using ``base_periods_per_year``.
            - "effective": stats Series using an adjusted
              ``periods_per_year`` based on active exposure days
              (falls back to calendar if ``exposure`` is None or
              has no non-zero days).
    """
    if isinstance(equity, pd.Series):
        eq = equity
    else:
        eq = pd.Series(equity)

    res = _results_from_equity(eq, name=name)

    # Calendar-based stats
    stats_calendar = calculate_stats(
        res,
        periods_per_year=int(round(base_periods_per_year)),
    )

    # Exposure-adjusted stats: derive effective periods_per_year
    if exposure is None:
        stats_effective = stats_calendar
    else:
        if isinstance(exposure, pd.Series):
            exp_series = exposure
        else:
            exp_series = pd.Series(exposure)
        if len(exp_series) != len(eq):
            exp_series = exp_series.reindex(eq.index)
        active_days = int((exp_series.abs() > 1e-9).sum())
        if active_days <= 0:
            stats_effective = stats_calendar
        else:
            ppy_eff = int(
                round(base_periods_per_year * len(eq) / float(active_days))
            )
            if ppy_eff <= 0:
                ppy_eff = int(round(base_periods_per_year))
            stats_effective = calculate_stats(
                res,
                periods_per_year=ppy_eff,
            )

    return {"calendar": stats_calendar, "effective": stats_effective}


# ---------------------------------------------------------------------------
# PhotonTest results -> metrics, choosing equity source
# ---------------------------------------------------------------------------


def compute_photontest_stats_from_results(
    results: Iterable[Dict[str, Any]],
    periods_per_year: int = 365,
    metric_keys: Optional[Sequence[str]] = None,
    use_equity_rtstats: bool = True,
    use_equity_tweq: bool = False,
) -> pd.DataFrame:
    """
    Compute PT-style metrics for a list of PhotonTest result dicts.

    This mirrors the PortfolioReport logic but is usable standalone and
    lets callers choose which equity curve to use:

    - ``use_equity_rtstats``: prefer ``equity_curve_rtstats`` when present.
    - ``use_equity_tweq``: prefer ``equity_curve_tweq`` when present.

    When both flags are False, the raw ``equity_curve`` field is used.
    """
    rows: List[pd.Series] = []
    index: List[str] = []

    for res in results:
        name = res.get("strategy_name") or res.get("name") or "Unknown"
        metrics_input: Dict[str, Any] = dict(res)

        if use_equity_rtstats and "equity_curve_rtstats" in res:
            eq_rt = np.asarray(res.get("equity_curve_rtstats") or [], dtype=float)
            if eq_rt.size > 1:
                metrics_input["equity_curve"] = eq_rt.tolist()
                metrics_input["initial_capital"] = float(eq_rt[0])
                metrics_input["final_equity"] = float(eq_rt[-1])
        elif use_equity_tweq and "equity_curve_tweq" in res:
            eq_t = np.asarray(res.get("equity_curve_tweq") or [], dtype=float)
            if eq_t.size > 1:
                metrics_input["equity_curve"] = eq_t.tolist()
                metrics_input["initial_capital"] = float(eq_t[0])
                metrics_input["final_equity"] = float(eq_t[-1])

        if metrics_input.get("equity_curve") is not res.get("equity_curve"):
            metrics_input.pop("equity_curve_percent", None)  # the chosen curve is the base
        stats = calculate_stats(
            metrics_input,
            periods_per_year=periods_per_year,
            metric_keys=metric_keys,
        )
        rows.append(stats)
        index.append(str(name))

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows, index=index)


@dataclass
class StatsComparison:
    """Container for RT vs PT stats comparison tables."""

    rt_stats: pd.DataFrame
    pt_stats: pd.DataFrame
    joined: pd.DataFrame


def compare_realtest_and_photontest_stats(
    rt_equity_df: pd.DataFrame,
    pt_results: Iterable[Dict[str, Any]],
    *,
    periods_per_year: int = 365,
    metric_keys: Optional[Sequence[str]] = None,
    rt_include_columns: Optional[Sequence[str]] = None,
    pt_use_equity_rtstats: bool = True,
    pt_use_equity_tweq: bool = False,
) -> StatsComparison:
    """
    High-level helper: compute PT-style metrics for RT and PT and
    return aligned tables for direct comparison.

    The ``joined`` DataFrame uses a MultiIndex on the columns:
        (metric_name, source)
    where ``source`` is either ``'RT'`` or ``'PT'``.
    """
    rt_stats = compute_realtest_stats_from_equity_df(
        rt_equity_df,
        periods_per_year=periods_per_year,
        metric_keys=metric_keys,
        include_columns=rt_include_columns,
    )
    pt_stats = compute_photontest_stats_from_results(
        pt_results,
        periods_per_year=periods_per_year,
        metric_keys=metric_keys,
        use_equity_rtstats=pt_use_equity_rtstats,
        use_equity_tweq=pt_use_equity_tweq,
    )

    # Align on row index (strategy / portfolio names)
    common_index = sorted(set(rt_stats.index) & set(pt_stats.index))
    rt_aligned = rt_stats.loc[common_index]
    pt_aligned = pt_stats.loc[common_index]

    # Build a MultiIndex column layout: (metric, source)
    cols: List[Tuple[str, str]] = []
    data: Dict[Tuple[str, str], Any] = {}
    for source_name, src_df in (("RT", rt_aligned), ("PT", pt_aligned)):
        for col in src_df.columns:
            key = (col, source_name)
            cols.append(key)
            data[key] = src_df[col]

    if not cols:
        joined = pd.DataFrame(index=common_index)
    else:
        joined = pd.DataFrame(data, index=common_index)
        joined = joined.reindex(columns=cols)

    return StatsComparison(rt_stats=rt_stats, pt_stats=pt_stats, joined=joined)


# ---------------------------------------------------------------------------
# Trade-list based comparison helpers
# ---------------------------------------------------------------------------

def normalize_realtest_trades(
    trades_df: pd.DataFrame,
    *,
    initial_capital: float = 100000.0,
) -> pd.DataFrame:
    """
    Normalize a RealTest tradelist DataFrame to a common schema.

    Expected RT columns (case-sensitive):
        - 'Strategy'
        - 'Symbol'
        - 'Side'      ('Long' / 'Short')
        - 'DateIn'
        - 'DateOut'
        - 'Profit'    (dollar PnL)

    Returns a DataFrame with columns:
        ['strategy', 'symbol', 'side', 'entry_date', 'exit_date', 'pnl']
    where dates are pandas Timestamps and side is +1 for long, -1 for short.

    We do not attempt to reconstruct mark-to-market equity; instead, this
    provides a symmetric trade-level view that can be applied to both RT
    and PT tradelists.
    """
    df = trades_df.copy()

    required = ["Strategy", "Symbol", "Side", "DateIn", "DateOut", "Profit"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"RealTest tradelist is missing required columns: {missing}")

    df["entry_date"] = pd.to_datetime(df["DateIn"], errors="coerce")
    df["exit_date"] = pd.to_datetime(df["DateOut"], errors="coerce")
    side_map = {"Long": 1, "Short": -1}
    df["side_norm"] = df["Side"].map(side_map).fillna(0).astype(int)

    # Profit values may appear as strings like "$123.45" or "($44.80)".
    # Normalize by stripping "$" and "," and converting parentheses to
    # a leading minus sign before parsing as float.
    profit_raw = df["Profit"].astype(str)
    profit_clean = profit_raw.str.replace(r"[\$,]", "", regex=True)
    # Replace surrounding parentheses with a minus sign
    profit_clean = profit_clean.str.replace(
        r"^\((.*)\)$", r"-\1", regex=True
    )
    profit_vals = pd.to_numeric(profit_clean, errors="coerce").fillna(0.0)

    def _parse_number(column: str) -> pd.Series:
        if column not in df.columns:
            return pd.Series([np.nan] * len(df), index=df.index, dtype=float)
        raw = df[column].astype(str).str.strip()
        clean = raw.str.replace(r"[\$,]", "", regex=True)
        clean = clean.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        clean = clean.replace({"": np.nan, "n/a": np.nan, "nan": np.nan})
        return pd.to_numeric(clean, errors="coerce")

    def _parse_percent(column: str) -> pd.Series:
        if column not in df.columns:
            return pd.Series([np.nan] * len(df), index=df.index, dtype=float)
        raw = df[column].astype(str).str.strip()
        clean = raw.str.replace("%", "", regex=False)
        clean = clean.replace({"": np.nan, "n/a": np.nan, "nan": np.nan})
        return pd.to_numeric(clean, errors="coerce") / 100.0

    norm = pd.DataFrame(
        {
            "strategy": df["Strategy"].astype(str),
            "symbol": df["Symbol"].astype(str),
            "side": df["side_norm"],
            "entry_date": df["entry_date"],
            "exit_date": df["exit_date"],
            "pnl": profit_vals,
            "trade_num": _parse_number("Trade"),
            "qty_in": _parse_number("QtyIn"),
            "qty_out": _parse_number("QtyOut"),
            "entry_price": _parse_number("PriceIn"),
            "exit_price": _parse_number("PriceOut"),
            "fraction": _parse_percent("Fraction"),
            "size": _parse_number("Size"),
            "bars": _parse_number("Bars"),
            "reason": df["Reason"].astype(str) if "Reason" in df.columns else "",
        }
    )
    # Drop obviously invalid rows
    norm = norm.dropna(subset=["entry_date", "exit_date"])
    return norm


class TradeNormalizationError(ValueError):
    """A selected trade field could not be normalized without inventing evidence."""

    def __init__(
        self,
        message: str,
        *,
        field: str,
        result_index: int,
        trade_index: int,
        strategy: str,
        symbol: str,
        entry_date: str,
    ) -> None:
        def _bounded_context(value: Any) -> str:
            return "".join(
                char if char.isprintable() else "?" for char in str(value)
            )[:80]

        self.field = _bounded_context(field)
        self.result_index = int(result_index)
        self.trade_index = int(trade_index)
        self.strategy = _bounded_context(strategy)
        self.symbol = _bounded_context(symbol)
        self.entry_date = _bounded_context(entry_date)
        super().__init__(
            f"{message}: selected PnL field {self.field!r}; "
            f"result_index={self.result_index}; trade_index={self.trade_index}; "
            f"strategy={self.strategy!r}; symbol={self.symbol!r}; "
            f"entry_date={self.entry_date!r}"
        )


def normalize_photontest_trades_from_results(
    results: Iterable[Dict[str, Any]],
    *,
    pnl_field: str = "pnl",
) -> pd.DataFrame:
    """
    Normalize PhotonTest trades from a list of results dicts to the same
    schema as ``normalize_realtest_trades``.

    PT trade dicts are expected to contain:
        - 'strategy_name'
        - 'symbol'
        - 'side'            ('long' / 'short')
        - 'entry_date'      (integer bar index or timestamp-like)
        - 'exit_date'
        - the requested ``pnl_field`` (``'pnl'`` by default)

    Dates are kept as-is; if they are integer bar indices, downstream
    callers can choose whether to treat them as period indices or map
    them to actual timestamps.
    """
    records: List[Dict[str, Any]] = []

    if not isinstance(pnl_field, str) or not pnl_field.strip():
        raise TradeNormalizationError(
            "selected PnL field must be a nonempty string",
            field=str(pnl_field),
            result_index=-1,
            trade_index=-1,
            strategy="",
            symbol="",
            entry_date="",
        )

    def _float_or_nan(value: Any) -> float:
        if value is None:
            return float("nan")
        try:
            return float(value)
        except Exception:
            return float("nan")

    missing = object()

    for result_index, res in enumerate(results):
        if not isinstance(res, Mapping):
            raise TradeNormalizationError(
                "result row must be a mapping",
                field=pnl_field,
                result_index=result_index,
                trade_index=-1,
                strategy="",
                symbol="",
                entry_date="",
            )
        name = res.get("strategy_name") or res.get("name") or "Unknown"
        trades = res.get("trades")
        if trades is None:
            trades = []
        elif isinstance(trades, (str, bytes, Mapping)) or not isinstance(
            trades, Iterable
        ):
            raise TradeNormalizationError(
                "trades container must be an iterable of mappings",
                field=pnl_field,
                result_index=result_index,
                trade_index=-1,
                strategy=str(name),
                symbol="",
                entry_date="",
            )
        for trade_index, t in enumerate(trades):
            if not isinstance(t, Mapping):
                raise TradeNormalizationError(
                    "trade row must be a mapping",
                    field=pnl_field,
                    result_index=result_index,
                    trade_index=trade_index,
                    strategy=str(name),
                    symbol="",
                    entry_date="",
                )
            symbol = str(t.get("symbol", ""))
            entry_date = t.get("entry_date")
            selected_pnl = t.get(pnl_field, missing)
            if selected_pnl is missing:
                failure = "missing selected PnL"
            elif isinstance(selected_pnl, (bool, np.bool_)):
                failure = "boolean selected PnL is invalid"
            else:
                try:
                    selected_pnl = float(selected_pnl)
                except (TypeError, ValueError, OverflowError):
                    failure = "selected PnL is not float-convertible"
                else:
                    failure = "selected PnL is nonfinite" if not np.isfinite(selected_pnl) else ""
            if failure:
                raise TradeNormalizationError(
                    failure,
                    field=pnl_field,
                    result_index=result_index,
                    trade_index=trade_index,
                    strategy=str(name),
                    symbol=symbol,
                    entry_date=str(entry_date),
                )
            side_raw = str(t.get("side", "")).lower()
            if side_raw.startswith("long"):
                side_val = 1
            elif side_raw.startswith("short"):
                side_val = -1
            else:
                side_val = 0
            records.append(
                {
                    "strategy": str(name),
                    "symbol": symbol,
                    "side": side_val,
                    "entry_date": entry_date,
                    "exit_date": t.get("exit_date"),
                    "pnl": selected_pnl,
                    "pnl_before_funding": _float_or_nan(t.get("pnl")),
                    "funding_accrual": _float_or_nan(t.get("funding_accrual")),
                    "entry_commission": _float_or_nan(t.get("entry_commission")),
                    "exit_commission": _float_or_nan(t.get("exit_commission")),
                    "total_commission": (
                        _float_or_nan(t.get("entry_commission"))
                        + _float_or_nan(t.get("exit_commission"))
                    ),
                    "entry_kind": str(t.get("entry_kind", "") or ""),
                    "exit_kind": str(t.get("exit_kind", "") or ""),
                    "partial": (
                        bool(t.get("partial")) if "partial" in t else pd.NA
                    ),
                    "entry_price": _float_or_nan(t.get("entry_price")),
                    "exit_price": _float_or_nan(t.get("exit_price")),
                    "raw_entry_price": _float_or_nan(t.get("raw_entry_price")),
                    "raw_exit_price": _float_or_nan(t.get("raw_exit_price")),
                    "shares": _float_or_nan(t.get("shares")),
                    "qty_in": _float_or_nan(t.get("qty_in")),
                    "qty_out": _float_or_nan(t.get("qty_out")),
                    "bars_held": _float_or_nan(t.get("bars_held")),
                    "allocation_basis": _float_or_nan(t.get("allocation_basis")),
                    "fraction": _float_or_nan(t.get("fraction")),
                    "point_value": _float_or_nan(t.get("point_value")) if t.get("point_value") is not None else 1.0,
                    "slippage": _float_or_nan(t.get("slippage")),
                }
            )
    if not records:
        return pd.DataFrame(
            columns=[
                "strategy",
                "symbol",
                "side",
                "entry_date",
                "exit_date",
                "pnl",
                "pnl_before_funding",
                "funding_accrual",
                "entry_commission",
                "exit_commission",
                "total_commission",
                "entry_kind",
                "exit_kind",
                "partial",
                "entry_price",
                "exit_price",
                "raw_entry_price",
                "raw_exit_price",
                "shares",
                "qty_in",
                "qty_out",
                "bars_held",
                "allocation_basis",
                "fraction",
                "point_value",
                "slippage",
            ]
        )
    return pd.DataFrame.from_records(records)


def build_equity_from_trades(
    trades: pd.DataFrame,
    initial_capital: float,
    *,
    use_exit_date: bool = True,
) -> pd.Series:
    """
    Construct a simple equity curve from a tradelist.

    The intent is not to re-create RealTest's daily mark-to-market path,
    but to provide a *symmetric* trade-level view:

        equity_t = initial_capital + cumulative sum of PnL for trades
                    whose chosen date (entry or exit) <= t.

    By default, PnL is realised on ``exit_date``.  This function expects
    a normalized tradelist with at least:
        - 'entry_date'
        - 'exit_date'
        - 'pnl'
    """
    if trades.empty:
        return pd.Series([initial_capital])

    date_col = "exit_date" if use_exit_date else "entry_date"
    if date_col not in trades.columns:
        raise ValueError(f"trades DataFrame must contain '{date_col}'")

    # Sort trades by the chosen date and aggregate PnL per unique date.
    df = trades.copy()
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col)
    grouped = df.groupby(date_col)["pnl"].sum().sort_index()

    # For trade-level equity we track steps in abstract "periods". To keep
    # things simple and symmetric between RT and PT, we ignore the actual
    # timestamps here and use an integer index. The first point is the
    # initial capital before any trade PnL is realised.
    equity_vals = [float(initial_capital)]
    cur = float(initial_capital)
    for pnl in grouped:
        cur += float(pnl)
        equity_vals.append(cur)

    equity = pd.Series(equity_vals, index=range(len(equity_vals)))
    equity.name = "equity"
    return equity


def compute_stats_from_trades(
    trades: pd.DataFrame,
    initial_capital: float,
    *,
    periods_per_year: int = 252,
    use_exit_date: bool = True,
    name: str = "PORTFOLIO",
) -> pd.Series:
    """
    Compute PT-style metrics from a tradelist-only equity curve.

    This builds a trade-level equity curve via ``build_equity_from_trades``
    and then runs the usual ``calculate_stats`` on it.

    Because this ignores mark-to-market between trades, the resulting
    metrics will not match RealTest's internal daily stats exactly, but
    they *will* be directly comparable between RT and PT when both are
    fed through the same pipeline.
    """
    equity = build_equity_from_trades(
        trades=trades,
        initial_capital=initial_capital,
        use_exit_date=use_exit_date,
    )
    res = _results_from_equity(equity, name=name)
    return calculate_stats(res, periods_per_year=periods_per_year)


def compute_realtest_portfolio_stats_from_tradelist(
    path: PathLike,
    *,
    initial_capital: float = 100000.0,
    periods_per_year: int = 252,
    use_exit_date: bool = True,
) -> pd.Series:
    """
    Convenience wrapper: compute portfolio-level stats from a RealTest
    tradelist CSV.

    This uses the same trade-based equity construction as
    ``compute_stats_from_trades`` and therefore provides a symmetric
    comparison point to PhotonTest tradelist stats.
    """
    raw = pd.read_csv(path)
    trades = normalize_realtest_trades(raw, initial_capital=initial_capital)
    # Aggregate across all strategies to obtain portfolio-level PnL
    portfolio_trades = trades.copy()
    return compute_stats_from_trades(
        portfolio_trades,
        initial_capital=initial_capital,
        periods_per_year=periods_per_year,
        use_exit_date=use_exit_date,
        name="PORTFOLIO",
    )


def compute_photontest_portfolio_stats_from_tradelist(
    results: Iterable[Dict[str, Any]],
    *,
    initial_capital: float,
    periods_per_year: int = 252,
    use_exit_date: bool = True,
) -> pd.Series:
    """
    Convenience wrapper: compute portfolio-level stats from PhotonTest
    trades extracted from engine ``results``.

    Internally this follows the same pathway as the RealTest helper:
    normalize tradelist -> build trade-level equity -> calculate_stats.
    """
    trades = normalize_photontest_trades_from_results(results)
    portfolio_trades = trades.copy()
    return compute_stats_from_trades(
        portfolio_trades,
        initial_capital=initial_capital,
        periods_per_year=periods_per_year,
        use_exit_date=use_exit_date,
        name="PORTFOLIO",
    )


def _map_bar_index_or_date(values: pd.Series, dates: "pd.Index | None") -> pd.Series:
    """Resolve a column that may hold bar indices, timestamps, or a mix of both.

    PhotonTest tradelists report bar indices; RealTest reports dates. A column that
    silently carries whichever it happened to get is the source of the `exit_date_pt`
    reporting defect, where a match table showed `2356` beside `2026-06-11` and made a
    one-day timing difference look like a six-week one.
    """
    # A datetime column is never a bar index, and must not be routed through the numeric
    # branch: `pd.to_numeric` on datetime64 succeeds, returning epoch nanoseconds, so a real
    # timestamp would be classified as an out-of-range bar number and become NaT. The
    # reconciliation suite caught exactly that.
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce")

    idx = pd.to_datetime(pd.Index(dates), errors="coerce") if dates is not None else pd.DatetimeIndex([])
    numeric = pd.to_numeric(values, errors="coerce")
    is_bar = numeric.notna() & (numeric % 1 == 0) & (numeric >= 0) & (numeric < len(idx))

    mapped = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if bool(is_bar.any()):
        positions = numeric[is_bar].astype("int64")
        mapped.loc[is_bar] = positions.map(lambda i: idx[int(i)])

    # A number that is not a usable bar index is not a timestamp either. Letting pandas
    # parse it would read it as nanoseconds since the epoch, so bar 2356 with no date
    # index becomes 1970-01-01 — a wrong date that looks like a real one. NaT says
    # "unknown", which is what it is.
    parseable = ~is_bar & numeric.isna()
    if bool(parseable.any()):
        mapped = mapped.fillna(pd.to_datetime(values.where(parseable, None), errors="coerce"))
    return mapped


def build_trade_match_table(
    rt_trades: pd.DataFrame,
    pt_trades: pd.DataFrame,
    *,
    symbol_col_rt: str = "Symbol",
    symbol_col_pt: str = "symbol",
    datein_col_rt: str = "DateIn",
    datein_col_pt: str = "entry_date",
) -> pd.DataFrame:
    """
    Build a joined table marking which trades are present in RT only,
    PT only, or both, keyed by (Symbol, DateIn).

    Both inputs should already be filtered to a specific strategy.
    """
    rt = rt_trades.copy()
    pt = pt_trades.copy()

    rt["entry_date_key"] = pd.to_datetime(rt[datein_col_rt])
    pt["entry_date_key"] = pd.to_datetime(pt[datein_col_pt], unit="D", errors="ignore")

    rt_key_cols = [symbol_col_rt, "entry_date_key"]
    pt_key_cols = [symbol_col_pt, "entry_date_key"]

    rt_small = rt.set_index(rt_key_cols)
    pt_small = pt.set_index(pt_key_cols)

    joined = rt_small.join(
        pt_small,
        how="outer",
        lsuffix="_rt",
        rsuffix="_pt",
    )

    def _side(row: pd.Series) -> str:
        has_rt = not row.filter(like="_rt").isna().all()
        has_pt = not row.filter(like="_pt").isna().all()
        if has_rt and has_pt:
            return "both"
        if has_rt:
            return "rt_only"
        if has_pt:
            return "pt_only"
        return "none"

    joined["match_side"] = joined.apply(_side, axis=1)
    return joined.reset_index()


def build_trade_match_table_with_pt_dates(
    rt_trades: pd.DataFrame,
    pt_trades: pd.DataFrame,
    *,
    pt_dates: "pd.Index | list | None" = None,
    # Use normalized column names by default (works with normalize_* helpers)
    strategy_col_rt: str = "strategy",
    strategy_col_pt: str = "strategy",
    symbol_col_rt: str = "symbol",
    symbol_col_pt: str = "symbol",
    datein_col_rt: str = "entry_date",
    datein_col_pt: str = "entry_date",
) -> pd.DataFrame:
    """
    Build a joined table marking which trades are present in RT only, PT only,
    or both, keyed by (strategy, symbol, entry_date).

    Unlike `build_trade_match_table`, this helper supports PhotonTest tradelists
    where `entry_date` is an **integer bar index** by mapping it to actual
    timestamps using `pt_dates` (typically the cache/universe date index).

    Parameters
    ----------
    rt_trades, pt_trades:
        RealTest/PhotonTest tradelists. These can be full multi-strategy tables;
        the key includes `strategy` to avoid collisions.
    pt_dates:
        Date index for mapping PT bar indices to timestamps. If None, PT dates are
        parsed via `pd.to_datetime` (works when PT already stores timestamps).
    """
    rt = rt_trades.copy()
    pt = pt_trades.copy()
    rt["entry_date_key"] = _map_bar_index_or_date(rt[datein_col_rt], pt_dates)
    pt["entry_date_key"] = _map_bar_index_or_date(pt[datein_col_pt], pt_dates)

    rt_key_cols = [strategy_col_rt, symbol_col_rt, "entry_date_key"]
    pt_key_cols = [strategy_col_pt, symbol_col_pt, "entry_date_key"]

    def _side(row: pd.Series) -> str:
        has_rt = not row.filter(like="_rt").isna().all()
        has_pt = not row.filter(like="_pt").isna().all()
        if has_rt and has_pt:
            return "both"
        if has_rt:
            return "rt_only"
        if has_pt:
            return "pt_only"
        return "none"

    def _join(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        joined_ = left.set_index(rt_key_cols).join(
            right.set_index(pt_key_cols), how="outer", lsuffix="_rt", rsuffix="_pt"
        )
        joined_["match_side"] = (
            joined_.apply(_side, axis=1) if len(joined_) else pd.Series(dtype=object)
        )
        return joined_.reset_index()

    # Rows whose entry key would not resolve are held out of the join.
    #
    # pandas joins NaT to NaT, so leaving them in produces a Cartesian product of spurious
    # `both` rows: two unresolvable RealTest entries against two unresolvable Photon entries
    # became four confident matches in a probe. That is worse than the raw-index reporting
    # defect this normalisation was introduced to fix, because it corrupts the presence
    # counts a reconciliation gate is built on. An unresolvable entry date cannot be shown to
    # match anything, so it is reported one-sided — which is the honest answer.
    rt_ok = rt["entry_date_key"].notna()
    pt_ok = pt["entry_date_key"].notna()
    frames = [_join(rt[rt_ok], pt[pt_ok])]
    if not bool(rt_ok.all()):
        frames.append(_join(rt[~rt_ok], pt.iloc[:0]))
    if not bool(pt_ok.all()):
        frames.append(_join(rt.iloc[:0], pt[~pt_ok]))

    out = (
        frames[0]
        if len(frames) == 1
        else pd.concat(frames, ignore_index=True, sort=False)
    )

    # Photon reports bar indices; reading one straight against a RealTest date is what
    # produced a wrong mechanism claim in a reconciliation report (`2356` vs `2026-06-11`
    # read as six weeks when it was one day). Resolve them here rather than leaving three
    # downstream scripts to each re-derive it. Raw columns are untouched, so existing
    # consumers — including those that parse the raw value as an index — keep working.
    for raw, mapped in (
        ("entry_date_pt", "entry_date_pt_mapped"),
        ("exit_date_pt", "exit_date_pt_mapped"),
    ):
        if raw in out.columns:
            out[mapped] = _map_bar_index_or_date(out[raw], pt_dates)

    return out
