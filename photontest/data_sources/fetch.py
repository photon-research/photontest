"""P4 (Part A): external data fetch for PIT fundamentals / events / corporate actions.

Thin provider adapters that return tables in the EXACT shape the matching `normalize_*` expects
(`fundamentals.normalize_fundamentals`, `events.normalize_events`,
`corporate_actions.normalize_corporate_actions`), so the output flows straight into the PIT builders
and `feature_provider.enrich_ohlcv_df`.

Design for testability + safety:
- Each fetcher takes an injectable `ticker_factory(symbol) -> ticker_obj`; the default lazily imports
  yfinance (`yf.Ticker`). Tests pass a fake factory returning a stub with the few attributes used, so
  the whole module is exercised OFFLINE (no network in CI).
- Per-symbol try/except: a bad/empty symbol is skipped and recorded in a `FetchReport`
  (fetched / empty / failed counts + failures), never raising — a partial provider outage degrades to
  fewer features, not a crashed backtest (mirrors the funding-backfill fail-safe).

yfinance is the conservative default provider for equities; the protocol is provider-agnostic so a
CCXT / CSV / vendor adapter can be dropped in by supplying a different `ticker_factory` (or a different
fetcher with the same `.fetch()` contract).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

TickerFactory = Callable[[str], Any]


def _default_ticker_factory() -> TickerFactory:
    import yfinance as yf  # lazy: only needed for live fetches, not for tests/imports
    return lambda symbol: yf.Ticker(symbol)


@dataclass
class FetchReport:
    fetched: list = field(default_factory=list)   # symbols that yielded >=1 row
    empty: list = field(default_factory=list)     # symbols with no data
    failed: list = field(default_factory=list)    # symbols that raised
    errors: dict = field(default_factory=dict)    # symbol -> error string

    def record_ok(self, sym: str, n_rows: int) -> None:
        (self.fetched if n_rows > 0 else self.empty).append(sym)

    def record_fail(self, sym: str, exc: Exception) -> None:
        self.failed.append(sym)
        self.errors[sym] = str(exc)

    def as_dict(self) -> dict:
        return {"fetched": list(self.fetched), "empty": list(self.empty),
                "failed": list(self.failed), "errors": dict(self.errors)}


def _ny_date(value) -> pd.Timestamp:
    from .events import ny_session_dates

    return ny_session_dates([value])[0]


class YFinanceFundamentals:
    """Fetch sector / industry / market_cap as of today.

    yfinance `.info` is a snapshot of today's values (no history), so each row is stamped at the
    fetch date (New York) — the as-of forward fill in build_pit_fundamentals makes it visible from
    that date onward, never earlier. For historical fundamentals, supply a provider with history
    via the same `.fetch()` contract."""

    _FIELD_MAP = {"sector": "sector", "industry": "industry", "market_cap": "marketCap"}

    def __init__(self, ticker_factory: Optional[TickerFactory] = None):
        self._factory = ticker_factory

    def fetch(self, symbols: Sequence[str], *,
              fields: Sequence[str] = ("sector", "industry", "market_cap")) -> "tuple[pd.DataFrame, FetchReport]":
        factory = self._factory or _default_ticker_factory()
        report = FetchReport()
        rows = []
        asof = _ny_date(pd.Timestamp.now(tz="UTC"))
        for sym in symbols:
            try:
                info = getattr(factory(sym), "info", None) or {}
                row = {"date": asof, "symbol": str(sym)}
                got = 0
                for f in fields:
                    key = self._FIELD_MAP.get(f, f)
                    val = info.get(key) if isinstance(info, dict) else None
                    if val is not None:
                        row[f] = val
                        got += 1
                if got > 0:
                    rows.append(row)
                report.record_ok(sym, got)
            except Exception as exc:  # noqa: BLE001 - per-symbol fail-safe
                report.record_fail(sym, exc)
        cols = ["date", "symbol", *fields]
        df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
        return df, report


class YFinanceEvents:
    """Fetch earnings dates -> (earnings_date, symbol) rows, filtered to [start, end].

    Each date is the New York session date of the release (yfinance stamps the time of day)."""

    def __init__(self, ticker_factory: Optional[TickerFactory] = None):
        self._factory = ticker_factory

    def fetch(self, symbols: Sequence[str], *, start: Optional[str] = None,
              end: Optional[str] = None) -> "tuple[pd.DataFrame, FetchReport]":
        factory = self._factory or _default_ticker_factory()
        report = FetchReport()
        rows = []
        lo = pd.Timestamp(start) if start else None
        hi = pd.Timestamp(end) if end else None
        for sym in symbols:
            try:
                tk = factory(sym)
                getter = getattr(tk, "get_earnings_dates", None)
                ed = getter() if callable(getter) else getattr(tk, "earnings_dates", None)
                dates = []
                if ed is not None and len(ed) > 0:
                    idx = ed.index if hasattr(ed, "index") else ed
                    for d in idx:
                        ts = _ny_date(d)
                        if (lo is None or ts >= lo) and (hi is None or ts <= hi):
                            dates.append(ts)
                for ts in dates:
                    rows.append({"earnings_date": ts, "symbol": str(sym)})
                report.record_ok(sym, len(dates))
            except Exception as exc:  # noqa: BLE001
                report.record_fail(sym, exc)
        df = pd.DataFrame(rows, columns=["earnings_date", "symbol"]) if rows \
            else pd.DataFrame(columns=["earnings_date", "symbol"])
        return df, report


class YFinanceCorpActions:
    """Fetch splits + dividends -> long-form (date, symbol, action_type, value) rows in [start, end].

    Dates are New York session dates. Yahoo divides each dividend by every later split; the
    amounts here are multiplied back, so a dividend is the cash per share actually paid then,
    matching the raw-price separate-actions path."""

    def __init__(self, ticker_factory: Optional[TickerFactory] = None):
        self._factory = ticker_factory

    def fetch(self, symbols: Sequence[str], *, start: Optional[str] = None,
              end: Optional[str] = None) -> "tuple[pd.DataFrame, FetchReport]":
        factory = self._factory or _default_ticker_factory()
        report = FetchReport()
        rows = []
        lo = pd.Timestamp(start) if start else None
        hi = pd.Timestamp(end) if end else None

        def _in_range(ts: pd.Timestamp) -> bool:
            return (lo is None or ts >= lo) and (hi is None or ts <= hi)

        for sym in symbols:
            try:
                tk = factory(sym)
                got = 0
                splits = getattr(tk, "splits", None)
                all_splits = []
                if splits is not None and len(splits) > 0:
                    for d, ratio in splits.items():
                        ts = _ny_date(d)
                        if float(ratio) > 0.0:
                            all_splits.append((ts, float(ratio)))
                            if _in_range(ts):
                                rows.append({"date": ts, "symbol": str(sym),
                                             "action_type": "split", "value": float(ratio)})
                                got += 1
                divs = getattr(tk, "dividends", None)
                if divs is not None and len(divs) > 0:
                    for d, amt in divs.items():
                        ts = _ny_date(d)
                        if _in_range(ts) and float(amt) >= 0.0:
                            later = [ratio for split_ts, ratio in all_splits if split_ts > ts]
                            rows.append({"date": ts, "symbol": str(sym), "action_type": "dividend",
                                         "value": float(amt) * float(np.prod(later))})
                            got += 1
                report.record_ok(sym, got)
            except Exception as exc:  # noqa: BLE001
                report.record_fail(sym, exc)
        cols = ["date", "symbol", "action_type", "value"]
        df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
        return df, report
