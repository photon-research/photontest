"""A benchmark picked after the run: one symbol bought and held next to a stored run.

Prices are read locally only (the run's own data file, saved Yahoo prices, then PhotonData), never downloaded.
The symbol is bought at its first close on or after the buy day, on a day the run has, then held.
The buy day is the session of the first entry for a run with RealTest accounting, which counts from
there, and the first session for other runs. Statistics hold the run's starting money up to that
close; the drawn line starts there.

Statistics come from the function the run's own window statistics use (``run_stats._calculate``),
on a stand-in run whose equity is the benchmark line, so both sides are measured the same way.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pandas as pd

from photondesk.services.bars_service import _COL_MAP, _pick
from photondesk.services.run_stats import (
    has_cash_flows,
    StatsInputError,
    _calculate,
    _day,
    intraday_bar_fields,
    primary_curve_key,
    window_accounting,
    window_indices,
)

logger = logging.getLogger(__name__)

SYMBOL_PATTERN = r"^[$^A-Za-z0-9][A-Za-z0-9.^$=_-]{0,31}$"
METRIC_KEYS = ("NetProfit", "TotalReturnPct", "CAGR", "MaxDD", "Volatility", "Sharpe", "Sortino", "MAR")
# A session without its own close may use one at most this old; a purchase may wait as long.
_MAX_AGE = np.timedelta64(7, "D")
# The names the engine reads dividends and splits from, in any case.
_DIVIDEND_COLUMNS = {"dividend", "dividends", "div"}
_SPLIT_COLUMNS = {"split_ratio", "split"}
# Dividend-adjusted stores only; Polygon's closes are adjusted for splits alone. EODHD goes
# first: the default store misses the dividend on some ex-dates.
_PHOTONDATA_READS = (
    ("PhotonData (EODHD)", {"source": "eodhd"}),
    ("PhotonData", {}),
    ("PhotonData (crypto)", {"market": "crypto"}),
)

_MAX_CSV_BYTES = 100_000_000

_CACHE_MAX = 16
_CACHE_SECONDS = 600  # prices added to a local store show up after this
_cache: OrderedDict[tuple, "_Line"] = OrderedDict()
_cache_lock = threading.Lock()


class _Unavailable(Exception):
    """No benchmark for this run or window; the text is shown to the user."""


@dataclass(frozen=True)
class _Grid:
    """The run's bars and its reporting sessions."""

    fields: dict[str, Any]  # what reporting_session_frame reads
    days: np.ndarray        # each session's date
    ends: np.ndarray        # each session's last bar
    session: np.ndarray     # each bar's session


@dataclass(frozen=True)
class _Line:
    """One symbol held next to one run."""

    source: str
    grid: _Grid
    buy_session: int
    price_days: np.ndarray
    purchase_bar: int | None  # None: no close on or after the buy day
    late: bool                # bought more than seven days after the buy day, level with the run
    curve: np.ndarray         # finite on every bar, for the statistics
    known: np.ndarray         # bars the statistics may use


def _run_grid(series: dict) -> _Grid:
    from photontest.metrics.intraday_aggregation import reporting_session_frame

    dates = list(series["dates"])
    intraday = bool(series.get("is_intraday"))
    bars = intraday_bar_fields(series) if intraday else {"bar_dates": [_day(d) for d in dates]}
    fields = {**bars, "is_intraday": intraday, "equity_curve": [1.0] * len(dates)}
    try:
        frame = reporting_session_frame(fields)
    except ValueError as exc:
        raise _Unavailable(f"A benchmark cannot be lined up with this run: {exc}.") from exc
    ends = frame["bar_index"].to_numpy()
    return _Grid(
        fields=fields,
        days=frame["session_key"].to_numpy(dtype="datetime64[D]"),
        ends=ends,
        session=np.searchsorted(ends, np.arange(len(dates))),
    )


def _buy_session(series: dict, grid: _Grid) -> int:
    accounting = series.get("realtest_accounting")
    if not accounting:
        return 0
    first = accounting.get("realtest_first_entry_date")
    stamps = pd.DatetimeIndex(grid.fields["bar_dates"])
    if first is None:
        bar = len(stamps)
    elif not grid.fields["is_intraday"]:
        bar = int(stamps.searchsorted(pd.Timestamp(_day(first))))
    else:
        bar = int(stamps.searchsorted(_in_zone(pd.DatetimeIndex([first]), stamps.tz)[0]))
    if bar >= len(stamps):
        raise _Unavailable("This run made no trades, so there is no day to buy the benchmark.")
    return int(grid.session[bar])


def _in_zone(stamps: pd.DatetimeIndex, zone: Any) -> pd.DatetimeIndex:
    if zone is None:
        return stamps if stamps.tz is None else stamps.tz_localize(None)
    if stamps.tz is None:
        return stamps.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
    return stamps.tz_convert(zone)


def _daily_closes(stamps: pd.DatetimeIndex, closes: Any, grid: _Grid) -> pd.Series:
    """The last close of each session day, by day.

    A bar between two bars of one run session belongs to that session (an overnight session
    carries the next date); any other bar belongs to its own date.
    """
    run_bars = pd.DatetimeIndex(grid.fields["bar_dates"])
    intraday = grid.fields["is_intraday"]
    stamps = _in_zone(stamps, run_bars.tz if intraday else None)
    values = pd.Series(pd.to_numeric(pd.Series(closes), errors="coerce").to_numpy(dtype=float), index=stamps)
    values = values[stamps.notna() & np.isfinite(values.to_numpy()) & (values.to_numpy() > 0)].sort_index(kind="stable")
    days = values.index.tz_localize(None).to_numpy().astype("datetime64[D]")
    if intraday and len(values):
        grid_ns, own_ns = run_bars.as_unit("ns").asi8, values.index.as_unit("ns").asi8
        before = np.searchsorted(grid_ns, own_ns, side="right") - 1
        after = np.searchsorted(grid_ns, own_ns, side="left")
        inside = (before >= 0) & (after < len(grid_ns))
        left = grid.session[np.maximum(before, 0)]
        right = grid.session[np.minimum(after, len(grid_ns) - 1)]
        days = np.where(inside & (left == right), grid.days[left], days)
    return pd.Series(values.to_numpy(), index=days).groupby(level=0).last()


def _read_run_file(path: Path, symbol: str, grid: _Grid, looked: list[str]) -> pd.Series | None:
    """The symbol's closes in the run's own parquet or CSV file."""
    import pyarrow.parquet as parquet

    csv = path.suffix.lower() == ".csv"
    if csv and path.stat().st_size > _MAX_CSV_BYTES:
        looked[-1] += " (not read: a CSV file this large takes too long)"
        return None
    header = list(pd.read_csv(path, nrows=0).columns) if csv else parquet.read_schema(path).names
    own = {name: name.casefold() if csv and name.casefold() in ("date", "symbol") else name for name in header}
    names = list(own.values())
    close = _pick(names, _COL_MAP["close"])
    if close is None or not {"date", "symbol"} <= set(names):
        return None
    dividends = [name for name in names if name.casefold() in _DIVIDEND_COLUMNS]
    splits = [name for name in names if name.casefold() in _SPLIT_COLUMNS]
    if csv:
        wanted = {"date", "symbol", close, *dividends, *splits}
        frame = pd.read_csv(path, usecols=lambda name: own[name] in wanted, dtype=str).rename(columns=own)
        frame = frame[frame["symbol"] == symbol]
        # 01/02/2020 can be read two ways; only year-first dates are certain.
        frame["date"] = pd.to_datetime(frame["date"], format="ISO8601")
    else:
        frame = parquet.read_table(
            path, columns=["date", close, *dividends, *splits], filters=[("symbol", "==", symbol)],
        ).to_pandas(ignore_metadata=True)
    for columns, neutral, what in ((dividends, (0,), "dividends"), (splits, (0, 1), "splits")):
        values = frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0)
        if not values.isin(neutral).all(axis=None):
            looked[-1] += f" (not used: its prices leave out {what})"
            return None
    return _daily_closes(pd.DatetimeIndex(pd.to_datetime(frame["date"])), frame[close], grid)


def _read_saved_yahoo(path: Path, grid: _Grid) -> pd.Series:
    """The closes a Yahoo script reads, adjusted for splits and dividends."""
    frame = pd.read_parquet(path, columns=["C"])
    return _daily_closes(pd.DatetimeIndex(frame.index), frame["C"], grid)


def _read_photondata(symbol: str, grid: _Grid, options: dict) -> pd.Series:
    from photontest.data import load_flexdata

    frame = load_flexdata(
        [symbol], start=str(grid.days[0] - _MAX_AGE), end=str(grid.days[-1]),
        sync=False, realtime=False, stale=None, **options,
    )
    if frame.empty:
        return pd.Series(dtype=float)
    # Daily bars: the date as stored is the session.
    days = pd.DatetimeIndex(frame.index.get_level_values("date")).tz_localize(None)
    closes = pd.Series(frame["C"].to_numpy(dtype=float), index=days.to_numpy().astype("datetime64[D]"))
    return closes[np.isfinite(closes) & (closes > 0)].groupby(level=0).last()


def _photondata_missing() -> str | None:
    """Why PhotonData cannot be read. Opening it creates its folder, so look at the folder first."""
    try:
        from photondata.core import _DEFAULT_PATH
    except ImportError:
        return "PhotonData (not installed)"
    return None if Path(_DEFAULT_PATH).is_dir() else "PhotonData (no data folder)"


def _sources(run: Any, symbol: str, grid: _Grid, looked: list[str], own_data: bool) -> Iterator[tuple[str, pd.Series]]:
    """Each local source holding the symbol, best first; ``own_data``: only the run's own file, when it has one."""
    used = ((run.rts or {}).get("data_used") or {}).get("source")
    source = str(used or (run.portfolio_config or {}).get("data_source") or "")
    if source in ("demo_etf", "demo_intraday"):
        raise _Unavailable(f"This run uses made-up demo prices, so the real {symbol} says nothing about it.")
    from photontest.data import saved_yahoo_path, yahoo_symbols

    path = Path(source).expanduser()

    def closes(name: str, read: Any) -> pd.Series | None:
        looked.append(name)
        try:
            found = read()
        except Exception as exc:  # one unreadable source must not hide the next
            logger.warning("Benchmark %s: %s could not be read: %s", symbol, name, exc)
            looked[-1] += " (could not be read)"
            return None
        return found if found is not None and len(found) else None

    if path.suffix.lower() in (".parquet", ".pq", ".csv") and path.is_file():
        name = "the run's data file"
        found = closes(name, lambda: _read_run_file(path, symbol, grid, looked))
        if found is not None:
            yield name, found
    if own_data and path.suffix and not yahoo_symbols(source):  # a Yahoo run's own data are the saved prices
        return
    saved = saved_yahoo_path(symbol)
    if saved.is_file():
        name = "saved Yahoo prices"
        found = closes(name, lambda: _read_saved_yahoo(saved, grid))
        if found is not None:
            yield name, found
    missing = _photondata_missing()
    if missing is not None:
        looked.append(missing)
        return
    for name, options in _PHOTONDATA_READS:
        found = closes(name, lambda: _read_photondata(symbol, grid, options))
        if found is not None:
            yield name, found


def _latest_price(price_days: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each session the last price on or before it (-1: none) and whether it is recent enough."""
    index = np.searchsorted(price_days, days, side="right") - 1
    return index, (index >= 0) & (days - price_days[np.maximum(index, 0)] <= _MAX_AGE)


def _starting_money(run: Any, curve: np.ndarray) -> float:
    stored = (run.metrics or {}).get("Initial Capital")
    return float(stored if stored is not None else curve[0])


def _in_account_money(symbol: str, closes: pd.Series, account: str) -> pd.Series:
    from photontest.data import saved_yahoo_path, yahoo_currency
    from photontest.data_sources.rates import account_rates, currency_code

    try:
        saved = saved_yahoo_path(symbol)
        said = (pd.read_parquet(saved).attrs.get("symbol_currency") or {}).get(symbol.upper()) if saved.is_file() else None
        rates, _, _ = account_rates(account, [currency_code(said or yahoo_currency(symbol))], pd.DatetimeIndex(closes.index), {})
    except ValueError as exc:
        raise _Unavailable(f"{symbol} could not be counted in {account}: {exc}") from exc
    return closes * rates[0]


def _build_line(run: Any, symbol: str, series: dict, run_curve: np.ndarray, own_data: bool) -> _Line:
    from photontest.metrics.benchmark import project_reference_to_chart

    grid = _run_grid(series)
    buy = _buy_session(series, grid)
    looked: list[str] = []
    best: tuple[int, str, pd.Series] | None = None
    for name, closes in _sources(run, symbol, grid, looked, own_data):
        count = int(np.isin(grid.days[buy:], closes.index.to_numpy(dtype="datetime64[D]")).sum())
        if best is None or count > best[0]:
            best = count, name, closes
        if count == len(grid.days) - buy:
            break
    if best is None:
        raise _Unavailable(f"{symbol} was not found. Looked in: {', '.join(looked)}.")
    _, source, closes = best
    if account := (run.rts or {}).get("currency"):  # as the account counts, with the rates the run uses
        closes = _in_account_money(symbol, closes, account)
    price_days = closes.index.to_numpy(dtype="datetime64[D]")
    latest, covered = _latest_price(price_days, grid.days)
    line = {"source": source, "grid": grid, "buy_session": buy, "price_days": price_days}

    # An older price carried forward is no purchase price.
    real = np.flatnonzero((latest[buy:] >= 0) & (price_days[np.maximum(latest[buy:], 0)] >= grid.days[buy]))
    if not len(real):
        return _Line(**line, purchase_bar=None, late=False, curve=np.ones(len(run_curve)),
                     known=np.zeros(len(run_curve), dtype=bool))
    session = buy + int(real[0])
    late = bool(price_days[latest[session]] - grid.days[buy] > _MAX_AGE)
    bar = int(grid.ends[session])
    level = float(run_curve[bar]) if late else _starting_money(run, run_curve)
    prices = np.asarray(project_reference_to_chart(
        grid.fields,
        {"equity_curve": closes.to_numpy(), "bar_dates": [str(day) for day in price_days], "is_intraday": False},
        initial_capital=1.0,
    ))
    curve = np.full(len(run_curve), level)
    curve[bar + 1:] = prices[bar + 1:] / prices[bar] * level
    # A bar inside a session still shows the close before it.
    at_end = np.zeros(len(run_curve), dtype=bool)
    at_end[grid.ends] = True
    known = covered[np.where(at_end, grid.session, np.maximum(grid.session - 1, 0))]
    known[:bar] = not late
    return _Line(**line, purchase_bar=bar, late=late, curve=curve, known=known)


def _line(run: Any, symbol: str, series: dict, run_curve: np.ndarray, own_data: bool) -> _Line:
    key = (run.id, getattr(run, "finished_at", None), symbol, own_data, int(time.monotonic() // _CACHE_SECONDS))
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
    line = _build_line(run, symbol, series, run_curve, own_data)
    with _cache_lock:
        _cache[key] = line
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return line


def _check_window(line: _Line, symbol: str, accounting: Any, i0: int, i1: int) -> None:
    """Refuse a window the line does not cover, from its opening bar to its end."""
    grid = line.grid
    buy_bar = int(grid.ends[line.buy_session])
    if i1 < buy_bar:
        if accounting:
            raise _Unavailable(f"The first trade ({grid.days[line.buy_session]}) comes after this period.")
        raise _Unavailable("This period ends before the close of the run's first session.")
    start = max(buy_bar, i0 - 1)
    missing = np.flatnonzero(~line.known[start:i1 + 1])
    if len(missing):
        bar = start + int(missing[0])
        session = int(grid.session[bar])
        day = grid.days[session if bar == grid.ends[session] else max(session - 1, 0)]
        price = int(_latest_price(line.price_days, np.asarray([day]))[0][0])
        if price < 0:
            raise _Unavailable(
                f"{symbol} prices start on {line.price_days[0]}, but this period needs them from {day}.")
        if price == len(line.price_days) - 1:
            raise _Unavailable(f"{symbol} prices end on {line.price_days[-1]}, before this period ends "
                               f"({grid.days[grid.session[i1]]}).")
        raise _Unavailable(
            f"{symbol} has no prices between {line.price_days[price]} and {line.price_days[price + 1]}.")
    if i1 < line.purchase_bar:
        raise _Unavailable(f"The first {symbol} close to buy at ({grid.days[grid.session[line.purchase_bar]]}) "
                           "comes after this period.")


def _allocation(line: _Line, accounting: dict, run_curve: np.ndarray) -> np.ndarray:
    """The money each bar's return is measured on, by the rule in the run's own stored allocations."""
    stored = np.asarray(accounting["realtest_period_allocation"], dtype=float)
    curve = line.curve
    grows = np.allclose(stored[1:], run_curve[:-1], rtol=1e-9, atol=1e-6)
    if not grows and not np.allclose(stored, float(accounting["realtest_start_equity"]), rtol=1e-9, atol=1e-6):
        raise _Unavailable("This script sizes by its own Allocation rule, which a benchmark cannot follow.")
    compounded = accounting["realtest_compounded"]
    if line.late and not (grows and compounded and accounting.get("realtest_drawdown_compounded", compounded)):
        raise _Unavailable("The benchmark's prices start more than 7 days after the run's buy day. This script's "
                           "returns or drawdowns are measured on its starting money, so they cannot be compared.")
    return np.r_[curve[0], curve[:-1]] if grows else np.full(len(curve), curve[0])


def _stand_in(line: _Line, series: dict, run_curve: np.ndarray) -> tuple[Any, dict]:
    """A run without trades whose equity is the benchmark line, with the run's dates and accounting."""
    stand_series = {key: value for key, value in series.items()
                    if key not in ("curves", "drawdowns", "exposure", "realtest_accounting", "strategy_percent")}
    curve = line.curve
    accounting = series.get("realtest_accounting")
    if accounting:
        stand_series["realtest_accounting"] = {
            **accounting,
            "realtest_start_equity": float(curve[0]),
            "realtest_period_profit": np.diff(curve, prepend=curve[0]).tolist(),
            "realtest_period_allocation": _allocation(line, accounting, run_curve).tolist(),
        }
    return SimpleNamespace(metrics={"Initial Capital": float(curve[0])}, trades=[]), stand_series


def _correlation(line: _Line, series: dict, run_curve: np.ndarray, i0: int, i1: int) -> float | None:
    """Pearson correlation of the session returns in the window, from the session after the purchase."""
    first = max(i0, line.purchase_bar + 1)
    if first > i1:
        return None
    accounting = series.get("realtest_accounting")
    # RealTest's period profit leaves out deposits and withdrawals; the equity does not.
    profit = (np.asarray(accounting["realtest_period_profit"], dtype=float) if accounting
              else np.r_[0.0, np.diff(run_curve)])
    sessions = line.grid.session[first:i1 + 1]
    starts = np.flatnonzero(np.r_[True, sessions[1:] != sessions[:-1]])
    before = first + starts - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.add.reduceat(profit[first:i1 + 1], starts) / run_curve[before]
        other = np.add.reduceat(np.diff(line.curve)[first - 1:i1], starts) / line.curve[before]
    if len(own) < 3 or not np.isfinite(own).all() or min(np.std(own), np.std(other)) < 1e-12:
        return None
    return _finite(np.corrcoef(own, other)[0, 1])


def _finite(value: Any) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def _window_numbers(
    line: _Line, symbol: str, dates: list, series: dict, run: Any, run_curve: np.ndarray, i0: int, i1: int,
) -> tuple[dict[str, float | None], float | None]:
    from photontest.app_services.services.run_resolution import RunResolutionError

    _check_window(line, symbol, series.get("realtest_accounting"), i0, i1)
    stand_in, stand_series = _stand_in(line, series, run_curve)
    try:
        metrics, _ = _calculate(stand_in, dates, line.curve.tolist(), stand_series, i0, i1)
    except RunResolutionError as exc:  # a bar size without a yearly scale
        raise _Unavailable(f"Benchmark numbers cannot be calculated for this run: {exc}.") from exc
    numbers = {key: _finite(metrics.get(key)) for key in METRIC_KEYS}
    if numbers["NetProfit"] is not None:
        # On the money the run had when the window opened, so both profits compare in dollars.
        def opening(kept, curve, first):  # a run that does not compound measures on its start
            return (window_accounting(kept, dates, i0, i1, bool(series.get("is_intraday")))["realtest_start_equity"] if kept
                    else curve[i0 - 1] if i0 > 0 else first)
        numbers["NetProfit"] = _finite(numbers["NetProfit"] * opening(
            series.get("realtest_accounting"), run_curve, _starting_money(run, run_curve)) / opening(
            stand_series.get("realtest_accounting"), line.curve, line.curve[0]))
    if has_cash_flows(series.get("realtest_accounting"), run_curve):
        # The run also earned on the money added; the benchmark got none of it.
        numbers["NetProfit"] = numbers["TotalReturnPct"] = None
    if series.get("is_intraday") and series.get("realtest_accounting"):
        # RealTest counts peaks inside the day; daily closes do not have them.
        numbers["MaxDD"] = numbers["MAR"] = None
    return numbers, _correlation(line, series, run_curve, i0, i1)


def run_benchmark(run: Any, symbol: str, start: str | None = None, end: str | None = None,
                  own_data: bool = False) -> dict[str, Any]:
    """``{run_id, symbol, source, equity, benchmark_metrics}`` of one symbol held next to a run.

    ``equity`` (null before the purchase and where the symbol has no recent price) comes with the whole run only.
    """
    series = run.equity_series or {}
    dates = list(series.get("dates") or [])
    curves = series.get("curves") or {}
    key = primary_curve_key(curves)
    if not dates or key is None:
        raise StatsInputError(f"run {run.id} has no stored equity curve")
    run_curve = np.asarray(curves[key], dtype=float)
    source, equity, status, diagnostic = None, None, "unavailable", None
    numbers: dict[str, float | None] = dict.fromkeys(METRIC_KEYS)
    correlation = None
    try:
        line = _line(run, symbol, series, run_curve, own_data)
        source = line.source
        if not start and not end and line.purchase_bar is not None:
            equity = [float(value) if known and bar >= line.purchase_bar else None
                      for bar, (value, known) in enumerate(zip(line.curve, line.known))]
        window = window_indices(dates, start, end)
        if window is None:
            raise _Unavailable("The run has no bars in this period.")
        numbers, correlation = _window_numbers(line, symbol, dates, series, run, run_curve, *window)
        status = "available"
        if has_cash_flows(series.get("realtest_accounting"), run_curve):
            diagnostic = (f"This run has deposits or withdrawals and {symbol} gets none, so net profit, total return "
                          "and the line do not compare.")
    except _Unavailable as exc:
        diagnostic = str(exc)
    return {
        "run_id": run.id,
        "symbol": symbol,
        "source": source,
        "equity": equity,
        "benchmark_metrics": {
            "status": status,
            "diagnostic": diagnostic,
            "benchmark_id": symbol,
            "benchmark_label": f"Benchmark: {symbol}",
            "benchmark": numbers,
            "relative": {"Correlation": correlation},
        },
    }
