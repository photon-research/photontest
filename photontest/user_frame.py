"""A table of prices as people have it, read as the ``(date, symbol)`` frame both engines run on."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
import warnings

import numpy as np
import pandas as pd

from photontest.metrics.calculator import YEAR_OF_DAYS, calendar_periods_per_year
from photontest.timeframe import bar_size


#: How people name the columns of a price table, in any case.
DATE_NAMES, SYMBOL_NAMES = ("date", "datetime", "timestamp"), ("symbol", "ticker")
_PRICES = {"open": "O", "high": "H", "low": "L", "close": "C"}


def read_frame(frame: Any, options: Mapping[str, Any] | None = None) -> Any:
    """``frame`` by date and symbol, with real dates. With the options of a run, which say whether its bars are daily, daily bars also
    get one date a day. A frame that is so already, and anything that is no DataFrame, comes back as it is; the caller's own
    frame is never changed. A live step gives its own frame."""
    if not isinstance(frame, pd.DataFrame) or (options or {}).get("_live_step"):
        return frame
    if (options is None and list(frame.index.names) == ["symbol", "date"] and isinstance(frame.index.levels[1], pd.DatetimeIndex)
            and {"O", "H", "L", "C", "V"} <= set(frame.columns)):
        return frame  # a cache reads the two by name, and keeps the symbols in the order it was given
    frame = _real_dates(_by_date_and_symbol(frame))
    return frame if options is None else _one_date_a_day(frame, options)


def column_named(columns: Any, names: tuple[str, ...]) -> Any:
    """The first column that has one of ``names``, in any case; None without one."""
    return next((column for name in names for column in columns if str(column).strip().lower() == name), None)


def _by_date_and_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    """The shapes that leave nothing to guess: yfinance's wide table, dates and symbols in columns, the index the other way round."""
    index, columns = frame.index, frame.columns
    if (isinstance(index, pd.MultiIndex) and isinstance(index.levels[0], pd.DatetimeIndex)
            and not isinstance(columns, pd.MultiIndex) and {"O", "H", "L", "C", "V"} <= set(columns)):
        return frame
    out = _named_prices(_one_row_a_bar(frame) if isinstance(columns, pd.MultiIndex) else frame)
    index, dates, symbols = out.index, column_named(out.columns, DATE_NAMES), column_named(out.columns, SYMBOL_NAMES)
    if isinstance(index, pd.MultiIndex):
        if index.nlevels == 2 and isinstance(index.levels[1], pd.DatetimeIndex) and not isinstance(index.levels[0], pd.DatetimeIndex):
            out = out.swaplevel().rename_axis(["date", "symbol"]).sort_index()
    else:
        if isinstance(index, pd.RangeIndex) and dates is None:
            raise ValueError("the table has no dates, its rows are only numbered. Put the dates in the index: df = df.set_index('date')")
        if dates is not None and not isinstance(index, pd.DatetimeIndex):
            days = out[dates] if pd.api.types.is_numeric_dtype(out[dates]) else pd.to_datetime(out[dates])
            out = out.drop(columns=dates).set_index(pd.Index(days, name="date"))
        elif dates is not None and dates == index.name:  # set_index(..., drop=False)
            out = out.drop(columns=dates)
        if symbols is not None and out[symbols].nunique() > 1:
            out = out.set_index(symbols, append=True).rename_axis(["date", "symbol"]).sort_index()
        else:
            out = out.rename(columns={symbols: "symbol"}) if symbols is not None else out
            out = out if out.index.is_monotonic_increasing or out.index.dtype == object else out.sort_index(kind="stable")
    if out is not frame:
        out.attrs = dict(frame.attrs)
    return out


def _one_row_a_bar(table: pd.DataFrame) -> pd.DataFrame:
    """yfinance's table, a column for each price of each symbol, with one row a bar. A day a symbol did not trade is no bar."""
    fields = next((level for level in range(table.columns.nlevels)
                   if set(_PRICES) <= {str(name).lower() for name in table.columns.get_level_values(level)}), None)
    if table.columns.nlevels != 2 or fields is None:
        return table
    symbols = pd.unique(table.columns.get_level_values(1 - fields))
    rows = pd.concat({symbol: table.xs(symbol, axis=1, level=1 - fields) for symbol in symbols}, names=["symbol", "date"])
    rows = _named_prices(rows.swaplevel()).dropna(how="all", subset=["O", "H", "L", "C"])
    rows.columns.name = None
    return rows.sort_index()


def _named_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with its prices named O, H, L, C and V. Without a volume column the volume is 0."""
    names = {str(column).strip().lower(): column for column in reversed(frame.columns)}
    words = {**_PRICES, "volume": "V"}
    if {"o", "h", "l", "c"} <= set(names):  # one small letter alone may be a column of the user's own
        words |= {letter: letter.upper() for letter in "ohlcv"}
    out = frame.rename(columns={names[word]: price for word, price in words.items() if word in names and price not in frame.columns})
    if {"O", "H", "L", "C"} <= set(out.columns) and "V" not in out.columns:
        out = out.assign(V=0.0)
    return out


def _real_dates(frame: pd.DataFrame) -> pd.DataFrame:
    index = frame.index
    dates = index.levels[0] if isinstance(index, pd.MultiIndex) else index
    if not pd.api.types.is_numeric_dtype(dates.dtype):
        return frame
    out = frame.copy(deep=False)
    if isinstance(index, pd.MultiIndex):
        index = index.remove_unused_levels()
        out.index = index.set_levels(number_dates(index.levels[0]), level=0)
    else:
        out.index = number_dates(index)
    return out


def _one_date_a_day(frame: pd.DataFrame, options: Mapping[str, Any]) -> pd.DataFrame:
    """Daily bars of two markets, stamped at 16:00 and 17:00, on their days: by their times no two symbols would share a row, and
    a signal never found the next bar of its own symbol. Bars are daily here when each symbol has one a day at most."""
    index = frame.index
    if not isinstance(index, pd.MultiIndex) or index.nlevels != 2 or not isinstance(index.levels[0], pd.DatetimeIndex):
        return frame
    if (options.get("timeframe") or frame.attrs.get("timeframe") or "1d") != "1d":
        return frame
    stamps = index.levels[0]
    day_of_stamp, days = pd.factorize(stamps.normalize(), sort=True)
    if len(days) == len(stamps) or len(days) < 3 or min(codes.min(initial=0) for codes in index.codes) < 0:
        return frame
    day, symbol = day_of_stamp[index.codes[0]], np.asarray(index.codes[1])
    if len(np.unique(day.astype(np.int64) * len(index.levels[1]) + symbol)) < len(day):
        return frame  # several bars a day
    out = frame.copy(deep=False)
    out.index = pd.MultiIndex(levels=[days, index.levels[1]], codes=[day, symbol], names=index.names)
    return out


def number_dates(numbers: pd.Index) -> pd.DatetimeIndex:
    """20240102 is January 2, 2024, when every number reads as such a day. Any other numbers are refused: pandas takes them
    for nanoseconds after 1970."""
    whole = pd.to_numeric(numbers.to_series(), errors="coerce")
    if len(whole) and whole.between(19000101, 22001231).all() and (whole % 1 == 0).all():
        days = pd.to_datetime(whole.astype("int64").astype(str), format="%Y%m%d", errors="coerce")
        if not days.isna().any():
            return pd.DatetimeIndex(days, name=numbers.name)
    example = "" if not len(numbers) else f", such as {numbers[0]}"
    raise ValueError(f"the dates of this table are numbers{example}, and PhotonTest cannot tell which day they mean. Turn them into "
                     "dates first: pd.to_datetime(dates, unit='s') for seconds since 1970, or format='%Y%m%d' for 20240102")


def read_bar_size(data: Any, options: Mapping[str, Any] | None,
                  own_clocks: Callable[[], bool] = lambda: False) -> tuple[Any, Mapping[str, Any] | None]:
    """``(data, options)`` with the size of bars inside the day, when nobody said it, the times of the five symbols with the most
    bars make it clear, and nothing of the run has a clock of its own (``own_clocks``). A frame carries it as its own fact; a cache,
    which many runs share, stays as it is."""
    if (options or {}).get("_live_step"):
        return data, options
    data, options = _long_bars(data, options)
    given, frame = options or {}, isinstance(data, pd.DataFrame)
    facts = data.attrs if frame else getattr(data, "build_metadata", None) or {}
    if any(source.get(key) not in (None, "") for source in (given, facts) for key in ("timeframe", "flexdata_timeframe")):
        return data, options
    sizes = {bar_size(stamps) for stamps in _longest_symbols(data)}
    if len(sizes) != 1 or (size := sizes.pop()) in (None, "1d") or own_clocks():
        return data, options
    if not frame:
        return data, {**given, "timeframe": size}
    data = data.copy(deep=False)
    data.attrs = {**data.attrs, "timeframe": size}
    return data, options


def read_times_as_stamped(given: tuple[Any, Any], run: tuple[Any, Any], strategies: Any) -> Mapping[str, Any] | None:
    """The run's options, in which a bar's time stands for itself when a formula reads Hour, Minute or BarDateTime and nobody said what
    the time means: that is the label ``end``. One line says what the run took from the bars' times, this and their size."""
    from photontest.engine.run import coerce_strategies
    from photontest.engine.source_clock import bar_time_is_unsaid, takes_times_as_stamped

    def size(data: Any, options: Mapping[str, Any] | None) -> Any:
        facts = data.attrs if isinstance(data, pd.DataFrame) else getattr(data, "build_metadata", None) or {}
        return next((source[key] for source in (options or {}, facts) for key in ("timeframe", "flexdata_timeframe") if source.get(key)), None)

    data, options = run
    if (options or {}).get("_live_step"):
        return options
    said = [f"a bar is {size(data, options)} long (to set it: timeframe)"] if size(data, options) and not size(*given) else []
    try:
        listed, _ = coerce_strategies(strategies)
    except (TypeError, ValueError):  # the run refuses the strategy itself
        listed = []
    if bar_time_is_unsaid(listed, options or {}, data):
        said.append("Hour, Minute, BarTime and BarDateTime are each bar's time as it stands (to have the bar's end: bar_label='start' or 'end')")
    if takes_times_as_stamped(listed, options or {}, data):
        options = {**(options or {}), "bar_label": "end"}
        if not (data.attrs if isinstance(data, pd.DataFrame) else getattr(data, "build_metadata", None) or {}).get("timeframe"):
            options.setdefault("flexdata_timeframe", options["timeframe"])
    if said:
        warnings.warn("read from the bars' times: " + "; ".join(said), UserWarning, stacklevel=4)
    return options


def _long_bars(data: Any, options: Mapping[str, Any] | None) -> tuple[Any, Mapping[str, Any] | None]:
    """A table of weeks or months: a row is a bar, which is what the engines call 1d (also when ``timeframe`` says 1w or 1mo), and a
    year has 52 or 12 of them, for the metrics, for a yearly interest rate and for a formula that reads BarsPerYear."""
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    frame = isinstance(data, pd.DataFrame)
    facts = data.attrs if frame else getattr(data, "build_metadata", None) or {}
    said = (options or {}).get("timeframe") or facts.get("timeframe")
    try:
        size = _normalize_timeframe_code(said or "1d", field_name="timeframe")
    except ValueError:  # the run itself refuses it
        return data, options
    if size not in ("1d", "1w", "1mo"):
        return data, options
    dates = (data.index.levels[0] if isinstance(data.index, pd.MultiIndex) else data.index) if frame else getattr(data, "all_dates", None)
    if not isinstance(dates, pd.DatetimeIndex) and not isinstance(dates, (np.ndarray, list, tuple)):
        return data, options
    year = calendar_periods_per_year(dates)
    if year not in YEAR_OF_DAYS:
        if ((options or {}).get("trading_days_per_year") or facts.get("trading_days_per_year")) in (None, *YEAR_OF_DAYS):
            options = {**(options or {}), "trading_days_per_year": year}
    elif size != "1d" and len(dates) > 2:
        warnings.warn(f"timeframe={said!r}, but the bars are shorter, and the run trades each of them. For a strategy that decides once a "
                      f"week or month on daily bars write decision_timeframe={size!r} in the strategy",
                      UserWarning, stacklevel=4)
    if size == "1d":
        return data, options
    if frame and facts.get("timeframe"):
        data = data.copy(deep=False)
        data.attrs = {**data.attrs, "timeframe": "1d"}
    return data, {**(options or {}), "timeframe": "1d"}


def _longest_symbols(data: Any, most: int = 5) -> list[pd.DatetimeIndex]:
    """The bars' times of the symbols with the most bars."""
    if isinstance(data, pd.DataFrame):
        index = data.index
        if not isinstance(index, pd.MultiIndex):
            return [index] if isinstance(index, pd.DatetimeIndex) else []
        if index.nlevels != 2 or not isinstance(index.levels[0], pd.DatetimeIndex) or not len(index):
            return []
        dates, symbols = (np.asarray(codes) for codes in index.codes)
        if min(dates.min(), symbols.min()) < 0:
            return []
        return [index.levels[0][np.sort(dates[symbols == symbol])] for symbol in np.argsort(-np.bincount(symbols), kind="stable")[:most]
                if (symbols == symbol).any()]
    close, dates = getattr(data, "C", None), getattr(data, "all_dates", None)
    if not isinstance(close, np.ndarray) or close.ndim != 2 or dates is None or len(dates) != len(close):
        return []
    has, dates = np.isfinite(close), pd.DatetimeIndex(dates)
    return [dates[has[:, column]] for column in np.argsort(-has.sum(axis=0), kind="stable")[:most] if has[:, column].any()]
