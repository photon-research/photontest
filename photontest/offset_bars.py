"""Pure aggregation and session math for shifted crypto bars (daily, and hourly through ``fold_bars``)."""

from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
from numbers import Integral

import numpy as np
import pandas as pd


_LOWERCASE_COLUMNS = ("open", "high", "low", "close", "volume")
_UPPERCASE_COLUMNS = ("O", "H", "L", "C", "V")
_CANONICAL_COLUMNS = ("O", "H", "L", "C", "V")
#: Minutes in each bar an offset can be given for (the offset names a phase inside one of these).
_FOLD_BAR_MINUTES = {"1d": 1440, "1h": 60}


def validate_bar_offset(offset_minutes, bar: str = "1d") -> int:
    """Validate and return a supported bar offset in minutes, for bars of ``bar``.

    An offset names the phase of the bar's close inside its round grid, so the range is the bar's own length:
    a daily bar takes m00 to m1435, an hourly bar m00 to m55 (m60 would be another name for m00). The default
    ``bar="1d"`` is the only reading the daily callers ever had.
    """
    if isinstance(offset_minutes, bool) or not isinstance(offset_minutes, Integral):
        raise ValueError("bar_offset_minutes must be an integer")

    offset = int(offset_minutes)
    if offset != 0 and (offset > 0 or offset < -1435 or offset % 5 != 0):
        raise ValueError("bar_offset_minutes must be 0 or a negative multiple of 5 from -5 to -1435")
    if bar not in _FOLD_BAR_MINUTES:
        raise ValueError(f"bar must be one of {sorted(_FOLD_BAR_MINUTES)}")
    if bar == "1h" and offset <= -60:
        raise ValueError("hourly offsets are m00 to m55")
    return offset


def weights_sum_to_one(weights) -> bool:
    """Whether offset weights add up to 1: the one tolerance of the RTS ``Offsets:`` parser and ``combine_offsets``."""
    return bool(np.isclose(float(np.sum(np.asarray(weights, dtype=float))), 1.0, rtol=0, atol=1e-10))


def _utc_timestamp(ts: pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(ts)
    if timestamp.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware UTC")
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError("timestamps must be timezone-aware UTC")
    return timestamp.tz_convert("UTC")


def shifted_session_date(ts: pd.Timestamp, offset_minutes: int) -> date:
    """Return the shifted day D whose interval (D-1 24:00+k, D 24:00+k] contains ``ts``.

    Right-closed: a timestamp exactly at a shifted close boundary belongs to the
    day that just closed (a bar close-stamped D 23:20 with k=-40 is session D).
    """
    offset = validate_bar_offset(offset_minutes)
    timestamp = _utc_timestamp(ts)
    return (timestamp - pd.Timedelta(minutes=offset) - pd.Timedelta(nanoseconds=1)).date()


def entered_session_date(asof: pd.Timestamp, offset_minutes: int) -> date:
    """Return the calendar date of the next shifted boundary STRICTLY after ``asof``.

    An ``asof`` exactly at a boundary enters the NEXT session (open-domain rule).
    """
    offset = validate_bar_offset(offset_minutes)
    timestamp = _utc_timestamp(asof)
    return (timestamp - pd.Timedelta(minutes=offset)).date()


def latest_shifted_boundary(
    asof: pd.Timestamp, offset_minutes: int
) -> pd.Timestamp:
    """Return the latest shifted close boundary at or before ``asof`` in UTC."""
    offset = validate_bar_offset(offset_minutes)
    timestamp = _utc_timestamp(asof)
    boundary_date = (timestamp - pd.Timedelta(minutes=offset)).date()
    return pd.Timestamp(boundary_date, tz="UTC") + pd.Timedelta(minutes=offset)


def _normalise_input(df_5m: pd.DataFrame) -> tuple[pd.DataFrame, bool, list]:
    if not isinstance(df_5m, pd.DataFrame):
        raise ValueError("df_5m must be a pandas DataFrame")

    columns = tuple(df_5m.columns)
    if set(columns) == set(_LOWERCASE_COLUMNS) and len(columns) == len(_LOWERCASE_COLUMNS):
        rename = dict(zip(_LOWERCASE_COLUMNS, _CANONICAL_COLUMNS))
    elif set(columns) == set(_UPPERCASE_COLUMNS) and len(columns) == len(_UPPERCASE_COLUMNS):
        rename = {column: column for column in _UPPERCASE_COLUMNS}
    else:
        raise ValueError("df_5m columns must be exactly lowercase open/high/low/close/volume or uppercase O/H/L/C/V")

    index = df_5m.index
    is_multi = isinstance(index, pd.MultiIndex)
    if is_multi:
        if index.nlevels != 2:
            raise ValueError("df_5m MultiIndex must be (date, symbol)")
        raw_timestamps = index.get_level_values(0)
        symbols = list(index.get_level_values(1))
    elif isinstance(index, pd.DatetimeIndex):
        raw_timestamps = index
        symbols = []
    else:
        raise ValueError("df_5m index must be a UTC DatetimeIndex or (date, symbol) MultiIndex")

    timestamps = pd.DatetimeIndex(raw_timestamps)
    if timestamps.tz is None:
        raise ValueError("timestamps must be timezone-aware UTC")
    if any(timestamp.utcoffset() != timedelta(0) for timestamp in timestamps):
        raise ValueError("timestamps must be timezone-aware UTC")
    timestamps = timestamps.tz_convert("UTC")

    frame = df_5m.loc[:, list(columns)].rename(columns=rename).copy()
    frame = frame.loc[:, list(_CANONICAL_COLUMNS)]
    frame["_offset_timestamp"] = timestamps
    return frame, is_multi, symbols


def _is_complete_shifted_grid(
    timestamps: pd.Series, session: date, offset_minutes: int
) -> bool:
    """Return whether timestamps are the ordered 288-slot grid for a session."""
    if len(timestamps) != 288:
        return False
    close_timestamp = (
        pd.Timestamp(session, tz="UTC")
        + pd.Timedelta(days=1)
        + pd.Timedelta(minutes=offset_minutes)
    )
    expected = pd.date_range(
        close_timestamp - pd.Timedelta(days=1), periods=288, freq="5min"
    )
    return pd.DatetimeIndex(timestamps).equals(expected)


def aggregate_offset_daily(
    df_5m: pd.DataFrame,
    offset_minutes: int,
    include_partial_final: bool = False,
) -> pd.DataFrame:
    """Aggregate UTC 5-minute OHLCV bars into shifted daily bars."""
    offset = validate_bar_offset(offset_minutes)
    frame, is_multi, symbols = _normalise_input(df_5m)
    frame["_offset_session"] = [
        (timestamp - pd.Timedelta(minutes=offset)).date()
        for timestamp in frame["_offset_timestamp"]
    ]

    if is_multi:
        groups = {}
        for row_position, (session, symbol) in enumerate(
            zip(frame["_offset_session"], symbols)
        ):
            groups.setdefault((session, symbol), []).append(row_position)
        group_keys = sorted(groups, key=lambda key: (key[0], str(key[1])))
    else:
        groups = {}
        for row_position, session in enumerate(frame["_offset_session"]):
            groups.setdefault(session, []).append(row_position)
        group_keys = sorted(groups)

    if not group_keys:
        return _empty_result(is_multi, df_5m.index.name if not is_multi else None, offset)

    complete_keys = []
    for key in group_keys:
        positions = groups[key]
        timestamps = frame.iloc[positions]["_offset_timestamp"]
        session = key[0] if is_multi else key
        if _is_complete_shifted_grid(timestamps, session, offset):
            complete_keys.append(key)
    if not complete_keys and not include_partial_final:
        return _empty_result(is_multi, df_5m.index.name if not is_multi else None, offset)

    if is_multi:
        complete_bounds = {}
        for session, symbol in complete_keys:
            bounds = complete_bounds.setdefault(symbol, [session, session])
            bounds[0] = min(bounds[0], session)
            bounds[1] = max(bounds[1], session)
        retained_keys = {
            key
            for key in group_keys
            if key[1] in complete_bounds
            and complete_bounds[key[1]][0] <= key[0] <= complete_bounds[key[1]][1]
        }
        if include_partial_final:
            last_by_symbol = {}
            for key in group_keys:
                last_by_symbol[key[1]] = key
            retained_keys.update(last_by_symbol.values())
        retained_keys = [key for key in group_keys if key in retained_keys]
    else:
        if complete_keys:
            first_complete = group_keys.index(complete_keys[0])
            last_complete = group_keys.index(complete_keys[-1])
            retained_keys = group_keys[first_complete : last_complete + 1]
            if include_partial_final and group_keys[-1] not in retained_keys:
                retained_keys.append(group_keys[-1])
        else:
            retained_keys = [group_keys[-1]]
    records = []

    for key in retained_keys:
        positions = groups[key]
        group = frame.iloc[positions].sort_values("_offset_timestamp", kind="mergesort")
        session = key[0] if is_multi else key
        close_timestamp = (
            pd.Timestamp(session, tz="UTC")
            + pd.Timedelta(days=1)
            + pd.Timedelta(minutes=offset)
        )
        records.append(
            {
                "session": session,
                "symbol": key[1] if is_multi else None,
                "timestamp": close_timestamp,
                "O": group.iloc[0]["O"],
                "H": group["H"].max(),
                "L": group["L"].min(),
                "C": group.iloc[-1]["C"],
                "V": group["V"].sum(),
                "base_bar_count": len(group),
            }
        )

    result = pd.DataFrame.from_records(records)
    if is_multi:
        result = result.set_index(["timestamp", "symbol"])
        result.index.names = ["date", "symbol"]
        result = result.drop(columns=["session"])
    else:
        result = result.set_index("timestamp")
        result.index.name = df_5m.index.name
        result = result.drop(columns=["session", "symbol"])
    result = result.loc[:, [*(_CANONICAL_COLUMNS), "base_bar_count"]]
    result.attrs = {"timeframe": "1d", "bar_offset_minutes": offset}
    return result


def fold_bars(
    fine: pd.DataFrame,
    offset_minutes: int,
    bar: str,
    *,
    label: str = "start",
    fine_minutes: int | None = None,
    chunk_symbols: int = 50,
) -> pd.DataFrame:
    """Fold fine UTC bars into daily or hourly bars that close ``offset_minutes`` off the round grid.

    ``label="start"`` means a fine stamp is its bar's open (Binance Vision), ``"end"`` its close. Each output row is
    stamped with the real close of its bar; it holds the fine bars that close in ``(close - bar, close]``. The fine bar
    size is inferred from the data (``fine_minutes``, when given, must equal it) and must divide the output bar and the
    offset phase (``offset mod bar``). Rows whose O/H/L/C are all NaN are padding and are dropped first; null symbols
    are refused. Incomplete first and last buckets of each symbol are dropped; incomplete interior buckets are kept and
    show in ``base_bar_count``. An optional ``funding_rate`` column rides on the fine bar that holds the settlement and
    is summed into the same bucket as that bar's prices. ``attrs["data_provenance"]`` is carried over. Symbols are
    folded ``chunk_symbols`` at a time, so working copies scale with a chunk, not the whole panel.
    """
    offset = validate_bar_offset(offset_minutes, bar)
    if label not in ("start", "end"):
        raise ValueError("label must be 'start' or 'end'")
    if not isinstance(fine, pd.DataFrame):
        raise ValueError("fine must be a pandas DataFrame")
    if isinstance(chunk_symbols, bool) or not isinstance(chunk_symbols, Integral) or chunk_symbols < 1:
        raise ValueError("chunk_symbols must be a positive integer")
    columns = list(fine.columns)
    has_funding = "funding_rate" in columns
    price_columns = [column for column in columns if column != "funding_rate"]
    if set(price_columns) == set(_LOWERCASE_COLUMNS) and len(price_columns) == 5:
        source = dict(zip(_CANONICAL_COLUMNS, _LOWERCASE_COLUMNS))
    elif set(price_columns) == set(_UPPERCASE_COLUMNS) and len(price_columns) == 5:
        source = {column: column for column in _CANONICAL_COLUMNS}
    else:
        raise ValueError("fine columns must be open/high/low/close/volume or O/H/L/C/V, plus an optional funding_rate")
    if has_funding:
        source["funding_rate"] = "funding_rate"

    index = fine.index
    is_multi = isinstance(index, pd.MultiIndex)
    if is_multi:
        if index.nlevels != 2:
            raise ValueError("fine MultiIndex must be (date, symbol)")
        raw_timestamps, symbols = index.get_level_values(0), index.get_level_values(1)
        if symbols.isna().any():
            raise ValueError("fine bars have a null symbol")
    elif isinstance(index, pd.DatetimeIndex):
        raw_timestamps, symbols = index, pd.Index(np.zeros(len(index), dtype=np.int64))
    else:
        raise ValueError("fine index must be a UTC DatetimeIndex or (date, symbol) MultiIndex")
    timestamps = pd.DatetimeIndex(raw_timestamps)
    if timestamps.tz is None or (timestamps.tz_localize(None) != timestamps.tz_convert("UTC").tz_localize(None)).any():
        raise ValueError("timestamps must be timezone-aware UTC")
    stamps = timestamps.tz_convert("UTC").as_unit("ns").asi8
    codes, uniques = pd.factorize(symbols, sort=False)
    values = {name: fine[column].to_numpy() for name, column in source.items()}  # views, not copies

    # Rows grouped by symbol (stable), then chunks of ``chunk_symbols`` symbols, each sorted by (symbol, time).
    by_code = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniques)))]
    bounds = np.unique(np.r_[starts[::chunk_symbols], len(codes)])

    def chunks():
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            positions = by_code[lo:hi]
            positions = positions[np.lexsort((stamps[positions], codes[positions]))]
            prices = np.column_stack([values[column][positions].astype(float) for column in ("O", "H", "L", "C")])
            yield positions, np.isnan(prices).all(axis=1)

    steps_min = None
    for positions, padding in chunks():
        chunk_codes, chunk_stamps = codes[positions], stamps[positions]
        same = chunk_codes[1:] == chunk_codes[:-1]
        if (np.diff(chunk_stamps)[same] == 0).any():
            raise ValueError("fine bars must have unique (timestamp, symbol) keys")
        kept_codes, kept_stamps = chunk_codes[~padding], chunk_stamps[~padding]
        steps = np.diff(kept_stamps)[kept_codes[1:] == kept_codes[:-1]]
        if steps.size:
            steps_min = int(steps.min()) if steps_min is None else min(steps_min, int(steps.min()))
    if steps_min is None:
        raise ValueError("cannot infer the fine bar size: no symbol has two bars")
    fine_ns = steps_min
    if fine_minutes is not None and fine_ns != int(fine_minutes) * 60_000_000_000:
        raise ValueError(f"the fine bars are {fine_ns / 60_000_000_000:g} minutes apart, "
                         f"not the declared {fine_minutes} minutes")
    for lo in range(0, len(stamps), 1 << 24):
        if (stamps[lo:lo + (1 << 24)] % fine_ns).any():
            raise ValueError(f"fine timestamps are not on one {fine_ns // 60_000_000_000}-minute grid")
    bar_ns = _FOLD_BAR_MINUTES[bar] * 60_000_000_000
    phase_ns = (offset % _FOLD_BAR_MINUTES[bar]) * 60_000_000_000
    if bar_ns % fine_ns or phase_ns % fine_ns:
        raise ValueError(
            f"offset {offset} splits a {fine_ns // 60_000_000_000}-minute fine bar; "
            f"the fine bar must divide the {bar} bar and the offset phase"
        )

    def close_of(instant: np.ndarray) -> np.ndarray:
        # ceil onto the close grid: an instant exactly on a close belongs to that close
        return phase_ns - ((phase_ns - instant) // bar_ns) * bar_ns

    aggregations = dict(O=("O", "first"), H=("H", "max"), L=("L", "min"), C=("C", "last"), V=("V", "sum"),
                        base_bar_count=("O", "size"))
    if has_funding:
        aggregations["funding_rate"] = ("funding_rate", "sum")
    parts = []
    for positions, padding in chunks():
        positions = positions[~padding]
        chunk_stamps = stamps[positions]
        work = pd.DataFrame({
            "code": codes[positions], "close": close_of(chunk_stamps + (fine_ns if label == "start" else 0)),
            **{column: values[column][positions] for column in _CANONICAL_COLUMNS},
            **({"funding_rate": values["funding_rate"][positions].astype(float)} if has_funding else {}),
        })
        result = work.groupby(["code", "close"], sort=False).agg(**aggregations).reset_index()
        complete = result["base_bar_count"] == bar_ns // fine_ns
        first = result["close"].where(complete).groupby(result["code"]).transform("min")
        last = result["close"].where(complete).groupby(result["code"]).transform("max")
        parts.append(result[(result["close"] >= first) & (result["close"] <= last)])
    result = pd.concat(parts, ignore_index=True)

    result = result.assign(
        date=pd.DatetimeIndex(result["close"].to_numpy(), tz="UTC").as_unit(timestamps.unit),  # keep the input unit
        symbol=uniques.take(result["code"].to_numpy()) if len(result) else uniques[:0],
    )
    result = result.assign(_key=result["symbol"].astype(str)).sort_values(["close", "_key"], kind="mergesort")
    out_columns = [*_CANONICAL_COLUMNS, "base_bar_count", *(["funding_rate"] if has_funding else [])]
    if is_multi:
        result = result.set_index(["date", "symbol"])
        result.index.names = ["date", "symbol"]
    else:
        result = result.set_index("date")
        result.index.name = fine.index.name
    result = result.loc[:, out_columns]
    result["base_bar_count"] = result["base_bar_count"].astype(np.int64)
    result.attrs = {"timeframe": bar, "bar_label": "end", "bar_offset_minutes": offset}
    if "data_provenance" in fine.attrs:
        result.attrs["data_provenance"] = deepcopy(fine.attrs["data_provenance"])
    return result


def _empty_result(is_multi: bool, index_name, offset: int) -> pd.DataFrame:
    columns = [*(_CANONICAL_COLUMNS), "base_bar_count"]
    if is_multi:
        index = pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"])
    else:
        index = pd.DatetimeIndex([], tz="UTC", name=index_name)
    result = pd.DataFrame(columns=columns, index=index)
    result.attrs = {"timeframe": "1d", "bar_offset_minutes": offset}
    return result
