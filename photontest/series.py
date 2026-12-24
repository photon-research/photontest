# SPDX-License-Identifier: MIT
"""Dated input series that are not symbols (a volatility index, a spread, a rate, an exchange rate).

A run names its series in the ``series`` option: ``{name: {"path": file, "at": "close", "stale": "last"}}``
(``"values": pandas Series`` instead of ``path`` in a Python backtest). A column (or a weights leaf) that declares the
name in ``inputs`` reads it as ``bars[name]``: a pandas Series with the series' own rows before the first bar, then one
value per bar row (``align``).

- ``at``: ``close`` (default): the value dated d is known at the close of d and sits on the row of d. ``open``: the
  value dated d is known before the open of d and sits on the row before d, whose open event trades at that open
  (weights books only).
- ``stale``: ``last`` (default): a missing or NaN value takes the last known one. ``missing``: only a value dated
  since the previous row's date counts; otherwise the row is NaN.

A file is parquet or CSV with ``date``, ``value`` and an optional ``asof`` (the UTC time the value was taken). A date
may have several rows (a value taken before the close, later the final one): the newest one taken by the open its bar row
was last decided for wins (``_as_decided``), so a later revision never rewrites a past row, and a live step
(``series_asof``, its decision time) ignores rows taken after it and a decision-row value without ``asof``.
``write_series_value`` appends one row atomically, for data jobs.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

AT = ("close", "open")
STALE = ("last", "missing")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_KEYS = {"path", "values", "at", "stale"}


def series_specs(options: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The run's ``series`` option, checked: {name: {"path" or "values", "at", "stale"}}; {} without one."""
    raw = (options or {}).get("series")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("options['series'] must map a series name to {path: <file>, at: close|open, "
                         "stale: last|missing}")
    specs: dict[str, dict[str, Any]] = {}
    for name, spec in raw.items():
        where = f"series {name!r}"
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in ("O", "H", "L", "C", "V"):
            raise ValueError(f"{where}: a series name is letters, digits and underscores (not O, H, L, C or V)")
        if not isinstance(spec, Mapping) or set(spec) - _KEYS:
            raise ValueError(f"{where} must be {{path: <file>, at: close|open, stale: last|missing}}; unknown keys "
                             f"{sorted(set(spec) - _KEYS) if isinstance(spec, Mapping) else spec!r}")
        if ("path" in spec) == ("values" in spec):
            raise ValueError(f"{where} needs one of path (a parquet or CSV file) or values (a pandas Series)")
        if "values" in spec and not isinstance(spec["values"], pd.Series):
            raise ValueError(f"{where}: values must be a pandas Series indexed by date")
        at, stale = spec.get("at", "close"), spec.get("stale", "last")
        if at not in AT:
            raise ValueError(f"{where}: at must be 'close' or 'open', not {at!r}")
        if stale not in STALE:
            raise ValueError(f"{where}: stale must be 'last' or 'missing', not {stale!r}")
        specs[name] = {**({"path": str(spec["path"])} if "path" in spec else {"values": spec["values"]}),
                       "at": at, "stale": stale}
    return specs


def _naive_days(values: Any) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(pd.to_datetime(values))
    if days.tz is not None:
        days = days.tz_localize(None)
    return days.normalize()


def read_series(name: str, spec: Mapping[str, Any]) -> pd.DataFrame:
    """The series' rows: ``date`` (naive day), ``value`` (float), ``asof`` (UTC, NaT when not given); ``attrs["asof"]``
    says whether the file has an ``asof`` column."""
    if "values" in spec:
        values = spec["values"]
        frame = pd.DataFrame({"date": _naive_days(values.index), "value": values.to_numpy(dtype=float),
                              "asof": pd.NaT})
    else:
        path = Path(spec["path"]).expanduser()
        try:
            raw = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
        except Exception as exc:
            raise ValueError(f"series {name!r}: cannot read {path}: {type(exc).__name__}: {exc}") from None
        if "date" not in raw.columns and raw.index.name == "date":
            raw = raw.reset_index()
        missing = [column for column in ("date", "value") if column not in raw.columns]
        if missing:
            raise ValueError(f"series {name!r}: {path} lacks the column(s) {missing} (date, value, optional asof)")
        frame = pd.DataFrame({"date": _naive_days(raw["date"]),
                              "value": pd.to_numeric(raw["value"], errors="coerce").to_numpy(dtype=float),
                              "asof": pd.to_datetime(raw["asof"], utc=True) if "asof" in raw.columns else pd.NaT})
    frame["asof"] = pd.to_datetime(frame["asof"], utc=True)
    frame.attrs["asof"] = "values" not in spec and "asof" in raw.columns  # the file stamps its rows
    return frame


@lru_cache(maxsize=16)
def _session_opens(calendar: str, first: pd.Timestamp, last: pd.Timestamp) -> pd.Series:
    """The sessions' opens (UTC) by day, from ``first`` to past ``last``."""
    import pandas_market_calendars as mcal

    return mcal.get_calendar(calendar).schedule(first, last + pd.Timedelta(days=15))["market_open"]


def _as_decided(rows: pd.DataFrame, at: str, calendar: str | None) -> pd.DataFrame:
    """One row per date, sorted: the newest taken by the open that the date's bar row was last decided for (``at``
    open: the open of that date; close: the next one), else the first taken after it. A row without ``asof`` counts as
    the oldest. Opens are those of the run's ``calendar`` (XNYS without one)."""
    rows = rows.sort_values("asof", kind="stable", na_position="first").sort_values("date", kind="stable")
    several = rows["date"].duplicated(keep=False)
    if several.any() and rows.loc[several, "asof"].notna().any():
        days = pd.DatetimeIndex(rows.loc[several, "date"])
        opens = _session_opens(calendar or "XNYS", days[0], days[-1])
        position = opens.index.searchsorted(days, side="left" if at == "open" else "right")
        late = pd.Series(False, index=rows.index)
        late[several] = rows.loc[several, "asof"].to_numpy() > opens.to_numpy()[position]
        rows = rows[~(late & rows["date"].duplicated())]
    return rows.drop_duplicates("date", keep="last")


def align(rows: pd.DataFrame, spec: Mapping[str, Any], dates: pd.DatetimeIndex, stop: int, asof: Any = None,
          seen: Mapping[str, Any] | None = None, calendar: str | None = None
          ) -> tuple[pd.Series, np.ndarray, dict[str, Any] | None]:
    """(own rows before the first bar, one value per bar row ``dates[:stop]``, the last row's facts or None).

    The facts (live steps only, when ``asof`` is given): the row's ``stamp`` day, the ``date``, ``value`` and
    ``asof`` used, and ``stale`` (no usable value dated on the stamp day). ``seen``: a logged event's facts (a
    replay); on the same stamp day the last row takes their value, so a row written later never changes it."""
    days = _naive_days(dates[:stop])
    if spec["at"] == "close":
        stamps = days
    else:
        following = _naive_days(dates[1:stop + 1])
        stamps = following.append(pd.DatetimeIndex([pd.NaT])) if len(following) < stop else following
    if asof is not None:
        cutoff = pd.Timestamp(asof)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        # a history row without a stamp counts as known; the decision row's own value needs one taken by the cutoff
        decision = (rows["date"] == stamps[-1]) if stop else pd.Series(False, index=rows.index)
        rows = rows[(rows["asof"].isna() & ~decision) | (rows["asof"] <= cutoff)]
    rows = _as_decided(rows, spec["at"], calendar)
    if spec["stale"] == "last":
        rows = rows[np.isfinite(rows["value"].to_numpy())]
    own = pd.DatetimeIndex(rows["date"])
    values = rows["value"].to_numpy(dtype=float)
    taken = pd.DatetimeIndex(rows["asof"])
    position = np.full(stop, -1, dtype=np.int64)
    valid = ~stamps.isna()
    if len(own):
        position[valid] = own.searchsorted(stamps[valid], side="right") - 1
    bar = np.where(position >= 0, np.append(values, np.nan)[np.maximum(position, 0)], np.nan)
    if spec["stale"] == "missing" and stop and len(own):
        # only a value dated after the previous row's stamp (the first row of an open series: after its own day)
        lower = np.empty(stop, dtype="datetime64[ns]")
        lower[0] = np.datetime64("NaT") if spec["at"] == "close" else days[0].asm8
        lower[1:] = stamps[:-1].to_numpy()
        used = own.to_numpy()[np.maximum(position, 0)]
        bar = np.where((position >= 0) & (np.isnat(lower) | (used > lower)), bar, np.nan)
    first = days[0] if stop else pd.Timestamp.max
    if spec["at"] == "close":
        before = own < first
        pre = pd.Series(values[before], index=own[before])
    else:
        # a value dated d sits on the series' own previous date (the day before the open it serves)
        before = np.flatnonzero(own <= first)
        before = before[before > 0]
        pre = pd.Series(values[before], index=own[before - 1])
    facts = None
    if seen is not None and stop and pd.notna(stamps[-1]) and seen.get("stamp") == stamps[-1].date().isoformat():
        bar[-1] = np.nan if seen.get("value") is None else float(seen["value"])
        return pre, bar, dict(seen)
    if asof is not None and stop:
        stamp, at = stamps[-1], position[-1]
        used_day = own[at] if at >= 0 and np.isfinite(bar[-1]) else None
        stale = not (pd.notna(stamp) and used_day is not None and used_day == stamp and np.isfinite(bar[-1]))
        facts = {"at": spec["at"], "stamp": None if pd.isna(stamp) else stamp.date().isoformat(),
                 "date": None if used_day is None else used_day.date().isoformat(),
                 "value": float(bar[-1]) if np.isfinite(bar[-1]) else None,
                 "asof": None if used_day is None or pd.isna(taken[at]) else taken[at].isoformat(), "stale": stale}
    return pre, bar, facts


def compose(name: str, pre: pd.Series, bar: Any, index: pd.DatetimeIndex) -> pd.Series:
    """What a column function reads: the own rows before the first bar, then the bar rows (``index``)."""
    before = pd.DatetimeIndex(pre.index)
    if index.tz is not None and before.tz is None:
        before = before.tz_localize(index.tz)
    values = np.concatenate([pre.to_numpy(dtype=float), np.asarray(bar, dtype=float).reshape(-1)])
    return pd.Series(values, index=before.append(index), name=name)


def write_series_value(path: str | os.PathLike[str], date: Any, value: float, asof: Any = None) -> None:
    """Append one value (``date``, ``value``, ``asof``: the time it was taken, now by default) to a series file
    (parquet, or CSV by its suffix), atomically: written to a temporary file next to it, then renamed."""
    path = Path(path).expanduser()
    stamp = pd.Timestamp.now(tz="UTC") if asof is None else pd.Timestamp(asof)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    csv = path.suffix.lower() == ".csv"
    row = pd.DataFrame({"date": [_naive_days([date])[0]], "value": [float(value)], "asof": [stamp]})
    if path.exists():
        old = pd.read_csv(path) if csv else pd.read_parquet(path)
        old = old.assign(date=_naive_days(old["date"]),
                         asof=pd.to_datetime(old["asof"], utc=True) if "asof" in old.columns else pd.NaT)
        row = pd.concat([old[["date", "value", "asof"]], row], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if csv:
        row.to_csv(temporary, index=False)
    else:
        row.to_parquet(temporary, index=False)
    os.replace(temporary, path)


__all__ = ["AT", "STALE", "align", "compose", "read_series", "series_specs", "write_series_value"]
