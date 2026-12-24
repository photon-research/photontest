# SPDX-License-Identifier: MIT
"""When each row of an intraday run starts and ends on its exchange calendar, and coarser finished bars on that clock
(``bars.tf`` of a column function, the decision times of a weights book)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

MINUTE = 60 * 10**9


def intraday_minutes(code: Any) -> int | None:
    """The minutes of an intraday bar size code (``"5m"``, ``"1h"``), else None."""
    from photontest.bar_context import _intraday_minutes

    return _intraday_minutes(code)


@dataclass(frozen=True)
class BarClock:
    """The rows of a run (times are nanoseconds in UTC). A window is one stretch of trading; a session has one, or
    more around a lunch break. A row outside the calendar's sessions has window -1."""

    index: pd.DatetimeIndex
    size: str  # the run's bar size code
    minutes: int
    start: np.ndarray  # when each row starts
    end: np.ndarray  # when each row is finished
    window: np.ndarray  # each row's window
    opens: np.ndarray  # per window
    closes: np.ndarray
    session: np.ndarray  # per window: its session
    days: pd.DatetimeIndex  # per session: its date
    zone: Any  # the exchange's timezone
    local_zone: Any  # the timezone of the row labels
    label: str  # which end of its bar a row label names
    begin: int  # when the first row inside a session starts
    options: Mapping[str, Any] = field(repr=False)

    @classmethod
    def of(cls, index: pd.DatetimeIndex, options: Mapping[str, Any]) -> BarClock:
        """The clock of the rows ``index`` under the run's ``options``; ValueError when they do not give one."""
        from photontest.bar_context import _calendar_timezone, _edge_label, resolve_calendar_trading_windows

        size, minutes = str(options.get("timeframe") or "1d"), intraday_minutes(options.get("timeframe"))
        if minutes is None:
            raise ValueError(f"needs bars finer than a day, and this run's timeframe is {size}: give the size of its "
                             'bars, the option timeframe ("5m") or BarSize in a script')
        calendar, label = options.get("calendar"), _edge_label(options.get("bar_label"))
        if not calendar or label not in ("start", "end"):
            raise ValueError('needs the run options calendar (the exchange, "XNYS" for US stocks; Calendar: XNYS in a '
                             'script\'s Settings) and bar_label ("start" or "end": which end of its bar a timestamp '
                             'names; BarTimes: in a script\'s Import)')
        zone = _calendar_timezone(str(calendar))
        local = index if index.tz is not None else index.tz_localize(options.get("timezone") or zone)
        stamp = local.tz_convert("UTC").as_unit("ns").asi8
        dates = local.tz_convert(zone).tz_localize(None).normalize()
        weeks = pd.Timedelta(days=14)  # past any holiday
        windows = resolve_calendar_trading_windows(str(calendar), str((dates[0] - weeks).date()),
                                                   str((dates[-1] + weeks).date()))
        opens, closes = windows["start"].array.asi8, windows["end"].array.asi8
        ids, session = np.unique(windows["session_id"].to_numpy(), return_inverse=True)
        inside = stamp - (label == "end")  # a point inside the bar
        window = np.searchsorted(opens, inside, side="right") - 1
        window[(window >= 0) & (inside >= closes[window])] = -1
        length = minutes * MINUTE
        start = stamp - (length if label == "end" else 0)
        known = np.flatnonzero(window >= 0)
        begun = opens[window[known]] + (inside[known] - opens[window[known]]) // length * length
        end = start + length
        start[known] = begun
        end[known] = np.minimum(begun + length, closes[window[known]])
        named = begun if label == "start" else end[known]
        if (named != stamp[known]).any():
            bad = local[known[np.argmax(named != stamp[known])]]
            raise ValueError(f"needs {size} bars counted from the session open; the bar {bad} is not (bar_label "
                             f"{label!r}, calendar {calendar!r})")
        return cls(index=index, size=size, minutes=minutes, start=start, end=end, window=window, opens=opens, closes=closes,
                   session=session, days=pd.DatetimeIndex(pd.to_datetime(ids.astype(str), format="%Y%m%d")), zone=zone,
                   local_zone=local.tz, label=label, begin=int(begun[0]) if known.size else 0, options=options)

    def coarser(self, index: pd.DatetimeIndex, size: str) -> BarClock:
        """The clock of the ``size`` bars ``index`` that ``coarse`` made."""
        return self.of(index, {**self.options, "timeframe": size})

    @property
    def session_opens(self) -> np.ndarray:
        """Each session's open."""
        return self.opens[np.searchsorted(self.session, np.arange(len(self.days)))]

    @property
    def session_closes(self) -> np.ndarray:
        """Each session's close."""
        return self.closes[np.searchsorted(self.session, np.arange(len(self.days)), side="right") - 1]

    def coarse(self, size: str, load: Callable[[str], pd.DataFrame], daily: Mapping[str, pd.DataFrame] | None = None
               ) -> tuple[Callable[[str], pd.DataFrame], np.ndarray]:
        """The finished ``size`` bars: ``read(name)`` gives a field of them (one row per bar), and for each row of the
        run the position of the last one finished by the row's end (-1: none yet). ``daily``: the fields of the run's
        supplied daily bars (dates x symbols), read for ``"1d"`` instead of building days."""
        minutes = 1440 if size == "1d" else intraday_minutes(size)
        if minutes is None or minutes % self.minutes:
            raise ValueError(f"cannot build {size!r} bars from {self.size} bars (a whole multiple of them up to \"8h\", "
                             "or \"1d\")")
        rows = np.flatnonzero(self.window >= 0)
        window = self.window[rows]
        if daily and rows.size:
            return self._supplied(daily, self.session[window[0]])
        if size == "1d":
            begins, ends = self.session_opens[self.session[window]], self.session_closes[self.session[window]]
        else:
            opens, length = self.opens[window], minutes * MINUTE
            begins = opens + (self.end[rows] - 1 - opens) // length * length
            ends = np.minimum(begins + length, self.closes[window])
        first = np.flatnonzero(np.r_[True, begins[1:] != begins[:-1]]) if rows.size else rows
        if rows.size and self.begin > begins[0]:  # the beginning of the first one is not in the data
            first = first[1:]
        done = int(np.searchsorted(ends[first], self.end[-1], side="right")) if first.size else 0
        begins, ends = begins[first[:done]], ends[first[:done]]
        last = np.searchsorted(ends, self.end, side="right") - 1
        index = (self.days[self.session[window[first[:done]]]] if size == "1d" else
                 self._stamps(begins if self.label == "start" else ends))

        def read(name: str) -> pd.DataFrame:
            frame = load(name)
            values = frame.to_numpy()
            values = values if len(rows) == len(values) else values[rows]
            made = _FIELDS.get(name, _last)(values, first)[:done] if done else values[:0]
            made.flags.writeable = False
            return pd.DataFrame(made, index=index, columns=frame.columns, copy=False)

        return read, last

    def _supplied(self, daily: Mapping[str, pd.DataFrame], first: int
                  ) -> tuple[Callable[[str], pd.DataFrame], np.ndarray]:
        """The supplied days up to the last finished session, with an empty row for a session from the one before the
        run's ``first`` on that they lack: a missing day reads missing, never an older one."""
        last = np.searchsorted(self.session_closes, self.end, side="right") - 1
        given = daily["C"].index
        until = int(last.max(initial=first - 1))
        index = given[given <= self.days[until]].union(self.days[first - 1: until + 1])
        return lambda name: daily[name].reindex(index), index.get_indexer(self.days)[last]

    def _stamps(self, instants: np.ndarray) -> pd.DatetimeIndex:
        """Instants as the run labels its rows."""
        made = pd.DatetimeIndex(instants, tz="UTC").tz_convert(self.local_zone).as_unit(self.index.unit)
        return made if self.index.tz is not None else made.tz_localize(None)


def _first(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Each group's first value that is not missing."""
    return _pick(values, starts, np.minimum, len(values))


def _last(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Each group's last value that is not missing."""
    return _pick(values, starts, np.maximum, -1)


def _pick(values: np.ndarray, starts: np.ndarray, which: np.ufunc, none: int) -> np.ndarray:
    rows = np.where(np.isfinite(values), np.arange(len(values), dtype=np.int32)[:, None], np.int32(none))
    found = which.reduceat(rows, starts, axis=0)
    missing = found == none
    out = np.take_along_axis(values, np.where(missing, 0, found).astype(np.intp), axis=0)
    out[missing] = np.nan
    return out


def _total(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    known = np.isfinite(values)
    out = np.add.reduceat(np.where(known, values, 0.0), starts, axis=0)
    out[~np.logical_or.reduceat(known, starts, axis=0)] = np.nan
    return out


_FIELDS = {"O": _first, "H": np.fmax.reduceat, "L": np.fmin.reduceat, "C": _last, "V": _total}
