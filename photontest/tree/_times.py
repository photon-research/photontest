# SPDX-License-Identifier: MIT
"""Decision times: the slot ``t.times(...)`` of a weights book on bars finer than a day, and where its decisions stand
on the run's rows. The fold works on a small table with one row per bar that decides for some symbol
(``Plan.rows``), not on every minute."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import pandas as pd

from photontest.bar_clock import MINUTE, BarClock, intraday_minutes

#: A flat time is at least this long before the close (a half day's too).
FLAT_BEFORE_CLOSE = 5
_CLOCK = r"([01]\d|2[0-3]):([0-5]\d)"
_TIME = re.compile(_CLOCK)
_WINDOW = re.compile(rf"every\s+(\S+)\s+({_CLOCK})\s*-\s*({_CLOCK}|close)")


@dataclass(frozen=True)
class Times:
    """A slot made of decision times (``times``)."""

    at: tuple[str, ...]
    flat: str | None = None

    def __str__(self) -> str:
        return ", ".join(self.at) + (f", flat {self.flat}" if self.flat else "")

    def spec(self) -> dict[str, Any]:
        """The slot as plain data, in a tree spec and in ``describe``."""
        return {"at": list(self.at), "flat": self.flat}


def times(*at: str, flat: str | None = None) -> Times:
    """The slot of a part that trades at clock times, for a book on bars finer than a day.

    ``at``: times, ``"09:31"``, and windows, ``"every 5m 09:35-11:15"`` (both ends included; ``-close`` runs to the
    last one before the close), in the exchange's time. A time is a moment: it decides on bars finished by then and
    fills at the next bar's open. Between the times the position is held. ``flat``: the time the part is out again,
    every day; without it the part is held overnight."""
    if not at:
        raise ValueError('t.times needs at least one time, such as "09:31" or "every 5m 09:35-11:15"')
    made = Times(tuple(str(item).strip() for item in at), None if flat is None else str(flat).strip())
    for item in made.at:
        _read(item)
    if made.flat is not None:
        _clock_minutes(made.flat)
    return made


def _clock_minutes(text: str) -> int:
    found = _TIME.fullmatch(text)
    if found is None:
        raise ValueError(f'{text!r} is not a clock time from 00:00 to 23:59, such as "09:31"')
    return int(found[1]) * 60 + int(found[2])


def _read(item: str) -> tuple[int, int | None, int | None]:
    """(first time in minutes, step in minutes or None, last time or None for the close) of one item."""
    if not item.startswith("every"):
        return _clock_minutes(item), None, None
    found = _WINDOW.fullmatch(item)
    if found is None:
        raise ValueError(f'{item!r} does not read as a window: write "every 5m 09:35-11:15" or "every 1h 10:30-close"')
    step = intraday_minutes(found[1])
    if step is None:
        raise ValueError(f'{item!r}: {found[1]!r} is not a step; use 1m, 2m, 5m, 10m, 15m, 20m, 30m, 1h, 4h or 8h')
    return _clock_minutes(found[2]), step, None if found[5] == "close" else _clock_minutes(found[5])


class _Slot:
    """One ``Times`` on the clock's sessions: its decision instants with the instant each must act before, and per
    session the first decision and the flat instant."""

    def __init__(self, slot: Times, clock: BarClock) -> None:
        self.clock, opens, closes = clock, clock.session_opens, clock.session_closes
        self.flat = None
        until = closes
        if slot.flat is not None:
            wanted = self._at(_clock_minutes(slot.flat))
            if not (wanted <= closes).any():
                raise ValueError(self._nowhere(slot.flat))
            until = self.flat = self._bar_end(np.minimum(wanted, closes - FLAT_BEFORE_CLOSE * MINUTE))
        found, begins = [], []
        for item in slot.at:
            start, step, stop = _read(item)
            begin = self._at(start)
            if not (begin < closes).any():
                raise ValueError(self._nowhere(item))
            if (self._bar_end(begin) != begin)[begin < closes].all():
                raise ValueError(f"the time {item!r} is not the end of a {clock.size} bar, so nothing is finished then")
            if step is None:
                instants = begin[:, None]
            else:
                end = closes if stop is None else np.minimum(self._at(stop), closes)
                if stop is not None and (self._at(stop) < begin).all():
                    raise ValueError(f"{item!r} ends before it starts")
                if step % clock.minutes:
                    raise ValueError(f"{item!r}: these are {clock.size} bars, so a step must be a multiple of that")
                count = int(max((end - begin).max() // (step * MINUTE) + 1, 1))
                instants = begin[:, None] + np.arange(count) * step * MINUTE
                instants = np.where(instants <= end[:, None], instants, closes[:, None])
            kept = instants < until[:, None]
            if not kept.any():
                raise ValueError(f"{item!r} is at or after the flat time {slot.flat}")
            kept &= instants >= clock.end[0]  # a time before the data begins decides nothing in it
            begins.append(np.where(instants < until[:, None], instants, closes[:, None]).min(axis=1))
            session = np.broadcast_to(np.arange(len(opens))[:, None], instants.shape)
            found.append(np.stack([instants[kept], until[session[kept]]]))
        order = np.unique(np.concatenate(found, axis=1), axis=1)  # sorted by instant
        self.instants, self.before = order[0], order[1]
        self.first = np.min(begins, axis=0)  # per session its first decision, or its close when it has none

    def _at(self, minutes: int) -> np.ndarray:
        """Per session, the first instant after its open that the exchange's clock shows ``minutes``."""
        opened = pd.DatetimeIndex(self.clock.session_opens, tz="UTC").tz_convert(self.clock.zone).tz_localize(None)
        shown = opened.normalize() + pd.Timedelta(minutes=minutes)
        shown = shown.where(shown > opened, shown + pd.Timedelta(days=1))
        return shown.tz_localize(self.clock.zone, ambiguous=np.ones(len(shown), dtype=bool),
                                 nonexistent="shift_forward").tz_convert("UTC").as_unit("ns").asi8

    def _bar_end(self, instants: np.ndarray) -> np.ndarray:
        """The last bar end at or before each instant (inside a trading window; in a break the instant itself)."""
        clock = self.clock
        window = np.searchsorted(clock.opens, instants, side="left") - 1
        length = clock.minutes * MINUTE
        ended = clock.opens[window] + (instants - clock.opens[window]) // length * length
        return np.where(instants < clock.closes[window], ended, instants)

    def _nowhere(self, text: str) -> str:
        return (f"the time {text!r} falls in no session of the calendar: a time comes after the session's open (when "
                "the first bar is finished) and before its close, in the exchange's time")

    def rows(self, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(rows that decide, rows that go flat) of a symbol whose bars are the rows ``own``: its first bar that ends
        at or after each time, when that and the start of the run's next bar, whose open fills it, come before the flat
        time or the close; the first at or after each flat time, whenever that comes."""
        end = self.clock.end[own]
        following = np.r_[self.clock.start[1:], _expected(self.clock)[-1:]][own]

        def first(instants: np.ndarray, before: np.ndarray | None = None) -> np.ndarray:
            found = np.searchsorted(end, instants)
            kept = found < len(own)
            if before is not None:
                kept[kept] = np.maximum(end, following)[found[kept]] < before[kept]
            return own[found[kept]]

        flat = own[:0] if self.flat is None else first(self.flat[self.flat >= self.clock.end[0]])
        return first(self.instants, self.before), flat

    def out(self) -> np.ndarray:
        """The rows from a flat time to the next session's first decision, where the part holds nothing."""
        end = self.clock.end
        session = np.searchsorted(self.first, end, side="right") - 1  # the last session whose decisions began
        return (session < 0) | (end >= self.flat[session])


def _expected(clock: BarClock) -> np.ndarray:
    """When the calendar's next bar after each row starts: at once, or with the next trading window."""
    following = clock.opens[np.minimum(clock.window + 1, len(clock.opens) - 1)]
    return np.where(clock.end < clock.closes[clock.window], clock.end, following)


def check_slot(slot: Times, size: str, calendar: str) -> None:
    """ValueError when ``slot`` cannot work on ``size`` bars of the exchange ``calendar``, judged on an ordinary week
    before there is data."""
    from photontest.bar_context import resolve_calendar_trading_windows

    windows = resolve_calendar_trading_windows(calendar, "2024-03-04", "2024-03-08")
    step = pd.Timedelta(minutes=intraday_minutes(size))
    labels = [stamp for begin, end in zip(windows["start"], windows["end"])
              for stamp in pd.date_range(begin, end, freq=step, inclusive="left")]
    _Slot(slot, BarClock.of(pd.DatetimeIndex(labels), {"timeframe": size, "calendar": calendar, "bar_label": "start"}))


class Plan:
    """Where the decisions of a book's ``Times`` slots stand on the bars ``close`` (rows x symbols)."""

    def __init__(self, slots: Any, clock: BarClock, close: pd.DataFrame) -> None:
        self.like, self._clock = close, clock
        has = close.notna().to_numpy()
        self._slots = {slot: _Slot(slot, clock) for slot in dict.fromkeys(slots)}
        owned = [np.flatnonzero(has[:, j]) for j in range(has.shape[1])]
        traded = [np.flatnonzero(has[:, j] & (clock.window >= 0)) for j in range(has.shape[1])]
        acts = {slot: [made.rows(own) for own in traded] for slot, made in self._slots.items()}
        found = [rows for pairs in acts.values() for pair in pairs for rows in pair]
        #: the run's rows that decide for some symbol
        self.rows = np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)
        shape = (len(self.rows), len(owned))
        #: each symbol's own bars up to each of these rows, and its last own row there (its value there counts for a
        #: symbol without a bar: in another symbol's caps, say)
        self.bars = np.stack([np.searchsorted(own, self.rows, side="right") for own in owned], axis=1) if owned else \
            np.zeros(shape, dtype=np.int64)
        self._last = np.zeros(shape, dtype=np.int64)
        for j, own in enumerate(owned):
            self._last[:, j] = np.r_[own, 0][self.bars[:, j] - 1]
        self._decides: dict[Times, np.ndarray] = {}
        self._leaves: dict[Times, np.ndarray] = {}
        for slot, pairs in acts.items():
            decides, leaves = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
            for j, (decided, flat) in enumerate(pairs):
                decides[np.searchsorted(self.rows, decided), j] = True
                leaves[np.searchsorted(self.rows, flat), j] = True
            self._decides[slot], self._leaves[slot] = decides, leaves & ~decides
        self.table = pd.DataFrame(np.empty(shape), index=close.index[self.rows], columns=close.columns)

    def testable(self) -> np.ndarray:
        """The rows the look-ahead check may cut after: some symbol decides there and the run's next bar is the one the
        calendar has next (after a break, the first one again). After a gap in every symbol's bars, how late that bar
        comes says whether a decision still counts (``_Slot.rows``), which cut history cannot know."""
        clock = self._clock
        decides = np.logical_or.reduce(list(self._decides.values())).any(axis=1)
        rows = self.rows[decides]
        rows = rows[rows < len(clock.end) - 1]
        return rows[clock.start[rows + 1] == _expected(clock)[rows]]

    def pick(self, values: np.ndarray, unready: np.ndarray) -> pd.DataFrame:
        """The table of a leaf's ``values`` (on every row of the run): each symbol's at its last own bar, 0 where it is
        missing or ``unready``."""
        made = np.take_along_axis(values, self._last, axis=0)
        made[np.isnan(made) | unready] = 0.0
        return pd.DataFrame(made, index=self.table.index, columns=self.table.columns, copy=False)

    def standing(self, slot: Times, weights: pd.DataFrame) -> pd.DataFrame:
        """What a part holds on each row of the table: its last decision, 0 before the first and from a flat time on."""
        held = weights.where(self._decides[slot]).mask(self._leaves[slot], 0.0)
        return held.ffill().fillna(0.0)

    def place(self, held: pd.DataFrame, slots: Any) -> pd.DataFrame:
        """The target on every row of the run: ``held`` where one of ``slots`` decides or goes flat for the symbol,
        zero on every row on which all of them are out of the market, else missing (no decision)."""
        slots = list(dict.fromkeys(slots))
        says = np.logical_or.reduce([self._decides[slot] | self._leaves[slot] for slot in slots])
        made = np.full(self.like.shape, np.nan)
        if all(slot.flat is not None for slot in slots):
            made[np.logical_and.reduce([self._slots[slot].out() for slot in slots])] = 0.0
        made[self.rows] = np.where(says, held.to_numpy(), made[self.rows])
        made[self.like.isna().to_numpy()] = np.nan
        return pd.DataFrame(made, index=self.like.index, columns=self.like.columns, copy=False)


def check_blocks(where: str, parts: Any, kind: str) -> None:
    """Refuse by name a combiner or overlay of a part with decision times that works on days or prices: the fold has
    one row per decision there, no daily row."""
    from photontest.tree._book import _asked, _label
    from photontest.tree._library import BY_ROW

    allowed = [name for name, (fn, fits) in BY_ROW.items() if fits == kind]
    for part in parts:
        if kind == "combiner" and not _asked(part, bars=None, slot=None):
            continue
        if part.fn not in [fn for fn, fits in BY_ROW.values() if fits == kind]:
            raise ValueError(f"{where}: {_label(part)} does not work with decision times (t.times) yet: it may read "
                             f"prices or count days, and here a row is one decision. What works: {', '.join(allowed)}; "
                             "do the rest in the leaf")
