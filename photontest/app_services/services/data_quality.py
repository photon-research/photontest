"""What looks wrong in a set of prices, in plain words: ``photontest data check``, ``pt.data_check``, PhotonDesk's Data page and the
agent tool ``data_check``. It only tells: nothing here changes data or stops a run. The agent session's stored symbol lists live here
too."""
import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from photontest.data_validation import ohlc_in_range_mask

SHOWN = 100  # symbols listed per finding; the counts are always complete
NOTE_BARS = 3_000_000  # a run on more bars gets no line about its prices


class _Bars(NamedTuple):
    """The rows of a (date, symbol) frame: each one's date and symbol number, and the places of those with a close, by symbol and date
    (a row without one is a day the symbol did not trade)."""
    dates: pd.DatetimeIndex
    symbols: pd.Index
    row: np.ndarray
    column: np.ndarray
    at: np.ndarray


def _bars(frame: pd.DataFrame) -> _Bars:
    index = frame.index
    date, symbol = index.names.index("date"), index.names.index("symbol")
    dates, row, column = pd.DatetimeIndex(index.levels[date]), np.asarray(index.codes[date]), np.asarray(index.codes[symbol])
    if not dates.is_monotonic_increasing:
        order = dates.argsort()
        dates, row = dates[order], np.argsort(order)[row]
    at = np.argsort(column, kind="stable") if (row[1:] >= row[:-1]).all() else np.lexsort((row, column))
    closed = np.isfinite(frame["C"].to_numpy(dtype=float))
    return _Bars(dates, index.levels[symbol], row, column, at if closed.all() else at[closed[at]])


def _jumps(frame: pd.DataFrame, bars: _Bars) -> Tuple[np.ndarray, np.ndarray]:
    """Places in ``bars.at`` where the close jumps more than 40% on a day that was ordinary otherwise: (odd bars, the next one is back at
    the old price; new levels, the prices stay there).

    A real crash or squeeze comes with heavy trading. So the day traded less than 3 times its usual value or shares (a split changes the
    shares, a wrong price the value), and the move is 3 times the largest of the 20 bars before; a new level opens there, within 3 times
    the usual range. A symbol whose usual day has no range (one trade) is left out: its price does jump. Measured on 35,000 US symbols,
    listed and OTC, from 2019 to 2026: this finds 9 of 10 splits of liquid symbols, and names about one real crash or bankruptcy per 500
    symbols."""
    O, H, L, C, V = (frame[name].to_numpy(dtype=float) for name in "OHLCV")
    at, close = bars.at, C[bars.at]
    with np.errstate(all="ignore"):
        ratio = close[1:] / close[:-1]
        jump = np.flatnonzero((ratio > 1.4) | (ratio < 0.6)) + 1
        symbol = bars.column[at[jump]]
        jump, symbol = (part[symbol == bars.column[at[jump - 1]]] for part in (jump, symbol))
        before = jump[:, None] - np.arange(1, 22)
        own, before = before >= 0, np.maximum(before, 0)
        own &= bars.column[at[before]] == symbol[:, None]
        jump, symbol, before, own = (part[own[:, 4]] for part in (jump, symbol, before, own))  # five bars say what is usual
        if not len(jump):
            return jump, jump
        here, past, last = at[jump], at[before], close[jump - 1]
        usual = lambda values: np.nanmedian(np.where(own, values, np.nan)[:, :20], axis=1)
        moves = np.where(own[:, 1:], np.abs(np.log(C[past[:, :-1]] / C[past[:, 1:]])), 0.0).max(axis=1)
        spread, wide = np.log(H[here] / L[here]), usual(np.log(H[past] / L[past]))
        quiet = (C[here] * V[here] < 3 * usual(C[past] * V[past])) | (V[here] < 3 * usual(V[past]))
        ordinary = quiet & (np.abs(np.log(C[here] / last)) > 3 * moves) & (wide > 0)
        after = at[np.minimum(jump + 1, len(at) - 1)]
        back = (bars.column[after] == symbol) & (after != here) & (np.abs(C[after] / last - 1) < 0.1) & (np.abs(O[after] / last - 1) < 0.1)
        opened = O[here] / last
        level = ((opened > 1.4) | (opened < 0.6)) & (spread > 0) & (spread <= 3 * wide)
    return jump[ordinary & back], jump[ordinary & ~back & level]


def _split(old: float, new: float) -> str:
    """The split that would explain a new price level, when a plain one does."""
    times = max(old / new, new / old)
    whole = round(times)
    if abs(times / whole - 1) > 0.04 or whole > 50 or whole > 10 and whole % 5:
        return ""
    return f", as after a {whole}-for-1 split" if new < old else f", as after a 1-for-{whole} reverse split"


_FAULTS = ("a price is missing", "a price is zero or negative", "the high is below the low", "the open or close is outside the high and low",
           "the volume is missing or negative")


def _faults(O, H, L, C, V) -> np.ndarray:
    """What is impossible about each bar, as a place in ``_FAULTS`` from 1 (0: nothing): the bars a run refuses."""
    known = np.isfinite([O, H, L, C])
    return np.select([~known.any(axis=0), ~known.all(axis=0), np.minimum.reduce([O, H, L, C]) <= 0, H < L, ~ohlc_in_range_mask(O, H, L, C),
                      ~(np.isfinite(V) & (V >= 0))], range(6), 0)


def _count(count: int, unit: str = "symbol") -> str:
    return f"{count:,} {unit}" + "s" * (count != 1)


def _day(date: pd.Timestamp) -> str:
    return str(date.date() if date == date.normalize() else date)


def _stretches(days: Sequence[int], sessions: pd.DatetimeIndex) -> str:
    """Missing sessions by name, the ones that follow each other as one stretch."""
    runs = np.split(days, np.flatnonzero(np.diff(days) > 1) + 1)
    named = [_day(sessions[run[0]]) + (f" to {_day(sessions[run[-1]])} ({len(run)} days)" if len(run) > 1 else "") for run in runs[-3:]]
    return ", ".join(named) + (f" and {len(days) - sum(map(len, runs[-3:]))} earlier days" if len(runs) > 3 else "")


def _missing_days(bars: _Bars, calendar: str, other: Sequence[int], ended: np.ndarray) -> Tuple[List[Dict[str, str]], int, np.ndarray]:
    """(one row per symbol that lacks sessions of ``calendar`` from its first bar on, the most first; how many do; which ones lack days
    on more than 10 occasions). One that has ``ended`` counts to its last bar. The symbols ``other`` and those
    with weekend bars do not keep these days."""
    import pandas_market_calendars as mcal

    days, row, column = bars.dates.tz_localize(None).normalize(), bars.row[bars.at], bars.column[bars.at]
    try:
        sessions = mcal.get_calendar(calendar).valid_days(days[row.min()], days[row.max()]).tz_localize(None)
    except RuntimeError as exc:
        raise ValueError(f"There is no exchange calendar {calendar!r}. Examples: NYSE, LSE, XETR, TSX, 24/7.") from exc
    held = np.zeros((len(sessions), len(bars.symbols)), dtype=bool)
    session = np.minimum(sessions.searchsorted(days), len(sessions) - 1)
    on = (sessions[session] == days)[row]
    held[session[row[on]], column[on]] = True
    alive = np.logical_or.accumulate(held) & (~ended | np.logical_or.accumulate(held[::-1])[::-1])
    alive[:, other] = False
    if calendar != "24/7":
        alive[:, column[(days.day_of_week >= 5)[row]]] = False
    gone = alive & ~held
    thin = (gone[1:] & ~gone[:-1]).sum(axis=0) > 10
    missing = np.where(thin, 0, gone.sum(axis=0))
    order = [j for j in np.argsort(-missing, kind="stable") if missing[j]]
    rows = [{"name": str(bars.symbols[j]), "text": _stretches(np.flatnonzero(gone[:, j]), sessions)} for j in order[:SHOWN]]
    return rows, len(order), thin


def _gaps_in_a_day(bars: _Bars) -> np.ndarray:
    """How many bars are missing between each place in ``bars.at`` and the one before it, on the same day. A bar is due at a time that half
    of the days have, so a lunch break, a short day or a late start is no gap. Nothing on daily bars."""
    row, column = bars.row[bars.at], bars.column[bars.at]
    stamps = bars.dates.tz_localize(None)
    days, used = stamps.normalize(), np.unique(row)
    times, time = np.unique(stamps - days, return_inverse=True)
    due = np.bincount(time[used], minlength=len(times)) >= days[used].nunique() / 2
    before = np.r_[0, np.cumsum(due)]  # the due times before each time
    between = before[time[row[1:]]] - before[time[row[:-1]] + 1]
    return np.r_[0, np.where((column[1:] == column[:-1]) & (days[row[1:]] == days[row[:-1]]), np.maximum(between, 0), 0)]


def _listed(bars: _Bars, places: np.ndarray, words: Callable[[int], str]) -> Tuple[List[Dict[str, str]], int]:
    """(one row per symbol with its latest case, the latest first; how many symbols) for cases at these rows of the frame; ``words`` tells
    a case by its number."""
    latest = np.argsort(-bars.row[places], kind="stable")
    columns, first, count = np.unique(bars.column[places[latest]], return_index=True, return_counts=True)
    order = np.argsort(first)[:SHOWN]
    return [{"name": str(bars.symbols[columns[k]]), "text": f"{_day(bars.dates[bars.row[places[case]]])}  {words(case)}"
             + (f" (and {count[k] - 1} earlier)" if count[k] > 1 else "")} for k, case in zip(order, latest[first[order]])], len(columns)


def _load(source: Any, data: Any, file_bindings: Any) -> Tuple[pd.DataFrame, str, Mapping[str, Any]]:
    """(the prices a run would read, without the check that stops it at a bad bar; their source; the run's options)."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec
    from photontest.research.book_stream import script_prices

    if isinstance(source, pd.DataFrame):
        return source, "the frame", {}
    options = {"data_validation_mode": "off"}
    if str(source).casefold().endswith(".rts"):
        spec, frame = script_prices(source, data=data, file_bindings=file_bindings, engine_options=options)
    else:
        if str(source).casefold().endswith(".csv"):
            options["timeframe"] = "1m"  # a file with a Time column needs a bar size, and no check reads it
        spec = RunSpec("data check", str(source), "1900-01-01", "2100-01-01", engine_options=options)
        frame = load_data(spec)
    return frame, spec.data_source, spec.engine_options


def data_check(source: Any, *, data: Any = None, calendar: Optional[str] = None,
               file_bindings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """What looks wrong in the prices of ``source``: an .rts script, a CSV or Parquet file, ``yahoo:SPY,QQQ`` or a (date, symbol) frame.

    ``findings`` has one entry per kind of case: ``title``, ``meaning``, ``wrong`` (False: good to know, may be right), ``count`` and
    ``unit`` (how many symbols or columns) and ``rows`` (``name`` and its latest case in words, 100 at most). ``wrong`` counts the symbols
    with something wrong; ``notes`` say what could not be checked; ``columns`` holds the plain numbers of each numeric column. ``calendar`` (NYSE, 24/7) finds missing days; a script's own Calendar and Yahoo's US symbols need none.
    ``data`` and ``file_bindings`` are those of ``run_rts``. Nothing is changed, and nothing is graded: real crashes are left out."""
    from photontest.data import normalize_ohlcv_columns, symbol_ends, yahoo_symbols

    frame, source_name, options = _load(source, data, file_bindings)
    frame = normalize_ohlcv_columns(frame, copy=False)
    frame = frame if "V" in frame.columns else frame.assign(V=0.0)
    if absent := [word for word in ("date", "symbol") if word not in frame.index.names] + [
            word for word in ("Open", "High", "Low", "Close") if word[0] not in frame.columns]:
        raise ValueError(f"There is no {', '.join(absent)} in {source_name}; its columns are {', '.join(map(str, frame.columns))}")
    bars, prices = _bars(frame), [frame[letter].to_numpy(dtype=float) for letter in "OHLCV"]
    if not len(bars.at):
        raise ValueError(f"There are no prices in {source_name}")
    at, column, row = bars.at, bars.column[bars.at], bars.row[bars.at]
    O, close, volume = prices[0], prices[3][at], prices[4]
    findings, wrong, notes = [], set(), []

    def add(title: str, meaning: str, rows: List[Dict[str, str]], count: int, places: Optional[np.ndarray] = None, unit: str = "symbol") -> None:
        if count:
            findings.append({"title": title, "meaning": meaning, "wrong": places is not None, "count": count, "unit": unit, "rows": rows})
            wrong.update(() if places is None else np.unique(bars.column[places]).tolist())

    def closes(place: int) -> str:
        near = range(place - 1, min(place + 2, len(at)))
        return "closes " + ", ".join(f"{close[k]:g}" for k in near if column[k] == column[place])

    fault = _faults(*prices)
    bad = np.flatnonzero(fault)
    bar = lambda k: ", ".join(f"{word} {values[k]:g}" for word, values in zip(("open", "high", "low", "close", "volume"), prices))
    add("Impossible bars", "A run stops at them.",
        *_listed(bars, bad, lambda k: f"{_FAULTS[fault[bad[k]] - 1]}: {bar(bad[k]).replace('nan', 'none')}"), bad)
    again = 1 + np.flatnonzero((column[1:] == column[:-1]) & (row[1:] == row[:-1]))
    same = np.all([(values[at[again]] == values[at[again - 1]]) | np.isnan(values[at[again]]) for values in prices], axis=0)
    add("The same bar twice", "A run on the file stops at them; a script's Import takes the first one.", *_listed(
        bars, at[again], lambda k: "twice, with the same numbers" if same[k] else
        f"twice, with closes {close[again[k] - 1]:g} and {close[again[k]]:g}"), at[again])
    odd, level = _jumps(frame, bars)
    add("One odd bar", "The close jumps more than 40% and the next bar is back at the old price, on a day without heavy trading.",
        *_listed(bars, at[odd], lambda k: closes(odd[k])), at[odd])
    add("A new price level overnight", "The price opens more than 40% away and stays there, on an ordinary day's trading, while a real crash "
        "comes with heavy trading. Most often a split or a spin-off the prices do not allow for, or a symbol another company took over.",
        *_listed(bars, at[level], lambda k: closes(level[k]) + _split(close[level[k] - 1], O[at[level[k]]])), at[level])
    dated = [symbol for symbol, facts in (options.get("instrument_metadata_by_symbol") or {}).items()
             if facts.get("delist_date", facts.get("DelistDate"))]
    ended = symbol_ends(frame)[1]
    gone = bars.symbols.isin(ended.index[ended])
    last = np.flatnonzero(np.r_[column[1:] != column[:-1], True])
    ends = last[gone[column[last]] & ~bars.symbols[column[last]].isin(dated)]
    add("Prices end early", "Right for a company that left the exchange, wrong for one that still trades; there is no delisting date to tell. "
        "A position held there closes at the last price after 5 days.", *_listed(bars, at[ends], lambda k: f"the last bar, close {close[ends[k]]:g}"))
    from_yahoo = yahoo_symbols(source_name)
    yahoo = calendar is None and from_yahoo
    calendar = calendar or options.get("calendar") or ("NYSE" if yahoo else None)
    lost = _gaps_in_a_day(bars)
    thin = np.bincount(column[lost > 0], minlength=len(bars.symbols)) > 10
    gaps = np.flatnonzero((lost > 0) & ~thin[column])
    add("Gaps within a day", "Bars missing at times of the day that most days have. Minutes without a trade look the same.", *_listed(
        bars, at[gaps], lambda k: f"{_count(int(lost[gaps[k]]), 'bar')} missing since {bars.dates[row[gaps[k] - 1]].time()}"))
    if calendar:
        other = [j for j, symbol in enumerate(bars.symbols) if yahoo and not str(symbol).replace("-", "").isalnum()]
        rows, symbols, rare = _missing_days(bars, calendar, other, gone)
        thin |= rare
        opened = "Crypto trades every day." if calendar == "24/7" else f"{calendar} was open."
        add("Days without a bar", f"{opened} A halt or a day without a trade looks the same; a long gap is often another "
            "company under the same symbol.", rows, symbols)
        if other:
            notes.append("Missing days were checked for US symbols only.")
    else:
        notes.append("Missing days were not checked: the prices do not say which exchange they are from.")
    if thin.any():
        notes.append(f"{_count(int(thin.sum()))} lacked days or bars on more than 10 occasions, as thinly traded ones do; those are not listed.")
    held, traded = np.unique(column), np.unique(column[volume[at] > 0])
    days = np.asarray((bars.dates[row[last]] - bars.dates[row[np.r_[0, last[:-1] + 1]]]).days)
    if len(held) >= 50 and days.sum() >= 300 * 365 and gone.sum() < 0.005 * days.sum() / 365:
        add("Hardly any symbol ever ended", f"{gone.sum()} of {len(held)} ended in up to {days.max() / 365:.0f} years, though every year some "
            "companies are bought or fail. A list of today's stocks looks like this: it leaves those out, so every result on it is better "
            "than it could have been. Right for futures and currencies.", [], len(held))
    numbers, blank = {}, []
    for name in frame.columns:
        values = frame[name].iloc[at]
        if not from_yahoo and name not in list("OHLCV") and (empty := values.isna().to_numpy()).any():
            blank.append({"name": str(name), "text": f"empty on {empty.sum():,} of {len(at):,} bars, in {_count(len(np.unique(column[empty])))}"})
        if values.dtype.kind in "iuf" and len(numbers) < SHOWN:
            known = values[np.isfinite(values)]
            numbers[str(name)] = {"filled": len(known), **{word: float(value) if len(known) else None for word, value in zip(
                ("lowest", "highest", "average"), (known.min(), known.max(), known.mean()))}}
    add("Empty cells in other columns", "A formula finds no value there. The first bars of a running number are often empty.",
        blank[:SHOWN], len(blank), unit="column")
    if len(traded):
        silent = [{"name": str(bars.symbols[k]), "text": ""} for k in np.setdiff1d(held, traded)]
        add("No volume on any day", "Right for an index, wrong for a stock.", silent[:SHOWN], len(silent))
    else:
        notes.append("The prices have no volume, so jumps were not checked: without it a split looks like a crash.")
    return {"source": source_name, "symbols": len(held), "bars": len(at), "first": _day(bars.dates[row.min()]), "last": _day(bars.dates[row.max()]),
            "wrong": len(wrong), "columns": numbers, "findings": sorted(findings, key=lambda finding: not finding["wrong"]), "notes": notes}


def prices_note(frame: pd.DataFrame) -> Optional[str]:
    """One line for a run's notes when a jump in its prices looks like a fault; None for most runs. The run itself stops at impossible bars."""
    if len(frame) > NOTE_BARS or not set("OHLCV") <= set(frame.columns):
        return None
    bars = _bars(frame)
    found = np.unique(bars.column[bars.at[np.concatenate(_jumps(frame, bars))]])
    names = ", ".join(str(bars.symbols[k]) for k in found[:5]) + (", ..." if len(found) > 5 else "")
    return f"The prices of {_count(len(found))} look wrong ({names}). The data check shows them." if len(found) else None


def check_lines(report: Mapping[str, Any], shown: int = 5) -> List[str]:
    """The report as the command prints it."""
    lines = [f"{report['source']}: {_count(report['symbols'])}, {report['bars']:,} bars, {report['first']} to {report['last']}"]
    for wrong, heading in ((True, "Looks wrong"), (False, "Good to know")):
        found = [finding for finding in report["findings"] if finding["wrong"] == wrong]
        lines += ["", heading if found else "Nothing looks wrong."] if found or wrong else []
        for finding in found:
            more = finding["count"] - shown if finding["rows"] else 0
            wide = max((len(row["name"]) for row in finding["rows"][:shown]), default=0)
            lines += [f"  {finding['title']}: {_count(finding['count'], finding['unit'])}", f"    {finding['meaning']}",
                      *(f"    {row['name']:<{wide}}  {row['text']}".rstrip() for row in finding["rows"][:shown]),
                      *([f"    and {more:,} more"] if more > 0 else [])]
    return [*lines, *([""] if report["notes"] else []), *report["notes"]]


def main(argv: Sequence[str]) -> int:
    from photontest.cli import _DATA_HELP, _parse_bindings, _print_refusal
    from photontest.research.cli_options import with_options

    parser = argparse.ArgumentParser(prog="photontest data", description="Look at prices before you trust a result.")
    check = parser.add_subparsers(dest="command", required=True).add_parser(
        "check", help="say in plain words what looks wrong in a script's or a file's prices", description="Say in plain words what looks "
        "wrong in the prices: impossible bars, the same bar twice, odd jumps, splits left in, prices that end early, missing days. It "
        "only tells: no data are changed and no run is stopped.")
    check.add_argument("source", help="an .rts script, a CSV or Parquet file, or yahoo:SPY,QQQ")
    check.add_argument("--calendar", metavar="NAME", help="the exchange whose open days the prices should have, such as NYSE; 24/7 for crypto")
    check.add_argument("--data", help=_DATA_HELP)
    check.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                       help="bind an RTS source path to a local file; may be repeated")
    check.add_argument("--json", action="store_true", help="print up to 100 symbols of each kind as JSON")
    parsed = parser.parse_args(list(argv))
    try:
        report = data_check(parsed.source, data=parsed.data, calendar=parsed.calendar, file_bindings=_parse_bindings(parsed.bind) or None)
    except Exception as exc:
        return _print_refusal(exc, parsed.json)
    print(json.dumps(report, indent=2) if parsed.json else "\n".join(map(with_options, check_lines(report))))
    return 0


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

