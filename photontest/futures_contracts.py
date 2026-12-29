"""Which dated futures contract a continuous symbol stands for on a day: one rule for the backtest and for live.

A futures book names each continuous symbol's root, point value and switch rule once::

    instrument_metadata_by_symbol:
      MES.n.0: {root: MES, point_value: 5, roll_days_before_expiry: 7}

``contract_for`` is the rule: the first quarterly (H/M/U/Z) contract whose expiry (the third Friday, or the NYSE trading
day before it) is more than N calendar days after the session date. Live trades that contract
(``photontest_live.futures_contracts``); a backtest names the days on which it changes under an open position
(``add_rolls``). The price series keeps its own days for changing contracts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import re
from typing import Any

QUARTERLY_MONTHS = (3, 6, 9, 12)
DEFAULT_ROLL_DAYS = 7
# Cash-settled US index futures: the rule below is right for these roots alone (others expire on another day or deliver).
INDEX_ROOTS = ("ES", "MES", "NQ", "MNQ", "RTY", "M2K", "YM", "MYM")
_CONTRACT = re.compile(r"^([A-Z0-9]+)\.(\d{4})(\d{2})$")


@dataclass(frozen=True)
class FuturesSymbol:
    """One continuous research symbol of a futures book."""

    symbol: str
    root: str
    point_value: float
    roll_days: int = DEFAULT_ROLL_DAYS


def futures_symbols(metadata: Mapping[str, Any] | None,
                    point_values: Mapping[str, float] | None = None) -> dict[str, FuturesSymbol]:
    """The research symbols of ``instrument_metadata_by_symbol`` that name a ``root``.
    ``point_values``: the engine's resolved value per symbol (else the declared one, else 1)."""
    out = {}
    for symbol, meta in dict(metadata or {}).items():
        if not isinstance(meta, Mapping) or not str(meta.get("root") or "").strip():
            continue
        declared = meta.get("point_value", meta.get("multiplier"))
        value = (point_values or {}).get(str(symbol), declared if declared is not None else 1.0)
        out[str(symbol)] = FuturesSymbol(
            symbol=str(symbol), root=str(meta["root"]).strip().upper(), point_value=float(value),
            roll_days=int(meta.get("roll_days_before_expiry", DEFAULT_ROLL_DAYS)))
    return out


@lru_cache(maxsize=64)
def _nyse_sessions(year: int) -> frozenset[date]:
    import pandas_market_calendars as mcal

    days = mcal.get_calendar("XNYS").valid_days(start_date=f"{year}-01-01", end_date=f"{year}-12-31")
    return frozenset(day.date() for day in days)


def is_session(day: date) -> bool:
    return day in _nyse_sessions(day.year)


def quarterly_expiry(year: int, month: int) -> date:
    """The third Friday of the month, or the NYSE trading day before it when that Friday is a
    holiday (equity index futures' last trading day)."""
    first = date(year, month, 1)
    day = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
    return day if is_session(day) else session_before(day)


def parse_contract(contract_id: str) -> tuple[str, int, int] | None:
    """(root, year, month) of a dated id ``ROOT.YYYYMM``, else None."""
    match = _CONTRACT.match(str(contract_id or "").strip())
    if match is None or not 1 <= int(match.group(3)) <= 12:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))


def session_before(day: date) -> date:
    """The last NYSE session before ``day``."""
    day -= timedelta(days=1)
    while not is_session(day):
        day -= timedelta(days=1)
    return day


def contract_expiry(contract_id: str) -> date | None:
    parsed = parse_contract(contract_id)
    return None if parsed is None else quarterly_expiry(parsed[1], parsed[2])


def contract_for(meta: FuturesSymbol, session_date: date) -> str:
    """The dated contract the switch rule trades on ``session_date``."""
    for index in range(8):
        year, month = session_date.year + index // 4, QUARTERLY_MONTHS[index % 4]
        if (quarterly_expiry(year, month) - session_date).days > meta.roll_days:
            return f"{meta.root}.{year}{month:02d}"
    raise ValueError(f"no quarterly {meta.root} contract expires more than {meta.roll_days} days ahead")


def sessions_to_expiry(contract_id: str, today: date) -> int | None:
    """NYSE sessions from ``today`` (inclusive) before the contract's expiry, as PhotonOMS counts."""
    expiry = contract_expiry(contract_id)
    if expiry is None:
        return None
    count, day = 0, today
    while day < expiry:
        count += is_session(day)
        day += timedelta(days=1)
    return count


def contract_before(contract_id: str) -> str:
    """The quarterly contract before this one."""
    root, year, month = parse_contract(contract_id)
    return f"{root}.{year - (month == 3)}{(month - 4) % 12 + 1:02d}"


def add_rolls(results: Any, options: Mapping[str, Any] | None) -> Any:
    """``futures_rolls`` on each row of a target book's result, for the symbols that name a ``root``: the days on which the
    rule changes the contract under a position, ``{date, symbol, from_contract, to_contract, quantity}``. ``quantity`` is
    the net contracts of all target strategies after the day's trades. A position opened or turned round that day is in
    the new contract already: no roll. The list says what live has to roll; it moves no money."""
    symbols = futures_symbols((options or {}).get("instrument_metadata_by_symbol"))
    if not symbols or (options or {}).get("_live_step"):
        return results
    rows = results if isinstance(results, list) else [results]
    books = [row["target"] for row in rows if row.get("target")]
    if not books:
        return results
    if rows[-1].get("name") == "PORTFOLIO" and rows[-1].get("target"):
        books = books[-1:]  # the account's row holds the fills of every strategy
    days = [bar.date() for bar in rows[0].get("bar_dates") or ()]
    first = int(rows[0].get("source_bar_offset") or 0)  # a date window: its fills keep the numbers of all bars
    fills: dict[str, dict[int, float]] = {}
    for fill in (fill for book in books for fill in book.get("fills") or ()):
        by_bar, bar = fills.setdefault(str(fill["symbol"]), {}), max(int(fill["bar_index"]) - first, -1)  # -1: before it
        by_bar[bar] = by_bar.get(bar, 0.0) + float(fill["signed_quantity"])
    rolls = []
    for symbol, meta in symbols.items():
        traded, contract = fills.get(symbol, {}), None
        held = traded.get(-1, 0.0)
        for bar, day in enumerate(days if traded else ()):
            before, held = held, held + traded.get(bar, 0.0)
            prior, contract = contract, contract_for(meta, day)
            if prior not in (None, contract) and before * held > 0:
                rolls.append({"date": day.isoformat(), "symbol": symbol, "from_contract": prior, "to_contract": contract,
                              "quantity": round(held, 9)})
    rolls.sort(key=lambda roll: (roll["date"], roll["symbol"]))
    for row in rows:
        row["futures_rolls"] = rolls
    return results
