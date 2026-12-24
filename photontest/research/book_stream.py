# SPDX-License-Identifier: MIT
"""Export a finished run as a book stream: four plain files a combiner reads.

A book stream is one directory of text files, so a combiner needs no shared Python environment
with the engine that wrote it:

- ``meta.json``    the engine, the window, the book's capital and what ``cost`` means;
- ``daily.csv``    one row per session: ``session, equity, capital, fees, gross``;
- ``fills.csv``    one row per fill leg: ``ts, session, event, symbol, qty, price, cost,
  reducing, kind``;
- ``positions.csv`` one row per session and symbol held at that close: ``session, symbol, qty,
  mark``.

The basis of every number
-------------------------
- ``equity`` is the engine's own account curve, aggregated to sessions by the house recipe
  (``book_report._daily_equity``): the row whose ``equity_curve_role`` is ``"account"``, never
  ``equity_curve_alloc``, which is gross attribution. A run whose headline row is an attribution
  curve is refused.
- ``capital`` is CONSTANT: the account's initial equity. A book's capital is fixed and its equity
  drifts, so writing a drifting capital would read as a cash deposit on every profitable session.
- ``qty`` is signed: positive bought, negative sold. An entry leg is ``+side``, an exit leg
  ``-side``, and ``reducing`` is true on exit legs only.
- ``price`` is the EXECUTED (slipped) fill price the engine accounted at.
- ``cost`` is the commission charged on that leg, and nothing else. Slippage is published by the
  engine only as one combined per-trade figure, and a favourable slippage is a negative charge,
  which the stream forbids; splitting it per leg and clamping it at zero would throw money away
  and make ``fees`` disagree with the engine's own equity. So ``cost_model`` is
  ``"commission_only"``, ``fees`` is the running total of those commissions, and the slippage the
  run paid is reported once in ``meta.json`` as ``slippage_total``. No money is lost from the
  stream: ``equity`` is the engine's curve and already carries the slippage.
- ``event`` says where a fill happened: ``open_auction``, ``close_auction`` or ``other``. It is
  resolved the way ``book_report._fills`` resolves it, because the engine does not store the
  open/close class on a trade: a leg carrying an explicit fill timestamp is an intrabar fill and
  becomes ``other``; otherwise the raw (pre-slippage) fill price is compared with that bar's ``O``
  and ``C``. A bar whose open equals its close cannot tell the two apart, so it is ``other`` too. On an
  intraday run every fill is ``other``: the result does not say which bars open and close a session.
  ``other`` is the safe side: a combiner never nets an ``other`` fill, so a wrong ``other`` only
  understates netting, while a wrong ``close_auction`` would invent netting that live would not do.
- ``kind`` is ``limit`` only for a leg the engine filled as a limit order; every other kind
  (market, stop, end-of-data, maintenance) is ``market``, because only a limit auction order
  conflicts between books.
- ``mark`` is the data panel's close for that symbol on that session, carried forward over a
  session the symbol had no bar for.

Partial exits
-------------
A partially exited position emits several trade records that share one entry: ``shares`` and
``qty_out`` are only that piece, while ``qty_in`` is the position's original (or pyramided) total.
Taking ``shares`` for both legs of every record would enter the position once per piece. So the
records are first folded into episodes -- a run of records sharing one entry, closed by the first
record that is not ``partial`` -- and an episode emits ONE entry leg of the whole size plus one
exit leg per record. (``rts_variants._entry_episodes`` folds the same episodes but collapses the
exits into the last one, which a stream cannot do: each partial exit moved the position on its own
session.) The entry size is the larger of the episode's exited total and its declared ``qty_in``,
so a position still open when the data ends keeps its unexited remainder to the last session.

Weight books and other target strategies
----------------------------------------
They have fills, not trades. Their fills come from the account row's ``target`` payload: the net fills the
account traded (``external_fills``) and the closing of a position without an order (a symbol whose data ended, a
margin call). Each is one row beside the rules' legs:

- ``event`` comes from the fill's own boundary, the open or the close of its daily bar; a closing without an order is
  ``other``.
- The rows of one bar stand in the engine's order: a margin sale, the open, the close, a closing without an order.
- A closing without an order may have a ``price`` of 0: a delisting that paid nothing (a rule's exit too).
- ``reducing`` is true when the fill only makes the target strategies' net position smaller; one that crosses zero
  is not.
- ``kind`` is ``market``.

Exact folding
-------------
A combiner rejects a stream whose ``positions.csv`` is not exactly what the fills add up to,
starting flat, and it adds them as decimals read from the file. So every quantity here is carried
as a ``decimal.Decimal`` built from the string that is actually written, and ``positions.csv`` is
the running total of those same strings. There is no float cumulative sum to disagree with the
reader.

Non-goals
---------
- No P&L is recomputed: ``daily.csv`` copies the engine's curve.
- ``order_history`` and ``position_history`` are empty in every engine result by design, so the fills of rules
  come from round-trip ``trades``; an entry that never exits is invisible to the engine's trade
  list and so to this stream (``meta.json`` reports ``open_position_mark_value`` and
  ``closure_status`` so a reader can see when that happened).
- A share split that the run applies to a held position (``corporate_action_policy``) is no fill, so the quantities do
  not follow it. Export runs on split-adjusted prices.
- Tracker trades are skipped: they are analytics, not positions.
- Pyramided adds are reported at the episode's first entry bar, because the engine keeps one entry
  bar per position.
- A session is a calendar date, or the engine's session label on an intraday run. A fill whose
  session has no ``daily.csv`` row is refused rather than moved.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.metrics.calculator import calendar_periods_per_year

DAY_COLUMNS = ("session", "equity", "capital", "fees", "gross")
FILL_COLUMNS = ("ts", "session", "event", "symbol", "qty", "price", "cost", "reducing", "kind")
POSITION_COLUMNS = ("session", "symbol", "qty", "mark")

#: Fills of one session are written in this order, so an auction's fills group together.
_EVENT_ORDER = {"open_auction": 0, "other": 1, "close_auction": 2}
_ZERO = Decimal(0)
#: The finest quantity a broker trades (Alpaca's fractional shares). A share count is a float
#: inside the engine, so ``repr`` of a percent-sized position can carry fifteen decimals, which
#: is a float artifact and not a quantity anyone can send. Rounding here keeps the written
#: quantities tradeable; the exits are rounded first and the entry is their total, so the fills
#: still fold to exactly the position.
_QTY = Decimal("1E-9")


def _num(value: Any) -> str:
    """One number, as the text that goes in the file. Refuses anything that is not finite."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"a book stream cannot carry {value!r}: every number must be finite")
    return repr(number)


def _dec(value: Any) -> Decimal:
    """A number, as the reader will read it back: the decimal of the string that is written."""
    return Decimal(_num(value))


def _qty(value: Any) -> Decimal:
    """A share count, rounded to the finest quantity a broker trades and never in exponent
    form, so the text written and the decimal read back are the same number."""
    return Decimal(format(_dec(value).quantize(_QTY).normalize(), "f"))


def _episodes(trades: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Trade records grouped into positions: a run sharing one entry, closed by a full exit."""
    episodes: list[list[Mapping[str, Any]]] = []
    pending: dict[tuple, list[Mapping[str, Any]]] = {}
    for trade in trades:
        if trade.get("tracker"):
            continue
        key = (str(trade.get("strategy", trade.get("strategy_name", ""))),
               str(trade.get("symbol", "")), str(trade.get("side", "long")),
               str(trade.get("entry_date", "")), str(trade.get("entry_timestamp", "")))
        episode = pending.get(key)
        if episode is None:
            episode = []
            episodes.append(episode)
        episode.append(trade)
        if trade.get("partial"):
            pending[key] = episode
        else:
            pending.pop(key, None)
    return episodes


def _bar_sessions(dates: pd.DatetimeIndex, session_labels: Sequence[Any] | None) -> list[str]:
    """The session each bar belongs to: the engine's session label, else the bar's calendar date."""
    if session_labels is not None:
        if len(session_labels) != len(dates):
            raise ValueError(f"the run has {len(dates)} bars but {len(session_labels)} session "
                             "labels; a stream cannot place its fills")
        return [pd.Timestamp(str(int(label))).date().isoformat() for label in session_labels]
    return [stamp.normalize().date().isoformat() for stamp in dates]


def _event(trade: Mapping[str, Any], leg: str, key: tuple, opens, closes, intraday: bool) -> str:
    """Where a leg filled, by ``book_report``'s rule. ``other`` is the conservative answer."""
    if intraday or trade.get(f"{leg}_timestamp") is not None:
        return "other"  # an explicitly stamped fill is intrabar, not an auction
    price = float(trade.get(f"{leg}_price", float("nan")))
    raw = float(trade.get(f"raw_{leg}_price", price))
    at_open = (opens is not None and key in opens.index
               and bool(np.isclose(raw, float(opens[key]), rtol=1e-6)))
    at_close = key in closes.index and bool(np.isclose(raw, float(closes[key]), rtol=1e-6))
    if at_open and at_close:
        return "other"  # the bar's open equals its close; the two fills cannot be told apart
    return "open_auction" if at_open else "close_auction" if at_close else "other"


def _charge(symbol: str, name: str, value: Any) -> Decimal:
    charge = _dec(value or 0.0)
    if charge < _ZERO:
        raise ValueError(f"{symbol}: a negative {name} of {charge}; a book "
                         "stream's cost is a charge and cannot be a credit")
    return charge


def _commission(trade: Mapping[str, Any], leg: str) -> Decimal:
    key = f"{leg}_commission"
    return _charge(str(trade.get("symbol", "?")), key,
                   trade.get(key, trade.get("commission", 0.0) if leg == "exit" else 0.0))


def _bar(trade: Mapping[str, Any], leg: str, count: int) -> int:
    try:
        index = int(trade[f"{leg}_date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{trade.get('symbol', '?')}: no readable {leg}_date on a trade; a "
                         "stream needs the fill's bar") from exc
    if not 0 <= index < count:
        raise ValueError(f"{trade.get('symbol', '?')}: {leg}_date {index} is not a bar of this "
                         f"run (it has {count} bars)")
    return index


def fills_table(trades: Sequence[Mapping[str, Any]], data: pd.DataFrame,
                bar_dates: Sequence[Any], *, session_labels: Sequence[Any] | None = None,
                target: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """One row per fill leg, in time order, as text. ``data`` is the (date, symbol) panel, ``target`` the account
    row's payload of its target strategies. An intraday run gives its bars' ``session_labels``."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(bar_dates)))
    sessions = _bar_sessions(dates, session_labels)
    opens = data["O"] if "O" in data.columns else None
    closes = data["C"]
    intraday = session_labels is not None
    # Sorted on the fill's own time, not its text: a reader orders the parsed times.
    rows: list[tuple[pd.Timestamp, int, dict[str, str]]] = []
    for episode in _episodes(trades):
        first = episode[0]
        symbol = str(first["symbol"])
        side = 1 if str(first.get("side", "long")) == "long" else -1
        # Round each exit first, then make the entry their total: the fills fold to exactly the
        # position, whatever the float arithmetic inside the engine produced.
        exits = [_qty(t.get("qty_out", t.get("shares", 0.0)) or 0.0) for t in episode]
        exited = sum(exits, _ZERO)
        declared = max((_qty(t["qty_in"]) for t in episode if "qty_in" in t), default=_ZERO)
        # A closed position entered exactly what it exited: rounding the exits down must not
        # leave a lot of stock behind, which would hold a phantom position and report gross
        # exposure for every session after the close. ``qty_in`` is only needed while the
        # position is still open at the last bar.
        entered = max(exited, declared) if episode[-1].get("partial") else exited
        if entered <= _ZERO:
            raise ValueError(f"{symbol}: a position of no quantity entered on bar "
                             f"{first.get('entry_date')}")
        entry_cost = sum((_commission(t, "entry") for t in episode), _ZERO)
        rows.append(_leg(first, "entry", side * entered, entry_cost, dates, sessions, opens,
                         closes, intraday))
        for trade, quantity in zip(episode, exits, strict=True):
            if quantity <= _ZERO:
                raise ValueError(f"{symbol}: an exit of {quantity} on bar "
                                 f"{trade.get('exit_date')}")
            rows.append(_leg(trade, "exit", -side * quantity, _commission(trade, "exit"), dates,
                             sessions, opens, closes, intraday))
    rows += _target_legs(target or {}, dates, sessions, intraday)
    rows.sort(key=lambda row: (row[0], row[1]))
    return pd.DataFrame([row for _, _, row in rows], columns=list(FILL_COLUMNS))


def _leg(trade: Mapping[str, Any], leg: str, quantity: Decimal, cost: Decimal,
         dates: pd.DatetimeIndex, sessions: Sequence[str], opens, closes,
         intraday: bool) -> tuple[pd.Timestamp, int, dict[str, str]]:
    bar = _bar(trade, leg, len(dates))
    symbol = str(trade["symbol"])
    price = _dec(trade.get(f"{leg}_price", float("nan")))
    kind = str(trade.get(f"{leg}_kind", "") or "").casefold()
    if price < _ZERO or (price == _ZERO and not (leg == "exit" and kind == "end_of_data")):
        raise ValueError(f"{symbol}: a {leg} fill price of {price} on bar {bar}")
    stamp = trade.get(f"{leg}_timestamp")
    when = pd.Timestamp(stamp) if stamp is not None else dates[bar]
    event = _event(trade, leg, (dates[bar], symbol), opens, closes, intraday)
    return when, _EVENT_ORDER[event], {
        "ts": when.isoformat(), "session": sessions[bar], "event": event, "symbol": symbol,
        "qty": format(quantity, "f"), "price": str(price), "cost": str(cost),
        "reducing": "true" if leg == "exit" else "false",
        "kind": "limit" if kind == "limit" else "market"}


#: The engine's order of a target strategy's fills within a bar; any other boundary closes a position without an order
#: once the bar is done.
_BAR_ORDER = {"maintenance_liquidation": -1, "next_open": 0, "this_close": 2, "next_close": 2}


def _target_fills(target: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], int, bool]]:
    """The account's fills of its target strategies in the engine's order: each with its place in the bar and whether
    it closed a position without an order. The payload's other records split the same shares by strategy."""
    closed = [fill for fill in target.get("fills") or ()
              if fill.get("record_type") not in ("target_attribution_fill", "target_external_fill")]
    fills = [(fill, _BAR_ORDER.get(fill["execution_boundary"], 3), closing)
             for some, closing in ((target.get("external_fills") or (), False), (closed, True)) for fill in some]
    return sorted(fills, key=lambda item: (int(item[0]["bar_index"]), item[1]))


def _target_legs(target: Mapping[str, Any], dates: pd.DatetimeIndex, sessions: Sequence[str],
                 intraday: bool) -> list[tuple[pd.Timestamp, int, dict[str, str]]]:
    rows: list[tuple[pd.Timestamp, int, dict[str, str]]] = []
    held: dict[str, float] = {}
    written: dict[str, Decimal] = {}  # the same, rounded
    for fill, place, closing in _target_fills(target):
        symbol, bar = str(fill["symbol"]), int(fill["bar_index"])
        held[symbol] = held.get(symbol, 0.0) + float(fill["signed_quantity"])
        # The change of the rounded position, so many fractional fills still end at exactly the position.
        before, after = written.get(symbol, _ZERO), _qty(held[symbol])
        quantity = after - before
        if not quantity:
            continue
        written[symbol] = after
        price, cost = _dec(fill["execution_price"]), _charge(symbol, "commission", fill.get("commission"))
        if price < _ZERO or (price == _ZERO and not closing):
            raise ValueError(f"{symbol}: a fill price of {price} on bar {bar}")
        event = "other" if closing or intraday else "close_auction" if place else "open_auction"
        rows.append((dates[bar], place, {
            "ts": dates[bar].isoformat(), "session": sessions[bar], "event": event, "symbol": symbol,
            "qty": format(quantity, "f"), "price": str(price), "cost": str(cost),
            "reducing": "true" if before * quantity < 0 <= before * after else "false",
            "kind": "market"}))
    return rows


def session_closes(data: pd.DataFrame, bar_dates: Sequence[Any], sessions: Sequence[str], *,
                   session_labels: Sequence[Any] | None = None) -> pd.DataFrame:
    """The panel's closing price per session and symbol, carried forward over missing sessions."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(bar_dates)))
    frame = data["C"].astype(float).unstack(level=-1).reindex(dates)
    frame.index = pd.Index(_bar_sessions(dates, session_labels), name="session")
    frame = frame.groupby(level="session").last().sort_index().ffill()
    return frame.reindex(list(sessions)).ffill()


def positions_table(fills: pd.DataFrame, closes: pd.DataFrame,
                    sessions: Sequence[str]) -> pd.DataFrame:
    """What the fills add up to at each session's close, with the panel's mark."""
    by_session: dict[str, list[dict[str, str]]] = {}
    for row in fills.to_dict("records"):
        by_session.setdefault(row["session"], []).append(row)
    unknown = sorted(set(by_session) - set(sessions))
    if unknown:
        raise ValueError(f"fills on {', '.join(unknown)}, which the account curve has no session "
                         "for; a stream cannot move a fill to another session")
    held: dict[str, Decimal] = {}
    rows: list[dict[str, str]] = []
    for session in sessions:
        for row in by_session.get(session, ()):
            held[row["symbol"]] = held.get(row["symbol"], _ZERO) + Decimal(row["qty"])
        for symbol in sorted(symbol for symbol, quantity in held.items() if quantity):
            mark = closes.at[session, symbol] if symbol in closes.columns else float("nan")
            if not math.isfinite(float(mark)) or float(mark) <= 0.0:
                raise ValueError(f"{session} {symbol}: the position is {held[symbol]} but the "
                                 "data panel has no positive close to mark it at")
            rows.append({"session": session, "symbol": symbol,
                         # format and not str: Decimal's str turns below a millionth into
                         # exponent form, which fills.csv never writes.
                         "qty": format(held[symbol], "f"), "mark": _num(mark)})
    return pd.DataFrame(rows, columns=list(POSITION_COLUMNS))


def daily_table(equity: Mapping[str, Any], fills: pd.DataFrame, positions: pd.DataFrame,
                sessions: Sequence[str], capital: str) -> pd.DataFrame:
    """The engine's account curve per session, with the running fee total and the closing gross."""
    paid: dict[str, Decimal] = {}
    for row in fills.to_dict("records"):
        paid[row["session"]] = paid.get(row["session"], _ZERO) + Decimal(row["cost"])
    gross: dict[str, Decimal] = {}
    for row in positions.to_dict("records"):
        value = abs(Decimal(row["qty"]) * Decimal(row["mark"]))
        gross[row["session"]] = gross.get(row["session"], _ZERO) + value
    fees, rows = _ZERO, []
    for session in sessions:
        fees += paid.get(session, _ZERO)
        rows.append({"session": session, "equity": _num(equity[session]), "capital": capital,
                     "fees": str(fees), "gross": _num(gross.get(session, _ZERO))})
    return pd.DataFrame(rows, columns=list(DAY_COLUMNS))


def _account_row(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    rows = list(results or [])
    if not rows:
        raise ValueError("a book stream needs a run result; this one has no rows")
    row = next((r for r in rows if r.get("strategy_name") == "PORTFOLIO"), rows[0])
    role = str(row.get("equity_curve_role", ""))
    if role != "account":
        raise ValueError(f"the result's headline curve is {role!r}, not the account curve; a "
                         "book stream's equity must be the account, never gross attribution")
    if not row.get("bar_dates"):
        raise ValueError("the result carries no bar_dates; a stream cannot date its fills")
    return row


def book_stream_tables(results: Sequence[Mapping[str, Any]], data: pd.DataFrame, *,
                       capital: float | None = None,
                       meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A finished run result and its data panel as a book stream, in memory.

    ``results`` is the engine's result list (the ``PORTFOLIO`` row is used when there is one).
    ``data`` is the (date, symbol) panel the run read, with ``C`` and, to tell an opening fill from
    a closing one, ``O``. ``capital`` overrides the book's constant capital, which otherwise comes
    from the account's initial equity. ``meta`` overrides ``commit``, ``data_snapshot``,
    ``currency``, ``engine`` or ``sessions_per_year``. Returns ``{"meta", "daily", "fills",
    "positions"}``; the three tables hold the text that is written, so what a reader reads back is
    exactly what was checked here.
    """
    # The canonical intraday-to-daily recipe, so this curve is the one the book report shows.
    from photontest.research.book_report import _daily_equity

    row = _account_row(results)
    curve = _daily_equity(row)
    sessions = list(curve["dates"])
    if not sessions:
        raise ValueError("the account curve has no sessions; a stream needs at least one")
    equity = dict(zip(sessions, curve["values"]))
    trades, target = row.get("trades") or [], row.get("target") or {}

    fills = fills_table(trades, data, row["bar_dates"], session_labels=row.get("session_labels"), target=target)
    closes = session_closes(data, row["bar_dates"], sessions,
                            session_labels=row.get("session_labels"))
    positions = positions_table(fills, closes, sessions)

    summary = row.get("account_summary") or {}
    if capital is None:
        capital = summary.get("initial_equity", row.get("initial_capital"))
    if capital is None:
        raise ValueError("the result states no initial equity; pass capital= for the book")
    capital_text = _num(capital)
    mark = summary.get("position_mark_value")
    manifest = {
        "engine": "photontest", "capital": capital_text,
        "start": sessions[0], "end": sessions[-1],
        "commit": "", "data_snapshot": "", "cost_model": "commission_only", "currency": "USD",
        "sessions_per_year": calendar_periods_per_year(sessions, row.get("trading_days_per_year")),
        # Extra keys: a reader of the contract ignores them, a person reading the file does not.
        "fills_cost_basis": "commission charged on that leg; slippage is in daily.csv equity only",
        # A trade's slippage is its effect on profit: negative is a cost.
        "slippage_total": _num(sum(float(t.get("slippage", 0.0) or 0.0) for t in trades if not t.get("tracker"))
                               + sum(float((f["formula_price"] - f["execution_price"]) * f["signed_quantity"]
                                           * f.get("point_value", 1.0)) for f, _, _ in _target_fills(target))),
        "open_position_mark_value": None if mark is None else _num(mark),
        "closure_status": str(summary.get("closure_status", "not_verified")),
    }
    fixed = {"capital", "start", "end"} & set(meta or ())
    if fixed:
        raise ValueError(f"meta cannot set {', '.join(sorted(fixed))}: the window comes from the "
                         "account curve and the capital from capital=")
    manifest.update({str(key): value for key, value in (meta or {}).items()})
    return {"meta": manifest, "daily": daily_table(equity, fills, positions, sessions,
                                                   capital_text),
            "fills": fills, "positions": positions}


def write_book_stream(results: Sequence[Mapping[str, Any]], data: pd.DataFrame,
                      directory: str | Path, *, capital: float | None = None,
                      meta: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Write a run's book stream into ``directory``, creating it. Returns the paths written."""
    stream = book_stream_tables(results, data, capital=capital, meta=meta)
    folder = Path(directory).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    written = {"meta": str(folder / "meta.json")}
    (folder / "meta.json").write_text(
        json.dumps(stream["meta"], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n", encoding="utf-8")
    for name in ("daily", "fills", "positions"):
        path = folder / f"{name}.csv"
        stream[name].to_csv(path, index=False, lineterminator="\n")
        written[name] = str(path)
    return written


def load_script_panel(script: str | Path, **options: Any) -> pd.DataFrame:
    """The (date, symbol) panel an RTS script reads, for marking a stream's positions (options: ``script_prices``).

    A run result does not carry its data panel, so a caller that has only the script and its
    result loads the panel here (the same way ``book_report`` does) and passes it to
    ``write_book_stream``. This reads the bars again; it is the price of exporting a stream.
    """
    return script_prices(script, **options)[1]


def script_prices(script: str | Path, *, data: str | Mapping[str, Any] | None = None,
                  engine_options: Mapping[str, Any] | None = None,
                  file_bindings: Mapping[str, str | Path] | None = None,
                  source_text: str | None = None, start: str | None = None,
                  end: str | None = None) -> tuple[Any, pd.DataFrame]:
    """The run specification of an RTS script and the (date, symbol) prices it reads, without the days set aside.

    ``start`` and ``end`` read only those dates instead of the script's whole period.
    """
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.realtest_execution import (
        _raise_rts_refusal, _rts_data_spec, _rts_input_bindings,
    )
    from photontest.rts_check import script_default_data
    from photontest.rts_import import import_rts
    from photontest.rts_variants import _snapshot, script_holdout

    path, parsed, index, _ = _snapshot(script, source_text)
    default = script_default_data(parsed, data)
    aside = script_holdout(path, index, parsed, default)
    config, notes = import_rts(path, _script=parsed, file_bindings=_rts_input_bindings(parsed, file_bindings),
                               default_data=default, holdout_start=aside)
    _raise_rts_refusal(index, notes, config)
    spec = _rts_data_spec(config, engine_options)
    spec = replace(spec, start_date=start or spec.start_date, end_date=end or spec.end_date)
    return spec, load_data(spec, holdout_start=aside)


__all__ = ["DAY_COLUMNS", "FILL_COLUMNS", "POSITION_COLUMNS", "book_stream_tables", "daily_table",
           "fills_table", "load_script_panel", "positions_table", "script_prices", "session_closes",
           "write_book_stream"]
