# SPDX-License-Identifier: MIT
"""The live rules of a weights book (``t.column(book)``): what a live step gives when a node or the fold fails, which
targets the session already traded, and the block it logs. ``photontest.columns`` calls them, in live steps only (the
run option ``weights_log`` is given); a backtest never comes here.

A step's three outcomes per symbol and event:

- *Missing holds.* A missing target is no decision: the position stays and nothing is sent. The book gives one where the
  symbol has no bar and at the open where the open target equals the non-zero close target (``_book._events``; on a row
  whose close was traded, the traded close: ``_held_open``); a failed fold gives one while no continuing book is logged.
- *Zero retries an exit.* A zero is a target like any other: whatever is still held is sent to be closed. The open
  target stays zero after a close that asked for zero, so a closing exit that did not fill is sent again at the open.
- *A repeated weight resizes.* A weight is turned into shares at each event's own equity and price, so giving the same
  weight again trades the drift. That is why an unchanged open target is missing and not repeated.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from typing import Any, Callable, Mapping

import numpy as np

from photontest.tree._book import HOLD_TOLERANCE, event_outputs

BOOK_OPEN, BOOK_CLOSE = event_outputs("book")


@dataclass
class Hold:
    """What a live step's fold holds by and what it reports back (``photontest.tree._book.FoldSettings.live``)."""

    #: {node: (symbols, values)}: the newest logged row of each node
    held: Mapping[str, tuple[Any, Any]]
    #: whether a declared input is loaded
    has: Callable[[str], bool]
    #: None in the step's own run (a node's failure is caught: the node holds), or the nodes a look-ahead rerun holds
    #: without running (nothing is caught there)
    force: frozenset | None = None
    #: filled by the fold: {node: why} it failed; {node: its last row} and {node: the row before} (the quick check)
    failed: dict[str, str] = field(default_factory=dict)
    rows: dict[str, Any] = field(default_factory=dict)
    before: dict[str, Any] = field(default_factory=dict)
    #: filled by the fold: the continuing book, the part held through both events (a table; the event overlays on the
    #: close-to-close slot alone). Logged as ``continuing``; a failed fold trades toward the newest logged one
    continuing: Any = None
    #: filled by the fold: why its leaf pool stopped (the fold finished serially)
    serial: str | None = None

    def again(self) -> Hold:
        """For a look-ahead rerun: the nodes this run held, held without running."""
        return replace(self, force=frozenset(self.failed), failed={}, rows={}, before={}, continuing=None)


def newest_rows(blocks: list[Mapping[str, Any]]) -> dict[str, tuple[Any, Any]]:
    """Each node's newest logged row: {node: (symbols, values)}."""
    return {node: (block["symbols"], numbers) for block in blocks
            for node, numbers in (block.get("nodes") or {}).items()}


def _bars_digests(inputs: Mapping[str, Any], pre: Mapping[str, Any], index: Any, names: list[str]) -> tuple[str, str]:
    """(the rows before the last row, every row): digests of a live weights step's inputs (the prices and the series),
    each over the dates, the symbols with a close in those rows and their values, and each series' own rows
    before the first bar. An open event's block logs the second; the next step's quick check compares it with its
    first (``_quick_check``): equal unless a bar or a series value through that row changed, or a symbol was added
    with its history. A declared data column is not hashed: a live session's history only grows (its rows change
    only with their symbol, which the symbols show), and hashing every column costs seconds on a big book."""
    last = len(index) - 1
    closes = np.isfinite(inputs["C"].to_numpy(dtype=np.float64))

    def digest(stop: int) -> str:
        columns = closes[:stop].any(axis=0)  # one rule for both: a name without a close through the row is left out
        found = hashlib.blake2b(digest_size=20)
        found.update(np.ascontiguousarray(index[:stop].asi8).tobytes())
        found.update("\0".join(name for name, kept in zip(names, columns) if kept).encode())
        for key in sorted(inputs):
            values = inputs[key].to_numpy(dtype=np.float64)[:stop]
            if values.shape[1] == len(names):
                values = values[:, columns]
            found.update(key.encode() + b"\0" + np.ascontiguousarray(values).tobytes())
        for key in sorted(pre):
            found.update(key.encode() + b"\0" + pre[key].index.asi8.tobytes() + pre[key].to_numpy(dtype=float).tobytes())
        return found.hexdigest()

    return digest(last), digest(last + 1)


def _held_open(raw_open: np.ndarray, folded_close: np.ndarray, traded_close: np.ndarray) -> np.ndarray:
    """An open target decided on a row whose close was traded: missing (held) where it equals that traded close and is
    not zero (a missing open target means "equal to the fold's own close")."""
    raw = np.where(np.isnan(raw_open), folded_close, raw_open)
    with np.errstate(invalid="ignore"):
        same = (np.abs(raw - traded_close) <= HOLD_TOLERANCE) & (np.abs(raw) > HOLD_TOLERANCE)
    return np.where(same, np.nan, raw)


def _quick_check(alias: str, full: Mapping[str, np.ndarray], hold: Hold, blocks: list[Mapping[str, Any]],
                 index: Any, names: list[str], before: str) -> str | None:
    """A live weights step's look-ahead test, the full check's last cut for free: this fold on the row before the
    decision row must equal what the open event that decided that row logged (its target, and while its block is still
    whole its continuing book and node rows), within the cut test's tolerance. Skipped without that block, after its
    fold failed, when the bars through that row changed since (``before``, ``_bars_digests``) and when other nodes
    hold now than then (a held node's parents differ). The failure text, or None."""
    from photontest.causal_check import ATOL, RTOL, _day, _show

    last = len(index) - 1
    opens = [block for block in blocks if block.get("event") == "open" and _at(index, block.get("row")) == last - 1]
    if (last < 1 or not opens or opens[-1].get("failed") or opens[-1].get("bars") != before
            or set(opens[-1].get("held") or ()) != set(hold.failed)):
        return None
    block = opens[-1]
    column = {symbol: position for position, symbol in enumerate(names)}
    places = np.array([column.get(str(symbol), -1) for symbol in block["symbols"]], dtype=np.int64)
    expected = full[BOOK_OPEN][last - 1]
    closes = [item for item in blocks if item.get("event") == "close" and _at(index, item.get("row")) == last - 1]
    if closes:  # the open step held the open targets equal to that row's traded close
        traded = np.full(len(names), np.nan)
        for symbol, number in zip(closes[-1]["symbols"], closes[-1]["book"]):
            if str(symbol) in column:
                traded[column[str(symbol)]] = np.nan if number is None else float(number)
        expected = _held_open(expected, full[BOOK_CLOSE][last - 1], traded)
    compared: list[tuple[str, list, np.ndarray]] = [("the open target", block["book"], expected)]
    if block.get("continuing") is not None:
        compared.append(("the continuing book", block["continuing"], hold.continuing[last - 1]))
    for node, numbers in sorted((block.get("nodes") or {}).items()):
        now = hold.before.get(node)
        if node not in hold.failed and now is not None and len(now) == len(names):
            compared.append((f"node {node!r}", numbers, now))
    for what, logged, now in compared:
        old = np.array([np.nan if number is None else number for number in logged], dtype=np.float64)
        new = np.where(places >= 0, np.asarray(now, dtype=np.float64)[np.maximum(places, 0)], np.nan)
        changed = np.flatnonzero(~np.isclose(old, new, rtol=RTOL, atol=ATOL, equal_nan=True))
        if changed.size:
            at = int(changed[0])
            return (f"Column {alias!r}: look-ahead check failed (quick cut test). For {block['symbols'][at]} on "
                    f"{_day(index[last - 1])} {what} is {_show(new[at])} with the next bar but was {_show(old[at])} at "
                    "the open event that decided it: the fold reads bars after the date it is computed for.")
    return None


def _listed(values: np.ndarray) -> list:
    """A logged row: numbers, None for missing."""
    return [float(value) if np.isfinite(value) else None for value in np.asarray(values, dtype=np.float64)]


def _at(index: Any, label: Any) -> int | None:
    """The position of a logged row label in ``index``, or None."""
    import pandas as pd

    try:
        found = int(index.get_indexer([pd.Timestamp(label)])[0])
    except (TypeError, ValueError):
        return None
    return found if found >= 0 else None


def _weights_given(key: str, event: str, full: Mapping[str, np.ndarray] | None, failure: str | None,
                   hold: Hold, blocks: list[Mapping[str, Any]], outputs: tuple[str, ...], index: Any,
                   names: list[str]) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    """A live weights step's outputs and its logged block (``weights_log`` entries, one per column and event).

    The fold's outputs, or when the fold failed (``full`` None) missing everywhere and on the decision row (the last
    row) the newest logged continuing book in the event's own target (missing when none is logged yet). Then every
    logged row replaces ``book_open`` (open event blocks) or ``book_close`` (close event blocks) on its row: a row the
    session traded keeps the target it traded; an open target not logged on a row whose close is (the open step after a
    close) is held where it equals that traded close and is not zero (a zero stays an explicit exit, so a missed
    closing exit is retried). The decision row itself is logged already on a replay (an open: its logged target and
    flag stand) or at a second close of the session on the same row (the earlier close's targets stand for every
    symbol and its flag adds to this one: a new signal waits for the next open). The block logs the event's own
    target, the continuing book and each node's row on the decision row, the held nodes, the fold failure and whether
    the owner is reduce-only on that row (after a fold failure); after a healthy fold the step adds ``bars``, the
    digest of its inputs (``_bars_digests``)."""
    rows, width = len(index), len(names)
    column = {symbol: position for position, symbol in enumerate(names)}

    def aligned(symbols: Any, numbers: Any) -> np.ndarray:
        row = np.full(width, np.nan)
        for symbol, number in zip(symbols, numbers):
            position = column.get(str(symbol))
            if position is not None:
                row[position] = np.nan if number is None else float(number)
        return row

    given = {name: (np.array(full[name], dtype=np.float64) if full is not None
                    else np.full((rows, width), np.nan)) for name in outputs}
    if not rows:
        return given, None
    last = rows - 1
    folded_close = given[BOOK_CLOSE].copy()
    if full is not None:
        continuing = hold.continuing[last]
    else:
        latest = next((block for block in reversed(blocks) if block.get("continuing") is not None), None)
        continuing = aligned(latest["symbols"], latest["continuing"]) if latest else np.full(width, np.nan)
        given[f"book_{event}"][last] = continuing
    reduce_only = failure is not None
    opens, closes = set(), set()
    for block in blocks:
        at = _at(index, block.get("row"))
        if at is not None:
            name = BOOK_OPEN if block.get("event") == "open" else BOOK_CLOSE
            row = aligned(block["symbols"], block["book"])
            if at == last and block.get("event") == event:
                if event == "open":  # a replay: the logged decision, flag included
                    reduce_only = bool(block.get("reduce_only"))
                else:  # a second close: the earlier close's targets, and its flag with them
                    reduce_only = reduce_only or bool(block.get("reduce_only"))
            given[name][at] = row
            (opens if name == BOOK_OPEN else closes).add(at)
    for at in sorted(closes - opens):  # an open decided now on a row whose close was traded
        given[BOOK_OPEN][at] = _held_open(given[BOOK_OPEN][at], folded_close[at], given[BOOK_CLOSE][at])
    if full is not None:
        nodes = {node: np.asarray(values, dtype=np.float64) for node, values in hold.rows.items()}
    else:  # the newest logged rows stay the newest
        nodes = {node: aligned(*row) for node, row in hold.held.items()}
    block = {"key": key, "event": event, "row": index[last].isoformat(), "symbols": list(names),
             "book": _listed(given[f"book_{event}"][last]),
             "continuing": _listed(continuing),
             "nodes": {node: _listed(values) for node, values in sorted(nodes.items())},
             "held": dict(sorted(hold.failed.items())), "failed": failure, "reduce_only": reduce_only,
             "aliases": []}
    if hold.serial:  # the fold's leaf pool stopped and the fold finished serially (weights_fold_serial)
        block["serial"] = hold.serial
    return given, block


def export_block(block: dict[str, Any] | None, alias: str, blocks: list[Mapping[str, Any]], index: Any) -> None:
    """Hand a live weights step's block to the Orders capture (the cycle logs it) with the reading alias, and the
    rows the alias's owners are reduce-only on (``weights_reduce_only``: each logged open event's flagged row, and
    this event's decision row after a fold failure), which the Rust glue turns into the ``target_reduce_only`` run
    option."""
    from photontest.engine import orders_mode

    capture = orders_mode._ACTIVE.get()
    if capture is None or block is None:
        return
    if alias not in block["aliases"]:
        block["aliases"].append(alias)
    capture.weights[block["key"]] = block
    # The flag has no event key: an owner's close (this_close on row t) and the next open (next_open from row t) share
    # row t. A stepped close row is settle-only on a rerun (never planned again: the next step's fill feedback covers
    # it, even when the close sent nothing), so only stepped open flags count, with this event's own: a stepped close
    # flag would wrongly make a healthy next open on that row reduce-only.
    flagged = [item["row"] for item in (*(item for item in blocks if item.get("event") == "open"), block)
               if item.get("reduce_only") and _at(index, item["row"]) is not None]
    if flagged:
        capture.weights_reduce_only[alias] = sorted(set(flagged))


def step_outputs(alias: str, key: str, event: str, entry: Mapping[str, Any], blocks: list[Mapping[str, Any]],
                 index: Any, names: list[str], outputs: tuple[str, ...], daily: str | None, *,
                 check: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    """A live weights step's outputs and its logged block from its fold (``entry``: the evaluation record of
    ``photontest.columns``, its ``full``, ``failure``, ``hold``, ``inputs`` and ``series``). After a healthy fold a leak
    counts as a failed fold: ``daily``, the daily full check's failure, else the quick check's (``check`` false: the
    daily check's own run, which has none)."""
    full, failure, hold, digest = entry["full"], entry["failure"], entry["hold"], None
    if failure is None and check:
        for name in ("O", "H", "L", "C"):
            entry["load"](name)
        before, digest = _bars_digests({name: entry["inputs"][name] for name in ("O", "H", "L", "C", *entry["series"])
                                        if name in entry["inputs"]}, entry["series"], index, names)
        failure = daily or _quick_check(alias, full, hold, blocks, index, names, before)
    given, block = _weights_given(key, event, full if failure is None else None, failure, hold, blocks, outputs, index,
                                  names)
    if block is not None and digest is not None:
        block["bars"] = digest
    return given, block
