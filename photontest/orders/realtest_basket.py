"""RealTest Orders-mode output: the text order list and two-row CSV baskets (guide 15.1-15.4).

``realtest_execution.run_rts(mode="orders")`` runs the script through
``engine.orders_mode`` and hands its next-bar orders here. This module only maps
those rows to native orders (manual 15.2 and the ExchangeMap, 17.18.162) and
renders them; it never decides an order.

Formats are settled byte for byte by the RealTest 2.0.99.22 controls under
``tests/fixtures/realtest_workflows/orders/`` (text list, IB, Chartist and custom
templates; NextOpen/NextClose, day-trade, HolidayList, ExchangeMap, SymInfo,
OrderNote/Extra, OrdersComment and OrdersMktAsLmtPct cases). Shapes those
controls could not settle are refused by name.
"""
from __future__ import annotations

import csv
import fnmatch
import io
import re
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

__all__ = [
    "SUPPORTED_TOKENS", "constant_number", "constant_text", "exchange_row",
    "input_path", "max_entries_value", "native_orders", "next_order_date", "order_table", "read_exchange_map",
    "read_template", "render_basket", "render_text", "resolve_template", "shape_orders",
]

# Placeholders the guide lists (15.4). Only these strings are tokens; any other
# second-row value is a literal copied to every row.
_NATIVE_TOKENS = frozenset(
    "date act sym expiry rtsym curr domi sector indu exch type qty qty0 dlr frac lmt stp tif "
    "allhours gat gtd oca id parent primary sectype strat side maxent exit note nocomma "
    "tradeid uniqueid".split()
) | {f"extra{n}" for n in range(1, 10)}
# The orders table's column order when no template sets one.
_TABLE_ORDER = (
    "strat act qty sym type lmt stp tif gtd gat date side exit id parent oca maxent note rtsym exch "
    "primary curr sectype qty0 dlr frac allhours".split() + [f"extra{n}" for n in range(1, 10)]
)
SUPPORTED_TOKENS = frozenset(_TABLE_ORDER)
_TEMPLATES = resources.files("photontest.orders") / "templates"
_BUNDLED = {
    "examples/ib_basket_template.csv": "ib_basket_template.csv",
    "examples/chartist_api_template.csv": "chartist_api_template.csv",
}
_TYPES = {"market": "MKT", "limit": "LMT", "stop": "STP", "stop_limit": "STP LMT"}
_EXIT_REASONS = {"market": "ExitRule", "limit": "ExitLimit", "stop": "ExitStop"}
_EOL = "\r\n"
_SECTYPE = "STK"


def _date(stamp: pd.Timestamp) -> str:
    """Order date in the text title (1/13/25)."""
    return f"{stamp.month}/{stamp.day}/{stamp.year % 100:02d}"


def _num(value: Any) -> str:
    """Quantities and prices: 100, 108.5, 83.7655, else 8 fixed decimals (108.76544000).

    Fitted to the native controls: values with at most 4 decimals print trimmed
    (precision_ib), C - 1.23456 prints with 8 decimals (rounding_ib)."""
    if value is None or pd.isna(value):
        return ""
    value = float(value)
    if abs(value - round(value, 4)) > 1e-9:
        return f"{value:.8f}"
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _pct(value: float) -> str:
    """Entry size as % of AccountSize, printf %g: 11, 10.85, 0.143, 32.63."""
    return f"{value:g}"


def _ib_symbol(symbol: str) -> str:
    """`sym`: IB form of a US stock symbol (CCC.B -> CCC B)."""
    return symbol.replace(".", " ")


def _price_words(order: Mapping[str, Any]) -> str:
    """`market`, `x limit`, `x stop` or `x stop y limit` (a converted market order: `x limit`)."""
    kind = order["order_type"]
    if order.get("mkt_limit") is not None:
        return f"{_num(order['mkt_limit'])} limit"
    if kind == "market":
        return "market"
    if kind == "stop_limit":
        return f"{_num(order['stop_price'])} stop {_num(order['limit_price'])} limit"
    return f"{_num(order[kind + '_price'])} {kind}"


_VERBS = {("long", "entry"): "buy", ("long", "exit"): "sell",
          ("short", "entry"): "short", ("short", "exit"): "cover"}


def _order_price(order: Mapping[str, Any]) -> float:
    """An order's price reference: its market reference, stop (also for stop-limit), else limit."""
    kind = order["order_type"]
    return float(order["reference_price"] if kind == "market"
                 else order["limit_price"] if kind == "limit" else order["stop_price"])


def _entry_value(order: Mapping[str, Any]) -> float:
    return float(order["quantity"]) * _order_price(order)


def _text_line(order: Mapping[str, Any], account: float, note: str) -> str:
    """One text order line, settled by the controls: `<price words> <when>`, then a
    space pad (two; one more for a priced entry) that shrinks by one for a good-after
    and by two for a good-until time, then the entry's OrderNote or a market exit's reason. Market exits at the close
    drop the word `market` (and `good`); a market child prints one space, no reason."""
    head = f"{_VERBS[order['side'], order['action']]} {_num(order['quantity'])}"
    market = order["order_type"] == "market" or order.get("mkt_limit") is not None
    child = order["parent_index"] is not None
    words = _price_words(order)
    when = ("on close" if order["type"] in {"MOC", "LOC"}
            else "on open" if order["tif"] == "OPG" or (order["type"] == "MKT" and order["boundary"] == "open")
            else "")
    if order["gtd"]:
        when = f"good until  {order['gtd']}"
    if order["gat"]:
        when = f"good after {order['gat']}"
    pad = 2 - (1 if order["gat"] else 0) - (2 if order["gtd"] else 0)
    if order["action"] == "entry":
        value = _entry_value(order)
        return (f"    {head} ({_pct(value / account * 100)}%) [${value:,.2f}] {order['symbol']} "
                f"{words} {when}" + " " * (pad + (0 if market else 1)) + note)
    if child and order["type"] == "MOC":
        return f"    child: {head} {order['symbol']} market on close "
    if order["boundary"] == "close" and order["order_type"] == "market" and order.get("mkt_limit") is None:
        words, when = "", when.replace("good after", "after")
    tail = f"({order['reason']})" if market and not child else ""
    return f"    {'child: ' if child else ''}{head} {order['symbol']} {words} {when}" + " " * pad + tail


def _assign_ids(rows: list[dict[str, Any]], positions: pd.DataFrame, strategy_order: Sequence[str]) -> None:
    """Native order ids (settled by the controls). Strategies in script order: each
    held position takes the next id, then each of its market exits one more (not
    printed); 2+ resting exits of a held position share its id as `oca`, a lone one
    has none. Then entries are numbered in strategy order; a child carries its
    parent's id as `parent`, and 2+ children also as `oca`."""
    next_id = 0
    for name in strategy_order:
        for symbol in positions.loc[positions["owner"] == name, "symbol"]:
            next_id += 1
            held = [r for r in rows if r["strategy"] == name and r["symbol"] == symbol
                    and r["action"] == "exit" and r["parent_index"] is None]
            resting = [r for r in held if r["order_type"] in {"limit", "stop"}]
            if len(resting) > 1:
                for row in resting:
                    row["oca"] = str(next_id)
            next_id += sum(1 for r in held if r["order_type"] == "market")
    for row in rows:
        if row["action"] == "entry":
            next_id += 1
            row["id"] = str(next_id)
    for row in rows:
        if row["parent_index"] is not None:
            row["parent"] = rows[row["parent_index"]]["id"]
            if sum(1 for r in rows if r["parent_index"] == row["parent_index"]) > 1:
                row["oca"] = row["parent"]


# ---- Mapping -------------------------------------------------------------------------


def native_orders(
    orders: pd.DataFrame,
    *,
    strategy_order: Sequence[str],
    exit_kinds: Mapping[tuple[str, str], str],
    max_entries: Mapping[str, str],
    positions: pd.DataFrame,
    day_trade: set[str] = frozenset(),
    this_close: set[str] = frozenset(),
    mkt_as_lmt: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Map ``NextBarOrders.orders`` to native orders in output order, or refuse.

    ``exit_kinds`` names the engine exit kind of each market exit by (strategy,
    symbol); attached rows are same-day children of their strategy's entry on the
    symbol (market entries, and stop/limit entries with ``price_entry_children``).
    ``day_trade`` strategies (manual 15.2 special case) get a MOC child on each
    limit entry; ``this_close`` strategies (EntryTime ThisClose) may have no entry
    rows; ``mkt_as_lmt`` maps a strategy to its OrdersMktAsLmtPct. Raises
    ``ValueError`` naming the first refused row.
    """
    rows = [dict(row) for row in orders.to_dict("records")]
    mkt_as_lmt = mkt_as_lmt or {}
    for row in rows:
        what = f"{row['strategy']} {row['action']} {row['symbol']}"
        kind, at = row["order_type"], row["boundary"]
        if at not in {"open", "intraday", "close"} or kind not in _TYPES:
            raise ValueError(f"RTS Orders: unsupported {kind} order at {at} ({what})")
        if row["action"] == "entry" and row["strategy"] in this_close:
            raise ValueError(f"RTS Orders: ThisClose entry decided on the synthetic next bar ({what})")
        if not row["determined"] and not row["attached"]:
            raise ValueError(f"RTS Orders: order decided on the synthetic next bar ({what})")
        if row["action"] == "exit":
            kind = exit_kinds.get((row["strategy"], row["symbol"]), "") if kind == "market" else kind
            if kind not in _EXIT_REASONS:
                raise ValueError(f"RTS Orders: exit kind {kind!r} has no native order reason ({what})")
            row["reason"] = _EXIT_REASONS[kind]
        if row["attached"] and row["action"] != "exit":
            raise ValueError(f"RTS Orders: attached entry order ({what})")
        pct = mkt_as_lmt.get(row["strategy"], 0.0)
        row["mkt_limit"] = None
        if pct and (at == "close" or row["strategy"] in day_trade):
            # no native control converts close-timed or day-trade market orders
            raise ValueError(f"RTS Orders: OrdersMktAsLmtPct with close-timed or day-trade orders is not "
                             f"supported ({what})")
        if pct and row["order_type"] == "market" and at == "open":
            # manual 17.18.311: buying above, selling below the last close, unrounded
            buying = (row["side"] == "long") == (row["action"] == "entry")
            row["mkt_limit"] = float(row["reference_price"]) * (1 + (pct if buying else -pct) / 100)
            if abs(row["mkt_limit"] - round(row["mkt_limit"], 4)) > 1e-9:
                # native prints these inconsistently (82.16355000 vs 275.35784, mktaslmt_round)
                raise ValueError(f"RTS Orders: OrdersMktAsLmtPct limit {row['mkt_limit']:.8f} has more than "
                                 f"four decimals; native prints such prices inconsistently ({what})")
    for name in day_trade:
        for entry in [r for r in rows if r["strategy"] == name and r["action"] == "entry"]:
            rows.append({**entry, "action": "exit", "order_type": "market", "boundary": "close",
                         "attached": True, "reason": "ExitRule", "reference_price": None,
                         "stop_price": None, "limit_price": None})

    rank = {name: index for index, name in enumerate(strategy_order)}
    if set(orders["strategy"]) - set(rank):
        raise ValueError("RTS Orders: order from an unknown strategy")
    def price_first(rows_: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # native lists a position's limit exit before its stop exit
        return sorted(rows_, key=lambda r: {"limit": 0, "stop": 1}.get(r["order_type"], -1))

    ordered: list[dict[str, Any]] = []
    for name in strategy_order:
        exits = [r for r in rows if r["strategy"] == name and r["action"] == "exit" and not r["attached"]]
        for symbol in dict.fromkeys(r["symbol"] for r in exits):
            for row in price_first([r for r in exits if r["symbol"] == symbol]):
                row["parent_index"] = None
                ordered.append(row)
        for parent in (r for r in rows if r["strategy"] == name and r["action"] == "entry"):
            parent["parent_index"] = None
            ordered.append(parent)
            parent_index = len(ordered) - 1
            for child in price_first([r for r in rows if r["attached"] and r["strategy"] == name
                                      and r["symbol"] == parent["symbol"]]):
                child["parent_index"] = parent_index
                ordered.append(child)
    for row in rows:
        row.setdefault("parent_index", None)
        if row["attached"] and sum(1 for r in rows if r["action"] == "entry" and r["strategy"] == row["strategy"]
                                   and r["symbol"] == row["symbol"]) != 1:
            raise ValueError(
                f"RTS Orders: child exit {row['strategy']} {row['symbol']} has no unique parent entry")
    for row in ordered:
        row.update(id="", parent="", oca="", day_trade=row["strategy"] in day_trade,
                   # native: exits 0, an entry without MaxEntries 0
                   maxent=(max_entries.get(row["strategy"]) or "0") if row["action"] == "entry" else "0")
    _assign_ids(ordered, positions, strategy_order)
    return ordered


# ---- ExchangeMap and order dates -----------------------------------------------------


def read_exchange_map(path: Path | None = None) -> list[dict[str, str]]:
    """ExchangeMap rows in file order, cells stripped; the bundled native default when
    ``path`` is None. Columns may come in any order (17.18.162)."""
    path = path or Path(str(_TEMPLATES / "ExchangeMap.csv"))
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle)]
    if not rows or not {"Exchange", "Primary"} <= set(rows[0]):
        raise ValueError(f"RTS Orders: ExchangeMap {Path(path).name} needs Exchange and Primary columns")
    return rows


def exchange_row(rows: Sequence[Mapping[str, str]], symbol: str, exchange: str = "") -> Mapping[str, str]:
    """The first row matching a SymInfo exchange, else the symbol by Match1/Match2 (`*`, `?`).

    Rows that map by Market or by a symbol suffix such as `*.CA` (futures,
    international symbols, whose suffix native strips) are refused."""
    def hit(pattern: str, value: str) -> bool:
        return bool(pattern) and fnmatch.fnmatchcase(value.casefold(), pattern.casefold())

    for row in rows:
        if (hit(row["Exchange"], exchange) if exchange
                else hit(row.get("Match1", ""), symbol) or hit(row.get("Match2", ""), symbol)):
            break
    else:
        raise ValueError(f"RTS Orders: no ExchangeMap row matches {symbol}")
    if row.get("Market") or any("." in row.get(m, "") for m in ("Match1", "Match2")):
        raise ValueError(f"RTS Orders: ExchangeMap row {row['Exchange']!r} for {symbol} maps futures or "
                         "international symbols, which are not supported")
    return row


def _clock(row: Mapping[str, str], name: str, order_date: pd.Timestamp) -> str:
    """A GAT/GTD value: `yyyymmdd <map time as written> <TimeZone>` (20250313 9:31:00 US/Eastern)."""
    if not row.get(name) or not row.get("TimeZone"):
        raise ValueError(f"RTS Orders: ExchangeMap row {row['Exchange']!r} has no {name} or TimeZone")
    return f"{order_date:%Y%m%d} {row[name]} {row['TimeZone']}"


def _shape(row: Mapping[str, Any], ex: Mapping[str, str], order_date: pd.Timestamp,
           early: bool) -> tuple[str, str, str, str]:
    """(type, tif, gtd, gat) of a native order: manual 15.2 driven by the ExchangeMap row."""
    kind, at = row["order_type"], row["boundary"]
    def clock(name: str) -> str:
        return _clock(ex, ("Early" + name) if early else name, order_date)
    if ex.get("AllHours", "0") not in {"", "0"}:
        raise ValueError(f"RTS Orders: ExchangeMap AllHours orders are not supported ({row['symbol']})")
    if row.get("mkt_limit") is not None:
        return "LMT", "DAY", "", ""
    if at == "open" and kind == "limit" and ex.get("HasOpg") == "1":
        return "LMT", "OPG", "", ""
    if at == "open" and kind != "market":
        return _TYPES[kind], "GTD", _clock(ex, "LastOpenTime", order_date), ""
    if at == "close":
        if kind == "market" and ex.get("HasMoc") == "1":
            return "MOC", "DAY", "", ""
        if kind == "limit" and ex.get("HasLoc") == "1":
            return "LOC", "DAY", "", ""
        return _TYPES[kind], "DAY", "", clock("NearCloseTime")
    if row.get("day_trade") and row["action"] == "entry":
        return "LMT", "GTD", clock("LastMocTime"), ""
    return _TYPES[kind], "DAY", "", ""


def shape_orders(rows: Sequence[dict[str, Any]], order_date: pd.Timestamp, *,
                 exchanges: Mapping[str, tuple[Mapping[str, str], str]] | None = None,
                 early: bool = False) -> None:
    """Add each order's type, tif, gtd, gat, exchange row and currency.

    ``exchanges`` maps a symbol to its ExchangeMap row and currency (default: the
    bundled map by symbol, no currency); ``early`` selects the Early* times."""
    default = read_exchange_map() if exchanges is None else None
    for row in rows:
        ex, curr = exchanges[row["symbol"]] if exchanges is not None else (exchange_row(default, row["symbol"]), "")
        row["type"], row["tif"], row["gtd"], row["gat"] = _shape(row, ex, order_date, early)
        row.update(exchange=ex, curr=curr)


def next_order_date(last: pd.Timestamp, holiday_list: str, script_dir: Path,
                    bindings: Mapping[str, str | Path]) -> tuple[pd.Timestamp, bool]:
    """The order date after ``last`` under a HolidayList (17.18.206) and whether it closes early.

    `us_auto`/`us_auto_log`: NYSE regular holidays and early closes, not one-time
    closures such as 2025-01-09 (us_auto_early control). A file: one date per line,
    `*date` an early close."""
    text = str(holiday_list).strip().strip('"')
    day = pd.Timestamp(last).tz_localize(None).normalize()
    if text.casefold() in {"us_auto", "us_auto_log"}:
        import pandas_market_calendars as mcal
        nyse, end = mcal.get_calendar("NYSE"), day + pd.Timedelta(days=30)
        holidays = set(nyse.regular_holidays.holidays(day, end))
        early = {d for _, rules in nyse.special_closes for d in rules.holidays(day, end)}
    else:
        path = input_path(text, script_dir, bindings, "HolidayList")
        holidays, early = set(), set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            entry = line.strip()
            if not entry:
                continue
            try:
                date = pd.Timestamp(entry.lstrip("*").strip()).normalize()
            except ValueError:
                raise ValueError(f"RTS Orders: HolidayList {path.name} line {line!r} is not a date") from None
            (early if entry.startswith("*") else holidays).add(date)
    day += pd.Timedelta(days=1)
    while day.weekday() >= 5 or day in holidays:
        day += pd.Timedelta(days=1)
    return day, day in early


# ---- Rendering -----------------------------------------------------------------------


def _token_values(row: Mapping[str, Any], order_date: pd.Timestamp, account: float,
                  extras: Mapping[str, str]) -> dict[str, str]:
    buying = (row["side"] == "long") == (row["action"] == "entry")
    kind, ex = row["order_type"], row["exchange"]
    qty = _num(row["quantity"])
    entry = row["action"] == "entry"
    value = _entry_value(row) if entry else 0.0  # native: exits 0
    return {
        "date": f"{order_date:%Y-%m-%d}", "act": "BUY" if buying else "SELL",
        "sym": _ib_symbol(row["symbol"]), "rtsym": row["symbol"], "strat": row["strategy"],
        "side": "1" if row["side"] == "long" else "-1", "exit": "0" if entry else "1",
        "type": row["type"], "tif": row["tif"], "gtd": row["gtd"], "gat": row["gat"],
        "qty": qty, "qty0": qty if entry else "0",
        "lmt": _num(row["mkt_limit"] if row.get("mkt_limit") is not None
                    else row["limit_price"] if kind in {"limit", "stop_limit"} else None),
        "stp": _num(row["stop_price"]) if kind in {"stop", "stop_limit"} else "",
        "dlr": _num(value), "frac": _num(value / account),
        "id": row["id"], "parent": row["parent"], "oca": row["oca"],
        "exch": f"SMART/{ex['Primary']}", "curr": row["curr"], "sectype": _SECTYPE, "primary": ex["Primary"],
        "allhours": ex.get("AllHours") or "0", "maxent": row["maxent"],
        "note": "", **{f"extra{n}": "" for n in range(1, 10)}, **extras,
    }


def order_table(rows: Sequence[Mapping[str, Any]], order_date: pd.Timestamp, *, account: float = 100000.0,
                extras: Mapping[str, Mapping[str, str]] | None = None,
                first: Sequence[str] = ()) -> pd.DataFrame:
    """One row per shaped native order (``shape_orders``), one column per supported token.

    ``extras`` maps a strategy to its `note`/`extraN` values; ``first`` (the template's
    tokens) leads the column order, then a fixed logical order."""
    columns = list(dict.fromkeys([c for c in first if c in SUPPORTED_TOKENS] + _TABLE_ORDER))
    return pd.DataFrame([_token_values(row, order_date, account, (extras or {}).get(row["strategy"], {}))
                         for row in rows], columns=columns)


def render_text(rows: Sequence[Mapping[str, Any]], order_date: pd.Timestamp, *,
                strategy_order: Sequence[str], account: float,
                max_entries: Mapping[str, str], notes: Mapping[str, str] | None = None,
                comment: str = "", this_close: set[str] = frozenset()) -> str:
    """The native text order list (OrdersMode Text, and alongside every basket) of shaped orders.

    OrdersComment follows the title; OrderNote follows each entry line (not exits or
    children); a ThisClose-entry strategy prints the
    native cannot-foresee line instead of its entries."""
    notes = notes or {}
    lines = [f"*** ORDERS TO PLACE BEFORE THE OPEN OF {_date(order_date)} ***"] + (["", comment] if comment else [])
    for name in strategy_order:
        own = [r for r in rows if r["strategy"] == name]
        note = notes.get(name, "")
        exits = [_text_line(r, account, note) for r in own if r["action"] == "exit" and r["parent_index"] is None]
        entries = [_text_line(r, account, note) for r in own if r["action"] == "entry" or r["parent_index"] is not None]
        if name in this_close:
            entries = ["    (unable to generate entry orders for tomorrow when EntryTime is ThisClose)"]
        limit = max_entries.get(name)
        lines += ["", f"{name} exit orders -- change as needed to match actual positions", ""]
        lines += exits or ["    (no exit orders)"]
        lines += ["", f"{name} entry orders" + (f" -- only the first {limit} fills" if limit else ""), ""]
        lines += entries or ["    (no setups)"]
    return _EOL.join(lines) + _EOL


def input_path(text: str, script_dir: Path, bindings: Mapping[str, str | Path], setting: str) -> Path:
    """An input file named by a setting: its file binding, else a path from the script folder."""
    bound = next((v for k, v in bindings.items() if str(k).casefold() == text.casefold()), None)
    if bound is not None:
        return Path(bound).expanduser().resolve()
    path = Path(text.replace("\\", "/")).expanduser()
    path = path if path.is_absolute() else script_dir / path
    if not path.is_file():
        raise ValueError(f"RTS Orders: {setting} {text!r} was not found")
    return path


def resolve_template(raw: str, script_dir: Path, bindings: Mapping[str, str | Path]) -> Path:
    """An OrdersTemplate path: a file binding, a bundled native example, else a file path."""
    text = str(raw).strip().strip('"')
    bundled = _BUNDLED.get(text.replace("\\", "/").casefold())
    if bundled and not any(str(k).casefold() == text.casefold() for k in bindings):
        return Path(str(_TEMPLATES / bundled))
    return input_path(text, script_dir, bindings, "OrdersTemplate")


def read_template(path: Path) -> tuple[str, list[str]]:
    """Return the header line (copied verbatim) and the second row's cells, or refuse."""
    lines = [line for line in path.read_bytes().decode("utf-8-sig").splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) != 2:
        raise ValueError(f"RTS Orders: OrdersTemplate {path.name} must have exactly two rows")
    cells = next(csv.reader([lines[1]]))
    for cell in cells:
        if cell in _NATIVE_TOKENS and cell not in SUPPORTED_TOKENS:
            raise ValueError(f"RTS Orders: OrdersTemplate token {cell!r} is not supported")
    return lines[0], cells


def _csv_cell(value: str) -> str:
    if any(ch in value for ch in ',"\r\n'):
        return '"' + value.replace('"', '""') + '"'
    return value


def render_basket(header: str, cells: Sequence[str], table: pd.DataFrame) -> str:
    """The CSV basket: the template header, then one row per order (literals copied)."""
    out = io.StringIO()
    out.write(header + _EOL)
    for values in table.to_dict("records"):
        out.write(",".join(_csv_cell(values[c] if c in SUPPORTED_TOKENS else c) for c in cells) + _EOL)
    return out.getvalue()


_MAX_ENTRIES = re.compile(r"\s*\d+\s*")
_STRING = re.compile(r'\s*"([^"]*)"\s*')
_NUMBER = re.compile(r"\s*\d+(?:\.\d+)?\s*")


def max_entries_value(raw: Any) -> str:
    """A constant MaxEntries, blank when absent; a formula is refused."""
    if raw is None or str(raw).strip() == "":
        return ""
    if not _MAX_ENTRIES.fullmatch(str(raw)):
        raise ValueError(f"RTS Orders: MaxEntries formula {raw!r} has no settled `maxent` value")
    return str(raw).strip()


def constant_text(name: str, raw: Any) -> str:
    """OrderNote, OrderExtraN or OrdersComment: a quoted constant, blank when absent."""
    if raw is None or str(raw).strip() == "":
        return ""
    match = _STRING.fullmatch(str(raw))
    if not match:
        raise ValueError(f"RTS Orders: {name} formula {raw!r} is not supported (constant strings only)")
    return match.group(1)


def constant_number(name: str, raw: Any) -> float:
    """OrdersMktAsLmtPct: a constant percentage, 0 when absent."""
    if raw is None or str(raw).strip() == "":
        return 0.0
    if not _NUMBER.fullmatch(str(raw)):
        raise ValueError(f"RTS Orders: {name} formula {raw!r} is not supported (constant numbers only)")
    return float(raw)
