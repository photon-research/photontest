"""``photontest evening``: tomorrow's order sheets for a person who places the orders by hand.

One question an evening, for all scripts: what does your broker show now? The program fills in what it expects from the last
sheet and the day's prices; what the person says is the truth. ``book.json`` keeps it, and every sheet starts from it, never from
the simulated account. As in live, a missed buy is not chased and an unfinished sale is completed: a holding that should be out
carries the mark ``out``, and every sheet sells what is there of it until it is gone."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Iterable, Mapping

import pandas as pd

HOW = "y = exactly this, n = I placed none of the orders, or what is different, such as"
_SAID = re.compile(r"\s*(?:(\d+)|(?:([\w.\-]+)\s+)?([A-Za-z][\w.\-]*))\s+(\d+(?:\.\d+)?)(?:\s+(\d{4}-\d\d-\d\d))?(?:\s*@\s*(\d+(?:\.\d+)?))?\s*")
_REMEMBERS = re.compile(r"(?<![\w.$])[ST]\.[A-Za-z]\w*|\bTradeStat\w+|\bBarsSince(?:Entry|Exit)\b|\bStratData\b|"
                        r"\bPrevExit(?:Stop|Limit)\b|\b(?:Entry|Exit)TradeValue\b|\bStoreValue\b", re.I)
_LINE = {"row": None, "held": 0.0, "bar": None, "now": None, "words": "", "orders": [], "got": None, "paid": None, "price": None,
         "split": False, "known": True, "new": False, "dividend": 0.0, "stopped": False}  # one line of the question


class Unanswered(ValueError):
    """What was typed is right and not enough: (what to say, the lines still open)."""


class NoSheet(Exception):
    """Why there is no sheet now: (state, what to say, the one command that ends it)."""


def seed(bar: Any, holds: Iterable[Mapping[str, Any]], value: float) -> dict[str, Any]:
    """The engine's start from real holdings: rows of strategy, symbol, shares, day and price, in tonight's prices."""
    return {"bar": bar, "account_value": float(value), "prior_targets": [], "working_orders": [], "positions": [
        {"owner_key": row["strategy"], "symbol": row["symbol"], "quantity": float(row["shares"]),
         "entry_ts": pd.Timestamp(row["day"]).tz_localize(pd.Timestamp(bar).tz), "entry_price": float(row["price"])}
        for row in holds]}


def opens(day: Any) -> pd.Timestamp:
    return (pd.Timestamp(day).normalize() + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")


def waiting(old_prices: Mapping[str, Any], lacks: Mapping[str, int], symbols: int, *, last: pd.Timestamp, due: pd.Timestamp,
            now: pd.Timestamp) -> str:
    """Why the last session cannot be used yet, or "". ``old_prices``: the symbols without it; ``lacks``: how many sessions each
    symbol that counts is behind."""
    if last < due or len(old_prices) > max(1, symbols / 10):  # not one halted symbol: the download is broken
        return (f"{', '.join(sorted(old_prices))}: no price of the last session yet. If one is no longer traded, take it out of "
                "the script. Later:")
    until = opens(due) + pd.Timedelta(hours=14.5)  # Yahoo is late for an hour or two, never for a night
    if now < until and (late := ", ".join(sorted(symbol for symbol, sessions in lacks.items() if sessions == 1))):
        return (f"{late}: no price of the last session yet. Run this again later; from {until:%H:%M} New York time on it goes on "
                f"without {late}.")
    return ""


def unpriced(symbol: str, day: pd.Timestamp) -> str:
    return f"{symbol} has no price since {day:%m/%d/%y}"


def money(price: float) -> str:
    return f"{price:.2f}" if price >= 10 else f"{price:.4f}"


def default_folder() -> Path:
    return Path.home() / "PhotonTest" / "evening"


def load(folder: Path) -> dict[str, Any]:
    saved = folder / "book.json"
    return json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {"scripts": {}, "yours": {}}


def write(folder: Path, books: Mapping[str, Any]) -> None:
    kept = {**books, "scripts": {script: book for script, book in books["scripts"].items() if book}}
    (folder / "book.part").write_text(json.dumps(kept, indent=1), encoding="utf-8")
    (folder / "book.part").replace(folder / "book.json")


def fill(order: Mapping[str, Any], bar: Mapping[str, float] | None) -> tuple[float | None, float | None, str]:
    """What the day's prices say about an order: (shares, None when they cannot say; price; the words)."""
    buys, limit, stop, shares = order["action"] == "entry", order["limit"], order["stop"], order["shares"]
    did, level = "bought" if buys else "sold", limit if stop is None else stop
    name = " ".join(f"{kind} {value:.2f}" for kind, value in (("stop", stop), ("limit", limit)) if value)
    if bar is None:
        return 0.0, None, f"no prices that day, {name or 'market'} order not filled"
    if level is None:
        return shares, bar["O"], f"{did} {shares:g} at the open, {bar['O']:.2f}"
    down = buys == (stop is None)  # the price has to fall to it
    past = level - bar["O" if order["open"] else "L"] if down else bar["O" if order["open"] else "H"] - level
    if past < -0.0051:
        return 0.0, None, f"{name} not reached" + " at the open" * order["open"]
    if past <= 0.0051 or None not in (limit, stop):
        return None, level, f"{name} only just reached"
    price = min(level, bar["O"]) if down else max(level, bar["O"])
    return shares, price, f"{did} {shares:g} at {price:.2f}, {name}"


class Evening:
    """One script's side: ``_run_rts_orders`` calls ``start`` for the seed and leaves its ``rows`` here."""

    def __init__(self, folder: Path, books: dict[str, Any], script: str, *, again: bool, command: str) -> None:
        self.folder, self.books, self.script, self.again, self.command = folder, books, script, again, command
        same = [path for path in books["scripts"] if Path(path).stem == Path(script).stem]
        self.label = re.sub(r"[^\w.\-]+", "_", Path(script).stem if len(same) == 1 else "-".join(Path(script).with_suffix("").parts[-2:]))

    def run(self) -> None:
        """Make this script's ``page``: its sheet, or why there is none. ``lines`` is then what the person has to confirm."""
        from photontest.realtest_execution import run_rts

        self.book, self.lines, self.asking, self.ready = deepcopy(self.books["scripts"].get(self.script)), [], False, False
        try:
            if not Path(self.script).is_file():
                raise NoSheet("NO SHEET", f"{self.script} was not found. If you moved it, run photontest evening with its new place. "
                              "If you no longer use it:", f'{self.command} --drop "{self.script}"')
            with tempfile.TemporaryDirectory() as place:
                made = run_rts(self.script, mode="orders", output_dir=place, _account=self).artifact_paths
                self.page, self.ready = self.sheet(made["OrdersText"].read_text(encoding="utf-8")), True
                if "OrdersBasket" in made:
                    shutil.copy(made["OrdersBasket"], self.folder / f"today_{self.label}.csv")
        except NoSheet as stop:
            self.page = "{}\n\n{}\n    {}\n".format(*stop.args)
        except Exception as problem:  # no internet or a broken script: the page must say that there is no sheet
            self.page = f"NO SHEET\n\n{str(problem) or type(problem).__name__}\n\nWhen that is put right:\n    {self.command}\n"

    def start(self, data: pd.DataFrame, strategies: list[dict[str, Any]], source: str, *, last: pd.Timestamp, now: pd.Timestamp,
              due: pd.Timestamp, order_date: pd.Timestamp, old_prices: Mapping[str, Any], account_size: float) -> dict[str, Any]:
        self.names = refuse(strategies, source, self.command)
        self.targets = {s["name"] for s in strategies if s.get("position_mode") == "target"}
        self.last, self.order_date = pd.Timestamp(last).tz_localize(None).normalize(), order_date
        prices = data[[column for name in ("open", "high", "low", "close") for column in data
                       if str(column).casefold() in {name, name[0]}]].set_axis(list("OHLC"), axis=1)
        self.bars = {str(symbol): rows.droplevel(1).dropna() for symbol, rows in prices.groupby(level=1, observed=True)}
        for rows in self.bars.values():
            rows.index = pd.DatetimeIndex(rows.index).tz_localize(None).normalize()
        self.days = pd.DatetimeIndex(sorted(set().union(*(rows.index for rows in self.bars.values()))))
        if why := waiting(old_prices, {}, len(self.bars), last=self.last, due=due, now=now):
            raise NoSheet("WAITING FOR PRICES", why, self.command)
        if now >= opens(order_date):
            raise NoSheet("EXPIRED", f"The open of {order_date:%m/%d/%y} is over. After today's close:", self.command)
        if fresh := self.book is None:
            self.book = {"cash": account_size, "rows": [], "orders": [], "date": None, "last": None, "missed": None, "closes": {}}
        self.expect()
        if fresh or self.again or self.lines and self.book["last"] != str(self.last.date()):
            self.asking, self.again = True, False
            raise NoSheet("CHECK THE ACCOUNT", "", self.command)  # ``main`` asks for all scripts at once
        held = {row["symbol"] for row in self.book["rows"]}
        lacks = {symbol: int((self.days > rows.index[-1]).sum()) for symbol, rows in self.bars.items() if symbol in held | {*old_prices}}
        if why := waiting(old_prices, {symbol: lacks[symbol] for symbol in held}, len(self.bars), last=self.last, due=due, now=now):
            raise NoSheet("WAITING FOR PRICES", why, self.command)
        self.halted = {symbol for symbol, sessions in lacks.items() if sessions}
        self.notes = [f"Nothing was run since {pd.Timestamp(self.book['missed']):%m/%d/%y}."] if self.book["missed"] else []
        self.notes += [f"{unpriced(symbol, self.bars[symbol].index[-1])}, so this sheet has no order for it."
                       + (" Your shares count at that price." if symbol in held else "") for symbol in sorted(self.halted)]
        return seed(last, [{**row, "day": self.session(row["day"])} for row in self.book["rows"]], self.book["cash"] + self.worth())

    def finish(self, orders: pd.DataFrame, exit_kinds: dict[tuple[str, str, str], str]) -> pd.DataFrame:
        """The engine's orders, with one sale at the open for each holding that should be out in the place of its own."""
        out = {(row["strategy"], row["symbol"]): row for row in self.book["rows"] if row["out"]}
        kept = [order for order in orders.to_dict("records") if (order["strategy"], order["symbol"]) not in out]
        for (strategy, symbol), row in out.items():
            if symbol not in self.halted:
                self.notes.append(f"{row['shares']:g} {symbol} should be out since {pd.Timestamp(row['out']):%m/%d/%y}, so they are sold.")
                exit_kinds[strategy, symbol, "open"] = "market"
                kept.append({"strategy": strategy, "symbol": symbol, "action": "exit", "side": "long", "order_type": "market", "boundary": "open",
                             "quantity": row["shares"], "reference_price": self.close(symbol), "attached": False, "determined": True})
        return pd.DataFrame(kept, columns=orders.columns)

    def session(self, day: Any) -> pd.Timestamp:
        """The session of ``day``: that day, else the one before it, else the first."""
        return self.days[max(0, self.days.searchsorted(pd.Timestamp(day), side="right") - 1)]

    def close(self, symbol: str) -> float:
        return float(self.bars[symbol]["C"].iloc[-1]) if symbol in self.bars else self.book["closes"][symbol][1]

    def worth(self, rows: Iterable[Mapping[str, Any]] | None = None) -> float:
        return sum(row["shares"] * self.close(row["symbol"]) for row in (self.book["rows"] if rows is None else rows))

    def owner(self, strategy: str) -> str:
        return self.label if len(self.names) == 1 else f"{self.label}.{strategy}"

    def example(self, strategy: str, symbol: str = "", shares: float = 100) -> str:
        """A holding as it can be typed: whose, the symbol, the shares, the day and the price. The page takes it as it stands."""
        symbol = symbol if symbol in self.bars else next(iter(self.bars))
        return f'"{self.owner(strategy)} {symbol} {shares:g} {self.bars[symbol].index[-1]:%Y-%m-%d} @ {money(self.close(symbol))}"'

    def expect(self) -> None:
        """``lines``: for each holding and each order whose day is over, the shares that should be there now."""
        due = pd.Timestamp(self.book["date"] or "2200-01-01")
        orders = self.book["orders"] if due <= self.last else []
        rows = {(row["strategy"], row["symbol"]): row for row in self.book["rows"]}
        for strategy, symbol in dict.fromkeys([*rows, *((order["strategy"], order["symbol"]) for order in orders)]):
            row, (day, then) = rows.get((strategy, symbol)), self.book["closes"][symbol]
            mine = sorted((order for order in orders if (order["strategy"], order["symbol"]) == (strategy, symbol)),
                          key=lambda order: order["attached"])
            held, bars = row["shares"] if row else 0.0, self.bars.get(symbol)
            words, name, step, bar = [], strategy, 1.0, None
            if strategy not in self.names:  # the book follows the one new name, or the first
                name = next((new for new in self.names if new not in {row["strategy"] for row in self.book["rows"]}), self.names[0])
                words.append(f"were {strategy}'s, which the script no longer has; now {name}'s")
            if bars is None or pd.Timestamp(day) not in bars.index:
                words.append("the script has no prices of it any more, so what you type is yours")
            else:
                step = float(bars["C"][pd.Timestamp(day)]) / then
                bar = bars.loc[due].to_dict() if due in bars.index else None
            if split := abs(step - 1) > 0.05:
                words.append(f"{held:g} before; its older prices changed tonight as after a split")
                held, mine = float(round(held / step)), [{**order, "shares": order["shares"] / step} for order in mine]
            unclear = bool(words)
            now, bought, got, paid, stopped = held, 0.0, None, None, False
            for order in mine:
                shares, price, said = fill(order, bar)
                if order["attached"] and not bought:
                    continue
                if (order["limit"] or order["stop"]) and (split or abs(step - 1) > 0.0001 and due < self.last) or (
                        order["attached"] and shares and paid != bar["O"]):
                    shares, said = None, said + ", but nobody can tell from the day's prices"
                words.append(said)
                if order["stop"] and order["action"] == "exit":  # None: only the shares can tell
                    stopped = shares if shares is None else shares > 0
                if shares is None:
                    unclear, paid = True, paid or (price if order["action"] == "entry" else None)
                elif order["action"] == "entry":
                    now, bought, paid = now + shares, shares, price
                elif shares and now:
                    now, got = max(0.0, now - shares), price
            if not words:
                words = [f"bought {pd.Timestamp(row['day']):%m/%d/%y} at {row['price'] * step:.2f}"] + ["to be sold"] * bool(row["out"])
            self.lines.append({
                **_LINE, "account": self, "owner": self.owner(name), "strategy": name, "symbol": symbol, "row": row, "held": held, "bar": bar,
                "now": None if unclear else now, "words": "; ".join(words), "orders": mine, "got": got, "paid": paid, "stopped": stopped,
                "due": str(due.date()),
                "price": row["price"] * step if row else None, "split": split, "known": bars is not None,
                "dividend": held * then * (1 - step) if 0.0001 < 1 - step <= 0.05 else 0.0})

    def add(self, strategy: str, symbol: str, day: str | None, price: float | None) -> dict[str, Any]:
        """A line for shares that the book does not know."""
        if symbol not in self.bars or not day or pd.isna(pd.to_datetime(day, errors="coerce")):
            raise ValueError(f"{symbol} is new here. Write a symbol of the script, the shares, the day you bought and the price, such as "
                             f"{self.example(strategy, symbol)}.")
        rows = self.bars[symbol]
        bar = rows.iloc[max(0, rows.index.searchsorted(self.session(day), side="right") - 1)].to_dict()
        if price and not 0.67 * bar["L"] <= price <= 1.5 * bar["H"]:
            raise ValueError(f"{symbol} at {price:g}: the script's prices of that day are {bar['L']:.2f} to {bar['H']:.2f}. After a split "
                             "the older prices are divided, so divide yours too.")
        return {**_LINE, "account": self, "owner": self.owner(strategy), "strategy": strategy, "symbol": symbol, "new": True,
                "paid": bar["O"], "due": str(self.session(day).date())}

    def settle(self, said: list[tuple[dict[str, Any], float, float | None]]) -> dict[str, Any]:
        """The book as the person says it is. What was sold, bought or left over follows from the shares."""
        cash, value, rows, today = self.book["cash"], None, {}, str(self.last.date())
        for line, shares, price in said:
            if line["symbol"] == "VALUE":  # shares and cash together, as the person says
                value = shares
                continue
            symbol, held, bar, row = line["symbol"], line["held"], line["bar"], line["row"] or {}
            new, last = line["new"], self.close(symbol)
            if not line["known"]:  # the script cannot follow it: what is there is the person's own
                cash += max(0.0, held - shares) * last
                continue
            rule, most = any(order["rule"] for order in line["orders"]), sum(
                order["shares"] for order in line["orders"] if order["action"] == "entry")
            kept = 0.0 if new else shares if shares == held != line["now"] else min(shares, held) if not rule else max(0.0, shares - most)
            bought = shares - kept
            if not new and (kept > held + 1e-9 or bought > most + 1e-9):
                raise ValueError(f"{symbol} {shares:g} is more than {line['owner']} held and ordered, {held + most:g}. If the rest is yours, type "
                                 f'"yours {symbol} {shares - held - most:g}". If not, add when you bought, such as '
                                 f"{self.example(line['strategy'], symbol, shares)}.")
            paid = price or line["paid"]
            if bought and (not paid or price and bar and not 0.95 * bar["L"] <= price <= 1.05 * bar["H"]):
                raise ValueError(f"{symbol}: no price is known for that buy, so add yours, such as \"{line['number']} {shares:g} @ "
                                 f'{money(bar["C"] if bar else last)}".' if not price else
                                 f"{symbol}: {price:g} is far from that day's prices, {bar['L']:.2f} to {bar['H']:.2f}")
            cash += line["dividend"] + (held + bought - shares) * (line["got"] or last) - bought * (last if new else paid or 0.0)
            was, sold = price if price and not bought else line["price"], line["stopped"] or line["stopped"] is None and shares < held
            if shares > 1e-9:
                there = rows.setdefault((line["strategy"], symbol), {
                    "strategy": line["strategy"], "symbol": symbol, "shares": 0.0, "day": row.get("day") if kept else line["due"],
                    "price": ((was or 0.0) * kept + (paid or 0.0) * bought) / shares,
                    "out": row.get("out") or (line["due"] if kept and (rule or sold) else None)})
                there["shares"] += shares
        book = {**self.book, "cash": cash if value is None else value - self.worth(rows.values()), "rows": list(rows.values()),
                "last": today, "closes": self.closes()}
        if self.book["last"] != today:
            missed = self.book["last"] and (self.days > pd.Timestamp(self.book["last"])).sum() > 1
            book.update(orders=[], date=None, missed=self.book["last"] if missed else None)
        return book

    def closes(self) -> dict[str, list[Any]]:
        return self.book["closes"] | {symbol: [str(rows.index[-1].date()), float(rows["C"].iloc[-1])] for symbol, rows in self.bars.items()}

    def sheet(self, text: str) -> str:
        """The page around the order list; the book now waits for these orders' day."""
        orders = []
        for row in self.rows:
            limit, stop = (float(price) if pd.notna(price) else None for price in (
                row["limit_price"] if row["mkt_limit"] is None else row["mkt_limit"], row["stop_price"]))
            orders.append({"strategy": row["strategy"], "symbol": row["symbol"], "action": row["action"], "shares": float(row["quantity"]),
                           "limit": limit, "stop": stop, "attached": bool(row["attached"]),
                           "open": row["boundary"] == "open" and row["mkt_limit"] is None,  # a market order sent as a limit lasts all day
                           "rule": (row["action"], row["order_type"]) == ("exit", "market") and row["strategy"] not in self.targets})
        again = []
        if orders and self.book["date"] == str(self.order_date.date()) and self.book["orders"]:
            words = [[f"{'buy' if order['action'] == 'entry' else 'sell'} {order['shares']:g} {order['symbol']}" + "".join(
                f" {kind} {order[kind]:.2f}" for kind in ("stop", "limit") if order[kind]) for order in sheet]
                for sheet in (self.book["orders"], orders)]
            again = [f"You had this sheet at {self.book['made']}. Place only what is not waiting at your broker yet."]
            again += [f"Not on that sheet: {order}." for order in words[1] if order not in words[0]]
            again += [f"No longer on this sheet, so cancel it: {order}." for order in words[0] if order not in words[1]]
        self.book.update(orders=orders, date=str(self.order_date.date()), last=str(self.last.date()), closes=self.closes(),
                         made=f"{datetime.now():%H:%M on %m/%d}")
        self.books["scripts"][self.script] = self.book
        write(self.folder, self.books)
        good, here = opens(self.order_date), datetime.now().astimezone().tzinfo
        return "\n".join([f"{'ORDERS READY' if orders else 'NOTHING DUE'} for the open of {self.order_date:%m/%d/%y}", *again,
                          f"Good until {good:%H:%M} New York time on {good:%m/%d/%y}, which is {good.astimezone(here):%H:%M} here.",
                          *self.notes, "", *text.rstrip().splitlines(), ""])


def refuse(strategies: list[dict[str, Any]], source: str, command: str) -> list[str]:
    """The strategies' names, or what the evening run cannot follow yet, by name."""
    from photontest.rts_import import _strip_comments

    times = ("entry_time", "exit_time", "exit_limit_time", "exit_stop_time")
    why = [f"{s['name']} {what}" for s in strategies for what, hit in (
        ("trades at the close", "this_close" in (s.get("target_events") or ()) or
         {s.get(at) for at in times} - {None, "next_open", "intraday"}),
        ("sells in stages", s.get("exit_qty") or s.get("exit_limit_qty") or s.get("exit_stop_qty")),
        ("sells short", s.get("side") not in (None, "long")), ("adds to its positions", s.get("allow_pyramid"))) if hit]
    if found := _REMEMBERS.search(_strip_comments(source, notes_sections=True)):
        why.append(f"it remembers its own past trades ({found[0]})")
    if why:
        raise NoSheet("NOT POSSIBLE YET", f"The evening run cannot follow this script: {'; '.join(why)}. When you have changed that:",
                      command)
    return [s["name"] for s in strategies]


def gather(accounts: list[Evening], books: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """The lines of some scripts and the person's own shares by symbol, and as numbered text: under two owners of one symbol
    the sum that the broker shows."""
    lines, text = [line for account in accounts for line in account.lines], []
    alone = len(accounts) == 1 == len(accounts[0].names) and not books["yours"]
    for symbol, shares in books["yours"].items():
        split = any(line["split"] for line in lines if line["symbol"] == symbol)
        lines.append({**_LINE, "account": None, "owner": "yours", "symbol": symbol, "held": shares, "now": None if split else shares,
                      "split": split, "words": "changed by the split too" if split else ""})
    lines.sort(key=lambda line: line["symbol"])
    for number, line in enumerate(lines, 1):
        symbol, shares, line["number"] = line["symbol"], "?" if line["now"] is None else f"{line['now']:g}", number
        text.append(f"  {number}. {symbol:<5} {shares:>6}   {'' if alone else line['owner'] + ': '}{line['words']}".rstrip())
        same = [other["now"] for other in lines if other["symbol"] == symbol]
        if len(same) > 1 and symbol not in {other["symbol"] for other in lines[number:]}:
            text.append(f"     {symbol:<5} {'?' if None in same else format(sum(same), 'g'):>6}   in all")
    return lines, "\n".join(text or ["  nothing"])


def how(lines: list[dict[str, Any]], asking: list[Evening]) -> str:
    """How to answer, with an example that this page takes as it stands."""
    for line in sorted((line for line in lines if line["account"]), key=lambda line: line["paid"] is None):
        most = line["now"] or line["held"]
        if most:
            return f'{HOW} "{line["number"]} {most // 2:g}' + (f' @ {money(line["paid"])}".' if line["paid"] and most > 1 else '".')
    return f"{HOW} {asking[0].example(asking[0].names[0])}."


def understand(text: str, lines: list[dict[str, Any]], asking: list[Evening]) -> list[tuple[dict[str, Any], float, float | None]]:
    """(line, shares, price) for every line and every holding that was added; raises ValueError with what to type instead."""
    none, said, lines = False, {}, list(lines)
    owners = {account.owner(name): (account, name) for account in asking for name in account.names}
    for part in text.split(","):
        if part.strip().casefold() in {"y", "n"}:
            none = part.strip().casefold() == "n"
            continue
        found = _SAID.fullmatch(part)
        if not found:
            raise ValueError((f"I cannot read {part.strip()!r}. " if part.strip() else "It needs your answer. ") + how(lines, asking))
        number, owner, symbol, shares, day, price = found.groups()
        owner, symbol, price = owner or (next(iter(owners)) if len(owners) == 1 else None), (symbol or "").upper(), price and float(price)
        at = int(number) - 1 if number else next((at for at, line in enumerate(lines) if line["symbol"] == symbol and line["owner"] == owner), None)
        if owner is None and not number or owner not in {None, "yours", *owners} or at is not None and not 0 <= at < len(lines):
            account, name = next(iter(owners.values()))
            raise ValueError(f"I cannot place {part.strip()!r}. Use a number of the list, or say whose shares they are, such as "
                             f'{account.example(name)} or "yours SPY 200".')
        if at is None:
            at = len(lines)
            lines.append({**_LINE, "account": None if owner == "yours" else owners[owner][0], "symbol": symbol}
                         if owner == "yours" or symbol == "VALUE" else owners[owner][0].add(owners[owner][1], symbol, day, price))
        elif day and lines[at]["owner"] != "yours":  # with a day it is a holding of its own, whatever the book had
            old, lines[at] = lines[at], owners[lines[at]["owner"]][0].add(lines[at]["strategy"], lines[at]["symbol"], day, price)
            lines[at].update(dividend=old["held"] * old["account"].close(old["symbol"]), row=old["row"] and {"out": old["row"]["out"] or (
                old["due"] if any(order["rule"] for order in old["orders"]) or old["stopped"] else None)})
        said[at] = float(shares), price
    for at, line in enumerate(lines):
        if at not in said:
            said[at] = line["held"] if none and line["orders"] and not line["split"] and line["known"] else line["now"], None
    if missing := [f"{at + 1} {line['held']:g}" for at, line in enumerate(lines) if said[at][0] is None]:
        raise Unanswered(f"It still needs the shares that your broker shows for number {missing[0]}", missing)
    return [(line, *said[at]) for at, line in enumerate(lines)]


def ask(folder: Path, accounts: list[Evening], books: dict[str, Any], shows: str | None, command: str) -> str:
    """The one question for all scripts; "" when all is said. All books take the answer in one write, or none does. The page stands
    before it is answered, and an answer counts only for the question of the last page: another one would hit other lines."""
    asking = [account for account in accounts if account.asking]
    (lines, shown), asked = gather(asking, books), books.get("asked")
    text = "\n".join(["What does your broker show now?", shown,
                      *(f"  {account.label} is new, with ${account.book['cash']:,.0f}: y if it holds nothing yet, else what it holds, such as "
                        f'{account.example(account.names[0])}, and its money, such as "{account.owner(account.names[0])} value 98400".'
                        for account in asking if account.book["last"] is None), how(lines, asking)])
    missing = [f"{at} {line['held']:g}" for at, line in enumerate(lines, 1) if line["now"] is None]
    typing, problem, typed = shows is None and sys.stdin and sys.stdin.isatty(), "", []
    while True:
        page = "\n".join(["CHECK THE ACCOUNT", "", text, *(["", problem] if problem else []), "", "Your answer in the place of this one:",
                          f'    {command} --shows "{", ".join([*typed, *missing]) or "y"}"', ""])
        (folder / "today.txt").write_text(page, encoding="utf-8")
        write(folder, books | {"asked": shown})
        if not typing and (problem or not shows):
            return page
        try:
            answer = input(f"{problem or text}\n> ") if typing else shows
            if not typing and asked not in (None, shown):
                raise ValueError("The last page did not show this list, so nothing was taken over. Read it first.")
            said = understand(", ".join([*typed, answer]), lines, asking)  # the last word on a line counts
            settled = [account.settle([one for one in said if one[0]["account"] is account]) for account in asking]
        except Unanswered as error:
            (problem, missing), typed = error.args, [*typed, answer]
            continue
        except ValueError as error:
            problem = str(error)
            continue
        for line, shares, _ in said:
            if line["account"] is None or not line["known"]:
                books["yours"][line["symbol"]] = shares + (books["yours"].get(line["symbol"], 0.0) if line["account"] else 0.0)
        books["yours"] = {symbol: shares for symbol, shares in books["yours"].items() if shares}
        books["scripts"].update({account.script: book for account, book in zip(asking, settled)})
        write(folder, books)
        for account in asking:
            account.run()
        return ""


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="photontest evening", description="Tomorrow's orders, from what your broker shows.")
    parser.add_argument("scripts", nargs="*", help="a script to make sheets for from now on")
    parser.add_argument("--shows", metavar="ANSWER", help='what your broker shows: y, n, "1 40, 2 60 @ 511.80" or "value 98400"')
    parser.add_argument("--drop", metavar="SCRIPT", help="make no more sheets for this script")
    parser.add_argument("--auto", action="store_true", help="start by itself every evening from now on")
    parser.add_argument("--message", metavar="ADDRESS", help="with --auto: where a message goes when there is something to do, an ntfy "
                        'topic (https://ntfy.sh/a-long-name-only-you-know) or the webhook of a chat; "" for none')
    parser.add_argument("--stop", action="store_true", help="no longer start by itself")
    parser.add_argument("--alone", action="store_true", help=argparse.SUPPRESS)  # what the scheduler starts
    parser.add_argument("--folder", type=Path, default=default_folder(), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    folder = args.folder.expanduser()
    command = "photontest evening" + ("" if args.folder == parser.get_default("folder") else f' --folder "{folder}"')
    books = load(folder)
    follows = books["scripts"]
    if args.auto or args.message is not None or args.stop or args.alone:
        from photontest.orders import evening_alone

        if args.scripts or args.shows or args.drop:
            parser.error(f"first the scripts and the answer, then {command} --auto")
        if args.alone:
            return evening_alone.alone(folder, command)
        try:
            print(evening_alone.switch(folder, not args.stop, args.message))
        except (OSError, ValueError) as problem:
            parser.error(str(problem))
        return 0
    for script in (str(Path(script).expanduser().resolve()) for script in args.scripts):
        if script not in follows:
            if not Path(script).is_file():
                parser.error(f"{script} was not found")
            moved = next((old for old in follows if Path(old).name == Path(script).name and not Path(old).is_file()), None)
            follows[script] = follows.pop(moved, None)
    if args.drop and follows.pop(str(Path(args.drop).expanduser().resolve()), None) is None:
        parser.error(f"{args.drop} has no sheets. These have: {', '.join(follows)}")
    if not follows and not args.drop and not any((folder / "follow").glob("*.json")):
        parser.error(f"the first evening needs a script: {command} dip.rts")
    accounts, text, good = make(folder, command, books, args.shows, dropped=bool(args.drop))
    print(f"{text}\nSaved as {folder / 'today.txt'}")
    return 0 if good and all(account.ready for account in accounts) else 1


def make(folder: Path, command: str, books: dict[str, Any], shows: str | None, *, dropped: bool = False
         ) -> tuple[list[Evening], str, bool]:
    """One evening: every script's side, the page as it is saved, and whether each frozen script went well."""
    from photontest.research import follow

    (folder / "old").mkdir(parents=True, exist_ok=True)
    for page in folder.glob("today*"):  # an old sheet never stays under today's name
        page.replace(folder / "old" / f"{datetime.fromtimestamp(page.stat().st_mtime):%Y%m%d_%H%M%S_%f}_{page.name}")
    (folder / "today.txt").write_text(f"NO SHEET\n\nThis run did not come to its end.\n    {command}\n", encoding="utf-8")
    write(folder, books)
    accounts = [Evening(folder, books, script, again=shows is not None, command=command + ("" if book else f' "{script}"'))
                for script, book in books["scripts"].items()]
    for account in accounts:
        account.run()
    new = "".join(f' "{account.script}"' for account in accounts if account.asking and account.book["last"] is None)
    question = ask(folder, accounts, books, shows, command + new) if any(account.asking for account in accounts) else ""
    pages = [("Your answer", question)] * bool(question) + sorted(
        [(account.label, account.page) for account in accounts if not (question and account.asking)],
        key=lambda page: page[1].startswith(("ORDERS", "NOTHING")))
    text = pages[0][1] if len(pages) == 1 else "No script has sheets any more.\n" * dropped if not pages else "\n".join([
        *(f"{label}: {page.splitlines()[0]}" for label, page in pages), "", *(f"======== {label} ========\n{page}" for label, page in pages)])
    if ready := [account for account in accounts if account.ready]:
        for account in ready:
            account.lines = []
            account.expect()
        lines, books["asked"] = gather(ready, books)
        text += "\n".join(["", "*** YOUR BROKER SHOULD SHOW NOW ***", "", books["asked"],
                           *(f"  {account.label}: cash about ${account.book['cash']:,.0f}, in all about "
                             f"${account.book['cash'] + account.worth():,.0f}" for account in ready),
                           "", "Something different there? Say so, and the sheet is made again:",
                           f"    {command} --shows {how(lines, ready)[len(HOW) + 1:-1]}", ""])
        if not question:
            write(folder, books)
    lines, good = follow.evening(folder / "follow")
    text += ("\n*** FROZEN SCRIPTS ***\n\n" if text else "") + lines + "\n" if lines else ""
    (folder / "today.txt").write_text(text, encoding="utf-8")
    return accounts, text, good
