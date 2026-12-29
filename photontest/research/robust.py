"""``photontest robust SCRIPT`` and ``pt.robust``: questions about one result.

It tests the run it is asked about (the same data, dates, bindings and engine options, days set aside left out) and
answers each with one line, "fine" or "look closer" and the number that says why (``conclusion``), over its table and how
it was made. The limits behind "look closer" stand beside each question below. There is no overall grade."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.engine.indicator_registry import INDICATOR_REGISTRY
from photontest.metrics.calculator import calendar_periods_per_year

QUESTIONS = {"settings": "Does it need exactly these numbers?", "past": "Would the past have chosen them?",
             "best_trades": "Does it rest on five trades?", "resamples": "Was the history kind to it?",
             "day": "Does the day of the month matter?", "costs": "Does it survive higher costs?",
             "market": "Is it more than the market?", "money": "How much money fits?"}
#: The answers in their order: the last one is a table without a line. A day later is another strategy for many scripts, not a fault.
_ORDER = (*QUESTIONS, "timing")
_RULES = {"entrysetup", "exitrule", "entrylimit", "entrystop", "exitlimit", "exitstop"}
#: What takes a length: the engine's indicators, and the names of the script language it lowers to them.
_LENGTHS = {name.removeprefix("rt_") for name in INDICATOR_REGISTRY} | {
    "hhv", "llv", "havg", "correl", "beta", "spearman", "supertrend", "bbtop", "bbbot", "bbmid", "kbtop", "kbbot", "pctchg"}
_COST_STEPS = (2, 3, 5)
_SLIP_STEPS = (5, 10, 20)
#: The part of a symbol's usual day above which an order is counted; the years of orders that count (three books, asked again 1 to 8
#: years earlier: over 5 years the first symbol's size moved at most by half, over 3 years it once jumped 17 times); and the orders a
#: symbol needs to be named.
_PART, _YEARS, _ENOUGH = 0.01, 5, 20
#: How many days later the holdings are tried, the days the wider look covers, and the days a run needs beyond them.
_LATER, _LATEST, _LEAST = (1, 5, 21, 63), 126, 252
#: The years before the first choice of the numbers, and the years that must follow it.
_LEARNS, _FOLLOWS = 3, 2
#: The words that say on which day a script acts, and the days robust tries in their place, at the last bar of the day like the words.
_CALENDAR = {"endofmonth": [(f"{k} sessions before the month's last", f"(EndOfDay and TradingDaysLeftInMonth = {k})") for k in (5, 10, 15)],
             "endofweek": [(day, f"(EndOfDay and DayOfWeek = {k})") for k, day in enumerate(("Monday", "Tuesday", "Wednesday", "Thursday"), 1)]}
_CALENDAR_NAMES = {*_CALENDAR, "endofday", "tradingdaysleftinmonth", "dayofweek"}
#: A text in quotes, a symbol or a name.
_WORD = re.compile(r""""[^"]*"|'[^']*'|[$@]?[\w.]+""")
MEANS = "Look closer marks a weak spot, and the line says which."
_FIXED_COSTS = "Not raised: borrowing and short interest, dividends, funding, roll costs and fee lists."


def _entry_balance(equity: pd.Series, profit: np.ndarray, entries: pd.DatetimeIndex, start: float) -> np.ndarray:
    """The account at the start of each entry day, a deposit of the day included."""
    before = pd.Series(equity.to_numpy() - np.asarray(profit, dtype=float), index=equity.index).groupby(level=0).first()
    at = before.index.searchsorted(entries, side="right") - 1
    return np.where(at >= 0, before.to_numpy()[at], start)


def run_facts(results: Sequence[Mapping[str, Any]], fills: bool = False) -> dict[str, Any]:
    """What the questions read of a finished run: the book line `-test` shows, the execution costs paid (commission, and
    fills worse than their price), the closed trades, the daily returns from and after the first trade day and the curves that trade
    no account money (a Benchmark is one). ``fills`` adds every fill and the account it met, and what was held (``_held``)."""
    from photontest.cli_results import _ReportSessionCache, _book_row, _calculate, _line, _trades_table
    from photontest.metrics.basic_metrics import BasicMetrics
    from photontest.metrics.calculator import start_money
    from photontest.metrics.trade_metrics import TradeMetrics, money_traded, own_fills
    from photontest.research.capacity import order_fills

    book = _book_row(results)
    day = lambda values: pd.DatetimeIndex(pd.to_datetime(values)).tz_localize(None).normalize()
    # A curve of this name is read at each day's last bar, as the account's own.
    calculated = _calculate({**book, "equity_curve_exposed": np.subtract(*_exposed(book))}, _ReportSessionCache())
    curve, first = calculated[0].table(), calculated[0].results.get("realtest_first_entry_date")
    activity = TradeMetrics(calculated[0])._cost_metrics()
    curve.index = day(curve.index)
    trades = _trades_table(results).dropna(subset=["pnl"])
    profit = calculated[0].results.get("realtest_period_profit")
    if profit is None:  # no period ledger, so no deposits either
        profit = np.diff(curve["equity"], prepend=float(book["initial_capital"]))
    account = _entry_balance(curve["equity"], profit, day(trades["entry_time"]), float(book["initial_capital"]))
    # The report's yearly return grows from the close of the first trade day; without compounding it counts that day too.
    compounded = calculated[0].compounded
    entered = curve["return"][curve.index >= day([first or curve.index[0]])[0]]
    days = entered.iloc[int(compounded and first is not None):]
    traded = sum(money_traded(t, abs(t["shares"] * t.get("point_value", 1.0)) * (abs(t["entry_price"]) + abs(t["exit_price"]))) for t in
                 book.get("trades") or []) + sum(abs(fill["signed_quantity"] * fill["execution_price"] * fill["point_value"])
                                                 for fill in (book.get("target") or {}).get("fills") or [])
    earlier = curve.index[curve.index < days.index[0]] if len(days) else curve.index
    # Long minus short at each close from the first trade day on, as a part of the money the returns are of.
    exposure = np.asarray(calculated[0].results.get("net_exposure_frac") or (), dtype=float) if compounded else (
        np.asarray(calculated[0].results["equity_curve_exposed"]) / start_money(book))
    exposure = exposure[curve.index >= entered.index[0]] if len(exposure) == len(curve) else np.zeros(0)
    orders = None
    if fills:
        orders = order_fills(book.get("trades") or [], book["bar_dates"], own_fills(book), int(book.get("source_bar_offset") or 0))
        orders["strategy"] = orders["strategy"].fillna(book.get("strategy_name"))  # a run of one strategy does not name it
        orders["account"] = _entry_balance(curve["equity"], profit, pd.DatetimeIndex(orders["day"]), float(book["initial_capital"]))
    return {"currency": book.get("currency"), "fills": orders, "held": _held(book, curve) if fills else None, "book": _line(book, "book", calculated),
            "costs_paid": float(activity["TotalCosts"]), "turnover": float(activity["Turnover"]), "traded": float(traded),
            "net_exposure": float(np.mean(exposure)) if len(exposure) and np.isfinite(exposure).all() else None, "days": days, "returns": curve["return"],
            "entered": entered, "total_return": float(curve["growth"].iloc[-1] - 1),
            # The close the first of these returns starts from.
            "base": earlier[-1] if len(earlier) else curve.index[0], "compounded": compounded,
            # DrawdownCompounded: False counts a fall in parts of the starting money, not of the high before it.
            "fall_of_start": calculated[0].results.get("realtest_drawdown_compounded", compounded) is False,
            "years": BasicMetrics(calculated[0])._calculate_years(),
            "trades": list(zip(trades["pnl"].astype(float), trades["pnl"].astype(float) / account, trades["strategy"],
                               trades["symbol"], trades["entry_time"].astype(str).str[:10])),
            "trackers": {row["strategy_name"]: pd.Series(list(row["equity_curve"]), index=pd.to_datetime(list(row["bar_dates"])))
                           for row in results if row.get("is_tracker")}}


def _exposed(book) -> list[np.ndarray]:
    """The money long and short at each close. A strategy counts its parts of its own money, its ``portfolio_`` ones of the account's."""
    account = np.asarray(book.get("portfolio_equity_curve") or book["equity_curve"], dtype=float)
    parts = [np.asarray(book.get(f"portfolio_{key}") or book.get(key) or (), dtype=float) for key in ("long_exposure_frac", "short_exposure_frac")]
    with np.errstate(invalid="ignore"):  # an account at zero: not known
        return [part * account if len(part) == len(account) else np.zeros(0) for part in parts]


def _held(book, curve) -> dict[str, Any] | None:
    """What a run of daily bars held at each close, by day: ``units`` (shares, or contracts times their point value; short is negative)
    of each symbol, the money ``long`` and ``short`` as the engine counted it, and the ``money`` the next day's return is
    measured on. None for hourly bars and longer ones, and for an account that converts currencies."""
    from photontest.metrics.calculator import start_money

    days, size = curve.index, len(curve)
    if book.get("currency") or book.get("is_intraday") or len(book.get("long_exposure_frac") or ()) != size or size < 2 or days.has_duplicates or (
            days[-1] - days[0]).days > 2 * size:
        return None
    first, target = int(book.get("source_bar_offset") or 0), book.get("target") or {}
    changes = [(int(fill["bar_index"]) - first, fill["symbol"], fill["signed_quantity"] * fill["point_value"])
               for fill in target.get("fills") or []]
    for trade in book.get("trades") or []:
        if not trade.get("tracker"):
            units = (1 if trade["side"] == "long" else -1) * trade["shares"] * trade.get("point_value", 1.0)
            changes += [(int(trade["entry_date"]), trade["symbol"], units), (int(trade["exit_date"]), trade["symbol"], -units)]
    table = pd.DataFrame(changes, columns=["bar", "symbol", "units"])
    units = table.pivot_table(index="bar", columns="symbol", values="units", aggfunc="sum", fill_value=0.0)
    held = units.reindex(range(min([0, *units.index]), size), fill_value=0.0).cumsum().loc[0:].set_axis(days)
    equity = curve["equity"].to_numpy()
    money = np.full(size, start_money(book)) if book.get("realtest_compounded") is False else np.asarray(
        book.get("realtest_period_allocation", np.r_[float(book["initial_capital"]), equity[:-1]]), dtype=float)
    long, short = _exposed(book)
    return {"units": held, "long": long, "short": short,
            "money": np.r_[money[1:], np.nan]}


def _kind(value: str, start: int, end: int, price: bool) -> int | None:
    """0 for a length (a bare argument of an indicator) or a limit (one side of a comparison), 1 for a lag or a multiple in
    an order price, None for anything else: the number of a list, a divisor, the values of an IF, a factor close to 1."""
    before, after = value[:start].rstrip(), value[end:].lstrip()
    depth, opening = 0, ""
    for i in range(start - 1, -1, -1):
        depth += (value[i] in ")]") - (value[i] in "([")
        if depth < 0:
            name = re.search(r"([A-Za-z_]\w*)\s*$", value[:i])
            opening = "[" if value[i] == "[" else name[1].casefold() if name else "("
            break
    if before[-1:] in {"<", ">", "="} or after[:1] in {"<", ">", "="}:
        return 0
    if before[-1:] in {"(", ",", "["} and after[:1] in {",", ")", "]"} and opening:
        return 1 if opening == "[" else 0 if opening in _LENGTHS else None
    number = abs(float(value[start:end].replace(" ", "")))
    return 1 if price and "*" in (before[-1:], after[:1]) and not 0.8 < number < 1.25 else None


def _choices(value: float) -> list[float]:
    """The legal values within 20% of a number, itself included: whole numbers stay whole, move by at least 1 and never
    reach 1 or 0; others take five even steps."""
    if value.is_integer():
        reach = max(1, math.floor(abs(value) * 0.2))
        steps = [value + math.floor(reach * i / 10 + 0.5) for i in range(-10, 11)]
        return sorted({step for step in steps if step == value or abs(step) >= 2 and step * value > 0})
    return sorted({value, *(float(f"{value * factor:.6g}") for factor in (0.8, 0.9, 1.1, 1.2))})


def _pick(index, rows, vary, whole) -> tuple[list[dict], int]:
    """The numbers to move: the named ones, or at most eight lengths and limits; and how many more there are. A list an
    Ensemble runs (``whole``) stays as written."""
    items = {e.key for e in index.entries if e.section in {"data", "library"}}
    rows = [row for row in rows if not (row["_at"][0] == "parameters" and row["_at"][1] in whole)
            and not ("_shorthand" in row and re.search(r"\w+$", row["_at"][2][:row["_at"][4]])[0].casefold() in items)]
    label = lambda row: row["name"].split("::")[-1].rsplit("@", 1)[0]
    if vary:
        named = [[row for row in rows if name in (row["name"], ) or label(row) == name.casefold()] for name in vary]
        for name, found in zip(vary, named):
            if len(found) != 1 or len(_choices(found[0]["value"])) < 2:
                raise ValueError(f"{name!r} is not one number of this script that can move. Its numbers: "
                                 + ", ".join(row["name"] for row in rows))
        return [found[0] for found in named], 0
    # What a Parameter is for: a rule (True), or a size, a cost or another item of a strategy (False).
    text = {rule: " ".join(index.value_text(e) for e in index.entries if e.key is not None and (
        e.section in {"data", "library"} and rule or e.section in {"strategy", "template"} and rule == (
            e.key in _RULES | {"setupscore"}))) for rule in (True, False)}
    found = []
    for row in rows:
        section, key, value, start, end = row["_at"]
        used = lambda rule: re.search(rf"(?<![\w.]){re.escape(key)}(?![\w.])", text[rule], re.I)
        if section == "parameters" and re.search(rf"\b(?:in|by)?list(?:num)?\s*\([^()]*(?<![\w.]){re.escape(key)}(?![\w.])", text[True], re.I):
            continue  # it names a list, and another number is another set of symbols
        rule = section in {"data", "library"} or section in {"strategy", "template"} and key in _RULES
        if section == "parameters":
            kind = 0 if used(True) and not used(False) else None
        else:
            kind = None if not rule else 0 if "_shorthand" in row else _kind(value, start, end, "limit" in key or "stop" in key)
        # Never 0 or 1, and not a year.
        if kind is not None and "_linked" not in row and abs(row["value"]) not in {0, 1} and not 1900 <= row["value"] <= 2100:
            found.append((kind, len(found), row))
    chosen = sorted(sorted(found, key=lambda item: item[:2])[:8], key=lambda item: item[1])
    return [row for *_, row in chosen], len(found) - len(chosen)


def shown(value, pattern: str = ",.0f") -> str:
    """A number of a report as text; one that rounds to nothing has no sign."""
    if value is None:
        return "n/a"
    text = format(value, pattern)
    return text if re.search(r"[1-9a-z]", text) else text.lstrip("-+")


def _pct(value) -> str:
    return "n/a" if value is None else f"{shown(value, '.2f')}%"


def _a_year(annual, sharpe=None, first=True) -> str:
    """A yearly return in a sentence, its Sharpe beside it: "11.5% a year (Sharpe 0.90)", then "9.8% (0.61)"."""
    risk = "" if sharpe is None else f" ({'Sharpe ' * first}{shown(sharpe, '.2f')})"
    return f"{shown(annual, '.1f')}%{' a year' * first}{risk}"


def _sharpe(returns: np.ndarray, periods: int) -> float:
    return float(np.mean(returns) / np.std(returns) * math.sqrt(periods)) if np.std(returns) else 0.0


def _yearly(returns: np.ndarray, years: float, compounded: bool = True) -> float:
    """Percent a year as the report counts it: calendar years; a book that does not compound adds its days up."""
    if not compounded:
        return float(np.sum(returns)) / years * 100
    total = float(np.prod(1 + returns))
    return (total ** (1 / years) - 1) * 100 if total > 0 else -100.0


def _total(returns, compounded: bool) -> float:
    return float(np.prod(1 + np.asarray(returns)) - 1 if compounded else np.sum(returns))


def _answer(key, title, how, numbers, heads=(), rows=(), notes=(), closer=(), line=None) -> dict[str, Any]:
    """``line`` says the answer in one sentence when no reason in ``closer`` does."""
    reasons, notes = [reason for reason in closer if reason], [note for note in notes if note]
    line = reasons[0][0].upper() + reasons[0][1:] + "." if reasons else line
    return {"id": key, "title": title, "how": how, "numbers": numbers, "table": [list(heads), [list(row) for row in rows]],
            "notes": notes, "look_closer": "; ".join(reasons) or None, **({"line": line} if line else {})}


def conclusion(answers: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """One line per question, always in the same order: "fine", "look closer" or "no answer", and the number that says why."""
    found = {answer["id"]: answer for answer in answers}
    return [{"id": key, "question": question, "line": found[key].get("line") or found[key]["notes"][0],
             "answer": "look closer" if found[key]["look_closer"] else "fine" if found[key]["numbers"] and "line" in found[key] else "no answer"}
            for key, question in QUESTIONS.items() if key in found]


def _best_trades(facts) -> dict[str, Any]:
    from photontest.metrics.trade_metrics import best_share

    trades, days = facts["trades"], facts["days"]
    total = sum(row[0] for row in trades)
    by_symbol = pd.Series([row[0] for row in trades], index=[row[3] for row in trades], dtype=float).groupby(level=0).sum()
    symbol = by_symbol.idxmax() if len(by_symbol) > 1 and by_symbol.max() > 0 else None
    of_year = [group for _, group in days.groupby(days.index.year)]
    year = max(of_year, key=lambda group: _total(group, facts["compounded"])) if len(of_year) > 2 else None
    without_year = None if year is None else _yearly(days.where(days.index.year != year.index[0].year, 0).to_numpy(), facts["years"],
                                                     facts["compounded"])
    top = [sorted((row for row in trades if row[0] > 0), key=lambda row: -row[by])[:5] for by in (0, 1)]
    taken, left = sum(row[0] for row in top[0]), [total - sum(row[0] for row in rows) for rows in top]
    share = best_share(row[0] for row in trades)
    best = days.sort_values(ascending=False, kind="stable").head(5)
    annual = _yearly(days.to_numpy(), facts["years"], facts["compounded"])
    without = _yearly(days.where(~days.index.isin(best.index), 0).to_numpy(), facts["years"], facts["compounded"])
    rows = [("all closed trades", f"{len(trades):,}", shown(total), ""),
            (f"without the best {len(top[0])} by profit", f"{len(trades) - len(top[0]):,}", shown(left[0]),
             "n/a" if share is None else f"{share * 100:.0f}% of all winning trades' profit"),
            (f"without the best {len(top[1])} by share of the start-of-day balance", f"{len(trades) - len(top[1]):,}", shown(left[1]),
             ", ".join(f"{row[1] * 100:.1f}%" for row in top[1]))]
    if symbol is not None:
        count = sum(row[3] == symbol for row in trades)
        rows.append((f"without {symbol}, the best of {len(by_symbol):,} symbols", f"{len(trades) - count:,}", shown(total - by_symbol[symbol]),
                     f"{shown(by_symbol[symbol])} in {count:,} trades"))
    return _answer(
        "best_trades", "Without the best five trades", "Arithmetic on the closed trades, after costs; nothing is run again.",
        {"trades": len(trades), "taken": len(top[0]), "closed_profit": total, "left": left[0], "share_of_winners": share,
         "left_by_share": left[1], "best": [list(row) for row in top[0]], "best_by_share": [list(row) for row in top[1]],
         "best_days": [[day.date().isoformat(), float(value)] for day, value in best.items()], "annual": annual,
         "annual_without_best_days": without, "best_symbol": symbol, "left_without_symbol": None if symbol is None else total - by_symbol[symbol],
         "best_year": None if year is None else int(year.index[0].year), "annual_without_best_year": without_year},
        ("", "trades", "profit left", "taken away"), rows,
        [f"The five best days at zero ({', '.join(f'{day.date()} {value * 100:+.1f}%' for day, value in best.items())}): "
         f"{_pct(annual)} a year becomes {_pct(without)}.",
         None if year is None else f"The best year at zero ({year.index[0].year}, {_total(year, facts['compounded']) * 100:+.1f}%): {_pct(annual)} "
         f"a year becomes {_pct(without_year)}.",
         "No list of closed trades in this run: only the days count." if not trades else None],
        # Above half of the winners' profit, or nothing left.
        ["the closed trades lost money before any was taken away" if trades and total <= 0 else
         f"the run has only {len(trades)} closed trade{'s' * (len(trades) > 1)}" if 0 < len(trades) <= 5 else
         "nothing is left without the best five trades" if trades and left[0] <= 0 else
         f"the best five trades made {share * 100:.0f}% of the winning trades' profit" if share and share > 0.5 else None,
         f"without its five best days it makes {_a_year(without)}" if not trades and without <= 0 else None],
        f"Without the best five, {left[0] / total:.0%} of the profit is left." if trades and total > 0 else
        f"Without its five best days it makes {_a_year(without)} instead of {_a_year(annual, first=False)}.")


def _resamples(facts) -> dict[str, Any]:
    from photontest.research.script_robustness import bootstrap_ranges

    days, compounded = facts["entered"], facts["compounded"]  # with the first trade day, as the run's own fall and Sharpe
    made = bootstrap_ranges(days, compounded=compounded, fall_of_start=facts["fall_of_start"])
    own = {"return": facts["total_return"], "worst_fall": facts["book"]["max_drawdown_pct"] / 100, "sharpe": facts["book"]["sharpe"]}
    ranges = {"return": made["final_return"], "worst_fall": made["max_dd"], "sharpe": made["sharpe"], "wait": made["wait"]}
    own["wait"] = made["own_wait"]
    names = {"return": "whole-run return", "worst_fall": "worst fall", "sharpe": "Sharpe", "wait": "longest wait for a new high, trading days"}
    show = lambda key, value: shown(value, ".2f") if key == "sharpe" else shown(value) if key == "wait" else f"{shown(value * 100)}%"
    least = _yearly(np.array([ranges["return"]["p5"]]), facts["years"], compounded)
    return _answer(
        "resamples", "Resamples of this run",
        f"{made['n_sims']:,} histories of {len(days):,} days drawn in blocks from this run, {made['block_size']} days a block. A block "
        "can repeat or be left out. It says nothing about new markets.",
        {"days": len(days), "block": made["block_size"], "samples": made["n_sims"], "own": own, **ranges},
        ("", "this run", "5%", "50%", "95%"),
        [(names[key], show(key, own[key]), *(show(key, ranges[key][p]) for p in ("p5", "p50", "p95"))) for key in ranges],
        [f"Daily returns, {'compounded' if compounded else 'added up'}, as the script does."],
        [f"1 in 20 redrawn histories loses {_a_year(-least)} or more" if least < 0 else None],
        f"In 19 of 20 redrawn histories it makes {_a_year(least)} or more.")


def _benchmark(name, blocks, facts, frame) -> tuple[str | None, pd.Series | None]:
    """The benchmark's name and closes, in the account's money: the named one, else the script's own Benchmark, else SPY in the data."""
    from photontest.metrics.trade_metrics import in_account_money

    known = () if frame is None else frame.index.get_level_values("symbol").unique()
    symbols = {str(symbol).casefold(): symbol for symbol in known}
    blocks = {key.casefold(): key for key in facts["trackers"] if key.casefold() in blocks}
    wanted = (name or "SPY").casefold()
    if wanted in symbols and (name or not blocks):
        close = in_account_money(frame["C"].xs(symbols[wanted], level="symbol").rename(str(symbols[wanted])).astype(float).dropna(), facts.get("currency"))
        name = str(symbols[wanted])
    elif blocks and (name is None or wanted in blocks):
        name = blocks[wanted] if wanted in blocks else next(iter(blocks.values()))
        close = facts["trackers"][name]
    elif name is not None:
        raise ValueError(f"The benchmark {name} is not in the script's data and is no Benchmark of the script")
    else:
        return None, None
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return name, close.groupby(level=0).last()


def _market(facts, name, close) -> dict[str, Any]:
    from photontest.research.script_robustness import worst_fall

    title = "Market exposure"
    if close is None:
        return _answer("market", title, "Nothing to compare with.", None, notes=[
            "The data hold no SPY and the script has no Benchmark. Name a symbol of the data as the benchmark."])
    level = 1 + facts["days"].cumsum() if not facts["compounded"] else (1 + facts["days"]).cumprod()
    level = pd.concat([pd.Series([1.0], index=[facts["base"]]), level]).groupby(level=0).last()
    both = pd.concat([level, close], axis=1, join="inner").dropna()  # each return runs from one shared day to the next
    own = both.iloc[:, 0].pct_change() if facts["compounded"] else both.iloc[:, 0].diff()
    moves = pd.concat([own, both.iloc[:, 1].pct_change()], axis=1).iloc[1:]
    how = "Returns of the account and of the benchmark's closing prices as they stand in the data, from one shared day to the next."
    if len(moves) < 30 or not moves.std().gt(0).all():
        return _answer("market", title, how, None, notes=[f"Only {len(moves)} shared returns that move: too few to compare with {name}."])
    own, market = moves.iloc[:, 0].to_numpy(), moves.iloc[:, 1].to_numpy()
    years = (both.index[-1] - both.index[0]).days / 365.25
    start, end = (stamp.date().isoformat() for stamp in both.index[[0, -1]])
    # Each column of the table: its returns, and whether they compound.
    columns = {"this script": (own, facts["compounded"]), name: (market, True)}
    # One share for all days: when to hold more is the script's own doing. A script that is flat at the close has none.
    average = facts.get("net_exposure")  # None: not known, as after an account at zero
    beside = f"{name} at {average:.0%}" if average is not None and round(100 * average) else None
    if beside:
        columns[beside] = average * market, facts["compounded"]
    curve = {key: np.r_[1.0, np.cumprod(1 + values) if compounded else 1 + np.cumsum(values)]
             for key, (values, compounded) in columns.items()}
    annual = {key: _yearly(values, years, compounded) for key, (values, compounded) in columns.items()}
    fall = {key: 100 * worst_fall(line, facts["fall_of_start"] and key != name) for key, line in curve.items()}
    sharpe = {key: _sharpe(values, calendar_periods_per_year(both.index[1:])) for key, (values, _) in columns.items()}
    falls = [{"start": both.index[top].date().isoformat(), "end": both.index[low].date().isoformat(),
              "returns": {key: 100 * _total(values[top:low], compounded) for key, (values, compounded) in columns.items()}}
             for top, low in _falls(curve[name])]
    numbers = {"benchmark": name, "start": start, "end": end, "days": len(moves),
               "beta": float(np.cov(own, market)[0, 1] / np.var(market, ddof=1)), "correlation": float(np.corrcoef(own, market)[0, 1]),
               "annual": annual["this script"], "benchmark_annual": annual[name],
               "worst_fall": fall["this script"], "benchmark_worst_fall": fall[name], "sharpe": sharpe["this script"],
               "benchmark_sharpe": sharpe[name], "falls": falls}
    makes = f"it makes {_a_year(annual['this script'], sharpe['this script'])}"
    if beside:
        numbers |= {"held_as_much_annual": annual[beside], "held_as_much_worst_fall": fall[beside], "held_as_much_sharpe": sharpe[beside],
                    "average_net_exposure_pct": 100 * average}
        said = f"{makes}, {name} held as much ({average:.0%}) {_a_year(annual[beside], sharpe[beside], first=False)}"
        worse = round(annual["this script"], 1) <= round(annual[beside], 1) and round(sharpe["this script"], 2) <= round(sharpe[beside], 2)
    elif average is None:
        said, worse = None, False
    else:
        said = f"{makes} with nothing in the market on balance; its beta to {name} is {shown(numbers['beta'], '.2f')}"
        worse = annual["this script"] <= 0
    return _answer("market", title, how, numbers, ("", *columns),
                   [("a year", *map(_pct, annual.values())), ("worst fall", *map(_pct, fall.values())),
                    ("Sharpe", *(shown(value, ".2f") for value in sharpe.values())),
                    *((f"{row['start']} .. {row['end']}", *map(_pct, row["returns"].values())) for row in falls)],
                   [None if said else f"How much of the market it held could not be measured, so there is nothing to compare with {name}.",
                    f"{start} .. {end}, {len(moves):,} shared days: beta {shown(numbers['beta'], '.2f')}, correlation "
                    f"{shown(numbers['correlation'], '.2f')}.",
                    f"The dates are the deepest falls of {name}, from its high to its low within these days." if falls else None,
                    f"{beside}: every day the script's average net exposure at the close, without costs and interest. Bonds, gold and cash "
                    "funds count in full there, so this is the same money, not the same risk." if beside else None],
                   # Better in neither: a calm script that makes a little less is no fault.
                   [said if worse else None], said and f"I{said[1:]}.")


def _falls(curve: np.ndarray, count: int = 5) -> list[tuple[int, int]]:
    """The deepest falls of a curve, 5% or more, in time order: the bar of the high and of the low. One runs until the next new high."""
    tops = np.flatnonzero(curve >= np.maximum.accumulate(curve))
    spans = [(top, top + int(np.argmin(curve[top:end]))) for top, end in zip(tops, np.r_[tops[1:], len(curve)])]
    deep = sorted((curve[low] / curve[top] - 1, top, low) for top, low in spans if curve[low] <= 0.95 * curve[top])
    return sorted((int(top), low) for _, top, low in deep[:count])


def _timing(facts, frame) -> dict[str, Any]:
    """The same holdings some days later. Never earlier: a holding moved back would sit on the very prices it was chosen by."""
    title, how = "The same holdings, later", ("Each day's closing holdings meet the prices of a later day: same sizes, same mix, same length. Reckoned "
                                              "from close to close without costs; nothing is run again.")
    refuse = lambda why: _answer("timing", title, how, None, notes=[why])
    held = facts.get("held")
    if held is None:
        return refuse("Not for an account in another currency (Currency)." if facts.get("currency") else "Only for a script on daily bars.")
    if frame is None or not held["units"].to_numpy().any():
        return refuse("The holdings or the prices of this run are not known.")
    units, days = held["units"], held["units"].index
    raw = frame["C"][frame.index.get_level_values("symbol").isin(units.columns)].astype(float).unstack()
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    raw = raw.groupby(level=0).last().reindex(index=days, columns=units.columns)
    close = raw.ffill()
    listed = (close.notna() & raw.bfill().notna()).to_numpy()
    value = (units * close).fillna(0.0).to_numpy()
    # The account as the engine counted it, or no answer: a position still open at the end has no trade yet, for one.
    gap = np.abs(np.where(value > 0, value, 0).sum(1) - held["long"]) + np.abs(np.where(value < 0, -value, 0).sum(1) - held["short"])
    wrong = np.flatnonzero(~(gap <= 0.001 * np.fmax(np.abs(held["money"]), 1.0)))
    stop = int(wrong[0]) if len(wrong) else len(days) - 1
    cut, start = stop < len(days) - 1, int(np.argmax(np.abs(value).sum(1) > 0)) + _LATEST
    if stop - start < _LEAST:
        return refuse(f"The holdings are known on {max(0, stop - start + _LATEST):,} days in a row; it takes {_LATEST + _LEAST}.")
    known, close = listed[1:] & listed[:-1], close.to_numpy()
    moves = np.divide(np.diff(close, axis=0), close[:-1], out=np.zeros_like(known, dtype=float), where=known)
    at, symbol = np.nonzero(value[:stop])
    weight = np.divide(value[at, symbol], held["money"][at], out=np.zeros(len(at)), where=held["money"][at] > 0)
    periods = calendar_periods_per_year(days)

    def later(k):
        """The yearly return, added up, and the Sharpe of the holdings of ``k`` days before; None when too many had no price."""
        inside = (at + k >= start) & (at + k < stop)
        day, which, part = at[inside] + k, symbol[inside], weight[inside]
        if np.abs(part[~known[day, which]]).sum() > 0.02 * np.abs(part).sum():
            return None
        made = np.bincount(day - start, part * moves[day, which], minlength=stop - start)
        return made, float(made.mean() * periods * 100), float(made.mean() / made.std() * math.sqrt(periods)) if made.std() else 0.0

    own = later(0)
    real = facts["returns"].to_numpy()[start + 1:stop + 1]
    with np.errstate(invalid="ignore"):  # NaN when one of them never moves
        follows = own is not None and np.corrcoef(own[0], real)[0, 1] >= 0.8
    if not follows:
        return refuse("The daily returns reckoned from the closing holdings do not follow the run's own (correlation below 0.8). Trades opened and "
                      "closed within one day do that, for one.")
    rows = {k: later(k) for k in range(_LATEST + 1)}
    far = [row[1] for k, row in rows.items() if k > 21 and row is not None]
    numbers = {"start": days[start + 1].date().isoformat(), "end": days[stop].date().isoformat(), "days": stop - start,
               "run_annual": float(real.mean() * periods * 100),
               "later": [{"days": k, "annual": rows[k][1], "sharpe": rows[k][2]} for k in (0, *_LATER) if rows[k] is not None],
               "far_annual": [float(q) for q in np.percentile(far, (5, 50, 95))] if far else None}
    return _answer(
        "timing", title, how, numbers, ("", "a year, added up", "Sharpe"),
        [("as held" if not row["days"] else f"{row['days']} day{'s' * (row['days'] > 1)} later", _pct(row["annual"]), shown(row["sharpe"], ".2f"))
         for row in numbers["later"]],
        [f"Prices of {numbers['start']} .. {numbers['end']} in every line. The run itself made {_pct(numbers['run_annual'])} a year there, "
         "added up too, after costs and at its own fills.",
         f"It stops at {numbers['end']}: from there on the closed trades do not explain what was held, as with a position that is never sold." if cut else None,
         f"22 to {_LATEST} days later: {_pct(numbers['far_annual'][1])} a year in the middle, {_pct(numbers['far_annual'][0])} to "
         f"{_pct(numbers['far_annual'][2])} for nine in ten." if far else None,
         f"{_LATEST + 1 - sum(row is not None for row in rows.values())} of the {_LATEST} later days are left out: more than 2% of what was held had no price by then."
         if None in rows.values() else None])


def _other_days(index, first, columns=()) -> list[dict[str, Any]]:
    """The script with ``EndOfMonth`` and ``EndOfWeek`` in its rules moved to other days: every rule that names the word moves together."""
    from photontest.rts_import import _DATA_CONTROLS, _PATH_FIELDS

    # Names and files are no formulas; money paid in or out is no rule.
    others = {"library": set(), "data": _DATA_CONTROLS, "strategy": _DATA_CONTROLS | _PATH_FIELDS | {"feeslist", "using", "notes", "symbols", "weights"}}
    others["template"] = others["strategy"]
    entries = [entry for entry in index.entries if entry.key and entry.section in others and entry.key not in others[entry.section]
               and not (entry.section in {"strategy", "template"} and entry.key.startswith("cash"))]
    if _CALENDAR_NAMES & {str(name).casefold() for name in (*columns, *(name for entry in index.entries for name in (entry.key, entry.name)))}:
        return []  # an item, a Node or a strategy of the script or a column of its data has one of these names
    jobs = []
    for word, others in _CALENDAR.items():
        named = [entry for entry in entries if word in map(str.casefold, _WORD.findall(index.value_text(entry)))]
        for label, other in others if named else ():
            lines = list(index.lines)
            for entry in named:
                for i in range(entry.start, entry.end + 1):
                    lines[i] = _WORD.sub(lambda found: other if found[0].casefold() == word else found[0], lines[i])
            jobs.append({**first, "fills": False, "variant_id": label, "execution_text": "\n".join(lines) + "\n"})
    return jobs


def _day(base, rows) -> dict[str, Any]:
    lines = [{"day": label, "error": row["error"]} if row["status"] != "completed" else {"day": label, **{
        key: row["facts"]["book"][key] for key in ("trades", "annual_return_pct", "max_drawdown_pct", "sharpe")}}
        for label, row in (("as written", base), *((row["variant_id"], row) for row in rows))]
    own, others = lines[0]["annual_return_pct"], [line["annual_return_pct"] or 0.0 for line in lines[1:] if "error" not in line]
    middle = float(np.median(others)) if others else 0.0
    said = f"on other days it makes {_a_year(middle)} in the middle, as written {_a_year(own, first=False)}"
    return _answer(
        "day", "Another day of the month or week", "The run again with EndOfMonth or EndOfWeek in its rules moved to another day, entries and exits alike.",
        {"days": lines}, ("", "trades", "a year", "worst fall", "Sharpe"),
        [(line["day"], line["error"][:60], "", "", "") if "error" in line else
         (line["day"], f"{line['trades']:,}", _pct(line["annual_return_pct"]), _pct(line["max_drawdown_pct"]), shown(line["sharpe"], ".2f"))
         for line in lines],
        ["Rules that name the day in another way stay as written. A weekday that is a holiday skips its week."],
        [said if middle < own / 2 or middle <= 0 < own else None], f"O{said[1:]}.")


def _bench_yearly(close: pd.Series | None, facts) -> float | None:
    """The benchmark's yearly return in percent between the days a run's own yearly return covers."""
    if close is None or not len(facts["days"]):
        return None
    start, end = facts["base"], facts["days"].index[-1]
    first, last = close.asof(start), close.asof(end)
    return None if not first > 0 or not last > 0 else _yearly(np.array([last / first - 1]), (end - start).days / 365.25)


def _costs(steps, costless, funding, turnover) -> dict[str, Any]:
    """``steps``: (label, row) of each finished cost step, the script's own first."""
    lines = [{"step": label, "costs_paid": row["facts"]["costs_paid"], **{key: row["facts"]["book"][key] for key in (
        "net_profit", "annual_return_pct", "max_drawdown_pct")}} if row["status"] == "completed" else
        {"step": label, "error": row["error"]} for label, row in steps]
    done = [line for line in lines if "error" not in line]
    first, profit = done[0], [line for line in done[1:] if line["net_profit"] <= 0]
    middle, own = next((line for line in lines[2:3] if "error" not in line), done[-1]), first["annual_return_pct"]
    where = lambda line: f"at {line['step']}" if costless else f"at {line['step'].rstrip('x')} times the costs"
    at = where(middle)
    flat = [line["step"] for line, last in zip(done[1:], done) if line["costs_paid"] <= last["costs_paid"]]
    return _answer(
        "costs", "Higher costs",
        "The run again with Commission, Slippage, OpenSlip, CloseSlip, LimitSlip and StopSlip (and any cost option) "
        + ("replaced by a cost per side." if costless else "multiplied."), {"steps": lines},
        ("", "costs paid", "net profit", "a year", "worst fall"),
        [(line["step"], line["error"][:60], "", "", "") if "error" in line else
         (line["step"], shown(line["costs_paid"]), shown(line["net_profit"]), _pct(line["annual_return_pct"]),
          _pct(line["max_drawdown_pct"])) for line in lines],
        [_FIXED_COSTS, "Position sizes follow the smaller account, so costs do not rise by exactly the factor.",
         f"It buys and sells {shown(turnover, ',.1f')} times the average account a year." if math.isfinite(turnover) else None,
         "0 paid at 1x (rounded away)." if not costless and round(first["costs_paid"]) == 0 else None,
         "Commission in this script includes funding, so that part rose too." if funding else None],
        [f"it has no execution costs; {at} it makes {_a_year(middle['annual_return_pct'])}" if costless else None,
         "the run loses money as written" if first["net_profit"] <= 0 else f"no profit is left {where(profit[0])}" if profit else None,
         f"the costs paid did not rise at {', '.join(flat)}, so this shows nothing" if flat else None],
        f"A{at[1:]} it makes {_a_year(middle['annual_return_pct'])} instead of {_a_year(own, first=False)}.")


def _fixed_sizes(config) -> set[str]:
    """The strategies whose orders stay the same whatever the account: shares, contracts or money given as a number, or a part of an
    ``Allocation`` in dollars."""
    from photontest.rts_import import _bounded_allocation

    written = {str(k).casefold(): str(v.get("expression", "") if isinstance(v, Mapping) else v) for part in (
        config.get("library"), config.get("data_definitions")) for k, v in (part or {}).items()}
    authored = {s["name"]: {k.casefold(): v for k, v in s["fields"].items()} for s in config["realtest_source"]["strategies"]}

    def reads_account(text, seen=()):
        words = {word.casefold() for word in re.findall(r"[A-Za-z_][\w.]*", text)}
        return bool(words & {"s.alloc", "rtstartequity"}) or any(
            reads_account(written[word], (*seen, word)) for word in words & written.keys() - set(seen))

    fixed = set()
    for strategy in config["strategies"]:
        dollars = _bounded_allocation(str(authored.get(strategy["name"], {}).get("allocation") or "0"), config.get("parameters") or {})
        if not strategy.get("realtest_compounded") and (dollars and dollars[2] or strategy.get("qty_type") in {"shares", "money"}
                                                        and not reads_account(str(strategy.get("quantity_expr") or ""))):
            fixed.add(strategy["name"])
    return fixed


def _account_size(value: float, sign: str) -> str:
    """An account size to two digits: $1.2 million."""
    value = float(f"{value:.2g}")
    return f"{sign}{value / 1e9:g} billion" if value >= 1e9 else f"{sign}{value / 1e6:g} million" if value >= 1e6 else f"{sign}{value:,.0f}"


def _money(facts, frame, config) -> dict[str, Any]:
    """From which account size on the script's own orders are a noticeable part of what their symbols trade."""
    from photontest.data import yahoo_symbols
    from photontest.research.capacity import of_usual_day

    title, fills = "How much money fits?", facts["fills"]
    sign = f"{facts['currency']['account']} " if facts.get("currency") else "$"
    _dollars = lambda value: _account_size(value, sign)
    weekend = np.zeros(0) if frame is None else frame.index.get_level_values("date").day_of_week >= 5
    if weekend.any() and yahoo_symbols(config.get("data_source")):  # Yahoo gives the volume of crypto in dollars, not in coins
        crypto = frame.index.get_level_values("symbol").isin(frame.index[weekend].get_level_values("symbol").unique())
        frame = frame.assign(V=frame["V"].astype(float).where(~crypto, frame["V"] / frame["C"]))
    size, ended = float(config.get("initial_capital") or 100000.0), facts["book"]["final_equity"]
    daily = 24 * 60 if weekend.any() else 390
    how = (f"Everything the script buys, or sells, of one symbol in one day, beside what that symbol usually trades in a day (the middle one "
           f"of the 20 days before). {_PART:.0%} is what the market trades in about {daily * _PART:.0f} minutes.")
    parts = None if frame is None else of_usual_day(fills, frame)
    if parts is None or not parts.notna().any():
        return _answer("money", title, how, None, notes=[
            "The prices have no volume, so this cannot be told." if parts is None else "No order has a usual day to compare with."])
    fixed = _fixed_sizes(config)
    stays = fills["strategy"].isin(fixed)
    grown = {s["name"] for s in config["strategies"] if s.get("realtest_compounded")}  # sized from the account of the day, not of the start
    account = fills["account"].where(fills["strategy"].isin(grown), size)
    orders = pd.DataFrame({**fills[["day", "symbol", "side"]], "stays": parts.where(stays, 0.0), "grows": (parts / account).where(~stays, 0.0)})
    orders = orders[parts.notna()].groupby(["day", "symbol", "side"], as_index=False).sum().sort_values("day", kind="stable")
    with np.errstate(divide="ignore", invalid="ignore"):
        orders["at"] = np.where(orders["stays"] > _PART, 0.0, np.where(orders["grows"] > 0, (_PART - orders["stays"]) / orders["grows"], np.inf))
    twentieth = lambda sizes: float(np.quantile(sizes, 0.05, method="inverted_cdf"))
    recent = orders[orders["day"] >= min(orders["day"].iloc[-1] - pd.DateOffset(years=_YEARS), orders["day"].iloc[-min(100, len(orders))])]
    at, whole = twentieth(recent["at"]), twentieth(orders["at"])
    by_symbol = recent.groupby("symbol")["at"]
    first = by_symbol.agg(lambda sizes: float(np.quantile(sizes, 0.5, method="inverted_cdf")))  # its middle order: one thin day is no answer
    first = first[by_symbol.size() >= _ENOUGH].sort_values(kind="stable").head(5)
    lead = first.iloc[0] if len(first) and np.isfinite(first.iloc[0]) else np.inf
    rows, share = [], lambda value: f"{shown(value * 100, '.2g' if value < 0.1 else ',.0f')}%" if np.isfinite(value) else "all of it"
    for times in (1, 3, 10, 30, 100, 300, 1000):
        part = recent["stays"] + recent["grows"] * size * times
        rows.append((size * times, float((part > _PART).mean()), float((part > 5 * _PART).mean()),
                     float(np.quantile(part, 0.95, method="inverted_cdf"))))
        if stays.all() or times >= 30 and size * times >= at:
            break
    count, since = len(recent), recent["day"].iloc[0].date()
    which = "one order in twenty is" if count >= 20 else f"the largest of its {count} orders is"
    more, stuck = f"more than {_PART:.0%} of its symbol's usual day", "at any account: their size is fixed, or their symbol hardly trades."
    together = (f"{which.capitalize()} {more} " + (stuck if at == 0 else "at no account size." if at == np.inf else f"from an account of {_dollars(at)} on."))
    if stays.all():
        answer = f"Every order has a fixed size, so a larger account does not make it larger: {share(rows[0][1])} of them are {more}."
    elif len(first) and lead < np.inf:
        name = first.index[0]
        answer = (f"{f'From {_dollars(lead)} on,' if lead else 'At any account'} half of the {name} orders are more than {_PART:.0%} of what {name} "
                  "usually trades in a day" + (". " if lead else ": their size is fixed, or it hardly trades. "))
        answer = answer.strip() if recent["symbol"].nunique() == 1 else answer + (
            f"One in twenty of all the script's orders is that large from {_dollars(at)} on." if 0 < at < np.inf else
            "All orders of the script together never get there." if at else "The same holds for all orders of the script together.")
    else:
        answer = together
    others = [f"{symbol} from {_dollars(value)}" for symbol, value in first.iloc[1:].items() if 0 < value < np.inf]
    reached, large = max(size, ended or 0.0) if grown else size, min(lead, at)
    finite = lambda value: float(value) if np.isfinite(value) else None
    return _answer(
        "money", title, how, {"part": _PART, "account": finite(at), "account_whole_run": finite(whole), "orders": count, "since": str(since),
                              "first": {str(symbol): finite(value) for symbol, value in first.items()}, "fixed": sorted(fixed),
                              "by_account": [dict(zip(("account", "above_1_pct", "above_5_pct", "one_in_twenty"), map(finite, row))) for row in rows]},
        ("account", f"orders above {_PART:.0%}", f"above {5 * _PART:.0%}", "one in twenty is above"),
        [(f"{sign}{row[0]:,.0f}", *map(share, row[1:])) for row in rows],
        [answer, f"Next: {', '.join(others)}." if others else None,
         f"This covers its {count:,} orders since {since}." + (f" Over the whole run ({len(orders):,} orders) one in twenty is that large from {_dollars(whole)} on." if
                                                               len(orders) > count and 0 < whole < np.inf else ""),
         f"The orders of {', '.join(sorted(fixed))} have a fixed size and do not grow with the account." if fixed and not stays.all() else None,
         "At the open or the close only a part of the day's volume trades: there the same order weighs more.",
         f"{int(parts.isna().sum()):,} fills without 10 days of volume before them are left out." if parts.isna().any() else None],
        [f"{shown(rows[0][1] * 100)}% of its orders are {more}, and their size is fixed" if stays.all() and rows[0][1] > 0.05 else
         None if stays.all() else "its orders are large at any account: their size is fixed, or their symbol hardly trades" if large == 0 else
         f"its orders get large from an account of {_dollars(large)} on, and this one reached {_dollars(reached)}" if large < reached else None],
        "Its orders have a fixed size that is small for their market." if stays.all() else "Its orders stay small at any account size."
        if large == np.inf else f"Its orders stay small up to an account of {_dollars(large)}.")


def _named(moved, source) -> str:
    """The moved numbers as a trader finds them: "Score, line 40: 21, 63", one part per item."""
    written = {word.casefold(): word for word in reversed(re.findall(r"[A-Za-z_]\w*", source))}
    lines: dict[str, list[str]] = {}
    for row in moved:
        section, key, *_ = row["_at"]
        owner = row["name"].split("::")[-1].split(".")[0] if section in {"strategy", "template"} else ""
        where = " ".join(written.get(word, word) for word in (owner, key) if word)
        lines.setdefault(f"{where}, line {row['line']}", []).append(f"{row['value']:g}")
    return " · ".join(f"{where}: {', '.join(values)}" for where, values in lines.items())


def _settings(base, rows, moved, possible, more, whole, bench, source) -> dict[str, Any]:
    title = "Sensitivity to these settings"
    if not moved:
        return _answer("settings", title, "No length or limit to move in Data, entry or exit formulas.", None,
                       notes=["Name the numbers to move yourself."], line="It has no length or limit to move.")
    done = [row["facts"]["book"] for row in rows if row["status"] == "completed"]
    failed = [row["error"] for row in rows if row["status"] != "completed"]
    own = base["facts"]["book"]
    keys = ("annual_return_pct", "max_drawdown_pct", "sharpe")
    # A setting that never trades loses nothing, and its fall of 0% is none: it is counted on its own.
    traded = [book for book in done if book["trades"] or book["net_profit"]]
    never = len(done) - len(traded)
    spread = {key: sorted(book[key] for book in books if book[key] is not None) for key, books in zip(keys, (done, traded, traded))}
    rank = 1 + sum(value >= own[keys[0]] for value in spread[keys[0]]) if own[keys[0]] is not None else None
    ranked = len(spread[keys[0]]) + 1  # one that never trades has no yearly return
    losing = sum(book["net_profit"] <= 0 for book in traded)
    name, close = bench
    beside = [row["facts"]["book"][keys[0]] - market for row in (base, *rows) if row["status"] == "completed"
              and (market := _bench_yearly(close, row["facts"])) is not None and row["facts"]["book"][keys[0]] is not None]
    gaps = sorted(beside[1:])  # the script itself first, each over its own dates
    numbers = {"moved": [{"name": row["name"], "value": row["value"]} for row in moved], "possible": possible,
               "run": len(rows), "failed": len(failed),
               "tried": [list(row["numbers"].values()) for row in rows], "rank": rank, "losing": losing, "never_traded": never,
               "below_benchmark": sum(gap < 0 for gap in gaps) if gaps else None,
               "own": {key: own[key] for key in keys},
               **{key: [v[0], float(np.median(v)), v[-1]] if v else None for key, v in spread.items()}}
    table = [(label, *map(show, (own[key], *numbers[key][::-1 if key == keys[1] else 1])))
             for key, label, show in zip(keys, ("a year", "worst fall", "Sharpe"), (_pct, _pct, lambda value: shown(value, ".2f"))) if numbers[key]]
    if gaps:
        table.append((f"a year minus {name}", *(shown(gap, "+.2f") for gap in (beside[0], gaps[0], float(np.median(gaps)), gaps[-1]))))
    ran = len(done)
    middle, this = ([numbers[key] and numbers[key][1] for key in keys[::2]], [own[key] for key in keys[::2]])
    leads = bool(rank) and rank / ranked <= 0.05
    said = None if None in (*middle, *this) else f"the middle one of {ran} nearby settings makes {_a_year(*middle)}, this one {_a_year(*this, first=False)}"
    return _answer(
        "settings", title, f"{len(rows)} of {possible:,} nearby settings, drawn before any result was seen: each number within 20%, "
        "whole numbers by at least 1. Each line is sorted by itself.", numbers, ("", "this script", "worst nearby", "middle", "best nearby"), table,
        [f"Moved: {_named(moved, source)}." + (f" {more} more lengths and limits stay as written." if more else ""),
         f"The list an Ensemble runs and its axes stay as written: {', '.join(sorted(whole))}." if whole else None,
         f"{ran} finished, {len(failed)} failed; {losing} lose money" + (f", {never} never trade." if never else ".")
         + (f" {numbers['below_benchmark']} of {len(gaps)} stay below {name}." if gaps else ""),
         f"By yearly return this script is number {rank} of {ranked}." if rank and ranked > 1 else None,
         f"First failure: {failed[0][:160]}" if failed else None],
        # 1 neighbour in 10 that never trades, of those that trade 1 in 10 that loses, the script's own setting among the best 5%, or a
        # middle one that makes less than half of it.
        [f"all {len(rows)} nearby settings failed" if rows and not ran else None,
         f"{never} of {ran} nearby settings never trade" if ran and never >= 0.1 * ran else None,
         f"{losing} of {len(traded)} nearby settings lose money" if traded and losing >= 0.1 * len(traded) else None,
         f"this is {'the best' if rank == 1 else f'number {rank}'} of {ranked} nearby settings: {_a_year(*this)}, the middle one "
         f"{_a_year(*middle, first=False)}" if leads else None,
         said if said and not leads and 0 < this[0] and middle[0] < this[0] / 2 else None], said and f"T{said[1:]}.")


def _past(base, rows, moved, script, run, source) -> dict[str, Any]:
    """The script with its numbers chosen anew each January, by the years before, among itself and the nearby settings that ran.
    ``run`` runs a text as the script was run."""
    from photontest.research.rts_walk_forward import MAX_SEGMENTS, _best_until, named_numbers, switched_source
    from photontest.research.script_robustness import worst_fall

    title = "Its numbers, chosen by the past"
    how = (f"One run that holds what it holds from year to year. Its numbers change each January to those of the nearby settings, or its own, with the "
           f"best Sharpe until then; older years weigh less. The first choice comes after {_LEARNS} years.")
    refuse = lambda why, *more: _answer("past", title, how, None, notes=[why, *more])
    facts = base["facts"]
    days, own = facts["entered"].index, {row["name"]: row["value"] for row in moved}
    first = pd.Timestamp(year=(days[0] + pd.DateOffset(years=_LEARNS)).year + 1, month=1, day=1)
    if days[-1] < first + pd.DateOffset(years=_FOLLOWS):
        return refuse(f"It takes about {_LEARNS + _FOLLOWS + 1} years of trades.")
    settings = [(own, facts), *((row["numbers"], row["facts"]) for row in rows if row["status"] == "completed")]
    returns = pd.DataFrame({i: each["returns"].reindex(days, fill_value=0.0) for i, (_, each) in enumerate(settings)})
    years = pd.date_range(first, days[-1], freq="YS")[1 - MAX_SEGMENTS:]
    chosen = [settings[_best_until(returns[days < year], days[days < year][-1], 4.0)[0]][0] for year in years]
    try:
        text, names = named_numbers(**script, rows=moved)
        parts = [(when, {names[name]: value for name, value in values.items()}) for when, values in zip((days[0], *years), (own, *chosen))]
        made = run(switched_source(script["script"], parts, source_text=text))
    except (KeyError, ValueError) as exc:
        made = {"status": "failed", "error": str(exc)}
    if made["status"] != "completed":
        return refuse("Its numbers cannot change during a run.", made["error"][:200])
    since = days[days >= years[0]]
    start, periods = days[days < years[0]][-1], calendar_periods_per_year(days)

    def of(facts):
        """The yearly return, the worst fall and the Sharpe from the first choice on, in a run that began before it."""
        values = facts["returns"].reindex(days, fill_value=0.0)
        curve = np.cumprod(1 + values) if facts["compounded"] else 1 + np.cumsum(values)
        values = values[since].to_numpy()
        return {"annual": _yearly(values, (since[-1] - start).days / 365.25, facts["compounded"]),
                "worst_fall": 100 * worst_fall(curve[start:].to_numpy(), facts["fall_of_start"]), "sharpe": _sharpe(values, periods)}

    past, written = of(made["facts"]), of(facts)
    changes = [f"{year.year} to {', '.join(f'{value:g}' for value in new.values())}" for year, new, last in zip(years, chosen, (own, *chosen)) if new != last]
    said = (f"chosen anew each year by the years before, its numbers make {_a_year(past['annual'], past['sharpe'])} since {years[0].year}, "
            f"as written {_a_year(written['annual'], written['sharpe'], first=False)}")
    return _answer(
        "past", title, how, {"since": years[0].date().isoformat(), "chosen": past, "as_written": written,
                             "years": [{"year": year.year, "numbers": list(values.values())} for year, values in zip(years, chosen)]},
        (f"since {years[0].year}", "a year", "worst fall", "Sharpe"),
        [(label, _pct(row["annual"]), _pct(row["worst_fall"]), shown(row["sharpe"], ".2f"))
         for label, row in (("chosen by the past", past), ("as written", written))],
        [f"As written: {_named(moved, source)}.", f"Changed in {'; '.join(changes)}." if changes else "It kept them in every year."],
        # Less than half of what the script made as written in the same years, or nothing.
        [said if past["annual"] <= 0 or past["annual"] < written["annual"] / 2 else None], f"C{said[1:]}.")


def _memory(frame, index, years: float) -> str:
    """What the run with switched numbers holds more than a plain one, said from 1,000 symbols on: every Data item once per year."""
    if frame is None or frame.index.get_level_values("symbol").nunique() <= 1000:
        return ""
    items = sum(entry.section == "data" and entry.key is not None for entry in index.entries)
    return f" The one with its numbers chosen anew needs up to {max(1, len(frame) * 8 * items * years / 1e9):,.0f} GB of memory more than the first run."


def robust(script, *, data=None, file_bindings=None, engine_options=None, source_text=None, benchmark: str | None = None,
           vary: Sequence[str] = (), copies: int = 50, workers: int = 2, trial_log=None,
           on_answer: Callable[[dict], None] | None = None, say: Callable[[str], None] | None = None,
           cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Questions about the run ``run_rts(script, ...)`` makes, as plain data.

    ``conclusion`` holds one line per question: "fine", "look closer" or "no answer", and the number that says why. ``answers`` holds
    one dict per question (``QUESTIONS``; ``past`` with numbers to move, ``day`` for a script that names EndOfMonth or EndOfWeek) and
    ``timing``, a table without a line: title, how it was made, ``numbers``, a printable table, notes, ``line`` and ``look_closer`` (the
    reasons or None). ``vary`` names the numbers to move
    (as ``list_numbers`` or Parameters name them) in place of the lengths and limits it finds; ``copies`` caps the nearby
    settings, which count as tries of the script (``trial_log`` as in ``run_rts``). ``benchmark`` is a symbol of the script's
    data. ``on_answer`` gets each answer when it is ready, ``say`` the line about the time left; Ctrl+C, or ``cancelled`` that turns
    true, keeps what is done."""
    from photontest.research.cost_ladder import script_has_costs
    from photontest.research.tries import tries_words
    from photontest.realtest_execution import prepare
    from photontest.rts_import import _parse_rt_parameter_values
    from photontest.rts_check import script_default_data
    from photontest.rts_variants import (_numbers, _shared_sweep_data, _snapshot, book_family, ensemble_axes, execute_plan, log_jobs, prepare_sweep,
                                         run_variant, variant_source)

    if isinstance(copies, bool) or not isinstance(copies, int) or not 1 <= copies <= 1000:
        raise ValueError("copies must be a whole number from 1 to 1000")
    inputs = {"data": data, "engine_options": engine_options, "file_bindings": file_bindings}
    path, parsed, index, files = _snapshot(script, source_text, file_bindings)
    if parsed.offsets is not None:
        raise ValueError("robust does not read a script with an Offsets: section yet")
    first = {"variant_id": "base", "numbers": {}, "path": str(path), "costs": {}, "fills": True, **inputs,
             "execution_text": files[str(path)] if len(files) == 1 else parsed.effective_source}
    config, _, _ = prepare(path, parsed, index, data=script_default_data(parsed, data), bindings=file_bindings,
                           engine_options=engine_options, read_bars=False)
    # A Parameters list or loop has several numbers but one value in use, and a nearby copy moves that one. The list of an
    # Ensemble is in use as a whole.
    whole = ensemble_axes(parsed)
    written = {entry.key: index.value_text(entry) for entry in index.entries if entry.section == "parameters" and entry.key
               and entry.key not in whole}
    lists = {key: _parse_rt_parameter_values(value, expand=False)[1] for key, value in written.items()
             if re.search(r"[,{]|\b(from|def)\b", value, re.I)}
    text = variant_source(path, params=lists, source_text=source_text) if lists else source_text
    _, _, index, _ = _snapshot(path, text, file_bindings)
    moved, more = _pick(index, _numbers(index, path), list(vary), whole)
    choices = {row["name"]: _choices(row["value"]) for row in moved}
    possible = math.prod(map(len, choices.values())) - 1
    plan = {"jobs": []} if not possible else prepare_sweep(path, list(choices), source_text=text, mode="random", values=choices,
                                                           n=min(copies, possible) + 1, workers=workers, **inputs)
    own = {row["name"]: row["value"] for row in moved}
    nearby = [{**job, "costs": {}} for job in plan["jobs"] if job["numbers"] != own][:copies]
    frame = _shared_sweep_data([first, *nearby])
    close_frame = frame if frame is not None else _shared_sweep_data([first, first])
    say = say or (lambda line: None)
    reworded = {**first, "fills": False, "book": book_family(path, source_text, data, file_bindings)}  # another text of the same script
    steps, others = len(_COST_STEPS), _other_days(index, reworded, () if close_frame is None else close_frame.columns)
    more_runs = len(nearby) + steps + len(others) + bool(nearby)
    say(f"Runs the script once, then {more_runs} more runs: {len(nearby)} nearby settings, {steps} cost steps"
        + (f", {len(others)} other days" if others else "") + (" and one with its numbers chosen anew each year." if nearby else "."))
    started = time.perf_counter()
    base = run_variant(first, _loaded_data=close_frame)
    if base["status"] != "completed":
        raise ValueError(f"The script does not run: {base['error']}")
    facts, took = base["facts"], time.perf_counter() - started
    if facts["book"]["max_drawdown_pct"] is None:
        raise ValueError("This run's account fell to zero or below, so it has no yearly return and no worst fall to ask about")
    if not facts["days"].abs().sum():
        raise ValueError("This run made no trades, or gained and lost nothing after the first trade day, so there is nothing to ask about")
    say(f"The first run took {took:.1f} s; the {more_runs} more runs take about {more_runs * took / workers + 4 * (workers > 1):.0f} s with "
        f"{workers} worker{'s' * (workers > 1)}." + (_memory(close_frame, index, facts["years"]) if nearby else "") + " Cancelling keeps the answers so far.")
    costless = not script_has_costs(config, engine_options)
    stress = ([(f"{bp} bp a side", {"slip_bp": bp}) for bp in _SLIP_STEPS] if costless else
              [(f"{k}x", {"times": k}) for k in _COST_STEPS])
    jobs = [{**first, "fills": False, "variant_id": label, "costs": costs} for label, costs in stress] + others + nearby
    answers, ran, stopped = {}, [], False

    def ready(answer):
        answers[answer["id"]] = answer
        if on_answer:
            on_answer(answer)

    def cost_answer():
        return _costs([("as written" if costless else "1x", base), *((row["variant_id"], row) for row in ran[:steps])], costless,
                      config.get("commission_charges_funding"), facts["turnover"])

    def on_result(row):
        ran.append(row)
        if len(ran) == steps:
            ready(cost_answer())
        if others and len(ran) == steps + len(others):
            ready(_day(base, ran[steps:]))

    name, close = _benchmark(benchmark, {s.name.casefold() for s in parsed.strategies if s.is_benchmark}, facts, close_frame)
    try:
        ready(_best_trades(facts))
        ready(_resamples(facts))
        ready(_market(facts, name, close))
        if not (cancelled and cancelled()):
            ready(_timing(facts, close_frame))
        ready(_money(facts, close_frame, config))
        execute_plan({"kind": "rows", "workers": workers, "jobs": jobs, "frame": frame}, on_result=on_result, cancelled=cancelled)
        stopped = len(ran) < len(jobs)
        if nearby and not stopped:
            ready(_settings(base, ran[steps + len(others):], moved, possible, more, whole, (name, close), parsed.effective_source))
            ready(_past(base, ran[steps + len(others):], moved, {"script": path, "source_text": text, "file_bindings": file_bindings},
                        lambda text: run_variant({**reworded, "execution_text": text}, _loaded_data=close_frame), parsed.effective_source))
    except KeyboardInterrupt:
        stopped = True
    moved_days, tried = ran[steps:steps + len(others)], ran[steps + len(others):]
    # The script itself, the nearby settings and the other days are tries somebody could pick from; a cost step is not.
    counts = log_jobs([first, *nearby[:len(tried)], *others[:len(moved_days)]], [base, *tried, *moved_days], trial_log)
    if stopped and "costs" not in answers and len(ran) > 0:
        ready(cost_answer())
    if stopped and moved_days and "day" not in answers:
        ready(_day(base, moved_days))
    if "settings" not in answers and (tried or not stopped):
        ready(_settings(base, tried, moved, possible, more, whole, (name, close), parsed.effective_source))
    used, (tries, about) = base["data_used"], tries_words(counts, "tries of this script, with these questions")
    return {"script": str(path), "data": used["source"], "data_used": used, "holdout_note": base.get("holdout_note"), "core": base["core_path"],
            "period": {key: str(facts["returns"].index[at])[:10] for key, at in (("start", 0), ("end", -1))}, "book": facts["book"],
            "tries": tries, "tries_note": about, "stopped": stopped, "conclusion": conclusion(answers.values()),
            "answers": [answers[key] for key in _ORDER if key in answers]}


def answer_lines(answer: Mapping[str, Any]) -> list[str]:
    heads, rows = answer["table"]
    lines = ["", answer["title"], f"  {answer['how']}"]
    if rows:
        widths = [max(len(str(row[i])) for row in [heads, *rows]) for i in range(len(heads))]
        lines += [("  " + "  ".join([row[0].ljust(widths[0]), *(cell.rjust(width) for cell, width in zip(row[1:], widths[1:]))])).rstrip()
                  for row in [heads, *rows]]
    closer = [f"  look closer: {answer['look_closer']}"] if answer["look_closer"] else []
    return [*lines, *(f"  {note}" for note in answer["notes"]), *closer]


def conclusion_lines(rows: Sequence[Mapping[str, str]]) -> list[str]:
    wide = [max(len(row[key]) for row in rows) for key in ("answer", "question")]
    return ["", "Does it hold up?", MEANS, *(f"{row['answer'].ljust(wide[0])}  {row['question'].ljust(wide[1])}  {row['line']}" for row in rows)]


def book_text(result: Mapping[str, Any]) -> str:
    book, period = result["book"], result["period"]
    return (f"{period['start']} .. {period['end']}: {_pct(book['annual_return_pct'])} a year, worst fall "
            f"{_pct(book['max_drawdown_pct'])}, {book['trades']:,} trades"
            + (f" (percentages {book['percentages']})" if "percentages" in book else "")
            + (f". The history through {simulated['until']} is simulated" if (simulated := result["data_used"].get("simulated")) else ""))


def write_page(result: Mapping[str, Any], output: str | Path, name: str, heading: str, facts: Sequence[str | None]) -> Path:
    """Write the printed answers of a research report (this one's, or the signal report's) as one page."""
    from photontest.quickstart.report import _CSS, _LIGHT_CSS, _table
    from photontest.research.cli_options import with_options

    note = lambda text, style="muted small": f"<p class='{style}'>{html.escape(with_options(text))}</p>"
    lines = {row["id"]: row for row in result.get("conclusion", ())}

    def part(a):
        inside = (f"<div class='card'>{note(a['how'])}" + (_table(a["table"][0], a["table"][1]) if a["table"][1] else "")
                  + "".join(map(note, a["notes"])) + (note(f"look closer: {a['look_closer']}", "neg") if a["look_closer"] else "") + "</div>")
        if not lines:
            return f"<h2>{html.escape(a['title'])}</h2>{inside}"
        if (row := lines.get(a["id"])) is None:
            return f"<details><summary>{html.escape(a['title'])}</summary>{inside}</details>"
        tone = "neg" if a["look_closer"] else "muted"
        return (f"<details><summary><b class='{tone}'>{row['answer']}</b> {html.escape(row['question'])} {html.escape(with_options(row['line']))}"
                f"</summary><h3>{html.escape(a['title'])}</h3>{inside}</details>")

    parts = [f"<h2>Does it hold up?</h2>{note(MEANS)}"] * bool(lines) + [part(a) for a in result["answers"]]
    title = html.escape(f"{Path(result['script']).stem}: {heading}")
    path = Path(output).expanduser() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{_CSS}{_LIGHT_CSS}</style></head>
<body><main><h1>{title}</h1>{''.join(note(text) for text in facts if text)}
{''.join(parts)}<footer>{note(f"Script {result['script']} · data {result['data']}")}</footer></main></body></html>
""", encoding="utf-8")
    return path


def script_arguments(command: str, description: str, page: str) -> argparse.ArgumentParser:
    """The arguments the research commands of one script share."""
    from photontest.cli import _DATA_HELP

    parser = argparse.ArgumentParser(prog=f"photontest {command}", description=description)
    parser.add_argument("script", help="path to an .rts script")
    parser.add_argument("--data", help=_DATA_HELP)
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                        help="bind an RTS source path to a local file; may be repeated")
    parser.add_argument("--core", choices=["python", "rust", "rust_only"], help="backtest core, as for photontest -test")
    parser.add_argument("--output", metavar="DIR", help=f"also write the page {page} there")
    parser.add_argument("--json", action="store_true", help="print the answers as JSON")
    return parser


def main(argv: Sequence[str]) -> int:
    from photontest.cli import _parse_bindings, _print_refusal
    from photontest.research.cli_options import with_options

    parser = script_arguments("robust", "Ask questions about one result: nearby settings, numbers chosen by the past, higher costs, the best trades, a later day, "
                              "the order of the days, the market, how much money fits.", "robust.html")
    parser.add_argument("--benchmark", metavar="SYMBOL", help="a symbol of the script's data (default: the script's own Benchmark, else SPY)")
    parser.add_argument("--vary", action="append", default=[], metavar="NAME",
                        help="move this number or Parameter instead of the lengths and limits found; may be repeated")
    parser.add_argument("--copies", type=int, default=50, help="nearby settings to run at most (default: 50)")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2, help="runs at the same time (default: 2)")
    parser.add_argument("--tables", action="store_true", help="also print the table and the notes behind each line")
    parser.add_argument("--no-trial-log", dest="trial_log", action="store_false", default=None, help="do not count these runs as tries")
    parsed = parser.parse_args(list(argv))
    show = (lambda line: None) if parsed.json else (lambda line: print(with_options(line), flush=True))

    try:
        result = robust(parsed.script, data=parsed.data, file_bindings=_parse_bindings(parsed.bind) or None, benchmark=parsed.benchmark,
                        engine_options={"core": parsed.core} if parsed.core else None, vary=parsed.vary, copies=parsed.copies,
                        workers=parsed.workers, trial_log=parsed.trial_log, say=show)
        page = write_page(result, parsed.output, "robust.html", "questions about one result", [
            book_text(result), result["holdout_note"], result["tries"], result["tries_note"],
            "Stopped early: some answers are missing or partial." if result["stopped"] else None]) if parsed.output else None
    except Exception as exc:
        return _print_refusal(exc, parsed.json)
    if parsed.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    show("\n".join(conclusion_lines(result["conclusion"])))
    for answer in result["answers"] if parsed.tables else ():
        show("\n".join(answer_lines(answer)))
        if moved := (answer["numbers"] or {}).get("moved"):
            show(f"  Names for --vary: {', '.join(row['name'] for row in moved)}")
    if not parsed.tables:
        show("The numbers behind each line: --tables, or --output DIR for a page.")
    stopped = "stopped: the answers above are what was ready" if result["stopped"] else None
    for line in ("", book_text(result), result["holdout_note"], result["tries"], result["tries_note"], stopped, f"page: {page}" if page else None):
        if line is not None:
            show(line)
    return 0
