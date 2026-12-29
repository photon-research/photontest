"""``photontest signal SCRIPT`` and ``pt.signal``: what happened after this formula.

The formula's values come from the run's own preparation, stopped before any trade. The outcome starts at the next price the
script could trade and is measured in whole bars. Averages are taken per bar date first, so a day counts once."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.research.robust import _answer, answer_lines, script_arguments, shown, write_page

MIN_DATES = 20
MIN_STRETCHES = 5
PATH = (-5, -3, -1, 1, 2, 3, 5, 10, 15, 20)
MARGIN = 5  # bars: a price also moves on the days before an event and after it
_METHOD = "Error: one standard error; days whose outcomes overlap are counted once."


def _t975(df: float) -> float:
    """The 97.5% point of Student's t from its series in 1 / df (Abramowitz and Stegun 26.7.5): 0.03% low at 4, closer above."""
    z = 1.959963984540054
    terms = (z, (z**3 + z) / 4, (5 * z**5 + 16 * z**3 + 3 * z) / 96, (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384,
             (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160)
    return sum(term / df**power for power, term in enumerate(terms))


def long_run_error(per_date: np.ndarray, overlap: int, at: np.ndarray | None = None) -> tuple[float | None, float]:
    """(standard error of the mean of ``per_date``, number of separate stretches); NaN is a date without a value.

    Outcomes of ``overlap`` bars share their moves, so nearby dates are no separate evidence. The long-run variance uses
    Bartlett weights over 4 overlaps, and the error is widened so that 2 errors keep their usual meaning (about 5%) when the
    window is long for the sample (Kiefer and Vogelsang's fixed-b critical value) or when the dates (``at``: the event dates)
    lie in few stretches: G stretches of ``overlap`` bars, weighted by their dates, are read with a t distribution. None below
    20 dates or 5 stretches. ``tests/test_signal_report.py`` holds it to pure noise."""
    from photontest.learn.report import _long_run

    finite = np.isfinite(per_date)
    dates = np.flatnonzero(finite if at is None else finite & at)
    if not len(dates):
        return None, 0.0
    run = np.r_[0, np.cumsum(np.diff(dates) > overlap)]  # a gap longer than the overlap starts a new stretch
    first = dates[np.searchsorted(run, run)]
    sizes = np.unique(np.c_[run, (dates - first) // overlap], axis=0, return_counts=True)[1].astype(float)
    stretches = float(sizes.sum() ** 2 / (sizes @ sizes))
    if len(dates) < MIN_DATES or stretches < MIN_STRETCHES:
        return None, stretches
    span = per_date[np.flatnonzero(finite)[0]:np.flatnonzero(finite)[-1] + 1]
    held = np.isfinite(span)
    centred = np.where(held, span - span[held].mean(), 0.0)
    window = min(4 * overlap, len(span) - 1)
    b = window / len(span)
    critical = max(1.96 + 2.9694 * b + 0.4160 * b ** 2 - 0.5324 * b ** 3, _t975(stretches - 1))
    return _long_run(centred, window) / held.sum() * critical / 1.96, stretches


def _formula(index, config, item: str | None) -> dict[str, Any]:
    """What to look at: ``name``, ``expression`` to evaluate, ``text`` as written, ``condition`` (EntrySetup, or an item that
    compares; a SetupScore is always a number), and the ``timing`` and ``side`` of the strategy that trades it."""
    strategies = [s for s in config["strategies"] if not s.get("is_tracker")]
    fields = (("SetupScore", "setup_score"), ("EntrySetup", "entry_setup"))
    found = [(f"{s['name']}.{label}", s[key], s) for label, key in fields for s in strategies if str(s.get(key) or "").strip()]
    if item is not None:
        named = {e.key: index.value_text(e) for e in index.entries if e.section in {"data", "library"} and e.key is not None}
        if item.casefold() in named:
            return {"name": item, "expression": item, "text": named[item.casefold()], "condition": _compares(item, config),
                    "timing": "next_open", "side": None}
        choice = [row for row in found if row[0].casefold() == item.casefold()]
        if not choice:
            raise ValueError(f"The script has no item {item!r}. Items: " + ", ".join([*named, *(row[0] for row in found)]))
        found = choice
    if not found:
        raise ValueError("The script has no SetupScore and no EntrySetup. Pick a Data or Library item")
    name, expression, strategy = found[0]
    orders = [label for label, key in (("EntryLimit", "entry_limit"), ("EntryStop", "entry_stop")) if strategy.get(key)]
    timing = str(strategy.get("entry_time") or "next_open")
    if orders or timing not in _TIMINGS:
        raise ValueError(f"{strategy['name']} enters with {' and '.join(orders) or 'EntryTime ' + timing}, and the price it gets depends on "
                         "the bar: this report cannot tell it. Pick a Data or Library item to measure from the next open")
    written = {e.name.casefold(): index.value_text(e) for e in reversed(index.entries)
               if e.key == name.rsplit(".", 1)[1].casefold() and e.section in {"strategy", "template"}}
    text = written.get(strategy["name"].casefold()) or next(iter(written.values()), expression)
    return {"name": name, "expression": str(expression), "text": text, "condition": name.endswith(".EntrySetup"), "timing": timing,
            "side": str(strategy.get("side") or "long").casefold()}


#: How a strategy's entry is timed: bars from the signal to the entry, the price, and its words.
_TIMINGS = {"next_open": (1, "O", "the next bar's open"), "this_close": (0, "C", "the close of the signal bar"),
            "next_close": (1, "C", "the next bar's close")}


def _definitions(config) -> dict[str, str]:
    return {str(name).casefold(): str(value.get("expression", "") if isinstance(value, Mapping) else value) for part in (
        config.get("library"), config.get("data_definitions")) for name, value in (part or {}).items()}


def _compares(item: str, config) -> bool:
    """Whether a Data or Library item is a yes or no: its formula ends in a comparison, AND, OR or NOT, not its values."""
    from photontest.expr_ast import BinOp, Compare, UnaryOp, Variable
    from photontest.expr_parser import parse_expression

    items, seen, node = _definitions(config), set(), Variable(item)
    while isinstance(node, Variable) and node.name.casefold() in items and node.name.casefold() not in seen:
        seen.add(node.name.casefold())
        node = parse_expression(items[node.name.casefold()])
    return (isinstance(node, Compare) or isinstance(node, BinOp) and node.op in {"&", "|", "^"} or isinstance(node, UnaryOp)
            and node.op == "~" or isinstance(node, Variable) and node.name.casefold().startswith("endof"))


def _prepared(config, frame, expression, engine_options, events=()) -> dict[str, Any]:
    """The formula's values, prices and membership, from the preparation every run of this script makes, and whether a bar has one
    of ``events`` (columns of ``_dated_events``)."""
    from photontest.engine.run import _run_backtest_scheduled
    from photontest.learn.prepass import _key
    from photontest.realtest_execution import _photon_options, _strategy_from_dict

    options = _photon_options(config, {"initial_capital": 100000.0}, engine_options)
    learn, alias = list(options.get("learn") or []), "TheFormula"
    while alias.casefold() in {str(spec["alias"]).casefold() for spec in learn} | set(_definitions(config)):
        alias += "_"
    strategies = [_strategy_from_dict(s, parameters=config.get("parameters") or {}) for s in config["strategies"]]
    try:
        made = _run_backtest_scheduled(strategies, frame, 100000.0, {**options, "learn": [
            *learn, {"alias": alias, "target": "FwdRet(1)", "features": [expression, *events]}]}, learn_only="signal")
    except ValueError as exc:
        raise ValueError(str(exc).replace(f"Learn '{alias}' feature 1", "The formula").replace(
            "a Learn feature", "a signal")) from exc
    x, *values = (np.broadcast_to(made["features"][_key(len(learn), i)], np.shape(made["C"])) for i in range(1 + len(events)))
    dated = np.any([np.nan_to_num(value) != 0 for value in values], axis=0) if values else None
    return {**made, "x": np.array(x, dtype=float), "dated": dated, "options": options}


def _refuse_peeking(made, config, frame, expression, engine_options) -> None:
    """Evaluate the formula again on data cut at 40%, at 70% and two bars before the end: a value that changes has read later
    bars."""
    from photontest.engine.run import _cut_source

    size = len(made["dates"])
    for row in sorted({size * 2 // 5, size * 7 // 10, max(size - 3, 0)}):
        early = _prepared(config, _cut_source(frame, made["dates"][row]), expression, engine_options)
        columns = [list(made["symbols"]).index(symbol) for symbol in early["symbols"]]
        differs = ~np.isclose(made["x"][:row + 1][:, columns], early["x"], rtol=1e-6, atol=1e-9, equal_nan=True).all(axis=1)
        if differs.any():
            raise ValueError(f"The formula reads later bars: its value on {pd.Timestamp(made['dates'][int(differs.argmax())]).date()} "
                             f"changes when the bars after {pd.Timestamp(made['dates'][row]).date()} are taken away")


def _reads(config, expression) -> set[str]:
    """The names a formula reads, through every item it names, in lower case."""
    from photontest.learn.prepass import _names, _parsed, feature_closure

    asts = _parsed(config.get("library") or {}, config.get("data_definitions") or {}, {"__formula": expression})
    return {name for key in feature_closure(["__formula"], asts) for name in _names(asts[key])}


_EVENT = re.compile(r"_rt_event_(m?)(\d+)_[01]")


def _dated_events(config, frame, expression) -> list[str]:
    """The columns of the ``Event(type)`` a formula reads: dates somebody else set, each on the first bar that could know it."""
    bound = ((config.get("engine_options") or {}).get("realtest_data_bindings") or {}).get("events") or ()
    return sorted({item["column"] for item in bound if not item["latest"]} & set(frame.columns) & _reads(config, expression))


def _near(dated: np.ndarray, first: int, last: int) -> np.ndarray:
    """Whether a symbol has a dated event in the bars ``first`` to ``last`` from each bar, or in the ``MARGIN`` bars on either side."""
    seen, at = np.vstack([np.zeros(dated.shape[1], dtype=int), dated.cumsum(axis=0)]), np.arange(len(dated))
    return seen[np.minimum(at + last + MARGIN + 1, len(dated))] > seen[np.maximum(at + first - MARGIN, 0)]


def _unverified(config, frame, expression) -> list[str]:
    """What the formula reads besides prices and volume, through every item it names, whose release time nobody has checked: extra
    columns of the data, a DataValueFile, events without a Time on each of them, and Python columns."""
    from photontest.columns import script_column_aliases

    options, read = config.get("engine_options") or {}, _reads(config, expression)
    outside = {str(column).casefold(): str(column) for column in frame.columns if column not in {"O", "H", "L", "C", "V", "is_in_universe"}}
    outside.update({alias.casefold(): f"the Python column {alias}" for alias in script_column_aliases(options.get("feature_providers"))})
    outside.update({name.casefold(): name for name, item in (config.get("data_definitions") or {}).items()
                    if isinstance(item, Mapping) and item.get("value_file")})
    event = {name: _EVENT.fullmatch(name) for name in outside}
    return sorted(f"Event({'-' if event[name][1] else ''}{event[name][2]})" if event.get(name) else outside[name] for name in read & outside.keys()
                  if not (event.get(name) and frame.attrs.get("events_timed")))


def _settlements(C, dates, symbols, metadata) -> tuple[list[tuple[int, int, int, float]], list[tuple[int, int]]]:
    """Symbols whose bars end before the data do: known delistings as (symbol, last bar, settlement bar, cash a share), by the
    engine's rule (``engine.rust.spec``: ``delist_price``, else the last close), and the others as (symbol, last bar)."""
    from photontest.engine.rust.spec import _delist_price

    days, settled, unknown = pd.DatetimeIndex(dates).tz_localize(None).normalize(), [], []
    for j, symbol in enumerate(symbols):
        rows = np.flatnonzero(np.isfinite(C[:, j]))
        if not len(rows) or rows[-1] == len(C) - 1:
            continue
        last, facts = int(rows[-1]), (metadata or {}).get(str(symbol)) or {}
        price, delisted = _delist_price(facts), facts.get("delist_date", facts.get("DelistDate"))
        day = None if delisted in (None, "") else pd.Timestamp(delisted).tz_localize(None).normalize()
        if day is not None and price is not None and days[last] <= day <= days[-1]:
            settled.append((j, last, max(last, int(days.searchsorted(day))), price))
        elif day is not None and price is None and day == days[last]:
            settled.append((j, last, int(days.searchsorted(day, side="right")), float(C[last, j])))
        else:
            unknown.append((j, last))
    return settled, unknown


def _outcomes(prices, usable, wait, bars, settled=(), unknown=()) -> tuple[np.ndarray, dict[str, int]]:
    """(return of each signal cell over ``bars`` bars from an entry ``wait`` bars later, counts). A missing price stays missing;
    a delisting pays only a position still held at its settlement."""
    size = len(prices)
    y, paid = np.full(prices.shape, np.nan), np.zeros(prices.shape, dtype=bool)
    complete = max(size - wait - bars, 0)
    if complete:
        entry, leave = prices[wait:wait + complete], prices[wait + bars:]
        with np.errstate(invalid="ignore", divide="ignore"):
            y[:complete] = np.where((entry > 0) & (leave > 0), leave / entry - 1, np.nan)
        for j, last, row, price in settled:
            held = np.arange(max(row - wait - bars, 0), min(last - wait + 1, complete))
            held = held[np.isnan(y[held, j]) & (prices[held + wait, j] > 0)]
            y[held, j], paid[held, j] = price / prices[held + wait, j] - 1, True
    y = np.where(usable, y, np.nan)
    missing = usable & np.isnan(y)
    ended = np.zeros(prices.shape, dtype=bool)
    for j, last in unknown:
        ended[max(last - wait - bars + 1, 0):last + 1, j] = True
    return y, {"labels": int(np.isfinite(y).sum()), "missing": int(missing[:complete].sum()), "pending": int(missing[complete:].sum()),
               "settled": int((paid & usable).sum()), "unknown_ending": int((missing & ended)[:complete].sum())}


def _groups(x: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, int]:
    """(group of each cell, -1 for none; number of groups), ranked among the values known on the bar, ties sharing a rank:
    tenths from 50 symbols, fifths from 20, thirds from 9, below that the lowest and the highest one."""
    import bottleneck as bn

    count = usable.sum(axis=1)
    typical = np.median(count[count > 1]) if (count > 1).any() else 0
    groups = 10 if typical >= 50 else 5 if typical >= 20 else 3 if typical >= 9 else 2
    rank = bn.nanrankdata(np.where(usable, x, np.nan), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if groups == 2:
            cells = np.where(rank == 1, 0, np.where(rank == count[:, None], 1, -1))
        else:
            cells = np.floor((rank - 0.5) / count[:, None] * groups)
    return np.where(usable & (count[:, None] > 1), np.nan_to_num(cells, nan=-1), -1).astype(int), groups


def _replaced(group: np.ndarray, bars: int) -> float | None:
    """The share of a group that has left it ``bars`` bars later."""
    now, later = group[:-bars], group[bars:]
    both = now.any(axis=1) & later.any(axis=1)
    return float((now & ~later)[both].sum() / now[both].sum()) if both.any() else None


def _date_mean(y: np.ndarray, cells: np.ndarray) -> np.ndarray:
    cells = cells & np.isfinite(y)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cells, y, 0.0).sum(axis=1) / np.where(cells.any(axis=1), cells.sum(axis=1), np.nan)


def _mean(values: np.ndarray) -> float | None:
    return float(np.nanmean(values)) if np.isfinite(values).any() else None


def _measured(per_date, overlap, at=None) -> dict[str, Any]:
    error, stretches = long_run_error(per_date, overlap, at)
    value = _mean(per_date)
    dates = np.isfinite(per_date) if at is None else np.isfinite(per_date) & at
    return {"value": value, "error": error, "errors_from_zero": value / error if error else None, "dates": int(dates.sum()),
            "stretches": int(stretches)}


def _by_year(per_date, dates) -> dict[int, dict[str, Any]]:
    years = pd.DatetimeIndex(dates).year
    return {int(year): {"value": _mean(per_date[years == year]), "dates": int(np.isfinite(per_date[years == year]).sum())}
            for year in np.unique(years[np.isfinite(per_date)])}


def _own_other_days(y: np.ndarray, event: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One symbol: event days against its other days, as a series whose mean is the difference and whose spread is its error."""
    held = usable & np.isfinite(y)
    on, off = held & event, held & ~event
    out = np.full(len(y), np.nan)
    if on.any() and off.any():
        share = on.sum() / held.sum()
        out[on] = y[on].mean() - y[off].mean() + (y[on] - y[on].mean()) / share
        out[off] = y[on].mean() - y[off].mean() - (y[off] - y[off].mean()) / (1 - share)
    return out, on


def _bars(h: int) -> str:
    return f"{h} bar" if h == 1 else f"{h} bars"


def _pct(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{shown(value * 100, f'.{digits}f')}%"


def _plain(value: float | None, pattern: str = ".1f") -> str:
    return shown(value, pattern)


def _common_notes(measured) -> list[str]:
    short = [_bars(h) for h, m in measured.items() if m["error"] is None]
    return ["Separate stretches of dates: " + ", ".join(f"{m['stretches']:,} at {_bars(h)}" for h, m in measured.items()) + ".",
            f"No error at {', '.join(short)}: it needs {MIN_DATES} dates in at least {MIN_STRETCHES} separate stretches."
            if short else _METHOD]


def _year_answer(yearly, measured, what) -> tuple[dict[str, Any], str | None]:
    bars = list(yearly)
    years = sorted({year for rows in yearly.values() for year in rows})
    long = yearly[bars[-1]]
    sums = {year: row["value"] * row["dates"] for year, row in long.items()}
    total = sum(sums.values())
    top = max(sums, key=lambda year: sums[year] * np.sign(total)) if sums else None
    away = measured[bars[-1]]["errors_from_zero"]  # a total near zero has no share to speak of
    closer = (f"{top} alone makes more than half of it at {_bars(bars[-1])}" if len(sums) > 2 and total
              and sums[top] / total > 0.5 and (away is None or abs(away) > 1) else None)
    return _answer("years", "Year by year", f"{what}, by the year of the signal.", {str(h): yearly[h] for h in bars},
                   ("year", "dates", *map(_bars, bars)),
                   [(str(year), f"{long.get(year, {}).get('dates', 0):,}", *(_pct(yearly[h].get(year, {}).get("value")) for h in bars))
                    for year in years], closer=[closer])


def _ranked(x, usable, outcomes, dates, twice) -> list[dict[str, Any]]:
    from photontest.learn.fit import _rank_ic

    cells, groups = _groups(x, usable)
    names = {2: ["lowest", "highest"], 3: ["lowest", "middle", "highest"]}.get(groups) or ["lowest", *(str(g + 1) for g in range(1, groups - 1)), "highest"]
    top, bottom = cells == groups - 1, cells == 0
    size = {3: "thirds", 5: "fifths", 10: "tenths"}.get(groups, "the lowest and the highest symbol")
    means = {h: [_mean(_date_mean(y, cells == g)) for g in range(groups)] for h, (y, _) in outcomes.items()}
    spread = {h: _date_mean(y, top) - _date_mean(y, bottom) for h, (y, _) in outcomes.items()}
    money = {h: _measured(spread[h], outcomes[h][1]) for h in outcomes}
    rank = {h: _measured(_rank_ic(x, y, usable & np.isfinite(y)), k) for h, (y, k) in outcomes.items()}
    replaced = {h: [_replaced(group, h) for group in (top, bottom)] for h in outcomes}
    # Rebalanced every h bars: the share of each group that left is sold, and as much is bought.
    left = {h: None if None in (twice, *replaced[h], money[h]["value"]) else money[h]["value"] - 2 * sum(replaced[h]) * twice
            for h in outcomes}
    heads = ("", *map(_bars, outcomes))
    row = lambda label, make: (label, *(make(h) for h in outcomes))
    apart = [h for h in outcomes if rank[h]["value"] is not None and money[h]["value"] is not None and (
        rank[h]["value"] * money[h]["value"] < 0 or None not in (rank[h]["error"], money[h]["error"]) and (
            abs(rank[h]["errors_from_zero"]) > 2) != (abs(money[h]["errors_from_zero"]) > 2))]
    dear = [h for h in outcomes if left[h] is not None and left[h] <= 0]
    few = [h for h in outcomes if money[h]["error"] is None]
    numbers = {"groups": names, "bars": {str(h): {"average": means[h], "top_minus_bottom": money[h], "rank_correlation": rank[h],
                                                  "highest_replaced": replaced[h][0], "lowest_replaced": replaced[h][1], "after_twice_the_cost": left[h]} for h in outcomes}}
    years = {h: _by_year(spread[h], dates) for h in outcomes}
    return [_answer("groups", "Average return after the signal", f"Symbols ranked on each bar by the formula, among the values known then, in {size}.",
                    numbers, heads, [
                        *((name, *(_pct(means[h][g]) for h in outcomes)) for g, name in enumerate(names)),
                        row("highest minus lowest", lambda h: _pct(money[h]["value"])), row("  error", lambda h: _pct(money[h]["error"])),
                        row("  errors from zero", lambda h: _plain(money[h]["errors_from_zero"])),
                        row("rank correlation", lambda h: _plain(rank[h]["value"], ".3f")),
                        row("  error", lambda h: _plain(rank[h]["error"], ".3f")),
                        row("  errors from zero", lambda h: _plain(rank[h]["errors_from_zero"])),
                        row("highest / lowest group replaced", lambda h: " / ".join(_pct(share, 0) for share in replaced[h])),
                        *([row("highest minus lowest after 2x costs", lambda h: _pct(left[h]))] if twice is not None else [])],
                    [*_common_notes(money),
                     "No rank correlation below 5 symbols." if all(rank[h]["value"] is None for h in outcomes) else None],
                    [f"money and rank correlation disagree at {', '.join(map(_bars, apart))}" if apart else None,
                     f"it earns less than twice the cost at {', '.join(map(_bars, dear))}" if dear else None,
                     f"few separate dates at {', '.join(map(_bars, few))}" if few else None]),
            _year_answer(years, money, "Highest minus lowest")]


def _event(x, usable, outcomes, dates, C, ends, side, twice, wait, dated=None) -> list[dict[str, Any]]:
    event = usable & (x != 0)
    alone = usable.any(axis=0).sum() == 1
    # Events come in seasons: a symbol with an event of its own close by is no ordinary one. Only dates that somebody else set may
    # say so. Leaving out the symbols that meet a price rule soon would leave out the ones whose price is about to move that way.
    clean = dated is not None and not (event & ~dated).any()
    ordinary = lambda first, last: usable & ~event & ~_near(dated, first, last) if clean else usable & ~event
    if alone:
        column = int(usable.any(axis=0).argmax())
        against = "its own other days" + (" without an event nearby" if clean else "")
        compare = lambda y, *held: _own_other_days(y[:, column], event[:, column], (event | ordinary(*held))[:, column])
    else:
        against = "other symbols on the day without an event nearby" if clean else "the other symbols on the same bars"
        compare = lambda y, *held: (_date_mean(y, event) - _date_mean(y, ordinary(*held)), None)
    after = {h: _mean(_date_mean(y, event)) for h, (y, _) in outcomes.items()}
    series = {h: compare(y, 0, wait + h) for h, (y, _) in outcomes.items()}
    money = {h: _measured(series[h][0], outcomes[h][1], series[h][1]) for h in outcomes}
    priced = twice is not None and side in {"long", "short"}
    left = {h: (money[h]["value"] * (1 if side == "long" else -1) - 2 * twice) if priced and money[h]["value"] is not None else None
            for h in outcomes}
    path, path_dates = {}, {}
    for step in sorted({*PATH, *([0] if clean else [])}):
        if step > 0:
            moved = _outcomes(C, usable, 0, step, *ends)[0]
        else:  # what it had already gained by the signal's close; by the close before a dated event, and on its day
            moved, late = np.full(C.shape, np.nan), int(clean and step < 0)
            first = max(-step, 1) + late
            with np.errstate(invalid="ignore", divide="ignore"):
                moved[first:] = C[first - late:len(C) - late] / C[:-first] - 1
        differs, at = compare(moved, min(step, 0), max(step, 0))
        path[step], path_dates[step] = _mean(differs), int((np.isfinite(differs) & (True if at is None else at)).sum())
    dear = [h for h in outcomes if left[h] is not None and left[h] <= 0]
    few = [h for h in outcomes if money[h]["error"] is None or money[h]["stretches"] < MIN_DATES]
    row = lambda label, make: (label, *(make(h) for h in outcomes))
    met = event.any(axis=1) & ordinary(0, wait + min(outcomes)).any(axis=1)
    numbers = {"events": int(event.sum()), "event_dates": int(event.any(axis=1).sum()), "against": against,
               "compared_dates": None if alone else int(met.sum()),
               "bars": {str(h): {"after": after[h], "difference": money[h], "after_twice_the_cost": left[h]} for h in outcomes},
               "path": {str(step): value for step, value in path.items()},
               **({"path_dates": {str(step): count for step, count in path_dates.items()}} if clean else {})}
    named = lambda step: f"{'before' if step < 0 else 'after'} {abs(step)}" if step else "day 0"
    return [_answer("events", "Event return comparison", f"Bars on which the condition is true, averaged by date first, against {against}.",
                    numbers, ("", *map(_bars, outcomes)), [
                        row("after the event", lambda h: _pct(after[h])), row(f"minus {against}", lambda h: _pct(money[h]["value"])),
                        row("  error", lambda h: _pct(money[h]["error"])),
                        row("  errors from zero", lambda h: _plain(money[h]["errors_from_zero"])),
                        *([row("  days compared", lambda h: f"{money[h]['dates']:,}")] if clean else []),
                        *([row(f"as a {side} trade against them, after 2x costs", lambda h: _pct(left[h]))] if priced else [])],
                    [f"{numbers['events']:,} events on {numbers['event_dates']:,} dates"
                     + ("." if alone or clean else f"; {met.sum():,} of them have another symbol to compare with."),
                     f"Nearby: in the bars of a column, the wait for the entry included, or the {MARGIN} on either side. A day without such a "
                     "symbol is left out."
                     if clean else "The condition is also true on bars without an Event, so symbols with an event of their own stay in the "
                     "comparison. Name the Event itself to leave them out." if dated is not None else None, *_common_notes(money),
                     "The error is on the strict side when events come at regular intervals, such as month ends." if alone else None],
                    [f"few separate dates at {', '.join(map(_bars, few))}" if few else None,
                     f"it earns less than twice the cost at {', '.join(map(_bars, dear))}" if dear else None]),
            _answer("path", "Around the event", f"Close to close, minus {against}. " + (
                "Before: up to the close before the event. Day 0: the first bar that could know it." if clean else
                "Before: up to the event's close."), numbers["path"], (*([""] if clean else []), *map(named, path)),
                    [(*(["difference"] if clean else []), *map(_pct, path.values())),
                     *([("days compared", *(f"{count:,}" for count in path_dates.values()))] if clean else [])]),
            *([] if alone else [_year_answer({h: _by_year(series[h][0], dates) for h in outcomes}, money,
                                             f"After the event minus {against}")])]


def _fill_costs(job, frame, config) -> tuple[float | None, float | None, str]:
    """(cost of one fill as a share of the money traded, the same with every cost doubled, words), from two Tests of the script.
    None for the second when one rate cannot stand for the script's costs: they differ too much from fill to fill."""
    from photontest.metrics.trade_metrics import money_traded, trade_facts
    from photontest.research.cost_ladder import script_has_costs
    from photontest.rts_variants import run_variant

    if not script_has_costs(config, job["engine_options"]):
        return 0.0, None, None
    rates = []
    for times in (1.0, 2.0):
        run = run_variant({**job, "variant_id": "test", "costs": {"times": times} if times > 1 else {}}, _loaded_data=frame)
        if run["status"] != "completed" or not run["facts"]["traded"]:
            return None, None, "The script's Test does not run or trades nothing, so there is no line after costs."
        rates.append(run["facts"]["costs_paid"] / run["facts"]["traded"])
        if times == 1:
            fills = [sum(trade_facts(t)[key] for key in ("commission", "slippage_cost")) / money_traded(t, abs(t["shares"]) * (t["entry_price"] + t["exit_price"])
                     * t.get("point_value", 1.0)) for t in run["trades"] if t.get("shares")]
    low, high = np.percentile(fills, (10, 90)) if fills else (0.0, np.inf)
    if not 0 < high <= 4 * low or not rates[1] > 0:
        return rates[0], None, (f"The script's cost of a fill runs from {low * 1e4:.1f} to {high * 1e4:.1f} bp (or is not charged on every fill): one "
                                "rate cannot stand for it, so there is no line after costs.")
    return rates[0], rates[1], f"Cost of one fill in the script's Test: {rates[0] * 1e4:.1f} bp; with every cost doubled {rates[1] * 1e4:.1f} bp."


def signal(script, item: str | None = None, bars: Sequence[int] = (1, 5, 20), *, data=None, file_bindings=None, engine_options=None,
           source_text=None) -> dict[str, Any]:
    """What happened after a script's formula, as plain data.

    ``item`` is a Data or Library item, or ``Strategy.SetupScore`` / ``Strategy.EntrySetup``; without it the first SetupScore is
    read, else the first EntrySetup. A number gives rank groups, a condition an event comparison (``answers``, as
    ``pt.robust`` gives them). ``bars`` are the outcome lengths. Looks at a formula are not counted as tries."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.bar_context import build_period_selected_mask
    from photontest.long_history import simulated_history
    from photontest.realtest_execution import _rts_data_spec, _rts_data_used, _rts_default_data_used, _rts_trial_start, prepare
    from photontest.research.holdout import project_holdout
    from photontest.rts_check import script_default_data
    from photontest.rts_variants import _snapshot

    bars = sorted(dict.fromkeys(bars))
    if not bars or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in bars):
        raise ValueError("bars must be whole numbers from 1, for example 1,5,20")
    path, parsed, index, files = _snapshot(script, source_text, file_bindings)
    if parsed.offsets is not None:
        raise ValueError("signal does not read a script with an Offsets: section yet")
    default = script_default_data(parsed, data)
    aside = project_holdout(_rts_trial_start(index, parsed, path, False, data=default)["keys"], keep=False)
    config, notes, _ = prepare(path, parsed, index, data=default, bindings=file_bindings, engine_options=engine_options,
                               holdout_start=aside["start"])
    formula = _formula(index, config, item)
    wait, column, price = _TIMINGS[formula["timing"]]
    frame = load_data(_rts_data_spec(config, engine_options), holdout_start=aside["start"])
    made = _prepared(config, frame, formula["expression"], engine_options,
                     _dated_events(config, frame, formula["expression"]) if formula["condition"] else ())
    _refuse_peeking(made, config, frame, formula["expression"], engine_options)
    dates, options = pd.DatetimeIndex(made["dates"]), made["options"]
    window = {key: options.get(key) for key in ("analysis_start", "analysis_end", "start_date", "end_date")}
    selected = np.flatnonzero(build_period_selected_mask(dates, **window))
    if not len(selected):
        raise ValueError("The test window holds no bar")
    stop = int(selected[-1]) + 1
    x, dates, C = made["x"][:stop], dates[:stop], np.asarray(made["C"], dtype=float)[:stop]
    usable = np.asarray(made["member"], dtype=bool)[:stop] & np.isfinite(x) & np.isfinite(C) & (np.arange(stop) >= selected[0])[:, None]
    if not usable.any():
        raise ValueError(f"{formula['name']} has no value in the test window")
    ends = _settlements(C, dates, made["symbols"], made["metadata"])
    made_outcomes = {h: _outcomes(np.asarray(made[column], dtype=float)[:stop], usable, wait, h, *ends) for h in bars}
    outcomes, counts = {h: (y, h) for h, (y, _) in made_outcomes.items()}, {h: found for h, (_, found) in made_outcomes.items()}
    cost, twice, words = _fill_costs({"path": str(path), "execution_text": source_text or files[str(path)], "data": data,
                                      "file_bindings": file_bindings, "engine_options": engine_options}, frame, config)
    dated = None if made["dated"] is None else made["dated"][:stop]
    answers = (_event(x, usable, outcomes, dates, C, ends, formula["side"], twice, wait, dated) if formula["condition"] else
               _ranked(x, usable, outcomes, dates, twice))
    if outside := _unverified(config, frame, formula["expression"]):
        said = f"timing not verified: {', '.join(outside)} comes from outside the prices, and is taken as known at the close of its bar"
        answers[0]["look_closer"] = "; ".join(filter(None, (said, answers[0]["look_closer"])))
    long = counts[bars[-1]]
    known = "is_in_universe" in frame.columns
    answers.append(_answer(
        "data", "What was counted", f"Values of {len(made['symbols']):,} symbols from {dates[selected[0]].date()} to {dates[-1].date()}.",
        {"values": int(usable.sum()), "membership": known, "bars": {str(h): counts[h] for h in bars}},
        ("bars ahead", "with an outcome", "missing", "not over yet", "settled at a delisting"),
        [(str(h), *(f"{c[key]:,}" for key in ("labels", "missing", "pending", "settled"))) for h, c in counts.items()],
        [f"{long['unknown_ending']:,} of the missing ones: the symbol's data end without a delisting date." if long["unknown_ending"] else None,
         "Groups use the members the data give for each day." if known else None, (simulated_history(frame) or {}).get("note"), words]))
    sealed = f"The days from {aside['start']} on are set aside and left out." if aside["start"] else None
    return {"script": str(path), "data": str(config["data_source"]),
            "data_used": _rts_data_used(config, frame, _rts_default_data_used(notes, default)), "item": formula["name"], "formula": formula["text"],
            "kind": "condition" if formula["condition"] else "number", "outcome": f"From {price}, held 1 bar or more, in whole bars",
            "cost_per_fill": cost, "cost_per_fill_at_2x": twice, "holdout_note": aside["note"] or sealed, "answers": answers}


def main(argv: Sequence[str]) -> int:
    from photontest.cli import _parse_bindings, _print_refusal
    from photontest.research.cli_options import with_options

    parser = script_arguments("signal", "Show what happened after a script's formula was high or low, or after its condition was true.",
                              "signal.html")
    parser.add_argument("--item", metavar="NAME", help="a Data or Library item, or STRATEGY.SetupScore or STRATEGY.EntrySetup (default: "
                        "the first SetupScore, else the first EntrySetup)")
    parser.add_argument("--bars", default="1,5,20", metavar="N,N", help="bars ahead to measure (default: 1,5,20)")
    parsed = parser.parse_args(list(argv))
    try:
        bars = [int(part) if part.strip().isdigit() else part for part in parsed.bars.split(",")]
        result = signal(parsed.script, parsed.item, bars, data=parsed.data, file_bindings=_parse_bindings(parsed.bind) or None,
                        engine_options={"core": parsed.core} if parsed.core else None)
        facts = [f"{result['item']}: {result['formula']}", f"{result['outcome']}.", result["holdout_note"]]
        page = write_page(result, parsed.output, "signal.html", "what happened after this formula", facts) if parsed.output else None
    except Exception as exc:
        return _print_refusal(exc, parsed.json)
    if parsed.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    for line in [*filter(None, facts), *(line for answer in result["answers"] for line in answer_lines(answer)),
                 *([f"page: {page}"] if page else [])]:
        print(with_options(line))
    return 0
