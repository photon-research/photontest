"""What `photontest -test` shows and writes: the book, each year and strategy, the trades, the equity curve, the report
page and, for a script with Learn items, the forecast report. Also the top table and trials.csv of `-optimize`."""

from __future__ import annotations

from itertools import chain, count
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from photontest.engine.results import dropped_entries_lines
from photontest.metrics.basic_metrics import BasicMetrics
from photontest.metrics.calculator import MetricsCalculator, bar_table, total_return
from photontest.metrics.risk_metrics import RiskMetrics
from photontest.metrics.trade_metrics import closed_trades, currency_profit, in_account_money
from photontest.metrics.intraday_aggregation import _ReportSessionCache
from photontest.result_helpers import fill_count, result_row_kind, trades_frame
from photontest.user_frame import read_frame

_TRADE_COLUMNS = ["strategy", "symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price", "quantity",
                  "pnl", "commission", "funding", "exit_reason", "slippage_cost", "worst_point", "best_point"]


# What a line's percentages are of, said only when that is not the account.
OF_ITS_ALLOCATION = "of its allocation"


def _name(row: Mapping[str, Any]) -> str:
    return str(row.get("strategy_name") or row.get("name") or "")


def _is_portfolio(row: Mapping[str, Any]) -> bool:
    return result_row_kind(row) == "account"


def _book_row(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    portfolio = [row for row in results if _is_portfolio(row)]
    return portfolio[0] if portfolio else results[0] if len(results) == 1 else None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def shown_name(line: Mapping[str, Any]) -> str:
    """What a strategy line of the report is called on screen and on the page."""
    if line["role"] == "leftover_cash":
        return "cash outside strategies"
    return line["result"] + (" (tracker)" if line["role"] == "tracker" else "")


def _calculate(row: Mapping[str, Any], sessions: _ReportSessionCache) -> tuple[MetricsCalculator | None, dict]:
    """A row's calculator and the metrics shown here: net profit, return and drawdown (basic) and Sharpe (risk)."""
    try:
        calculator = MetricsCalculator(dict(row), _session_cache=sessions)
        return calculator, {**BasicMetrics(calculator).calculate(), **RiskMetrics(calculator).calculate()}
    except Exception:  # a row without an equity curve still has its trades
        return None, {}


def _line(row: Mapping[str, Any], role: str, calculated: tuple[MetricsCalculator | None, dict]) -> dict[str, Any]:
    if role == "leftover_cash":  # money, not a strategy: no return, drawdown or Sharpe
        return {"result": _name(row), "role": role, "trades": 0,
                "net_profit": float(row["final_equity"]) - float(row["initial_capital"]), "annual_return_pct": None,
                "max_drawdown_pct": None, "sharpe": None, "final_equity": _finite(row["final_equity"])}
    if row.get("offset_set") is not None:
        # An offset set's real-clock portfolio: the exact union-curve numbers (offset_set.curve_metrics).
        metrics = row["offset_set"]["portfolio"]
        return {"result": _name(row), "role": role, "trades": len(row.get("trades") or []),
                "net_profit": metrics["final_equity"] - float(row["initial_capital"]),
                "annual_return_pct": metrics["cagr"] * 100, "max_drawdown_pct": abs(metrics["max_drawdown"]) * 100,
                "sharpe": metrics["sharpe"], "final_equity": metrics["final_equity"]}
    trades = closed_trades(row)
    calculator, stats = calculated
    # TradeMetrics' rule: records without a single field make an empty trade frame, which counts no trades.
    count = len(trades) if calculator is None or any(trades) else 0
    annual, drawdown = _finite(stats.get("ROR")), _finite(stats.get("MaxDD"))
    return {"result": _name(row), "role": role, "trades": count,
            "net_profit": _finite(stats.get("NetProfit")),
            "annual_return_pct": None if annual is None else annual * 100,
            "max_drawdown_pct": None if drawdown is None else abs(drawdown),
            "sharpe": _finite(stats.get("Sharpe")), "sortino": _finite(stats.get("Sortino")), "final_equity": _finite(row.get("final_equity")),
            **({"percentages": OF_ITS_ALLOCATION} if row.get("percent_base") == "allocation" else {}),
            **({} if row.get("realtest_compounded") is None else {"annual_counts": (
                "from the close of the first trade day" if row["realtest_compounded"] else "added up, not compounded")})}


def book_line(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The whole-book numbers `-test` shows for a run's results, or an empty dict when no row stands for the book."""
    book = _book_row(results)
    if book is None:
        return {}
    calculated = _calculate(book, _ReportSessionCache())
    years = 0.0 if calculated[0] is None else RiskMetrics(calculated[0]).sharpe_years()
    dates = [] if book.get("bar_dates") is None else book["bar_dates"]
    return {**_line(book, "book", calculated), "years": years,
            **{key: _day(dates[at]) if len(dates) else None for key, at in (("first_day", 0), ("last_day", -1))}}


def _calendar(calculator: MetricsCalculator | None) -> dict[str, list[dict[str, Any]]]:
    """``years`` and ``months`` of the book. A book that does not compound adds its returns up, as its annual return."""
    curve = None if calculator is None else calculator.table()
    if curve is None or not isinstance(curve.index, pd.DatetimeIndex):
        return {"years": [], "months": []}

    def total(returns: pd.Series) -> float:
        return total_return(returns, calculator.compounded) * 100

    years, months = curve.groupby(curve.index.year), curve.groupby([curve.index.year, curve.index.month])
    return {"years": [{"year": int(year), "return_pct": _finite(total(part["return"])),
                       "max_drawdown_pct": _finite(abs(part["drawdown_pct"].min()))} for year, part in years],
            "months": [{"year": int(year), "month": int(month), "return_pct": _finite(total(part["return"]))}
                       for (year, month), part in months]}


def _day(value: Any) -> str | None:
    stamp = pd.Timestamp(value) if value is not None else pd.NaT
    return None if pd.isna(stamp) else stamp.date().isoformat()


def learn_result(results: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The run's ``result["learn"]`` block (every row of a run with Learn items carries it), or None."""
    return next((row["learn"] for row in results or () if row.get("learn")), None)


def after_tax_result(results: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The ``after_tax`` block of a run with Settings TaxRates (``metrics.after_tax``), or None."""
    return (_book_row(results or ()) or {}).get("after_tax")


def after_tax_numbers(block: Mapping[str, Any]) -> dict[str, Any]:
    """The block without its daily line."""
    return {key: value for key, value in block.items() if key not in ("dates", "equity", "returns", "added")}


def simulated_days(book: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """For a book tested on simulated history: the last day of it, and the book's numbers on the days after (``real``; None without
    such days). None when the tested days are all real."""
    made = (book or {}).get("simulated_history")
    if not made or _day(book["bar_dates"][0]) > made["until"]:
        return None
    from photontest.research.result_slicing import slice_economic_result

    days = [_day(value) for value in book["bar_dates"]]
    first = sum(day <= made["until"] for day in days)
    real = None
    if first < len(days) - 1:
        cut = slice_economic_result(dict(book), start=first, stop=len(days))
        real = {**_line(cut, "book", _calculate(cut, _ReportSessionCache())), "first_day": days[first]}
    return {"until": made["until"], "real": real}


def build_report(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The period, whole-book metrics, per-strategy metrics, years and months of a Test run, plus ``learn`` for a run
    with Learn and ``after_tax`` for one with TaxRates. A year's drawdown is its deepest point below the highest value so far."""
    results = list(results or [])
    book = _book_row(results)
    sessions = _ReportSessionCache()
    strategies = [_line(row, row.get("report_role") or result_row_kind(row), _calculate(row, sessions))
                  for row in results if not _is_portfolio(row) and row is not book]
    period = None
    if book is not None and book.get("bar_dates") is not None and len(book["bar_dates"]):
        dates = book["bar_dates"]
        period = {"start": _day(dates[0]), "end": _day(dates[-1]),
                  "first_trade": _day(book.get("realtest_first_entry_date"))}
    calculated = (None, {}) if book is None else _calculate(book, sessions)
    report = {"period": period, "book": None if book is None else _line(book, "book", calculated),
              "strategies": strategies, **_calendar(calculated[0])}
    if book is not None and book.get("idle_cash_interest") is not None:  # only a run with IdleCash has it
        report["book"].update(interest=float(book["idle_cash_interest"]), sharpe_above_interest=_finite(book.get("idle_cash_sharpe")))
    if book is not None and book.get("currency"):
        money, made = book["currency"], currency_profit(closed_trades(book))
        report["currency"] = (f"The account counts in {money['account']}. Exchange rates made {made:,.2f} of the closed trades' profit."
                              + (f" Rates: {', '.join(money['sources'])}." if money["sources"] else ""))
    learn = learn_result(results)
    if learn:  # only then, so a run without Learn keeps its exact report
        report["learn"] = learn
    if taxed := after_tax_result(results):
        report["after_tax"] = taxed
    if simulated := simulated_days(book):
        report["simulated"] = simulated
    notes = [*dropped_entries_lines(results), *([book["simulated_history"]["note"]] if simulated else [])]
    if notes:
        report["notes"] = notes
    return report


def _number(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else format(value, pattern)


def held_line(report: Mapping[str, Any], spy: pd.Series | None) -> str | None:
    """SPY bought and held over the days of a Test, for the line under its numbers; None when the data hold no SPY. From the first
    trade day on, as the account's yearly return counts and as PhotonDesk buys its benchmark."""
    from photontest.research.robust import _yearly

    period = report.get("period")
    closes = None if spy is None or not period else spy.loc[period.get("first_trade") or period["start"]:period["end"]].astype(float).dropna()
    if closes is None or len(closes) < 2 or closes.index[-1] == closes.index[0]:
        return None
    years = (closes.index[-1] - closes.index[0]).days / 365.25
    return (f"SPY, bought and held: {_yearly(closes.pct_change().iloc[1:].to_numpy(), years):.2f}% a year, "
            f"max drawdown {abs((closes / closes.cummax() - 1).min()) * 100:.2f}%")


def report_lines(report: Mapping[str, Any], spy: pd.Series | None = None) -> list[str]:
    lines = []
    period, book = report.get("period"), report.get("book")
    of_book = f" {book['percentages']}" if book and "percentages" in book else ""
    if period:
        first = f" (first trade {period['first_trade']})" if period.get("first_trade") else ""
        lines.append(f"period: {period['start']} .. {period['end']}{first}")
    if book:
        lines += [f"trades: {book['trades']:,}", f"net profit: {_number(book['net_profit'], ',.2f')}",
                  *([f"interest on cash: {book['interest']:,.2f} (part of the net profit)"] if "interest" in book else []),
                  f"annual return: {_number(book['annual_return_pct'], '.2f')}%{of_book}"
                  + (f" ({book['annual_counts']})" if "annual_counts" in book else ""),
                  f"max drawdown: {_number(book['max_drawdown_pct'], '.2f')}%{of_book}",
                  f"sharpe: {_number(book['sharpe'], '.3f')}",
                  *([f"sharpe above the interest rate: {_number(book['sharpe_above_interest'], '.3f')}"] if "interest" in book else []),
                  *filter(None, [report.get("currency"), held_line(report, spy)])]
        if real := (report.get("simulated") or {}).get("real"):
            lines.append(f"on real prices alone, from {real['first_day']}: annual return {_number(real['annual_return_pct'], '.2f')}%, "
                         f"max drawdown {_number(real['max_drawdown_pct'], '.2f')}%, sharpe {_number(real['sharpe'], '.3f')}, "
                         f"{real['trades']:,} trades")
        elif report.get("simulated"):
            lines.append("all tested days are simulated history")
    taxed = report.get("after_tax")
    if taxed:
        lines += [f"after tax ({' and '.join(f'{rate:g}%' for rate in dict.fromkeys(taxed['rates']))}"
                  f"{', simulated days included' if report.get('simulated') else ''}): "
                  f"annual return {_number(taxed['annual_return_pct'], '.2f')}%, max drawdown "
                  f"{_number(taxed['max_drawdown_pct'], '.2f')}%, tax paid {taxed['tax_paid']:,.2f}, "
                  f"still due if all were sold {taxed['tax_if_sold']:,.2f}"]
    strategies = report.get("strategies") or []
    if strategies:
        names = [shown_name(row) for row in strategies]
        width = max(len("strategy"), *map(len, names))
        lines += ["", f"{'strategy':<{width}} {'trades':>7} {'net profit':>16} {'annual %':>9} {'max dd %':>9} "
                      f"{'sharpe':>7}"]
        for label, row in zip(names, strategies):
            lines.append(f"{label:<{width}} {row['trades']:>7,} {_number(row['net_profit'], ',.2f'):>16} "
                         f"{_number(row['annual_return_pct'], '.2f'):>9} {_number(row['max_drawdown_pct'], '.2f'):>9} "
                         f"{_number(row['sharpe'], '.3f'):>7}"
                         + (f"  {row['percentages']}" if "percentages" in row else ""))
    if report.get("years"):
        lines += ["", f"{'year':<6} {'return %':>9} {'max dd %':>9}{of_book and f' {of_book}'}"]
        lines += [f"{row['year']:<6} {_number(row['return_pct'], '.2f'):>9} "
                  f"{_number(row['max_drawdown_pct'], '.2f'):>9}" for row in report["years"]]
    if taxed:
        lines += ["", "after tax", f"{'year':<6} {'gain to 1y':>14} {'gain over 1y':>14} {'loss carried':>14} {'tax':>14}"]
        lines += [f"{row['year']:<6} {row['gain_short']:>14,.2f} {row['gain_long']:>14,.2f} {row['carried_loss']:>14,.2f} "
                  f"{row['tax']:>14,.2f}" for row in taxed["years"]]
    if report.get("learn"):
        from photontest.learn.report import learn_lines

        lines += ["", *learn_lines(report["learn"])]
    return lines


def strategy_table(results: Sequence[Mapping[str, Any]]) -> str:
    """``pt.summary``'s table: one line per strategy, tracker and leftover cash, then the whole account."""
    sessions = _ReportSessionCache()
    table = [["strategy", "a year %", "worst fall %", "Sharpe", "profit", "activity", "avg exposure %", "percentages of"]]
    for row in sorted(results, key=_is_portfolio):
        role = result_row_kind(row)
        calculator, stats = _calculate(row, sessions)
        line = _line(row, role, (calculator, stats))
        fills = fill_count(row)
        trades = len(row.get("trades") or []) if fills else line["trades"]
        activity = [f"{count:,} {noun}{'s' * (count != 1)}" for count, noun in ((trades, "trade"), (fills, "fill")) if count]
        base = {"account": "the account", "allocation": "its allocation"}.get(
            "account" if role == "account" else row.get("percent_base"), "not recorded")
        cash, held = role == "leftover_cash", row.get("gross_exposure_frac")
        exposure = _finite(stats.get("AvgExp")) if held is not None and len(held) else None
        table.append(["whole account" if role == "account" else shown_name(line),
                      *("" if cash else _number(line[key], pattern) for key, pattern in (
                          ("annual_return_pct", ".2f"), ("max_drawdown_pct", ".2f"), ("sharpe", ".3f"))),
                      _number(line["net_profit"], ",.2f"), "" if cash else ", ".join(activity) or "0 trades",
                      "" if cash else _number(exposure, ".1f"), "" if cash else base])
    widths = [max(map(len, column)) for column in zip(*table)]
    return "\n".join("  ".join(cell.ljust(width) if i in (0, len(widths) - 1) else cell.rjust(width)
                               for i, (cell, width) in enumerate(zip(line, widths))).rstrip() for line in table)


def shown_score(value: Any) -> Any:
    """A number of the trials table where infinity cannot stand (JSON, a screen): a test without a loss has the words."""
    return "no losses" if value == math.inf else None if isinstance(value, float) and not math.isfinite(value) else value


def optimize_report(trials: pd.DataFrame, *, plan: str, score_column: str, by_score: bool = True,
                    own_score: bool = False, books: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """What an Optimize run shows, from its trials table (one row per test that ran, best first): the plan line, the
    number of tests, the column scored, and ``top``: the first 10 rows, then the script's own values if they ran and
    are not among them. A script that keeps only some results or turns their sorting off gets its own list here.
    ``own_score``: the script's own Results formula is the score, also under a name such as NetProfit. ``books``: the
    tests' book lines; ``percentages`` then says what the percentages are of when that is not the account."""
    bases = sorted({book.get("percentages", "of the account") for book in books}, reverse=True)
    shown = trials
    if "listed" in trials:
        shown = trials[trials["listed"].notna()]
        shown = (shown if by_score else shown.sort_values("listed")).drop(columns="listed")
    top = shown.head(10)
    if not top["defaults"].any():
        own = trials[trials["defaults"]].head(1)
        top = pd.concat([top, own[top.columns]])
    rows = [{key: value.item() if hasattr(value, "item") else value for key, value in row.items()}
            for row in top.to_dict("records")]
    return {"plan": plan, "tests": len(trials), "listed": len(shown), "score_column": score_column,
            "by_score": by_score, "own_score": own_score,
            **({"percentages": ", or ".join(bases)} if OF_ITS_ALLOCATION in bases else {}),
            "top": [{key: shown_score(value) for key, value in row.items()} for row in rows]}


_TOP_COLUMNS = {"score": ("score", ",.4f"), "net_profit": ("net profit", ",.2f"),
                "annual_return_pct": ("annual %", ".2f"), "max_drawdown_pct": ("max dd %", ".2f"),
                "mar": ("mar", ".2f"), "sharpe": ("sharpe", ".3f"), "trades": ("trades", ",.0f")}


def optimize_lines(report: Mapping[str, Any]) -> list[str]:
    """The table `-optimize` prints. ``*`` marks the script's own values."""
    rows, score = report["top"], report["score_column"]
    if not report["listed"]:
        return ["the script's own settings (OptKeepBest, OptKeepNoTrades) leave no test to show"]
    shown = f"{report['listed']} tests" if report["listed"] <= 10 else f"10 of {report['listed']} tests"
    lines = ["1 test ran, so there is nothing to compare:" if report["tests"] == 1 else
             f"{shown}, best {score} first:" if report["by_score"] else f"{shown}, in the script's own order:"]
    # The score is one of the other columns unless the script defines it itself.
    same = not report["own_score"] and score.casefold() in {"netprofit", "ror", "maxdd", "mar", "sharpe", "trades"}
    hidden = {"defaults", "score"} if same else {"defaults"}
    keys = [key for key in rows[0] if key not in hidden]
    heads = [score if key == "score" else _TOP_COLUMNS.get(key, (key, ""))[0] for key in keys]

    def cell(key: str, row: Mapping[str, Any]) -> str:
        if key == "rank":
            return f"{row['rank']}{'*' if row['defaults'] else ' '}"
        return str(row[key]) if key not in _TOP_COLUMNS or isinstance(row[key], str) else _number(row[key], _TOP_COLUMNS[key][1])

    cells = [heads, *([cell(key, row) for key in keys] for row in rows)]
    widths = [max(len(line[i]) for line in cells) for i in range(len(keys))]
    lines += ["  ".join(text.rjust(width) for text, width in zip(line, widths)) for line in cells]
    if any(row["defaults"] for row in rows):
        lines.append("* the script's own values")
    if "percentages" in report:
        lines.append(f"percentages are {report['percentages']}")
    return lines


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame[name] if name in frame else pd.Series(pd.NA, index=frame.index, dtype="object")


def _trades_table(results: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Every account trade once: the PORTFOLIO row holds them all; without it, trackers are left out."""
    portfolio = [row for row in results if _is_portfolio(row)]
    rows = portfolio[:1] or [row for row in results if not row.get("is_tracker")]
    tables = []
    for row in rows:
        frame = trades_frame(row)
        if frame.empty:
            continue
        strategy = frame["strategy"] if "strategy" in frame else pd.Series(_name(row), index=frame.index)
        reason = frame["exit_reason"] if "exit_reason" in frame else _column(frame, "exit_kind")
        tables.append(pd.DataFrame({
            "strategy": strategy, "symbol": _column(frame, "symbol"), "side": _column(frame, "side"),
            "entry_time": _column(frame, "entry_date"), "exit_time": _column(frame, "exit_date"),
            "entry_price": _column(frame, "entry_price"), "exit_price": _column(frame, "exit_price"),
            "quantity": _column(frame, "shares"), "pnl": _column(frame, "pnl"),
            "commission": frame["commission"],
            "funding": _column(frame, "funding_accrual"), "exit_reason": reason,
            **{name: _column(frame, name) for name in _TRADE_COLUMNS[-3:]},
            **({"offset": frame["offset"]} if "offset" in frame else {}),
            **({"simulated": _column(frame, "simulated").eq(True).fillna(False)} if row.get("simulated_history") else {}),
        }))
        if "entry_value" in frame:
            tables[-1] = tables[-1].assign(
                currency=frame["symbol"].map(row["currency"]["symbols"]), entry_rate=frame["entry_rate"], exit_rate=frame["exit_rate"],
                fx_pnl=[currency_profit([trade]) for trade in frame.to_dict("records")])
    offset_book = bool(portfolio) and "offset_set" in portfolio[0]
    if not tables:
        return pd.DataFrame(columns=_TRADE_COLUMNS + (["offset"] if offset_book else []))
    table = pd.concat(tables, ignore_index=True)
    columns = _TRADE_COLUMNS + [name for name in ("offset", "simulated", "currency", "entry_rate", "exit_rate", "fx_pnl") if name in table]
    return table.sort_values(["entry_time", "strategy", "symbol"], kind="stable")[columns]


def _equity_table(book: Mapping[str, Any] | None) -> pd.DataFrame:
    table = None if book is None else bar_table(book)
    if table is None:
        return pd.DataFrame(columns=["time", "equity", "drawdown_pct", "growth"])
    return pd.DataFrame({"time": table.index, "equity": table["equity"].to_numpy(),
                         "drawdown_pct": table["drawdown_pct"].abs().to_numpy(), "growth": table["growth"].to_numpy() * 100})


def _strategy_equity_table(results: Sequence[Mapping[str, Any]]) -> pd.DataFrame | None:
    """Each strategy's own equity curve per bar (the result rows' ``equity_curve``), for a run of two or more."""
    rows = [row for row in results if not _is_portfolio(row) and row.get("equity_curve") is not None]
    if len(rows) < 2 or any(row.get("offset_set") is not None for row in results):
        return None  # an offset set's rows are on different clocks; each offset folder has its own files
    dates = next((row["bar_dates"] for row in rows if row.get("bar_dates") is not None), None)
    curves = {_name(row): pd.Series(list(row["equity_curve"]), dtype=float).to_numpy() for row in rows}
    size = min(len(curve) for curve in curves.values())
    time = pd.to_datetime(list(dates))[:size] if dates is not None else pd.RangeIndex(size)
    table = pd.DataFrame({name: curve[:size] for name, curve in curves.items()})
    table.insert(0, "time", time, allow_duplicates=True)  # a strategy may be named "time"
    return table


def _write_table(table: pd.DataFrame, output: str | Path, name: str, taken: Iterable[str | Path]) -> str:
    path = _free_path(output, name, taken)
    table.to_csv(path, index=False)
    return str(path)


def _free_path(output: str | Path, name: str, taken: Iterable[str | Path]) -> Path:
    """``name`` in ``output`` (made if missing), or photontest_``name`` (then photontest2_``name``, ...) when that file
    is one the run read or the script itself asked for."""
    folder = Path(output).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    kept = [path for path in map(Path, taken) if path.exists()]
    names = chain([name, f"photontest_{name}"], (f"photontest{n}_{name}" for n in count(2)))
    return next(path for path in map(folder.joinpath, names)
                if not (path.exists() and any(path.samefile(other) for other in kept)))


def input_files(script: str | Path, data: str, bindings: Mapping[str, str | Path]) -> list[Path]:
    """The files a run read: the script, the files it names (also in quotes, in its Includes and in the scripts it
    names), the ``bindings`` and the ``data`` source. A data or bound folder stands for the files in it."""
    from photontest.reference import script_named_files

    found = []
    for path in map(os.path.expanduser, [script, data, *bindings.values()]):
        found += Path(path).iterdir() if os.path.isdir(path) else [Path(path)] if os.path.isfile(path) else []
    for path in found:  # grows with each script found
        if path.suffix.casefold() == ".rts":
            quoted = re.findall(r'"([^"\n]+)"', re.sub(r"(?im)^\s*(?:Save\w*As|OrdersFile)\s*:.*$", "",
                                                      path.read_text(encoding="utf-8", errors="replace")))
            named = [path.parent / re.sub(r"^\?scriptpath\?/*", "", text.replace("\\", "/"), flags=re.I)
                     for text in quoted]
            found += [file for file in [*script_named_files(path), *named] if os.path.isfile(file) and file not in found]
    return found


def write_trials(trials: pd.DataFrame, output: str | Path, taken: Iterable[str | Path] = ()) -> dict[str, str]:
    """Write trials.csv: every test an Optimize ran, best first (``tables["trials"]`` of its result)."""
    return {"trials": _write_table(trials, output, "trials.csv", taken)}


def write_result_files(report: Mapping[str, Any], results: Sequence[Mapping[str, Any]], output: str | Path,
                       taken: Iterable[str | Path] = (), page: Mapping[str, str] | None = None) -> dict[str, str]:
    """Write summary.csv, trades.csv and equity.csv, strategy_equity.csv (each strategy's own curve) for a run of two
    or more strategies, learn.csv for a run with Learn items, after_tax.csv (its years) for one with TaxRates, and with ``page`` (its title and details) report.html.
    A file in ``taken`` (what the run read, and what the script itself asked for) is never overwritten."""
    results = list(results or [])
    lines = ([report["book"]] if report.get("book") else []) + list(report.get("strategies") or [])
    summary = pd.DataFrame(lines)
    tables = {"summary.csv": summary, "trades.csv": _trades_table(results),
              "equity.csv": _equity_table(_book_row(results))}
    if taxed := report.get("after_tax"):
        for name in ("annual_return_pct", "max_drawdown_pct", "tax_paid", "tax_if_sold"):
            summary[name if name.startswith("tax") else f"after_tax_{name}"] = [taxed[name], *[None] * (len(summary) - 1)]
        tables["after_tax.csv"] = pd.DataFrame(taxed["years"])
    strategy_equity = _strategy_equity_table(results)
    if strategy_equity is not None:
        tables["strategy_equity.csv"] = strategy_equity
    if report.get("learn"):
        from photontest.learn.report import learn_table

        tables["learn.csv"] = learn_table(report["learn"])
    taken = list(taken)
    written = {name.removesuffix(".csv"): _write_table(table, output, name, taken) for name, table in tables.items()}
    if page is not None:
        from photontest.quickstart.report import write_test_report

        curve = MetricsCalculator(dict(_book_row(results))).table() if report.get("book") else None
        written["report"] = str(write_test_report(_free_path(output, "report.html", taken), report, curve,
                                                  tables["trades.csv"], **page))
    return written


#: What the first lines of each file written here hold, so that somebody's own file of that name is known.
_OURS = {"summary.csv": "result,role,", "trades.csv": "strategy,symbol,side,", "equity.csv": "time,equity,drawdown_pct",
         "strategy_equity.csv": "time,", "after_tax.csv": "year,gain_short,", "report.html": ": PhotonTest report</title>"}


class ReportFiles(dict):
    """The path of each file ``write_report`` wrote. It shows as the report page's path, and ``open`` and ``Path`` take it as that."""

    def __repr__(self) -> str:
        return self["report"]

    __fspath__ = __repr__


def write_report(result: Any, output: str | Path, *, title: str | None = None, data: pd.DataFrame | None = None,
                 benchmark: str | None = None) -> ReportFiles:
    """Write the report page of a finished run, with its tables, into the folder ``output``: report.html, summary.csv, trades.csv and
    equity.csv, as ``photontest -test --output`` does for a script. Returns the page's path; ``["trades"]`` and the other names
    give the tables' paths.

    ``result`` is what ``pt.run_backtest``, ``pt.backtest_weights`` or ``pt.run_rts`` returned. ``title`` is the strategies' names
    unless given. With ``data``, the prices of the run, the page draws ``benchmark``, bought and held, beside the account: SPY when
    the prices hold it, or the symbol you name. A file of the same name that is no such export is left alone, and the new one gets
    another name."""
    rows = getattr(result, "results", result)
    rows = [rows] if isinstance(rows, Mapping) else list(rows or [])
    book = _book_row(rows)
    absent = [key for key in ("equity_curve", "bar_dates", "initial_capital") if book is not None and book.get(key) is None]
    if book is None or absent:
        raise ValueError("write_report needs the result of a finished run" + (
            f"; this one has no {', '.join(absent)}" if absent else ": this one has no row for the whole account (PORTFOLIO)"))
    symbol, held = benchmark or "SPY", None if benchmark else getattr(result, "spy", None)
    data = read_frame(data)  # in the shapes run_backtest takes
    if data is not None and "symbol" not in data.index.names:
        from photontest.shared_cache import single_symbol_panel
        data = single_symbol_panel(data)  # one symbol by date only, as load_yfinance("SPY") gives it
    if data is not None and symbol in data.index.unique("symbol"):
        held = in_account_money(data["C"].xs(symbol, level="symbol").rename(symbol), book.get("currency"))
    elif benchmark:
        raise ValueError(f"benchmark={benchmark!r} needs " + (
            "the prices of the run: data=" if data is None else "prices that hold it; these do not"))
    names = [_name(row) for row in rows if result_row_kind(row) == "strategy"] or [_name(book)]
    title = title or ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    others = [path for name, mark in _OURS.items() if (path := Path(output).expanduser() / name).is_file()
              and mark not in path.read_text(encoding="utf-8", errors="replace")[:1000]]
    return ReportFiles(write_result_files(build_report(rows), rows, output, others, page={
        "title": title, "script": "", "core": book.get("core_path"), "data": "", "held": held}))


def write_offset_result_files(results: Sequence[Mapping[str, Any]], output: str | Path,
                              taken: Iterable[str | Path] = ()) -> dict[str, str]:
    """An RTS offset set's per-child files: ``offsets/mNN/`` (and the Compare run's folder) each get their own
    summary.csv, trades.csv and equity.csv beside the child's own exports. Nothing for other results."""
    book = _book_row(list(results or []))
    if book is None or book.get("offset_set") is None:
        return {}
    written = {}
    for entry in [*(book.get("offsets") or []), *([book["compare"]] if book.get("compare") else [])]:
        if "rts_results" not in entry:
            continue
        rows = entry["rts_results"]
        folder = Path(output).expanduser() / "offsets" / entry["folder"]
        files = write_result_files(build_report(rows), rows, folder,
                                   [*taken, *(entry.get("artifacts") or {}).values()])
        written.update({f"offsets/{entry['folder']}/{name}": path for name, path in files.items()})
    return written
