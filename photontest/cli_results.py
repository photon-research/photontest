"""What `photontest -test` shows and writes: the book, each strategy, the trades, the equity curve and, for a script
with Learn items, the forecast report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from photontest.metrics.basic_metrics import BasicMetrics
from photontest.metrics.calculator import MetricsCalculator
from photontest.metrics.risk_metrics import RiskMetrics
from photontest.metrics.intraday_aggregation import _ReportSessionCache
from photontest.result_helpers import trades_frame

_TRADE_COLUMNS = ["strategy", "symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price", "quantity",
                  "pnl", "commission", "funding", "exit_reason"]


def _name(row: Mapping[str, Any]) -> str:
    return str(row.get("strategy_name") or row.get("name") or "")


def _is_portfolio(row: Mapping[str, Any]) -> bool:
    return _name(row).upper() == "PORTFOLIO"


def _book_row(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    portfolio = [row for row in results if _is_portfolio(row)]
    return portfolio[0] if portfolio else results[0] if len(results) == 1 else None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _line(row: Mapping[str, Any], role: str, sessions: _ReportSessionCache) -> dict[str, Any]:
    if row.get("offset_set") is not None:
        # An offset set's real-clock portfolio: the exact union-curve numbers (offset_set.curve_metrics).
        metrics = row["offset_set"]["portfolio"]
        return {"result": _name(row), "role": role, "trades": len(row.get("trades") or []) + len(_target_trades(row)),
                "net_profit": metrics["final_equity"] - float(row["initial_capital"]),
                "annual_return_pct": metrics["cagr"] * 100, "max_drawdown_pct": abs(metrics["max_drawdown"]) * 100,
                "sharpe": metrics["sharpe"], "final_equity": metrics["final_equity"]}
    # Only the metrics shown here: net profit, return and drawdown (basic) and Sharpe (risk); trades are counted.
    trades = list(row.get("trades") or [])
    try:
        calculator = MetricsCalculator(dict(row), _session_cache=sessions)
        stats = {**BasicMetrics(calculator).calculate(), **RiskMetrics(calculator).calculate()}
        # TradeMetrics' rule: records without a single field make an empty trade frame, which counts no trades.
        count = len(trades) if any(trades) else 0
    except Exception:  # a row without an equity curve still has its trades
        stats, count = {}, len(trades)
    count += len(_target_episodes(row))  # a target sleeve's closed positions are its trades
    annual, drawdown = _finite(stats.get("ROR")), _finite(stats.get("MaxDD"))
    return {"result": _name(row), "role": role, "trades": count,
            "net_profit": _finite(stats.get("NetProfit")),
            "annual_return_pct": None if annual is None else annual * 100,
            "max_drawdown_pct": None if drawdown is None else abs(drawdown),
            "sharpe": _finite(stats.get("Sharpe")), "final_equity": _finite(row.get("final_equity"))}


def _day(value: Any) -> str | None:
    stamp = pd.Timestamp(value) if value is not None else pd.NaT
    return None if pd.isna(stamp) else stamp.date().isoformat()


def learn_result(results: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The run's ``result["learn"]`` block (every row of a run with Learn items carries it), or None."""
    return next((row["learn"] for row in results or () if row.get("learn")), None)


def build_report(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The period, whole-book metrics and per-strategy metrics of a Test run, plus ``learn`` for a run with Learn."""
    results = list(results or [])
    book = _book_row(results)
    sessions = _ReportSessionCache()
    strategies = [_line(row, row.get("report_role") or ("tracker" if row.get("is_tracker") else "strategy"), sessions)
                  for row in results if not _is_portfolio(row) and row is not book]
    period = None
    if book is not None and book.get("bar_dates") is not None and len(book["bar_dates"]):
        dates = book["bar_dates"]
        period = {"start": _day(dates[0]), "end": _day(dates[-1]),
                  "first_trade": _day(book.get("realtest_first_entry_date"))}
    report = {"period": period, "book": None if book is None else _line(book, "book", sessions),
              "strategies": strategies}
    learn = learn_result(results)
    if learn:  # only then, so a run without Learn keeps its exact report
        report["learn"] = learn
    return report


def _number(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else format(value, pattern)


def report_lines(report: Mapping[str, Any]) -> list[str]:
    lines = []
    period, book = report.get("period"), report.get("book")
    if period:
        first = f" (first trade {period['first_trade']})" if period.get("first_trade") else ""
        lines.append(f"period: {period['start']} .. {period['end']}{first}")
    if book:
        lines += [f"trades: {book['trades']:,}", f"net profit: {_number(book['net_profit'], ',.2f')}",
                  f"annual return: {_number(book['annual_return_pct'], '.2f')}%",
                  f"max drawdown: {_number(book['max_drawdown_pct'], '.2f')}%",
                  f"sharpe: {_number(book['sharpe'], '.3f')}"]
    strategies = report.get("strategies") or []
    if strategies:
        width = max(len("strategy"), *(len(row["result"]) + 10 * (row["role"] == "tracker") for row in strategies))
        lines += ["", f"{'strategy':<{width}} {'trades':>7} {'net profit':>16} {'annual %':>9} {'max dd %':>9} "
                      f"{'sharpe':>7}"]
        for row in strategies:
            label = row["result"] + (" (tracker)" if row["role"] == "tracker" else "")
            lines.append(f"{label:<{width}} {row['trades']:>7,} {_number(row['net_profit'], ',.2f'):>16} "
                         f"{_number(row['annual_return_pct'], '.2f'):>9} {_number(row['max_drawdown_pct'], '.2f'):>9} "
                         f"{_number(row['sharpe'], '.3f'):>7}")
    if report.get("learn"):
        from photontest.learn.report import learn_lines

        lines += ["", *learn_lines(report["learn"])]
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
            "commission": frame.get("entry_commission", 0.0) + frame.get("exit_commission", 0.0),
            "funding": _column(frame, "funding_accrual"), "exit_reason": reason,
            **({"offset": frame["offset"]} if "offset" in frame else {}),
        }))
    tables += [episodes for episodes in map(_target_trades, rows) if not episodes.empty]
    offset_book = bool(portfolio) and "offset_set" in portfolio[0]
    if not tables:
        return pd.DataFrame(columns=_TRADE_COLUMNS + (["offset"] if offset_book else []))
    table = pd.concat(tables, ignore_index=True)
    columns = _TRADE_COLUMNS + (["offset"] if "offset" in table else [])
    return table.sort_values(["entry_time", "strategy", "symbol"], kind="stable")[columns]


def _target_episodes(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """A target sleeve's closed positions (``result["target"]["trade_episodes"]``): its trades, as it has no orders."""
    return list((row.get("target") or {}).get("trade_episodes") or [])


def _target_trades(row: Mapping[str, Any]) -> pd.DataFrame:
    if row.get("offset_set") is not None:  # an offset book: each child's trades, dated on that child's clock
        tables = [_target_trades(entry["result"]).assign(offset=entry["offset"]) for entry in row.get("offsets") or []]
        tables = [table for table in tables if not table.empty]
        return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=_TRADE_COLUMNS)
    episodes = _target_episodes(row)
    if not episodes:
        return pd.DataFrame(columns=_TRADE_COLUMNS)
    dates = list(row["bar_dates"]) if row.get("bar_dates") is not None else None
    # the episodes count bars from the first data bar; bar_dates start at the output window (source_bar_offset)
    offset = int(row.get("source_bar_offset") or 0)

    def time(bar: Any) -> Any:
        bar = int(bar) - offset
        return dates[bar] if dates is not None and 0 <= bar < len(dates) else pd.NaT

    return pd.DataFrame({
        "strategy": [e["strategy_name"] for e in episodes], "symbol": [e["symbol"] for e in episodes],
        "side": ["long" if int(e["side"]) > 0 else "short" for e in episodes],
        "entry_time": pd.to_datetime([time(e["opened_bar"]) for e in episodes]),
        "exit_time": pd.to_datetime([time(e["closed_bar"]) for e in episodes]),
        "entry_price": [e["entry_execution_price"] for e in episodes],
        "exit_price": [e["exit_execution_price"] for e in episodes],
        "quantity": [e["quantity"] for e in episodes], "pnl": [e["net_pnl"] for e in episodes],
        "commission": [e["entry_commission"] + e["exit_commission"] for e in episodes],
        "funding": pd.NA, "exit_reason": "target",
    })


def _equity_table(book: Mapping[str, Any] | None) -> pd.DataFrame:
    if book is None or book.get("equity_curve") is None:
        return pd.DataFrame(columns=["time", "equity", "drawdown_pct"])
    equity = pd.Series(list(book["equity_curve"]), dtype=float)
    dates = book.get("bar_dates")
    time = pd.to_datetime(list(dates)) if dates is not None else equity.index
    return pd.DataFrame({"time": time, "equity": equity.to_numpy(),
                         "drawdown_pct": ((1 - equity / equity.cummax()) * 100).to_numpy()})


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


def write_result_files(report: Mapping[str, Any], results: Sequence[Mapping[str, Any]], output: str | Path,
                       taken: Iterable[str | Path] = ()) -> dict[str, str]:
    """Write summary.csv, trades.csv and equity.csv, strategy_equity.csv (each strategy's own curve) for a run of two
    or more strategies, and learn.csv for a run with Learn items. A file the script itself asked for is never
    overwritten."""
    results = list(results or [])
    folder = Path(output).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    reserved = {Path(path).expanduser().resolve() for path in taken}
    lines = ([report["book"]] if report.get("book") else []) + list(report.get("strategies") or [])
    tables = {"summary.csv": pd.DataFrame(lines), "trades.csv": _trades_table(results),
              "equity.csv": _equity_table(_book_row(results))}
    strategy_equity = _strategy_equity_table(results)
    if strategy_equity is not None:
        tables["strategy_equity.csv"] = strategy_equity
    if report.get("learn"):
        from photontest.learn.report import learn_table

        tables["learn.csv"] = learn_table(report["learn"])
    written = {}
    for name, table in tables.items():
        path = folder / name
        if path.resolve() in reserved:
            path = folder / f"photontest_{name}"
        table.to_csv(path, index=False)
        written[name.removesuffix(".csv")] = str(path)
    return written


def write_offset_result_files(results: Sequence[Mapping[str, Any]], output: str | Path) -> dict[str, str]:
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
        files = write_result_files(build_report(rows), rows, folder, (entry.get("artifacts") or {}).values())
        written.update({f"offsets/{entry['folder']}/{name}": path for name, path in files.items()})
    return written
