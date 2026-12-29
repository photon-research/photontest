"""Reporting and export services."""
from __future__ import annotations

import csv
import io
from typing import Optional

import pandas as pd

from photontest.metrics.calculator import MetricsCalculator, stored_row

from ..domain.models import ResultModel, RunRecord
from .analytics import account_trades, result_series


def export_metrics_csv(result: ResultModel) -> bytes:
    """Export portfolio metrics to CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Metric", "Value"])
    for k, v in sorted(result.portfolio_metrics.items()):
        writer.writerow([k, v])
    return output.getvalue().encode('utf-8')

def export_trades_csv(result: ResultModel) -> bytes:
    """Export all trades to CSV."""
    if not result.trades:
        return b"No trades"
    
    output = io.StringIO()
    keys = sorted({k for t in result.trades for k in (t or {}).keys()})
    writer = csv.DictWriter(output, fieldnames=keys)
    writer.writeheader()
    writer.writerows(result.trades)
    return output.getvalue().encode('utf-8')

def _stored_results(result: ResultModel) -> list[dict]:
    """A stored run as the engine's result rows: the account with its own trades, then each strategy and tracker."""
    series, first = result_series(result), result.portfolio_metrics.get("Initial Capital")
    if not {"Combined", "Portfolio"} & set(result.equity_curves):
        return []
    rows = [{**stored_row(series, start=first), "strategy_name": "PORTFOLIO",
             "trades": account_trades(result.trades), "after_tax": result.after_tax, "currency": result.currency,
             "simulated_history": result.simulated_history}]
    if "Interest" in result.portfolio_metrics:  # a run with IdleCash
        rows[0].update(idle_cash_interest=result.portfolio_metrics["Interest"],
                       idle_cash_sharpe=result.portfolio_metrics.get("SharpeAboveInterest"))
    for row in result.strategy_metrics:
        name, key = row.get("name"), f"Strategy: {row.get('name')} [alloc]"
        if key in result.equity_curves:
            rows.append({**stored_row(series, key), "strategy_name": name, "is_tracker": row.get("is_tracker"),
                         "trades": [trade for trade in result.trades if trade.get("strategy") == name]})
    if (result.temporal_contract or {}).get("is_intraday") and result.session_labels:  # measured by session, as the run itself
        times = list(pd.to_datetime(result.equity_dates, utc=True))  # one clock: the saved offsets change in summer
        for row in rows:
            row.update(is_intraday=True, bar_dates=times, session_labels=result.session_labels)
    return rows


def generate_html_report(result: ResultModel, record: Optional[RunRecord] = None, include_charts: bool = True) -> str:
    """The page of ``photontest -test`` (report.html) for a stored run. ``include_charts`` is kept for older callers: the page
    always has its charts."""
    from photontest.cli_results import _trades_table, build_report
    from photontest.quickstart.report import report_page

    rows = _stored_results(result)
    return report_page(build_report(rows), MetricsCalculator(rows[0]).table() if rows else None, _trades_table(rows),
                            title=record.spec.portfolio_name if record else "Backtest", script=f"run {result.run_id}",
                            core=result.core_path, data=str(record.spec.data_source) if record else "")
