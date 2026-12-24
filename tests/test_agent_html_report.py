"""The agent's HTML report is the page of `photontest -test`: the same numbers, and every name as plain text."""
from __future__ import annotations

from html import escape
from pathlib import Path

import pytest

from photontest.app_services.domain.models import ResultModel, RunRecord, RunSpec
from photontest.app_services.services.reporting import generate_html_report
from tests.test_mcp_scripts import RULES, server  # noqa: F401  (server is a fixture)

BAD = '<img src=x onerror=alert(1)>'


def _stored():
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    trade = {"strategy": BAD, "symbol": BAD, "side": "long", "entry_date": 0, "exit_date": 2, "entry_price": 10.0,
             "exit_price": 12.0, "shares": 5, "pnl": 10.0, "exit_kind": BAD}
    curves = {"Combined": [1000.0, 1005.0, 1010.0, 1010.0], f"Strategy: {BAD} [alloc]": [1000.0, 1005.0, 1010.0, 1010.0]}
    rows = [{"name": BAD, "Trades": 1, "CAGR": 0.1, "Sharpe": 1.0, "MaxDD": 0.0}]
    spec = RunSpec(portfolio_name=BAD, data_source=BAD, start_date=days[0], end_date=days[-1], initial_capital=1000.0)
    return ResultModel("run", {"Initial Capital": 1000.0}, rows, curves, days, {}, [trade], core_path=BAD), RunRecord.create(spec)


def test_a_name_with_html_in_it_is_shown_as_text():
    page = generate_html_report(*_stored())
    assert BAD not in page and "<img" not in page and "<script" not in page
    assert page.count(escape(BAD)) >= 5  # the title, the strategy, and the trade's strategy, symbol and reason
    assert ">10<" in page  # its net profit


def test_the_page_has_the_runs_own_numbers(server, tmp_path, monkeypatch):  # noqa: F811
    from photontest_mcp.desk_bridge import DeskBridge
    monkeypatch.setattr(DeskBridge, "discover", lambda: None)
    rows = "".join(f"2024-{1 + day // 28:02d}-{1 + day % 28:02d},AAA,{50 + day % 7},{52 + day % 7},{49 + day % 7},{51 + day % 7},1000\n"
                   for day in range(140))
    (tmp_path / "bars.csv").write_text("date,symbol,open,high,low,close,volume\n" + rows)
    script = tmp_path / "book.rts"
    script.write_text(RULES + RULES.replace("Buy", "Second").replace("MA(C, 3)", "MA(C, 5)"))
    run = server.handle_tool_call("run_rts_script", {"path": str(script), "data": str(tmp_path / "bars.csv"),
                                                     "engine_options": {"core": "rust_only"}})["result"]
    made = server.handle_tool_call("generate_html_report", {"run_id": run["run_id"]})
    assert made["success"], made
    page = Path(made["result"]["path"]).read_text(encoding="utf-8")
    metrics = run["metrics"]
    for shown in (f"{metrics['CAGR'] * 100:.2f}%", f"{metrics['MaxDD']:.2f}%", f"{metrics['Sharpe']:.3f}", f"{metrics['NetProfit']:,.0f}",
                  "Second", "10 best trades", "Year by year", "Account value"):
        assert shown in page, shown


def test_a_run_without_a_curve_says_so():
    page = generate_html_report(ResultModel("run", {"CAGR": 0.0, "Sharpe": None}, [], {}, [], {}, []))
    assert "no account curve" in page and "n/a" in page
