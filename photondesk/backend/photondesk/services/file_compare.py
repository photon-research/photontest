"""A trade file beside a stored run: ``compare_trades`` on the trades the run kept and the prices it read."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from photondesk.services.bars_service import load_run_panel, price_file_changed


def _results(run, strategies: list[dict]) -> list[dict]:
    """The stored run as the engine's result rows: the account with every trade and fill, then each strategy by name. A stored run
    marks a Benchmark only on its trades, and lists a weight strategy's positions as trades beside its fills."""
    from photontest.metrics.calculator import stored_row

    target = run.target or {}
    weighted = any(trade.get("exit_kind") == "target" for trade in run.trades or [])
    if (weighted or target.get("fills")) and "source_bar_offset" not in target:
        raise ValueError("This run did not keep the days of its weight strategy's fills. Run it again to compare it with a file.")
    trades = [{**trade, "strategy": trade.get("strategy_name"),
               **{f"{leg}_date": trade[f"{leg}_date_idx"] for leg in ("entry", "exit") if f"{leg}_date_idx" in trade}}
              for trade in run.trades or [] if trade.get("exit_kind") != "target"]
    trackers = {trade["strategy"] for trade in trades if trade.get("is_tracker")}
    return [{**stored_row(run.equity_series, start=(run.metrics or {}).get("Initial Capital")), "strategy_name": "PORTFOLIO",
             "trades": trades, "target": target, "source_bar_offset": target.get("source_bar_offset")},
            *({"strategy_name": row["name"], "trades": []} for row in strategies if row["name"] not in trackers)]


def compare_file(run, strategies: list[dict], name: str, text: str, *, source_text: str | None, origin_path: str | None) -> dict:
    """What ``compare_trades`` says about the file, as plain data. The file is gone afterwards. A ValueError in words when it
    cannot be read or the run has nothing to compare."""
    from photontest.research.compare_trades import compare_trades

    if not (run.equity_series or {}).get("curves"):
        raise ValueError("This run kept no trades. Run it again to compare it with a file.")
    rows = _results(run, strategies)
    try:
        if price_file_changed((run.rts or {}).get("data_used") or {}):
            raise ValueError("The price file changed after this run.")
        prices, unread = load_run_panel(run, source_text=source_text, origin_path=origin_path), None
    except (OSError, ValueError) as exc:
        prices, unread = None, f"Compared without the run's prices. {exc}"
    with TemporaryDirectory() as folder:
        path = Path(folder) / (Path(name).name or "file.csv")
        path.write_text(text, encoding="utf-8")
        answer = compare_trades(rows, path, data=prices).to_dict()
    return {**answer, "notes": [*answer["notes"], *([unread] if unread else [])]}
