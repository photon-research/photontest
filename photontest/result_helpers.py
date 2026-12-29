"""Small presentation helpers for public result dictionaries."""

from __future__ import annotations

from numbers import Real
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from .metrics.reporting import calculate_stats
from .metrics.trade_metrics import closed_trades, trade_facts


def zero_trade_guidance(*, trade_count: int, entry_signal_matches: Any) -> str | None:
    """Return focused guidance when a completed result contains no trades."""
    if trade_count != 0 or entry_signal_matches is None:
        return None
    if int(entry_signal_matches) == 0:
        return (
            "No static entry signals matched in the compiled panel; runtime and gated "
            "entry signals are not counted here. Use probe_signals to inspect the entry "
            "rule, and check runtime gates, capacity and fill conditions."
        )
    return (
        "Entry signals matched, but no trade was closed. Positions may still be open at the end; "
        "if nothing was bought, check capacity and fill conditions."
    )


LEFTOVER_CASH = "UNALLOCATED_CASH"  # the engine's row for the account's money that no strategy owns


def result_row_kind(row: Mapping[str, Any] | str) -> str:
    """What a result row (or the name of a stored one) is: ``"account"`` for the whole book, ``"leftover_cash"`` for
    the account's money and interest that no strategy owns, ``"tracker"`` or ``"strategy"``."""
    name = row if isinstance(row, str) else str(row.get("strategy_name") or row.get("name") or "")
    if name == "PORTFOLIO":
        return "account"
    if name == LEFTOVER_CASH:
        return "leftover_cash"
    return "tracker" if not isinstance(row, str) and row.get("is_tracker") else "strategy"


def strategy_answer(metrics: list[dict] | None, percent: Mapping[str, Mapping] | None) -> dict[str, Any]:
    """An agent's answer about a run's strategies: their metrics, each with what its percentages are of (``percent`` is
    the stored run's ``strategy_percent``, None on an older run), and that in words."""
    rows = [{**row, **({"percent_base": base} if (base := (percent or {}).get(
        f"Strategy: {row.get('name')} [alloc]", {}).get("percent_base")) else {})} for row in metrics or []]
    bases = {row["percent_base"] for row in rows if "percent_base" in row}
    words = ("older run: percentages were measured the earlier way" if percent is None and len(rows) > 1
             else "percentages are of the account, or of a strategy's own allocation" if len(bases) > 1
             else "percentages are of its allocation" if "allocation" in bases else "percentages are of the account")
    return {"strategies": rows, "percentages": words}


def _portfolio_result(
    result: Mapping[str, Any] | list[Mapping[str, Any]],
) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result
    if not result:
        raise ValueError("result list is empty")
    if len(result) == 1:
        return result[0]
    for item in result:
        if result_row_kind(item) == "account":
            return item
    raise ValueError("multi-strategy result list has no PORTFOLIO row")


def fill_count(row: Mapping[str, Any]) -> int:
    """The fills of a target strategy (a weights book); 0 for a strategy that makes trades."""
    return int(((row.get("target") or {}).get("metrics") or {}).get("fill_count") or 0)


def _first_trade_note(account: Mapping[str, Any]) -> list[str]:
    """The line on a weights book that waited for its first trade at least 2 % of the run: a script's yearly return and
    Sharpe count from that trade, a Python run's from the first bar."""
    fills, dates = (account.get("target") or {}).get("fills"), account.get("bar_dates")
    if not fills or dates is None:
        return []
    first = min([int(fills[0]["bar_index"]) - int(account.get("source_bar_offset") or 0),
                 *(int(trade["entry_date"]) for trade in account.get("trades") or [])])
    if first * 50 < len(dates):
        return []
    counted = ("count those bars too; the same book as a script counts from the first trade"
               if account.get("realtest_compounded") is None else "count from that trade")
    return [f"info: first trade {pd.Timestamp(dates[first]).date()}: the account waits {first} bars for it. The yearly "
            f"return and the Sharpe {counted}"]


def summary(result: Mapping[str, Any] | list[Mapping[str, Any]]) -> str:
    """The headline numbers of a run as text.

    A run of one strategy: a short list of metrics. A run of several: one line per strategy, and per node of a weights
    book that ran with ``trackers=True``, then the whole account. ``a year %`` is the yearly return, ``worst fall %``
    the deepest drop from an earlier high, ``profit`` is in account currency. ``activity`` counts trades (bought and
    sold again) or, for a strategy that follows targets, its fills. ``avg exposure %`` is what it held at each close on
    average, so a part held only during the day shows 0. The percentages of a line are of the money that strategy sizes
    from, named in the last column: the account, or its own allocation (a tracker: its own capital). So the lines'
    percentages do not add up to the account's; their profits do, except for the trackers, which trade no money.
    """
    account, rows = _portfolio_result(result), [result] if isinstance(result, Mapping) else result
    fills = fill_count(account) or sum(fill_count(row) for row in rows if not row.get("is_tracker"))
    trades = len(account.get("trades") or [])
    keys = ("NetProfit", "ROR", "MaxDD", "Sharpe", "Trades", "PeriodsPerYear")
    if len(rows) > 1:
        from .cli_results import strategy_table

        rendered = strategy_table(rows)
    else:
        if account.get("offset_set") is not None and isinstance(account.get("metrics"), Mapping):
            # an offset set's curve is real-clock marks; its metrics come from the daily view (offset_set._daily_view)
            stats = pd.Series({key: account["metrics"][key] for key in keys if key in account["metrics"]})
        else:
            stats = calculate_stats(dict(account), metric_keys=keys)
        if fills:
            stats = pd.concat([stats if trades else stats.drop("Trades", errors="ignore"), pd.Series({"Fills": fills})])
        rendered = stats.rename_axis("Metric").to_frame("Value").to_string()
    guidance = None if fills else zero_trade_guidance(
        trade_count=trades, entry_signal_matches=account.get("entry_signal_matches"))
    notes = dict.fromkeys(f"info: {note['message']}" for row in rows for note in row.get("build_warning_details") or ()
                          if note.get("handler") in ("causal_check_off", "causal_check_passed", "target_events_final_close")
                          or str(note.get("handler")).startswith("weights_"))
    return "\n\n".join([rendered, *([guidance] if guidance else []), *_first_trade_note(account), *notes])


def trades_frame(result: Mapping[str, Any] | list[Mapping[str, Any]]) -> pd.DataFrame:
    """The closed trades of a result, one row each: dates as timestamps when the result has them, the costs paid, the
    worst and best point when recorded, and what closed it. A target strategy's trades are its closed positions."""
    result = _portfolio_result(result)
    trades = [{**trade, **trade_facts(trade)} for trade in closed_trades(result)]
    dates = result.get("bar_dates")
    frame = pd.DataFrame(trades if dates is None else dated_trades(trades, list(dates)))
    for column in ("entry_date", "exit_date") if dates is not None else ():
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame.drop(columns=["entry_date_idx", "exit_date_idx"], errors="ignore")


def dated_trades(trades: Iterable[Mapping[str, Any]], dates: Sequence[Any]) -> list[dict[str, Any]]:
    """Trades with the day of their bars in place of bar numbers, which stay as ``entry_date_idx`` and ``exit_date_idx``.
    None: a bar that ``dates`` does not have."""
    out = []
    for trade in trades:
        trade = dict(trade)
        for key in ("entry_date", "exit_date"):
            bar = trade.get(key)
            if isinstance(bar, Real) and not isinstance(bar, bool) and float(bar).is_integer():
                trade[key + "_idx"], trade[key] = int(bar), dates[int(bar)] if 0 <= bar < len(dates) else None
        out.append(trade)
    return out


__all__ = ["result_row_kind", "summary", "trades_frame", "zero_trade_guidance"]
