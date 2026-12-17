"""Explain one entry decision (X-IDEA-01).

Reruns the backtest with the allocator trace switched on for one strategy and one
date, then reads that date's allocation and fill records for one symbol. Every
fact comes from the engine's own trace: the rank is the allocator's decision
order, never a re-sort. Traced runs use the Python loop, which is parity-tested
against the compiled core, so the rerun trades the same.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .run import run_backtest

_BLOCKER_KEYS = (
    "same_symbol_active_other_strategies",
    "same_symbol_pending_other_strategies",
    "same_symbol_scheduled_other_strategies",
    "max_same_symbol_blocker_source",
    "max_same_symbol_active_blockers",
    "max_same_symbol_pending_blockers",
    "max_same_symbol_scheduled_blockers",
)
_FILL_KEYS = ("outcome", "entry_kind", "fill_class", "order_source", "filled_shares", "raw_price", "exec_price")


def explain_options(options: Mapping[str, Any] | None, *, strategy: str, date: str) -> dict[str, Any]:
    """``options`` plus a one-date allocator trace of ``strategy``.

    The original run's diagnostic file paths are dropped so the rerun cannot
    overwrite them."""
    copied = {
        key: value
        for key, value in dict(options or {}).items()
        if key not in ("allocator_trace_path", "phase_timing_path")
    }
    return {
        **copied,
        # The allocator trace exists on the Python engine only.
        "core": "python",
        "include_allocator_debug": True,
        "trace_strategies": [str(strategy)],
        "allocator_trace_start_date": str(date),
        "allocator_trace_end_date": str(date),
    }


def explain_entry(
    strategies: Any,
    data: Any,
    capital: float,
    options: Mapping[str, Any] | None = None,
    *,
    strategy: str,
    symbol: str,
    date: str,
) -> dict[str, Any]:
    """Why ``strategy`` did or did not enter ``symbol`` on allocation date ``date``."""
    programs = list(strategies) if isinstance(strategies, (list, tuple)) else [strategies]
    program = next((item for item in programs if str(getattr(item, "name", "")) == str(strategy)), None)
    if program is None:
        raise ValueError(f"unknown strategy {strategy!r}")
    out = run_backtest(strategies, data, capital, explain_options(options, strategy=strategy, date=date))
    results = out if isinstance(out, list) else [out]
    result = next((r for r in results if str(r.get("strategy_name", r.get("name", ""))) == str(strategy)), results[0])
    date = str(date)
    bar_keys = [str(value)[: len(date)] for value in result.get("bar_dates") or ()]
    if date not in bar_keys:
        raise ValueError(f"{date} is not a bar of this run")

    def on_date(record: Mapping[str, Any]) -> bool:
        return str(record.get("bar_date_key", "")).startswith(date) and record.get("strategy") == strategy

    trace = [record for record in result.get("allocator_trace") or () if on_date(record)]
    allocations = [record for record in trace if record.get("event_type") == "allocation"]
    chosen, candidate = None, None
    for record in allocations:
        found = next((c for c in record.get("candidates", ()) if c.get("symbol") == symbol), None)
        if found is not None and (candidate is None or (found.get("scheduled") and not candidate.get("scheduled"))):
            chosen, candidate = record, found
    chosen = chosen or (allocations[0] if allocations else {})
    steps = list(chosen.get("decision_trace") or ())
    step = next((s for s in steps if s.get("symbol") == symbol), None)
    scheduled_steps = [s for s in steps if s.get("scheduled")]
    fills = [record for record in trace if record.get("event_type") == "fill" and record.get("symbol") == symbol
             and (not chosen or record.get("bar") == chosen.get("bar"))]
    fill = next((f for f in fills if f.get("outcome") == "filled"), fills[-1] if fills else None)

    if fill is not None and fill.get("outcome") == "filled":
        decision, reason = "filled", None
    elif candidate is None:
        decision, reason = "no_signal", None
    elif candidate.get("scheduled"):
        decision, reason = "scheduled_not_filled", fill.get("outcome") if fill else None
    else:
        decision, reason = "rejected", candidate.get("reason")

    detail = {**(candidate or {}), **(fill or {})}
    trade = None
    if decision == "filled":
        trade = next((t for t in result.get("trades") or ()
                      if t.get("symbol") == symbol and t.get("entry_date") == fill.get("bar")), None)
    return {
        "strategy": strategy,
        "symbol": symbol,
        "date": date,
        "decision": decision,
        "reason": reason,
        "allocator_reject_detail": (candidate or {}).get("allocator_reject_detail"),
        "signal_date": (candidate or chosen).get("source_setup_date_key"),
        "allocation_date": chosen.get("allocation_bar_date_key"),
        "selector_mode": chosen.get("selector_mode"),
        "score": candidate.get("score") if candidate else None,
        "rank": step.get("candidate_rank_strategy") if step else None,
        "candidates_ranked": len(steps),
        "cutoff_score": scheduled_steps[-1].get("score") if scheduled_steps else None,
        "scheduled_symbols": list(chosen.get("scheduled_symbols") or ()),
        "setup_skip": {
            "expression": getattr(program, "setup_skip", None),
            **{k: v for k, v in (candidate or {}).items() if k.startswith("setup_skip")},
        },
        "sizing": {k: v for k, v in detail.items() if k.startswith("sizing_")},
        "entry_stop": detail.get("entry_stop_price", detail.get("scheduled_stop_price")),
        "entry_limit": detail.get("entry_limit_price", detail.get("scheduled_limit_price")),
        "fill": {k: fill.get(k) for k in _FILL_KEYS} if fill else None,
        "blockers": {k: candidate[k] for k in _BLOCKER_KEYS if candidate and k in candidate},
        "exit": {
            "exit_rule": getattr(program, "exit_rule", None),
            "exit_stop": getattr(program, "exit_stop", None),
            "exit_limit": getattr(program, "exit_limit", None),
            "exit_date": trade.get("exit_date") if trade else None,
            "exit_price": trade.get("exit_price") if trade else None,
        },
        "trade": trade,
    }
