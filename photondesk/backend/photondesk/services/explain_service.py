"""Explain one trade entry of a saved run (X-IDEA-01).

An ordinary run is rebuilt from its frozen portfolio_config the way probe_service and
RunManager._run_core build the RunSpec, and rerun with a one-date allocator trace.
A script run answers from its trades and its refused entries; when the run did not
record refusals, the script is rerun once to get them. Nothing is stored.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if math.isfinite(number) else None


_NO_DETAIL = {
    "reason": None, "note": None, "allocator_reject_detail": None, "signal_date": None, "allocation_date": None,
    "score": None, "rank": None, "candidates_ranked": 0, "cutoff_score": None, "setup_skip": {}, "sizing": {}, "entry_stop": None,
    "entry_rule": None, "entry_limit": None, "fill": None, "blockers": {},
    "exit": {"exit_rule": None, "exit_stop": None, "exit_limit": None, "exit_price": None},
}


def explain_run_entry(run, *, strategy: str, symbol: str, date: str, trade_index: int | None = None,
                      refused: list | None = None, source_text: str | None = None, origin_path: str | None = None) -> dict:
    """Why ``strategy`` did or did not enter ``symbol`` on ``date`` in this run.

    ``trade_index`` picks one of a script run's several entries that day (without it, the first).
    ``refused`` is the run's saved refusal log; ``source_text`` and ``origin_path`` are a script run's own text and
    file. Only what is recorded is said: a day without a trade, a held position or a refusal is ``"not_recorded"``.
    """
    days = [str(day)[:10] for day in (run.equity_series or {}).get("dates") or []]

    def day(trade: dict, side: str) -> str:
        value = trade.get(f"{side}_date_idx", trade.get(f"{side}_date"))
        return days[int(value)] if isinstance(value, (int, float)) else str(value)[:10]

    trades = [trade for _, trade in sorted(enumerate(run.trades or []), key=lambda item: item[0] != trade_index)
              if trade.get("strategy_name") == strategy and trade.get("symbol") == symbol]
    held = next((trade for trade in trades if day(trade, "entry") < date < day(trade, "exit")), None)
    holding = {} if held is None else {
        "decision": "already_held", "trade": held, "note": f"Held from {day(held, 'entry')} to {day(held, 'exit')}."}

    if run.portfolio_config:
        answer = _explain_config_run(run.portfolio_config, strategy=strategy, symbol=symbol, date=date)
        return _json_safe({**answer, **holding}) if answer["decision"] == "no_signal" else answer
    if run.kind != "rts_test":
        raise ValueError("This run has no trades to explain")
    if date not in days:
        raise ValueError(f"{date} is not a bar of this run")
    answer = {**_NO_DETAIL, "strategy": strategy, "symbol": symbol, "date": date, "trade": None}
    trade = next((trade for trade in trades if day(trade, "entry") == date), None)
    if trade is not None:
        shares, entry = trade.get("quantity"), trade.get("entry_price")
        rules = _rules(run, strategy, source_text, origin_path)
        return _json_safe({
            **answer, "decision": "filled", "allocation_date": date, "trade": trade,
            "entry_rule": rules.get("EntrySetup"),
            "sizing": {"sizing_final_shares": shares},
            "fill": {"outcome": "filled", "filled_shares": shares, "exec_price": entry},
            "exit": {**answer["exit"], "exit_rule": rules.get("ExitRule"), "exit_price": trade.get("exit_price")},
        })
    if holding:
        return _json_safe({**answer, **holding})
    if refused is None:
        refused = _rerun_refusals(run, source_text or "", origin_path or "")
    refusal = next((row for row in refused if str(row.get("date"))[:10] == date and row.get("strategy") == strategy
                    and row.get("symbol") == symbol), None)
    if refusal is not None:
        return _json_safe({**answer, "decision": "rejected", "allocation_date": date, "reason": refusal["cap_name"],
                           "blockers": {str(refusal["cap_owner_type"]): refusal["cap_owner"]}})
    note = "No trade and no refusal is recorded for this day. The run does not record why."
    if refused and refused[-1].get("truncated"):
        note += f" The refusal list is full: it ends on {str(refused[-2]['date'])[:10]}."
    return {**answer, "decision": "not_recorded", "note": note}


def _rules(run, strategy: str, source_text: str | None, origin_path: str | None) -> dict:
    """The strategy's items with its templates' under them. {} when the script no longer reads as it ran: the trade is
    still shown."""
    from photontest.rts_import import _resolve_effective_strategies
    from photontest.rts_variants import _snapshot, _source_hash

    try:
        _, script, _, files = _snapshot(origin_path or "script.rts", source_text or "", (run.rts or {}).get("bindings"))
    except (OSError, ValueError):
        return {}
    if len(files) > 1 and _source_hash(files) != (run.rts or {}).get("resolved_source_sha256"):
        return {}  # an included file may have changed after the run
    return next((s.fields for s in _resolve_effective_strategies(script, [], lower=False) if s.name == strategy), {})


def _rerun_refusals(run, source_text: str, origin_path: str) -> list[dict]:
    """The refusal log of the same script on the same bars, from one rerun that writes no files."""
    from photondesk.services.bars_service import price_file_changed, same_prices, script_inputs
    from photontest.rts_variants import run_variant

    inputs = script_inputs(run, source_text, origin_path)
    used = run.rts["data_used"]
    if price_file_changed(used):
        raise ValueError(f"The price file changed after this run: {used['source']}. Run the script again to use it.")
    rerun = run_variant({"variant_id": run.id, "path": origin_path, "unit": {"kind": "portfolio"},
                         "execution_text": inputs.pop("source_text"), **inputs})
    if rerun["status"] != "completed":
        raise ValueError(f"The script could not be run again: {rerun['error']}")
    if not same_prices(used, rerun["data_used"]):
        raise ValueError("The prices changed after this run. Run the script again.")
    return rerun["refused_entries"]


def _explain_config_run(portfolio_config: dict, *, strategy: str, symbol: str, date: str) -> dict:
    from photontest.app_services.adapters.photontest_adapter import (
        explain_backtest_entry,
        load_data,
        load_timeframe_sources,
    )
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE
    from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance

    pc = PortfolioConfig.from_dict(dict(portfolio_config))
    data_provenance, _ = check_portfolio_data_provenance(pc)
    engine_options = dict(portfolio_config.get("engine_options", {}))
    engine_options["use_portfolio_config"] = True
    engine_options["portfolio_config_json"] = pc.to_json()
    engine_options.setdefault("engine", DEFAULT_ENGINE)
    spec = RunSpec(
        portfolio_name=pc.name,
        data_source=pc.data_source,
        start_date=pc.start_date,
        end_date=pc.end_date,
        initial_capital=pc.initial_capital,
        engine_options=engine_options,
        data_provenance=data_provenance,
    )
    data = load_data(spec, portfolio_config=pc)
    if data is None or getattr(data, "empty", True):
        raise ValueError("No data loaded for the configured data source / date range")
    timeframe_sources = load_timeframe_sources(spec)
    if timeframe_sources:
        spec = replace(spec, engine_options={**engine_options, "tf_data": timeframe_sources})
    return _json_safe(explain_backtest_entry(spec, data, pc, strategy=strategy, symbol=symbol, date=date))
