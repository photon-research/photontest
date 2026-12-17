"""Explain one trade entry of a saved run (X-IDEA-01).

Rebuilds the run from its frozen portfolio_config the way probe_service and
RunManager._run_core build the RunSpec, loads the same data, and asks the
photontest adapter to rerun it with a one-date allocator trace. Nothing is stored.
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


def explain_run_entry(portfolio_config: dict, *, strategy: str, symbol: str, date: str) -> dict:
    """Why ``strategy`` did or did not enter ``symbol`` on ``date`` in this run's config."""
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
