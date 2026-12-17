"""Pure, picklable sweep combo compute — the unit shipped to worker processes.

`run_combo(run_id, portfolio_config)` runs ONE independent backtest and returns a
plain-dict payload (no DB, no event publishing, no engine objects). It mirrors the
exact spec construction in ``RunManager._run_core`` so a combo computed in a worker
process is identical to one computed inline. Everything it accepts (a config dict)
and returns (JSON-serializable dict) is picklable, so it crosses the spawn-process
boundary cleanly. All persistence (run_store) and event publishing stay in the
parent process — the worker is side-effect free.

This module must be importable in a fresh ``spawn`` interpreter (it is a normal
package module, not defined inside a closure/test), which is what makes it a valid
``ProcessPoolExecutor`` target.
"""

from __future__ import annotations

import time
import traceback
from types import SimpleNamespace
from typing import Any


def _build_spec(adapter, portfolio_config: dict):
    """Construct the RunSpec exactly as RunManager._run_core does (single source of truth)."""
    from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE
    from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance

    pc = adapter.PortfolioConfig.from_dict(portfolio_config)
    data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)
    engine_options = dict(portfolio_config.get("engine_options", {}))
    engine_options["use_portfolio_config"] = True
    engine_options["portfolio_config_json"] = pc.to_json()
    engine_options.setdefault("engine", DEFAULT_ENGINE)
    benchmark = portfolio_config.get("benchmark_source")
    if benchmark:
        engine_options["benchmark_source"] = benchmark

    spec = adapter.RunSpec(
        portfolio_name=pc.name,
        data_source=pc.data_source,
        start_date=pc.start_date,
        end_date=pc.end_date,
        initial_capital=pc.initial_capital,
        engine_options=engine_options,
        data_provenance=data_provenance,
    )
    return spec, provenance_warnings


def run_combo(run_id: str, portfolio_config: dict) -> dict[str, Any]:
    """Run one sweep combo and return a picklable result payload.

    Returns a dict with:
      - status: "completed" | "failed"
      - metrics, equity_series, trades, duration_ms  (on success)
      - error  (on failure)

    Never raises: failures are captured into the payload so the parent records the
    run as failed (a worker exception would otherwise poison the pool result).
    """
    # Import inside the function so this module stays import-light for the parent
    # and so the heavy engine import happens in the worker interpreter.
    from photondesk.services.run_manager import (
        _equity_series_from_result_model, _import_adapter, _normalize_trades,
    )

    t0 = time.monotonic()
    try:
        adapter = _import_adapter()
        spec, provenance_warnings = _build_spec(adapter, portfolio_config)
        result_model = adapter.run_full_backtest(run_id, spec)  # default no-op emit
        duration_ms = int((time.monotonic() - t0) * 1000)
        equity_series = _equity_series_from_result_model(result_model)
        trades = _normalize_trades(result_model.trades)
        from photondesk.services.run_receipt import build_run_receipt
        receipt = build_run_receipt(
            run_id,
            portfolio_config,
            spec,
            SimpleNamespace(
                portfolio_metrics=result_model.portfolio_metrics,
                equity_dates=result_model.equity_dates,
                equity_curves=result_model.equity_curves,
                trades=trades,
            ),
            warnings=provenance_warnings,
        )
        return {
            "status": "completed",
            "metrics": result_model.portfolio_metrics,
            "equity_series": equity_series,
            "trades": trades,
            "duration_ms": duration_ms,
            "warnings": provenance_warnings,
            "receipt": receipt,
        }
    except Exception as e:
        duration_ms = int((time.monotonic() - t0) * 1000)
        error_msg = str(e)
        if "No module named" in error_msg:
            error_msg = (
                "photontest is not installed. Install with: pip install -e '.[gui]'. "
                f"Original error: {error_msg}"
            )
        return {
            "status": "failed",
            "error": error_msg,
            "traceback": traceback.format_exc(),
            "duration_ms": duration_ms,
        }
