"""Picklable fake sweep-combo workers for parallel-sweep tests.

These must live in an importable module (not inside a test function) so a spawn
worker process can import them. They stand in for the real
`photondesk.services.sweep_worker.run_combo` (which would spin up the heavy engine
in each subprocess) while still exercising the real ProcessPoolExecutor path.
"""

from __future__ import annotations

import os
import time
from typing import Any


def pid_worker(run_id: str, portfolio_config: dict) -> dict[str, Any]:
    """Deterministic compute that tags its result with the worker PID.

    Sleeps briefly so worker execution remains observable under process-pool
    startup and scheduling differences.
    """
    time.sleep(0.05)
    mp = portfolio_config.get("strategies", [{}])[0].get("max_positions", 0)
    metric = float(mp)
    return {
        "status": "completed",
        "metrics": {"Sharpe": metric, "pid": os.getpid()},
        "equity_series": {"dates": ["2020-01-01"], "curves": {"Combined": [1.0]}, "drawdowns": {}},
        "trades": [],
        "duration_ms": 1,
    }


def deterministic_worker(run_id: str, portfolio_config: dict) -> dict[str, Any]:
    """Pure deterministic compute (no PID, no sleep) for serial==parallel parity."""
    mp = portfolio_config.get("strategies", [{}])[0].get("max_positions", 0)
    metric = float(mp) * 1.5
    return {
        "status": "completed",
        "metrics": {"Sharpe": metric},
        "equity_series": {"dates": ["2020-01-01"], "curves": {"Combined": [1.0 + metric]}, "drawdowns": {}},
        "trades": [{"symbol": "SPY", "pnl": metric}],
        "duration_ms": 1,
    }


def objective_eq_max_positions_worker(run_id: str, portfolio_config: dict) -> dict[str, Any]:
    """Sharpe == max_positions, with a small sleep so concurrent sweeps interleave.

    Used by the research-integrity 2.4.a regression: two sweeps with DISJOINT
    max_positions ranges must report their OWN best. The brief sleep guarantees
    both sweeps are genuinely in flight at the same time on the shared service
    instance, so a shared ``_best`` singleton would corrupt one of them.
    """
    time.sleep(0.02)
    mp = portfolio_config.get("strategies", [{}])[0].get("max_positions", 0)
    metric = float(mp)
    return {
        "status": "completed",
        "metrics": {"Sharpe": metric},
        "equity_series": {"dates": ["2020-01-01"], "curves": {"Combined": [1.0]}, "drawdowns": {}},
        "trades": [],
        "duration_ms": 1,
    }


def cancel_probe_worker(run_id: str, portfolio_config: dict) -> dict[str, Any]:
    """Slow deterministic compute so a sweep can be cancelled mid-flight.

    The sleep keeps later combos in the ``pending`` state long enough for the
    2.4.e cancel-cascade regression to flip the sweep to ``cancelled`` before all
    children have started/finished.
    """
    time.sleep(0.15)
    mp = portfolio_config.get("strategies", [{}])[0].get("max_positions", 0)
    return {
        "status": "completed",
        "metrics": {"Sharpe": float(mp)},
        "equity_series": {"dates": ["2020-01-01"], "curves": {"Combined": [1.0]}, "drawdowns": {}},
        "trades": [],
        "duration_ms": 1,
    }
