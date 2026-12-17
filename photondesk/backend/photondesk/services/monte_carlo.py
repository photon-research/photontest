"""Monte Carlo analysis service.

Every public method delegates resampling and statistics to ``photontest.research.monte_carlo``.
This layer owns job persistence and adapts the core schema for PhotonDesk.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone

import numpy as np


def import_mc_core():
    """Lazily import the research Monte-Carlo core.

    photontest is an OPTIONAL dependency of the backend (the package adapts to it being
    absent), so the import is deferred to call time.
    ``photontest.research.monte_carlo`` module."""
    from photontest.research import monte_carlo as core
    return core


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _original_rank(original_value: float, distribution: np.ndarray) -> dict:
    """Compute the percentile rank of the original value within the distribution."""
    below = np.count_nonzero(distribution < original_value)
    tied = np.count_nonzero(distribution == original_value)
    percentile = float((below + 0.5 * tied) / len(distribution) * 100)
    return {"value": float(original_value), "percentile": round(percentile)}


def _trade_contribution(t: dict, initial_capital: float) -> float:
    """Realized trade PnL as an account-return contribution."""
    if float(initial_capital) <= 0.0:
        raise ValueError("trade Monte Carlo requires positive initial_capital")
    if t.get("pnl") is None:
        raise ValueError("trade Monte Carlo requires realized dollar pnl on every trade")
    return float(t["pnl"]) / float(initial_capital)


_PCTL_KEYS = ("p5", "p25", "p50", "p75", "p95")


def _core_result_to_schema(core_result, initial_capital: float, original_curve: list) -> dict:
    """Reshape a core ``MonteCarloResult`` into PhotonDesk's MC result schema + ``risk_of_ruin``.

    The core reports compounded equity starting at 1.0; PhotonDesk curves are absolute dollars,
    so percentile fans are scaled by ``initial_capital``. ``risk_of_ruin`` (P(max drawdown >=
    threshold) over sims) and ``lag1_autocorr_mean`` are carried through unchanged."""
    percentile_curves = {
        k: [float(v) * float(initial_capital) for v in core_result.equity_percentiles.get(k, [])]
        for k in _PCTL_KEYS
    }

    # max-DD distribution (fractions) -> summary stats over its percentiles.
    dd = core_result.max_dd_percentiles
    fr = core_result.final_return_dist
    summary_stats = {
        "max_dd": {
            "mean": float(dd.get("mean", 0.0)),
            "median": float(dd.get("p50", 0.0)),
            "std": float(dd.get("std", 0.0)),
            "p5": float(dd.get("p5", 0.0)),
            "p25": float(dd.get("p25", 0.0)),
            "p75": float(dd.get("p75", 0.0)),
            "p95": float(dd.get("p95", 0.0)),
        },
        "final_return": {
            "mean": float(fr.get("mean", 0.0)),
            "median": float(fr.get("p50", 0.0)),
            "std": float(fr.get("std", 0.0)),
            "p5": float(fr.get("p5", 0.0)),
            "p25": float(fr.get("p25", 0.0)),
            "p75": float(fr.get("p75", 0.0)),
            "p95": float(fr.get("p95", 0.0)),
        },
    }

    original_arr = np.asarray(original_curve, dtype=float)
    if original_arr.size >= 2 and original_arr[0] > 0:
        peaks = np.maximum.accumulate(original_arr)
        original_max_dd = float(np.max((peaks - original_arr) / peaks))
        original_final_return = float(original_arr[-1] / original_arr[0] - 1.0)
    else:
        original_max_dd = 0.0
        original_final_return = 0.0
    max_dd_distribution = np.asarray(core_result.max_dd_distribution, dtype=float)
    final_return_distribution = np.asarray(core_result.final_return_distribution, dtype=float)

    return {
        "percentile_curves": percentile_curves,
        "original_curve": original_curve,
        # Path risk and final return are meaningful for every sample kind. Deliberately omit
        # trade-step Sharpe/CAGR: treating trades as 252 equally-spaced annual bars is invalid.
        "metric_distributions": {
            "max_dd": max_dd_distribution.tolist(),
            "final_return": final_return_distribution.tolist(),
        },
        "summary_stats": summary_stats,
        "original_rank": {
            "max_dd": _original_rank(original_max_dd, max_dd_distribution),
            **({"final_return": _original_rank(original_final_return, final_return_distribution)}
               if core_result.sample_kind != "trade" or core_result.method != "shuffle" else {}),
        },
        "risk_of_ruin": {str(k): float(v) for k, v in core_result.risk_of_ruin.items()},
        "lag1_autocorr_mean": float(core_result.lag1_autocorr_mean),
        # Descriptive core label (e.g. "block_bootstrap(block_size=5)"); kept distinct from the
        # job's canonical `method` so the response method stays the stored value.
        "core_method": core_result.method,
        "sample_kind": core_result.sample_kind,
        "transformation": core_result.transformation,
        "sample_descriptor": core_result.sample_descriptor,
    }


class MonteCarloService:
    def __init__(self, conn: sqlite3.Connection, *, run_store=None, experiment_store=None) -> None:
        self._conn = conn
        self._run_store = run_store
        self._experiment_store = experiment_store

    def create_job(
        self,
        job_id: str,
        run_id: str,
        job_type: str,
        method: str | None,
        config: dict,
    ) -> None:
        """Create an analysis job record in the database."""
        self._conn.execute(
            """INSERT INTO analysis_jobs
               (id, run_id, type, method, status, progress, config, created_at)
               VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)""",
            (job_id, run_id, job_type, method, json.dumps(config), _now_iso()),
        )
        self._conn.commit()

    def get_job(self, job_id: str) -> dict | None:
        """Fetch a job row as a dict."""
        row = self._conn.execute(
            "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_jobs(self, run_id: str) -> list[dict]:
        """List all analysis jobs for a run."""
        rows = self._conn.execute(
            "SELECT id, run_id, type, method, status, progress, duration_ms, created_at "
            "FROM analysis_jobs WHERE run_id = ? ORDER BY created_at DESC",
            (run_id,),
        ).fetchall()
        return [
            {
                "job_id": r["id"],
                "type": r["type"],
                "method": r["method"],
                "status": r["status"],
                "progress": r["progress"],
                "duration_ms": r["duration_ms"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def find_cached(
        self,
        run_id: str,
        job_type: str,
        method: str | None,
        config: dict,
    ) -> str | None:
        """Find a completed job with matching parameters. Returns job_id or None."""
        rows = self._conn.execute(
            "SELECT id, config FROM analysis_jobs "
            "WHERE run_id = ? AND type = ? AND method IS ? AND status = 'completed'",
            (run_id, job_type, method),
        ).fetchall()
        expected = {k: v for k, v in config.items() if k != "research_provenance"}
        for row in rows:
            stored = json.loads(row["config"] or "{}")
            stored.pop("research_provenance", None)
            if stored == expected:
                return row["id"]
        return None

    def _update_progress(self, job_id: str, progress: int) -> None:
        """Update job progress percentage."""
        self._conn.execute(
            "UPDATE analysis_jobs SET progress = ?, status = 'running' "
            "WHERE id = ? AND status IN ('pending', 'running')",
            (progress, job_id),
        )
        self._conn.commit()

    def is_cancelled(self, job_id: str) -> bool:
        row = self._conn.execute("SELECT status FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
        return bool(row and row["status"] == "cancelled")

    def cancel_job(self, job_id: str) -> bool:
        cursor = self._conn.execute(
            "UPDATE analysis_jobs SET status = 'cancelled' "
            "WHERE id = ? AND status IN ('pending', 'running')",
            (job_id,),
        )
        self._conn.commit()
        return cursor.rowcount == 1

    def recover_interrupted_jobs(self) -> int:
        cursor = self._conn.execute(
            "UPDATE analysis_jobs SET status = 'orphaned', "
            "error_message = 'PhotonDesk restarted before this analysis completed' "
            "WHERE status IN ('pending', 'running')"
        )
        self._conn.commit()
        return cursor.rowcount

    def _complete_job(self, job_id: str, result_data: dict, duration_ms: int) -> None:
        """Mark job as completed with result data."""
        row = self._conn.execute(
            "SELECT run_id, config FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        config = json.loads(row["config"]) if row and row["config"] else {}
        provenance = config.get("research_provenance")
        if provenance:
            from photontest.research.provenance import finalize_research_provenance
            result_data = dict(result_data)
            result_data["research_provenance"] = finalize_research_provenance(
                provenance, result_data
            )
        if self._experiment_store is not None and self._run_store is not None and row:
            run = self._run_store.get(row["run_id"])
            if run is not None:
                self._experiment_store.record_analysis(
                    experiment_type="monte_carlo",
                    workflow_id=job_id,
                    run=run,
                    config=config,
                    result=result_data,
                )
        self._conn.execute(
            "UPDATE analysis_jobs SET status = 'completed', progress = 100, "
            "result_data = ?, duration_ms = ? WHERE id = ? AND status IN ('pending', 'running')",
            (json.dumps(result_data), duration_ms, job_id),
        )
        self._conn.commit()

    def _fail_job(self, job_id: str, error: str, duration_ms: int) -> None:
        """Mark job as failed."""
        self._conn.execute(
            "UPDATE analysis_jobs SET status = 'failed', error_message = ?, duration_ms = ? "
            "WHERE id = ? AND status IN ('pending', 'running')",
            (error, duration_ms, job_id),
        )
        self._conn.commit()

    def _sample_descriptor(
        self,
        job_id: str,
        *,
        start: str | None,
        end: str | None,
        transformation: str,
    ) -> dict:
        row = self._conn.execute(
            "SELECT run_id FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        return {
            "role": "monte_carlo",
            "start": start,
            "end": end,
            "lineage": "persisted_run_result",
            "run_identity": row["run_id"] if row else None,
            "transformation": transformation,
        }

    def start_trade_shuffle(
        self,
        job_id: str,
        trades: list[dict],
        initial_capital: float,
        n_simulations: int,
        original_metrics: dict,
        seed: int | None = None,
    ) -> None:
        """Permute realized trade order through the canonical research kernel."""
        t0 = time.monotonic()
        self._update_progress(job_id, 0)

        try:
            if self.is_cancelled(job_id):
                return
            contributions = np.asarray(
                [_trade_contribution(t, initial_capital) for t in trades], dtype=float
            )
            core = import_mc_core()
            descriptor = self._sample_descriptor(
                job_id,
                start=str(trades[0].get("exit_date")) if trades else None,
                end=str(trades[-1].get("exit_date")) if trades else None,
                transformation="trade_pnl_contribution_order_permutation",
            )
            result_obj = core.monte_carlo_trades(
                contributions,
                method="shuffle",
                n_sims=int(n_simulations),
                seed=int(seed or 0),
                sample_descriptor=descriptor,
            )
            original_curve = (
                float(initial_capital)
                * np.concatenate(([1.0], 1.0 + np.cumsum(contributions)))
            ).tolist()
            result = _core_result_to_schema(result_obj, initial_capital, original_curve)

            duration_ms = int((time.monotonic() - t0) * 1000)
            self._complete_job(job_id, result, duration_ms)

        except Exception as e:
            duration_ms = int((time.monotonic() - t0) * 1000)
            self._fail_job(job_id, str(e), duration_ms)

    def start_block_bootstrap(
        self,
        job_id: str,
        equity_series: dict,
        initial_capital: float,
        n_simulations: int,
        original_metrics: dict,
        block_size: int | None = None,
        seed: int | None = None,
    ) -> None:
        """Run block (stationary) bootstrap via the research core. Synchronous; updates DB.

        Resamples blocks of consecutive per-bar returns (preserving serial structure) from the
        portfolio equity curve and reports the core's percentile fan, max-DD/final-return summary,
        and ``risk_of_ruin``. ``block_size=1`` reduces to iid; ``None`` lets the core default to
        ``round(sqrt(n))``."""
        t0 = time.monotonic()
        self._update_progress(job_id, 0)
        try:
            curves = equity_series.get("curves", {})
            portfolio_curve = curves.get("Portfolio", curves.get("Combined", []))
            portfolio_arr = np.array(portfolio_curve, dtype=float)
            if len(portfolio_arr) < 2:
                raise ValueError("Equity series too short for block bootstrap")

            daily_returns = np.diff(portfolio_arr) / portfolio_arr[:-1]
            effective_block_size = (
                int(block_size)
                if block_size is not None
                else max(1, int(round(np.sqrt(len(daily_returns)))))
            )

            core = import_mc_core()
            result_obj = core.monte_carlo_returns(
                daily_returns,
                block_size=effective_block_size,
                n_sims=int(n_simulations),
                seed=int(seed or 0),
                sample_kind="return",
                sample_descriptor=self._sample_descriptor(
                    job_id,
                    start=str(equity_series.get("dates", [None])[0]) if equity_series.get("dates") else None,
                    end=str(equity_series.get("dates", [None])[-1]) if equity_series.get("dates") else None,
                    transformation=(
                        "iid_return_bootstrap" if effective_block_size == 1
                        else "block_return_bootstrap"
                    ),
                ),
            )

            original_curve = (
                [float(initial_capital)]
                + (float(initial_capital) * np.cumprod(1.0 + daily_returns)).tolist()
            )
            result = _core_result_to_schema(result_obj, initial_capital, original_curve)

            duration_ms = int((time.monotonic() - t0) * 1000)
            self._complete_job(job_id, result, duration_ms)
        except Exception as e:
            duration_ms = int((time.monotonic() - t0) * 1000)
            self._fail_job(job_id, str(e), duration_ms)

    def start_returns_bootstrap(
        self,
        job_id: str,
        equity_series: dict,
        initial_capital: float,
        n_simulations: int,
        original_metrics: dict,
        seed: int | None = None,
    ) -> None:
        """IID-bootstrap persisted per-bar returns through the canonical research kernel."""
        t0 = time.monotonic()
        self._update_progress(job_id, 0)

        try:
            # Extract portfolio equity curve
            curves = equity_series.get("curves", {})
            portfolio_curve = curves.get("Portfolio", curves.get("Combined", []))
            portfolio_arr = np.array(portfolio_curve, dtype=float)

            if len(portfolio_arr) < 2:
                raise ValueError("Equity series too short for bootstrap")

            daily_returns = np.diff(portfolio_arr) / portfolio_arr[:-1]
            if self.is_cancelled(job_id):
                return
            core = import_mc_core()
            result_obj = core.monte_carlo_returns(
                daily_returns,
                block_size=1,
                n_sims=int(n_simulations),
                seed=int(seed or 0),
                sample_kind="return",
                sample_descriptor=self._sample_descriptor(
                    job_id,
                    start=str(equity_series.get("dates", [None])[0]) if equity_series.get("dates") else None,
                    end=str(equity_series.get("dates", [None])[-1]) if equity_series.get("dates") else None,
                    transformation="iid_return_bootstrap",
                ),
            )
            original_curve = (
                [float(initial_capital)]
                + (float(initial_capital) * np.cumprod(1.0 + daily_returns)).tolist()
            )
            result = _core_result_to_schema(result_obj, initial_capital, original_curve)

            duration_ms = int((time.monotonic() - t0) * 1000)
            self._complete_job(job_id, result, duration_ms)

        except Exception as e:
            duration_ms = int((time.monotonic() - t0) * 1000)
            self._fail_job(job_id, str(e), duration_ms)
