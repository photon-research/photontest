"""Walk-forward analysis service — fixed-parameter OOS validation, plus a true-WFO route.

One of **three** walk-forward modules in this repo, which are three different products
rather than three implementations of one. Naming them explicitly because a review counted
their combined line totals as "duplicated financial statistics" and nearly deleted two of
them:

- ``photontest/research/walk_forward.py`` — **true walk-forward optimization**: re-optimizes
  parameters per in-sample window, freezes the winner, scores it out-of-sample. The canonical
  implementation; this module's true-WFO route delegates to it rather than reimplementing it.
- ``photontest/app_services/services/walk_forward.py`` — **post-hoc stability analysis** of
  an already-completed equity curve. Nothing is re-optimized and the engine is not re-run.
- this module — **fixed-parameter OOS validation** (re-run one parameter set forward across
  windows) with persistence, plus the delegating true-WFO route.

R8: the bar-count window arithmetic all three needed is now owned once by
``photontest.research.walk_forward.bar_count_window_bounds``; ``compute_windows`` and
``windows_from_spec`` below are projections of it.
"""

from __future__ import annotations

import copy
import json
import hashlib
import math
import sqlite3
import time
import uuid
import warnings
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE

from photondesk.services.research_core import import_research
from photondesk.services.run_manager import _import_adapter

# Match the canonical research WFO warmup default so the legacy fixed-parameter route does not
# accidentally score cold indicator state. A caller may override this with portfolio warmup_bars.
FIXED_PARAM_WFO_WARMUP_BARS = 60

FIXED_PARAM_WFO_BANNER = (
    "This re-runs fixed parameters out-of-sample. True walk-forward optimization "
    "re-optimizes each in-sample window."
)

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- core-research bridges for the true-WFO path (lazy: photontest stays out of module scope) ---


def _resolve_objective(objective):
    """Resolve a GUI objective string (preset name or raw metric key) to the core ObjectiveFn.

    A callable passes straight through (the core's ``resolve_objective`` honours that), so the spy
    tests can also hand a callable. Lazy-imports the core so the backend boots without photontest."""
    if callable(objective):
        return objective
    from photontest.research.optimizer import resolve_objective
    return resolve_objective(objective)


def _window_bounds(
    total_bars: int,
    in_sample_bars: int,
    oos_bars: int,
    step_bars: int | None,
    *,
    anchored: bool,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """R8: the core's single owner of walk-forward window arithmetic.

    Resolved with a function-local import, the same idiom as ``_resolve_objective`` above, and
    deliberately **not** through ``import_research()``. Window arithmetic is pure integer
    index maths with no relationship to the optimizer, so routing it through that namespace
    coupled a trivial computation to a heavy optional dependency — and to every test that
    substitutes a partial research double. Doing so broke the legacy fixed-parameter path,
    because a spy namespace providing only ``optimize`` raised AttributeError that the
    caller's ``except`` turned into a silently failed job.
    """
    from photontest.research.walk_forward import bar_count_window_bounds
    return bar_count_window_bounds(
        total_bars, in_sample_bars, oos_bars, step_bars, anchored=anchored
    )


def _param_targets(param_space: dict) -> dict[str, str]:
    """Route each param key to ``"engine_option"`` | ``"strategy_var"`` via the core
    ``parse_param_target`` (``strategy.<id>.<var>`` -> strategy var, else engine option), so the
    build fn applies a swept ``strategy.m.side`` to the strategy's ``vars`` rather than the engine."""
    from photontest.research.types import parse_param_target
    return {key: parse_param_target(key).kind for key in (param_space or {})}


def _bind_managed_timeframe_sources(build, timeframe_sources: dict):
    """Bind resolved child frames to each candidate without changing saved config.

    ``make_build_fn`` deliberately keeps the portfolio snapshot JSON-safe so it can
    resolve each candidate's identity.  Resolved managed frames therefore belong in
    the candidate's runtime options, after that builder has completed.  The mapping
    is shared across candidates; only each candidate's options dictionary is copied.
    """
    if not timeframe_sources:
        return build

    def build_with_sources(config):
        candidate = build(config)
        runtime_options = {**(candidate.options or {}), "tf_data": timeframe_sources}
        return replace(candidate, options=runtime_options)

    return build_with_sources


def _is_oos_pair(is_metrics: dict | None, oos_metrics: dict | None) -> dict:
    """Group IS/OOS metric dicts into the §5.1 ``{metric: {"is": .., "oos": ..}}`` shape, JSON-safe,
    via the core reporting helper (single source of truth for the pairing convention)."""
    from photontest.research.reporting import is_oos_metrics
    return is_oos_metrics(is_metrics or {}, oos_metrics or {})


def _serialize_wfo(res) -> dict:
    """JSON-safe serialization of a core ``WFOResult`` for the PhotonDesk true-WFO surface.

    Per window: ``best_config`` (the IS-chosen winner), ``is_objective``, IS/OOS date ranges, a §5.1
    ``metrics`` block pairing the full IS/OOS metric sets grouped by metric name, and ``wfe`` (OOS
    objective / IS objective). Plus the hypothetical independent-window index (absent for overlap), the param history,
    ``wfe_mean`` (mean WFE across OK windows), and the read-only stability report."""
    from photontest.research.wfo_report import wfo_stability_report

    windows = []
    for w in res.windows:
        windows.append({
            "window_number": int(w.index),
            "status": w.status,
            "best_config": dict(w.best_config) if w.best_config else None,
            "is_objective": w.is_objective,
            "is_date_range": [str(x) for x in w.is_date_range],
            "oos_date_range": [str(x) for x in w.oos_date_range],
            "oos_return": w.oos_return,
            "oos_opening_equity": getattr(w, "oos_opening_equity", None),
            # §5.1: paired IS/OOS metrics grouped by metric name (never OOS-only).
            "metrics": _is_oos_pair(getattr(w, "is_metrics", None), getattr(w, "oos_metrics", None)),
            "wfe": getattr(w, "wfe", None),
        })
    # P2.9: persist the EXACT integer index windows the core actually used so the GUI's bar-count
    # request (in_sample_bars/oos_bars/step_bars) is visibly honored, not silently dropped.
    windows_used = getattr(res, "windows_used", None)
    aggregate_status = getattr(
        res, "aggregate_status", "hypothetical_independent_window_index"
    )
    aggregate_available = aggregate_status == "hypothetical_independent_window_index"
    return {
        "n_windows": int(res.n_windows),
        "anchored": bool(res.anchored),
        "cancelled": bool(getattr(res, "cancelled", False)),
        "windows": windows,
        "windows_used": [
            {"is_idx": list(w["is_idx"]), "oos_idx": list(w["oos_idx"])}
            for w in windows_used
        ] if windows_used else None,
        "param_history": [dict(c) for c in (res.param_history or [])],
        "oos_equity": ({
            "dates": [str(d) for d in (res.oos_dates or [])],
            "values": [float(v) for v in (res.oos_equity or [])],
        } if aggregate_available else None),
        "wfe_mean": getattr(res, "mean_wfe", None),
        "interpretation": getattr(res, "interpretation", "independent_window_diagnostic"),
        "aggregate_status": aggregate_status,
        "aggregate_reason": getattr(res, "aggregate_reason", None),
        "aggregate_opening_equity": getattr(res, "aggregate_opening_equity", None),
        "stability": wfo_stability_report(res),
    }


def compute_windows(
    dates: list[str],
    in_sample_bars: int,
    oos_bars: int,
    step_bars: int,
) -> list[dict]:
    """Generate walk-forward window definitions from a date array.

    Raises ValueError if the number of windows would exceed 50.
    Returns empty list if data is too short for even one window.
    """
    total_bars = len(dates)
    # R8: same single owner as `windows_from_spec`, projected into date strings. This window
    # set is always ROLLING (never anchored) — the GUI's date-range view expects a moving IS
    # start — which is the one substantive difference from that function.
    if int(in_sample_bars) < 1 or int(oos_bars) < 1:
        return []
    if int(in_sample_bars) + int(oos_bars) > total_bars:
        return []
    bounds = _window_bounds(
        total_bars, int(in_sample_bars), int(oos_bars), step_bars, anchored=False
    )
    windows = [
        {
            "window_number": i + 1,
            "is_start": dates[is_lo],
            "is_end": dates[is_hi],
            "oos_start": dates[oos_lo],
            "oos_end": dates[oos_hi],
            "oos_start_idx": oos_lo,
            "oos_end_idx": oos_hi,
        }
        for i, ((is_lo, is_hi), (oos_lo, oos_hi)) in enumerate(bounds)
    ]

    if len(windows) > 50:
        # Calculate minimum step_bars to stay under 50
        total_oos_range = total_bars - in_sample_bars - oos_bars
        min_step = max(1, math.ceil(total_oos_range / 49))
        raise ValueError(
            f"Too many windows ({len(windows)}). Increase step_bars to at least {min_step}."
        )

    return windows


def windows_from_spec(
    dates: list,
    in_sample_bars: int,
    oos_bars: int,
    step_bars: int | None = None,
    anchored: bool = True,
) -> list[dict]:
    """Bridge the GUI's bar-count walk-forward config to integer index ranges, RealTest-style.

    Returns one ``{"is_idx": (lo, hi), "oos_idx": (lo, hi)}`` per window (inclusive bounds into the
    ``dates`` array). With ``anchored=True`` the IS range expands from index 0 each window (the
    expanding window); ``anchored=False`` rolls a fixed ``in_sample_bars``-wide IS window forward.
    ``step_bars`` defaults to ``oos_bars`` (non-overlapping OOS blocks). This is the bar-count bridge
    the core's even ``n_windows`` split does not express — the GUI surfaces in/oos bar counts, so a
    consumer that needs explicit windows derives them here.

    R8: this is now a projection of `photontest.research.walk_forward.bar_count_window_bounds`,
    not a second implementation. It previously duplicated that loop with identical arithmetic
    and identical variable names, so the two could have drifted apart silently.
    """
    total = len(dates)
    # The core raises when the timeline is too short; this surface has always returned an
    # empty list instead, and callers rely on that. Guarding here keeps the difference at
    # the boundary rather than parameterizing the shared arithmetic.
    if int(in_sample_bars) < 1 or int(oos_bars) < 1:
        return []
    if int(in_sample_bars) + int(oos_bars) > total:
        return []
    bounds = _window_bounds(
        total, int(in_sample_bars), int(oos_bars), step_bars, anchored=bool(anchored)
    )
    return [{"is_idx": is_idx, "oos_idx": oos_idx} for is_idx, oos_idx in bounds]


def concatenate_oos_equity(
    segments: list[tuple[list[str], list[float]]],
    initial_capital: float,
) -> tuple[list[str], list[float]]:
    """Stitch OOS equity segments end-to-end with rescaling.

    Each segment is rescaled so it starts where the previous one ended.
    """
    if not segments:
        return [], []

    combined_dates: list[str] = []
    combined_values: list[float] = []
    scale_factor = initial_capital

    for seg_dates, seg_values in segments:
        if not seg_values or seg_values[0] == 0:
            continue
        segment_scale = scale_factor / seg_values[0]
        scaled = [v * segment_scale for v in seg_values]
        combined_dates.extend(seg_dates)
        combined_values.extend(scaled)
        scale_factor = scaled[-1]

    return combined_dates, combined_values


def compute_efficiency_ratios(wf_metrics: dict, full_metrics: dict) -> dict:
    """Compute WF efficiency ratios (WF / full-sample).

    For MaxDD, ratio is abs(full_maxdd) / abs(wf_maxdd) so that
    worse WF drawdown => ratio < 1.
    """
    ratios = {}
    for metric in ["sharpe", "cagr"]:
        full_val = full_metrics.get(metric, 0.0)
        wf_val = wf_metrics.get(metric, 0.0)
        if full_val != 0:
            ratios[metric] = round(wf_val / full_val, 4)
        else:
            ratios[metric] = 0.0

    # MaxDD: larger absolute drawdown is worse, so invert the ratio
    full_dd = abs(full_metrics.get("max_dd", 0.0))
    wf_dd = abs(wf_metrics.get("max_dd", 0.0))
    if wf_dd != 0:
        ratios["max_dd"] = round(full_dd / wf_dd, 4)
    else:
        ratios["max_dd"] = 0.0

    return ratios


def _bar_times(dates: list) -> list:
    """Comparable bar timestamps; a day key would also match earlier bars of an intraday day."""
    import pandas as pd

    return list(pd.to_datetime([str(d) for d in dates], format="ISO8601", utc=True))


def _compute_wf_metrics(
    equity_values: list[float], n_bars: int, *, equity_series: dict | None = None, dates: list | None = None
) -> dict:
    """Compute basic metrics from a walk-forward equity curve.

    Sharpe and max drawdown come from ``photontest.metrics.curve_metrics`` so this
    surface cannot drift from the canonical definitions. The previous local
    implementation used ``ddof=0``, accepted two observations, and divided without
    guarding non-positive prior equity.

    Published units are unchanged: ``max_dd`` stays a negative fraction and values stay
    rounded to four decimals. ``n_observations`` and ``insufficient_sample`` are added
    so a short window is no longer indistinguishable from a genuine zero.
    """
    timing = equity_series or {}
    if timing.get("is_intraday") and equity_values:
        from photondesk.services.run_stats import intraday_bar_fields
        from photontest.metrics.intraday_aggregation import aggregate_results_to_daily

        reporting = {**timing, "dates": dates}
        aggregated = aggregate_results_to_daily({
            "equity_curve": equity_values,
            "initial_capital": equity_values[0],
            "is_intraday": True,
            "bars_per_session": timing.get("bars_per_session"),
            **intraday_bar_fields(reporting),
        })
        equity_values = list(aggregated["equity_curve"])
        n_bars = len(equity_values)
    if len(equity_values) < 2:
        return {
            "sharpe": 0.0,
            "cagr": 0.0,
            "max_dd": 0.0,
            "total_return": 0.0,
            "n_observations": 0,
            "insufficient_sample": True,
        }

    from photontest.metrics.calculator import calendar_periods_per_year
    from photontest.metrics.curve_metrics import curve_metrics

    if timing.get("is_intraday"):
        from photondesk.services.run_stats import intraday_bar_fields

        bars = intraday_bar_fields({**timing, "dates": dates})
    else:
        bars = {"bar_dates": dates}
    # The engine's calendar rule (Wave D2): 365 when the data trades on weekends, else trading_days_per_year.
    periods_per_year = calendar_periods_per_year(bars.get("bar_dates"), timing.get("trading_days_per_year"),
                                                 bars.get("session_labels"))
    arr = np.array(equity_values, dtype=float)
    canonical = curve_metrics(arr.tolist(), periods_per_year=periods_per_year)

    # CAGR stays local: it is a function of the window's bar count, not of the curve
    # alone, so it is not part of the canonical curve contract.
    total_return = arr[-1] / arr[0] - 1.0 if arr[0] > 0 else 0.0
    years = n_bars / periods_per_year
    if years > 0 and arr[0] > 0 and arr[-1] > 0:
        cagr = float((arr[-1] / arr[0]) ** (1.0 / years) - 1.0)
    else:
        cagr = 0.0

    return {
        "sharpe": round(canonical.sharpe, 4),
        "cagr": round(cagr, 4),
        "max_dd": round(canonical.max_dd_signed_fraction, 4),
        "total_return": round(float(total_return), 4),
        "n_observations": canonical.n_observations,
        "insufficient_sample": canonical.insufficient_sample,
    }


class WalkForwardService:
    def __init__(self, conn: sqlite3.Connection, *, run_store=None, experiment_store=None) -> None:
        self._conn = conn
        self._run_store = run_store
        self._experiment_store = experiment_store

    def create_job(
        self,
        job_id: str,
        run_id: str,
        config: dict,
    ) -> None:
        """Create a walk-forward analysis job record."""
        self._conn.execute(
            """INSERT INTO analysis_jobs
               (id, run_id, type, method, status, progress, config, created_at)
               VALUES (?, ?, 'walk_forward', NULL, 'pending', 0, ?, ?)""",
            (job_id, run_id, json.dumps(config), _now_iso()),
        )
        self._conn.commit()

    def get_job(self, job_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        return dict(row) if row else None

    def find_cached(self, run_id: str, config: dict) -> str | None:
        rows = self._conn.execute(
            "SELECT id, config FROM analysis_jobs "
            "WHERE run_id = ? AND type = 'walk_forward' AND status = 'completed'",
            (run_id,),
        ).fetchall()
        expected = {k: v for k, v in config.items() if k != "research_provenance"}
        for row in rows:
            stored = json.loads(row["config"] or "{}")
            stored.pop("research_provenance", None)
            if stored == expected:
                return row["id"]
        return None

    def _update_progress(self, job_id: str, progress: int) -> None:
        self._conn.execute(
            "UPDATE analysis_jobs SET progress = ?, status = 'running' "
            "WHERE id = ? AND status IN ('pending', 'running')",
            (progress, job_id),
        )
        self._conn.commit()

    def _job_status(self, job_id: str) -> str | None:
        row = self._conn.execute("SELECT status FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
        return str(row["status"]) if row else None

    def cancel_job(self, job_id: str) -> bool:
        cursor = self._conn.execute(
            "UPDATE analysis_jobs SET status = 'cancelled' "
            "WHERE id = ? AND type = 'walk_forward' "
            "AND status IN ('pending', 'running')",
            (job_id,),
        )
        self._conn.commit()
        return cursor.rowcount == 1

    def _complete_job(self, job_id: str, result_data: dict, duration_ms: int) -> None:
        row = self._conn.execute(
            "SELECT run_id, config FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        config = json.loads(row["config"]) if row and row["config"] else {}
        provenance = config.get("research_provenance")
        if provenance:
            from photontest.research.provenance import finalize_research_provenance
            result_data = dict(result_data)
            result_data["research_provenance"] = finalize_research_provenance(
                provenance,
                result_data,
                candidates=result_data.get("windows"),
            )
        if self._experiment_store is not None and self._run_store is not None and row:
            run = self._run_store.get(row["run_id"])
            if run is not None:
                self._experiment_store.record_analysis(
                    experiment_type="wfo",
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
        self._conn.execute(
            "UPDATE analysis_jobs SET status = 'failed', error_message = ?, duration_ms = ? "
            "WHERE id = ? AND status IN ('pending', 'running')",
            (error, duration_ms, job_id),
        )
        self._conn.commit()

    def run_walk_forward(
        self,
        job_id: str,
        run_id: str,
        portfolio_config: dict,
        equity_series: dict,
        full_metrics: dict,
        in_sample_bars: int,
        oos_bars: int,
        step_bars: int,
    ) -> dict | None:
        """Execute the LEGACY fixed-parameter walk-forward. Runs synchronously in calling thread.

        For each OOS window, applies the SAME fixed config to the windowed date range (it never
        re-optimizes the in-sample window — see ``run_walk_forward_optimize_sync`` for that). Returns
        the result dict, including its fixed-parameter description, and persists it to the job;
        ``None`` on failure. Does NOT create runs table entries.
        """
        t0 = time.monotonic()
        self._update_progress(job_id, 0)

        try:
            dates = equity_series.get("dates", [])
            windows = compute_windows(dates, in_sample_bars, oos_bars, step_bars)

            if not windows:
                raise ValueError("Not enough data for any walk-forward window")

            # Import adapter for OOS execution
            from photondesk.services.run_manager import _import_adapter
            adapter = _import_adapter()

            from photondesk.services.run_stats import _trade_exit_index

            oos_segments = []
            window_results = []
            initial_capital = portfolio_config.get("initial_capital", 100_000)

            for i, w in enumerate(windows):
                if self._job_status(job_id) == "cancelled":
                    return None
                self._update_progress(job_id, int((i / len(windows)) * 90))

                # Load a warmup margin before OOS, then slice the returned curve back to the
                # exact OOS date range. The old path loaded only OOS dates, creating cold-start
                # indicator bias in every fixed-parameter window.
                window_config = {**portfolio_config}
                warmup_bars = max(
                    0, int(portfolio_config.get("warmup_bars", FIXED_PARAM_WFO_WARMUP_BARS))
                )
                load_start_idx = max(0, w["oos_start_idx"] - warmup_bars)
                window_config["start_date"] = dates[load_start_idx]
                window_config["end_date"] = w["oos_end"]

                try:
                    pc = adapter.PortfolioConfig.from_dict(window_config)
                    from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
                    data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)
                    window_config["data_provenance"] = data_provenance
                    engine_options = dict(window_config.get("engine_options", {}))
                    engine_options["use_portfolio_config"] = True
                    engine_options["portfolio_config_json"] = pc.to_json()
                    engine_options.setdefault("engine", DEFAULT_ENGINE)

                    spec = adapter.RunSpec(
                        portfolio_name=pc.name,
                        data_source=pc.data_source,
                        start_date=pc.start_date,
                        end_date=pc.end_date,
                        initial_capital=pc.initial_capital,
                        engine_options=engine_options,
                        data_provenance=data_provenance,
                    )

                    data = adapter.load_data(spec)
                    timeframe_sources = adapter.load_timeframe_sources(spec)
                    runtime_spec = spec
                    if timeframe_sources:
                        runtime_spec = copy.copy(spec)
                        runtime_options = dict(spec.engine_options or {})
                        runtime_options["tf_data"] = timeframe_sources
                        runtime_spec.engine_options = runtime_options
                    raw_results = adapter.run_backtest(
                        runtime_spec, data, portfolio_config=pc
                    )
                    metrics = adapter.calculate_metrics_safe(
                        raw_results, initial_capital=pc.initial_capital
                    )
                    result_model = adapter.convert_to_result_model(
                        f"wf_{w['window_number']}", spec, raw_results, metrics
                    )

                    result_dates = list(result_model.equity_dates or [])
                    oos_equity_curves = result_model.equity_curves
                    oos_curve_key = next(iter(oos_equity_curves), None)
                    result_values = (
                        list(oos_equity_curves.get(oos_curve_key, []))
                        if oos_curve_key else []
                    )
                    if len(result_dates) != len(result_values):
                        raise ValueError(
                            "fixed WFO equity/date length mismatch: "
                            f"{len(result_values)} values vs {len(result_dates)} dates"
                        )
                    oos_start, oos_end = _bar_times([w["oos_start"], w["oos_end"]])
                    kept = [
                        index for index, value in enumerate(_bar_times(result_dates))
                        if oos_start <= value <= oos_end
                    ]
                    if not kept:
                        raise ValueError(
                            "fixed WFO result has no equity points in the requested OOS date range"
                        )
                    oos_equity_dates = [result_dates[index] for index in kept]
                    oos_values = [result_values[index] for index in kept]
                    oos_segments.append((oos_equity_dates, oos_values))

                    # Warmup exists only to initialize rolling indicators. Publish curve
                    # statistics from the exact OOS slice, never from the warmed run.
                    oos_timing = dict(equity_series)
                    labels = getattr(result_model, "session_labels", None)
                    if labels is not None:
                        oos_timing["session_labels"] = [labels[index] for index in kept]
                    elif equity_series.get("session_labels") is not None:
                        source_labels = dict(zip(_bar_times(dates), equity_series["session_labels"]))
                        oos_timing["session_labels"] = [source_labels[value] for value in _bar_times(oos_equity_dates)]
                    oos_metrics = _compute_wf_metrics(
                        oos_values, len(oos_values), equity_series=oos_timing, dates=oos_equity_dates
                    )
                    # A trade belongs to the window it exits in (the run_stats rule).
                    oos_trades = 0
                    for trade in result_model.trades or []:
                        if trade.get("account_participating") is False:
                            continue
                        exit_index = _trade_exit_index(trade)
                        if exit_index is not None and kept[0] <= exit_index <= kept[-1]:
                            oos_trades += 1

                    oos_return = 0.0
                    if oos_values and len(oos_values) >= 2 and oos_values[0] != 0:
                        oos_return = (oos_values[-1] - oos_values[0]) / oos_values[0]

                    window_results.append({
                        "window_number": w["window_number"],
                        "is_start": w["is_start"],
                        "is_end": w["is_end"],
                        "oos_start": w["oos_start"],
                        "oos_end": w["oos_end"],
                        "oos_return": round(oos_return, 4),
                        "oos_sharpe": oos_metrics["sharpe"],
                        "oos_max_dd": oos_metrics["max_dd"],
                        "oos_trades": oos_trades,
                        "profitable": oos_return > 0,
                        "status": "completed",
                        "data_provenance": data_provenance,
                        "data_provenance_warnings": provenance_warnings,
                    })

                except Exception as e:
                    window_results.append({
                        "window_number": w["window_number"],
                        "is_start": w["is_start"],
                        "is_end": w["is_end"],
                        "oos_start": w["oos_start"],
                        "oos_end": w["oos_end"],
                        "oos_return": None,
                        "oos_sharpe": None,
                        "oos_max_dd": None,
                        "oos_trades": None,
                        "profitable": None,
                        "status": "error",
                        "error": str(e),
                    })

            # Concatenate OOS equity
            oos_dates, oos_values = concatenate_oos_equity(oos_segments, initial_capital)

            # Full sample equity
            curves = equity_series.get("curves", {})
            full_curve_key = next(iter(curves), None)
            full_values = curves.get(full_curve_key, []) if full_curve_key else []

            # WF metrics on concatenated OOS equity
            wf_timing = dict(equity_series)
            if equity_series.get("session_labels") is not None:
                source_labels = dict(zip(_bar_times(dates), equity_series["session_labels"]))
                wf_timing["session_labels"] = [source_labels[value] for value in _bar_times(oos_dates)]
            wf_metrics = _compute_wf_metrics(
                oos_values, len(oos_values), equity_series=wf_timing, dates=oos_dates
            )
            wf_metrics["n_trades"] = sum(
                (w.get("oos_trades") or 0) for w in window_results
            )

            # Full sample metrics (extract from run)
            full_sample_metrics = {
                "sharpe": full_metrics.get("Sharpe", 0.0),
                "cagr": full_metrics.get("CAGR", 0.0),
                # Engine wire MaxDD is a percentage-point magnitude; the local curve
                # metric above is a signed fraction. Normalize before comparing efficiency.
                "max_dd": -abs(float(full_metrics.get("MaxDD", 0.0))) / 100.0,
            }

            complete = all(window.get("status") == "completed" for window in window_results)
            efficiency = (
                compute_efficiency_ratios(wf_metrics, full_sample_metrics)
                if complete else None
            )

            result = {
                "n_windows": len(windows),
                "windows": window_results,
                "oos_equity": {"dates": oos_dates, "values": oos_values},
                "full_sample_equity": {
                    "dates": equity_series.get("dates", []),
                    "values": full_values,
                },
                "wf_metrics": wf_metrics,
                "full_sample_metrics": full_sample_metrics,
                "efficiency_ratios": efficiency,
                "status": "completed" if complete else "incomplete",
                "banner": FIXED_PARAM_WFO_BANNER,
            }

            duration_ms = int((time.monotonic() - t0) * 1000)
            self._complete_job(job_id, result, duration_ms)
            return result

        except Exception as e:
            duration_ms = int((time.monotonic() - t0) * 1000)
            self._fail_job(job_id, str(e), duration_ms)
            return None

    # --- TRUE re-optimizing walk-forward (§4.b headline fix) ---

    def run_walk_forward_optimize_sync(
        self,
        portfolio_config: dict,
        param_space: dict,
        *,
        objective: str,
        direction: str | None = None,
        method: str = "grid",
        n_windows: int = 3,
        anchored: bool = True,
        in_sample_bars: int | None = None,  # P2.9: explicit RealTest-style bar-count windowing
        oos_bars: int | None = None,
        step_bars: int | None = None,
        warmup_bars: int = 60,  # P2.4: warm OOS by default (mirrors research DEFAULT_WFO_WARMUP_BARS)
        n_iter: int = 50,
        seed: int = 0,
        capture_candidate_oos: bool = False,  # R1.2b: thread candidate-OOS capture to the core
        should_cancel=None,
        on_window_complete=None,
        wfo_id: str | None = None,
        resume: bool = False,
        error_policy: str = "raise",
    ) -> dict:
        """TRUE walk-forward optimization: re-optimize the in-sample window, freeze the winner, apply
        it out-of-sample — per window — via the REAL core ``walk_forward_optimize``.

        Unlike :meth:`run_walk_forward` (which re-runs ONE fixed config OOS), this drives the headless
        research core so each window's params are CHOSEN on its own in-sample data and the reported
        performance never includes the data its parameters were chosen on. Loads the full-history
        DataFrame once via the adapter, builds the param-target-routed ``build`` fn, and serializes
        each window with ``best_config``, ``is_objective``, a §5.1 ``metrics`` block carrying PAIRED
        IS/OOS values grouped by metric (``{"Sharpe": {"is": .., "oos": ..}}``), and per-window WFE
        (= OOS objective / IS objective). Returns any hypothetical independent-window index + the param history +
        ``wfe_mean``. Runs synchronously in the calling thread (the route offloads it to a thread)."""
        from photondesk.models import default_direction, validate_objective_label

        validate_objective_label(objective)
        direction = direction or default_direction(objective)
        research = import_research()
        adapter = _import_adapter()
        pc = adapter.PortfolioConfig.from_dict(portfolio_config)
        from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
        data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)
        portfolio_config["data_provenance"] = data_provenance
        for message in provenance_warnings:
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        engine_options = dict(portfolio_config.get("engine_options", {}) or {})
        spec = adapter.RunSpec(
            portfolio_name=pc.name,
            data_source=pc.data_source,
            start_date=pc.start_date,
            end_date=pc.end_date,
            initial_capital=pc.initial_capital,
            engine_options=engine_options,
            data_provenance=data_provenance,
        )
        df = adapter.load_data(spec)
        timeframe_sources = {}
        if engine_options.get("tf_data") is not None:
            timeframe_sources = adapter.load_timeframe_sources(spec)

        param_targets = _param_targets(param_space)
        build = research.make_build_fn(pc, param_targets=param_targets)
        build = _bind_managed_timeframe_sources(build, timeframe_sources)
        # P2.9: thread the GUI's RealTest-style bar counts to the core, which windows by those counts
        # (and derives n_windows) when supplied, else falls back to the even n_windows split. The
        # exact windows used come back on the result and are serialized so the surface is honest.
        bar_count_kwargs: dict = {}
        if oos_bars is not None or in_sample_bars is not None:
            bar_count_kwargs["in_sample_bars"] = in_sample_bars
            bar_count_kwargs["oos_bars"] = oos_bars
            if step_bars is not None:
                bar_count_kwargs["step_bars"] = step_bars
        journal = None
        completed_windows = []
        if wfo_id is not None:
            from photontest.research.optimization_identity import (
                build_optimization_run_identity, resolve_implementation_identity,
            )
            from photontest.research.optimization_journal import OptimizationJournal
            from photontest.research.provenance import identity
            from photontest.research.walk_forward import (
                build_wfo_run_identity, wfo_window_from_receipt, wfo_window_plan,
            )
            resumable_form = method in {"grid", "random"} and not capture_candidate_oos
            if resume and not resumable_form:
                raise ValueError(
                    "WFO resume supports only grid or seeded random search without "
                    "candidate-OOS capture"
                )
            implementation, dirty = resolve_implementation_identity()
            if not implementation or dirty:
                if resume:
                    raise ValueError("WFO resume requires a stable, clean implementation identity")
            elif resumable_form:
                plan = wfo_window_plan(
                    df, n_windows=n_windows, anchored=anchored, warmup_bars=warmup_bars,
                    in_sample_bars=in_sample_bars, oos_bars=oos_bars, step_bars=step_bars,
                )
                import pandas as pd
                ordered = df.sort_index()
                data_hash = pd.util.hash_pandas_object(ordered, index=True, categorize=True)
                data_identity = hashlib.sha256(data_hash.to_numpy().tobytes()).hexdigest()
                objective_fn = _resolve_objective(objective)
                optimization_identity = build_optimization_run_identity(
                    implementation_identity=implementation,
                    implementation_dirty=False,
                    base_strategy_identity=identity(portfolio_config),
                    data_identity=identity({"content": data_identity, "provenance": data_provenance}),
                    sample_descriptor={
                        "role": "walk_forward", "start": plan[0]["is_date_range"][0],
                        "end": plan[-1]["oos_date_range"][1], "window_count": len(plan),
                    },
                    method=method, parameter_space=param_space, seed=seed, n_iter=n_iter,
                    max_trials=5000, objective=objective_fn, objective_identity=str(objective),
                    direction=direction, initial_capital=float(pc.initial_capital),
                    engine_options=engine_options, capture_returns=False, cost_model=engine_options,
                )
                wfo_identity = build_wfo_run_identity(
                    optimization_identity.document, plan, anchored=anchored,
                    warmup_bars=warmup_bars, error_policy=error_policy,
                    capture_candidate_oos=capture_candidate_oos,
                )
                journal = OptimizationJournal(self._conn)
                if resume:
                    journal.recover_wfo_interrupted(wfo_id)
                journal.create_or_open_wfo(wfo_id, wfo_identity, plan)
                journal.start_wfo(wfo_id, resume=resume)
                completed_windows = [
                    wfo_window_from_receipt(item) for item in journal.load_wfo_windows(wfo_id)
                ]

        def _commit_window(window) -> None:
            if journal is not None:
                from photontest.research.walk_forward import wfo_window_receipt
                journal.record_wfo_window(wfo_id, wfo_window_receipt(window))

        try:
            res = research.walk_forward_optimize(
                build, df, param_space,
                objective=_resolve_objective(objective),
                method=method,
                direction=direction,
                n_windows=n_windows,
                anchored=anchored,
                warmup_bars=warmup_bars,
                initial_capital=float(pc.initial_capital),
                seed=seed,
                n_iter=n_iter,
                capture_candidate_oos=capture_candidate_oos,
                error_policy=error_policy,
                should_cancel=should_cancel,
                on_window_complete=on_window_complete,
                on_window_commit=_commit_window if journal is not None else None,
                resume=resume,
                completed_windows=completed_windows,
                **bar_count_kwargs,
            )
            if journal is not None:
                if res.cancelled:
                    journal.set_wfo_status(wfo_id, "cancelled")
                else:
                    journal.finalize_wfo(wfo_id)
                    journal.set_wfo_status(wfo_id, "completed")
            return _serialize_wfo(res)
        except Exception:
            if journal is not None:
                journal.set_wfo_status(wfo_id, "failed")
            raise
