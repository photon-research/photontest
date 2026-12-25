"""SQLite-backed run persistence."""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from photondesk.db import RUN_LAST_DAY, RUN_VERSION, SCRIPT_RUN
from photondesk.models import RunListItem, RunOut, RunSummary
from photondesk.services.run_stats import has_cash_flows, primary_curve_key
from photondesk.services.strategy_stats import strategy_curve_key

# Whitelist of sortable fields -> SQL ORDER BY expression.
# Real columns sort directly. L4: sharpe/cagr/max_dd read from denormalized,
# indexed REAL columns (kept in sync by complete_run + the backfill migration)
# instead of scanning the metrics JSON blob. The remaining metric fields still
# read from the JSON blob until they too are denormalized.
_SORT_EXPRESSIONS: dict[str, str] = {
    "created_at": "r.created_at",
    "run_number": "r.run_number",
    "duration_ms": "r.duration_ms",
    "sharpe": "r.metric_sharpe",
    "cagr": "r.metric_cagr",
    "max_dd": "r.metric_max_dd",
    "profit_factor": "CAST(json_extract(r.metrics, '$.ProfitFactor') AS REAL)",
    "win_rate": "CAST(json_extract(r.metrics, '$.PctWins') AS REAL)",
    "trades": "CAST(json_extract(r.metrics, '$.Trades') AS REAL)",
}


_STRATEGY_DATA_KEYS = (
    "strategy_metrics", "strategy_metric_states", "positions_count",
    "pnl_attribution", "refused_entries",
)
_TARGET_SUMMARY_KEYS = ("_target_fill_count", "_target_episode_count")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Summary columns for list endpoints. Deliberately excludes the large
# result_data (equity/trades) and portfolio_config blobs — only get() and
# list_runs_for_sweep need those. Both _row_to_summary and _row_to_list_item
# read exactly these columns.
_SUMMARY_COLUMNS = (
    "id, session_id, run_number, status, error_message, "
    "metrics, duration_ms, created_at, logs, favorite, tags, label, notes, "
    "sweep_id, optimization_id, source_kind, kind"
)


def _json_dumps(val: dict | list | None) -> str | None:
    return json.dumps(val) if val is not None else None


def _json_loads(val: str | None):
    return json.loads(val) if val is not None else None


def _metric_real(metrics: dict | None, key: str) -> float | None:
    """Coerce a metric value to float for the denormalized column, else None.

    Mirrors the ``CAST(... AS REAL)`` behaviour of the SQL backfill: a missing
    or non-numeric metric becomes NULL so it sorts last under ``NULLS LAST``.
    """
    if not metrics:
        return None
    val = metrics.get(key)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _target_summary_counts(target: dict | None) -> tuple[int | None, int | None]:
    """Count target activity separately from ordinary closed trades."""
    if not isinstance(target, dict):
        return None, None
    target_metrics = target.get("metrics")
    fill_count = target_metrics.get("fill_count") if isinstance(target_metrics, dict) else None
    if not isinstance(fill_count, int) or isinstance(fill_count, bool) or fill_count < 0:
        fills = target.get("fills")
        fill_count = len(fills) if isinstance(fills, list) else None
    episodes = target.get("trade_episodes")
    episode_count = len(episodes) if isinstance(episodes, list) else None
    return fill_count, episode_count


def _legacy_benchmark_metrics(
    equity_series: dict | None,
    *,
    portfolio_config: dict | None = None,
    receipt: dict | None = None,
) -> dict | None:
    """Apply the canonical backend comparison to readable pre-payload reports."""
    if not isinstance(equity_series, dict):
        return None
    dates = equity_series.get("dates")
    curves = equity_series.get("curves")
    if not isinstance(dates, list) or not isinstance(curves, dict):
        return None
    benchmark_item = next(
        (
            (str(name), values)
            for name, values in curves.items()
            if str(name).lower().startswith("benchmark")
        ),
        None,
    )
    if benchmark_item is None:
        return None
    label, benchmark_curve = benchmark_item
    strategy_curve = curves.get("Combined", curves.get("Portfolio"))
    if not isinstance(strategy_curve, list) or not isinstance(benchmark_curve, list):
        return None
    date_only = all(
        isinstance(value, str)
        and len(value.strip()) == 10
        and value.strip()[4:5] == "-"
        and value.strip()[7:8] == "-"
        for value in dates
    )
    if not date_only:
        return {
            "status": "unavailable",
            "benchmark_id": f"legacy:{label}",
            "benchmark_label": label,
            "periods_per_year": 252,
            "return_basis": "unknown_legacy_basis",
            "alignment_basis": "common_completed_reporting_sessions",
            "diagnostic": "legacy timestamped report is missing intraday session metadata",
        }
    temporal = receipt.get("temporal_contract") if isinstance(receipt, dict) else None
    engine = receipt.get("engine") if isinstance(receipt, dict) else None
    receipt_options = engine.get("options") if isinstance(engine, dict) else None
    config_options = None
    if isinstance(portfolio_config, dict):
        config_options = portfolio_config.get("engine_options")
        if not isinstance(config_options, dict):
            config_options = portfolio_config.get("options")
    metadata_sources = (
        equity_series,
        temporal if isinstance(temporal, dict) else {},
        receipt_options if isinstance(receipt_options, dict) else {},
        config_options if isinstance(config_options, dict) else {},
        portfolio_config if isinstance(portfolio_config, dict) else {},
    )
    raw_periods_per_year = next(
        (
            source.get("trading_days_per_year")
            for source in metadata_sources
            if source.get("trading_days_per_year") is not None
        ),
        None,
    )
    try:
        periods_per_year = int(raw_periods_per_year)
    except (TypeError, ValueError):
        periods_per_year = 0
    if periods_per_year <= 0:
        return {
            "status": "unavailable",
            "benchmark_id": f"legacy:{label}",
            "benchmark_label": label,
            "periods_per_year": 0,
            "return_basis": "unknown_legacy_basis",
            "alignment_basis": "common_completed_reporting_sessions",
            "diagnostic": "legacy Daily report is missing annualization metadata",
        }
    from photontest.metrics.benchmark import build_benchmark_comparison

    common = {
        "bar_dates": dates,
        "dates": dates,
        "is_intraday": False,
        "timeframe": "1d",
        "trading_days_per_year": periods_per_year,
    }
    return build_benchmark_comparison(
        {**common, "equity_curve": strategy_curve},
        {**common, "equity_curve": benchmark_curve},
        benchmark_id=f"legacy:{label}",
        benchmark_label=label,
        return_basis="unknown_legacy_basis",
    )


def _with_returns(equity_series: dict | None, metrics: dict | None) -> dict | None:
    """A run's series with what the app draws and adds up in percent: ``returns`` per curve and bar on the money its
    percentages are of (null: not available), ``added``, the curves whose returns add up instead of compounding,
    ``of_allocation`` when the account's own percentages are of an allocation, and ``cash_flows`` when money was paid in or
    out. A benchmark is only its prices."""
    from photontest.metrics.calculator import bar_table, stored_row

    if not equity_series or not equity_series.get("curves"):
        return equity_series
    out = {**{key: value for key, value in equity_series.items() if key != "drawdowns"}, "returns": {}, "added": []}
    account = primary_curve_key(equity_series["curves"])
    for key, curve in equity_series["curves"].items():
        if key.lower().startswith("benchmark") or not curve or None in curve:
            continue
        row = {**stored_row(equity_series, key, (metrics or {}).get("Initial Capital") if key == account else None), "bar_dates": None}
        out["returns"][key] = [round(v, 12) if v == v else None for v in bar_table(row)["return"].tolist()]
        if row.get("realtest_compounded") is False:
            out["added"].append(key)
        if key == account:
            out["of_allocation"] = row.get("percent_base") == "allocation"
            out["cash_flows"] = has_cash_flows(equity_series.get("realtest_accounting"), curve)
    return out


def _older_trade(trade: dict) -> dict:
    """A trade stored before ``trade_facts`` were kept, with them; PhotonDesk stored its worst and best point in money."""
    from photontest.metrics.trade_metrics import trade_facts

    points = {"mae_pnl": None, "mfe_pnl": None, "worst_point": trade.get("mae_pnl"), "best_point": trade.get("mfe_pnl")}
    return {**trade, **trade_facts({**trade, **points})}


def _trade_facts(trades: list[dict] | None, target: dict | None) -> dict | None:
    from photontest.metrics.trade_metrics import best_share, own_fills, traded_and_paid

    own = [t for t in trades or [] if not t.get("is_tracker") and not t.get("tracker") and t.get("account_participating") is not False]
    known = any("direct_costs" in t or "commission" in t for t in own)
    return {"best_five_share": best_share(t.get("pnl") for t in own),
            "costs_paid": traded_and_paid(own, own_fills({"target": target}))[1] if known else None} if own else None


def _without_leftover_cash(equity_series: dict | None) -> dict | None:
    """Older runs stored the account's leftover cash as one more strategy curve: leave it out."""
    from photontest.result_helpers import LEFTOVER_CASH

    key = strategy_curve_key(LEFTOVER_CASH)
    if not equity_series or key not in (equity_series.get("curves") or {}):
        return equity_series
    return {**equity_series, "curves": {name: values for name, values in equity_series["curves"].items() if name != key}}


def _rts_view(rts: dict | None) -> dict | None:
    """An RTS envelope for the API: file names and sizes, not their contents."""
    if not isinstance(rts, dict):
        return None
    files = [{"name": f["name"], "size": f["size"]} for f in rts.get("files") or []]
    return {**rts, "files": files}


class RunStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()

    def create_run(
        self,
        session_id: str,
        portfolio_config: dict | None,
        data_source: str | None,
        sweep_id: str | None = None,
        optimization_id: str | None = None,
        optimization_trial_id: int | None = None,
        source: dict | None = None,
        kind: str | None = None,
    ) -> RunOut:
        """``source`` is the run's script: {source_text, source_format, source_kind},
        plus its script history version (``script_commit`` or ``script_base_commit``).

        ``kind`` is None for an ordinary backtest, else the RTS operation.
        """
        source = source or {}
        with self._lock:
            run_id = uuid.uuid4().hex[:12]
            now = _now_iso()
            row = self._conn.execute(
                "SELECT COALESCE(MAX(run_number), 0) FROM runs WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            run_number = row[0] + 1
            self._conn.execute(
                """INSERT INTO runs
                   (id, session_id, run_number, portfolio_config, data_source,
                    status, sweep_id, optimization_id, optimization_trial_id, created_at,
                    source_text, source_format, source_kind, kind,
                    script_commit, script_base_commit)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, session_id, run_number, _json_dumps(portfolio_config),
                 data_source, "pending", sweep_id, optimization_id,
                 optimization_trial_id, now, source.get("source_text"),
                 source.get("source_format"), source.get("source_kind"), kind,
                 source.get("script_commit"), source.get("script_base_commit")),
            )
            self._conn.commit()
            return RunOut(
                id=run_id,
                session_id=session_id,
                run_number=run_number,
                portfolio_config=portfolio_config,
                data_source=data_source,
                status="pending",
                optimization_id=optimization_id,
                optimization_trial_id=optimization_trial_id,
                created_at=now,
                source_kind=source.get("source_kind"),
                kind=kind,
            )

    def get(self, run_id: str) -> RunOut | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE id = ?", (run_id,),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_run_out(row)

    def list_runs(self, session_id: str) -> list[RunSummary]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_SUMMARY_COLUMNS} FROM runs "
                "WHERE session_id = ? ORDER BY run_number ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_summary(row) for row in rows]

    def latest_completed_run(self, session_id: str, kind=...) -> RunSummary | None:
        """The newest completed run; ``kind`` limits it (None: an ordinary backtest)."""
        where, params = "", (session_id,)
        if kind is None:
            where = " AND kind IS NULL"
        elif kind is not ...:
            where, params = " AND kind = ?", (session_id, kind)
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_SUMMARY_COLUMNS} FROM runs "
                f"WHERE session_id = ? AND status = 'completed'{where} "
                "ORDER BY run_number DESC LIMIT 1",
                params,
            ).fetchone()
            return self._row_to_summary(row) if row is not None else None

    def script_labels(self, run_id: str) -> dict:
        """The run's script-history labels ({script_commit, script_base_commit}, unset ones left out)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT script_commit, script_base_commit FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        return {key: row[key] for key in ("script_commit", "script_base_commit") if row and row[key]}

    def result_payload(self, run_id: str) -> dict | None:
        """The run's stored result document (metrics, rts envelope, strategy data, …)."""
        with self._lock:
            row = self._conn.execute("SELECT result_data FROM runs WHERE id = ?", (run_id,)).fetchone()
        data = _json_loads(row["result_data"]) if row else None
        return data if isinstance(data, dict) else None

    def made_with(self, session_id: str) -> list[dict]:
        """The session's own finished runs of another version than this one, and what ``services.old_results`` asks of each."""
        from photontest import __version__

        kept = {"data": "$.rts.data", "bindings": "$.rts.bindings", "symbols": "$.rts.data_used.symbols",
                "intraday": "$.equity_series.is_intraday", "first": "$.equity_series.dates[0]", "second": "$.equity_series.dates[1]"}
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, source_text, source_format, portfolio_config, {RUN_VERSION} AS version, "
                + ", ".join(f"json_extract(result_data, '{path}') AS {name}" for name, path in kept.items())
                + " FROM runs WHERE session_id = ? AND status = 'completed' AND sweep_id IS NULL AND optimization_id IS NULL "
                + f"AND ({RUN_VERSION} < ? OR {RUN_VERSION} > ? OR {RUN_VERSION} IS NULL)", (session_id, __version__, __version__)).fetchall()
        return [dict(row) for row in rows]

    def script_runs_reaching(self, session_id: str, day: str) -> set[str]:
        """The session's script Tests and Optimizes whose data reach ``day``."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM runs WHERE session_id = ? AND {SCRIPT_RUN} AND {RUN_LAST_DAY} >= ?", (session_id, day)).fetchall()
        return {row["id"] for row in rows}

    def list_runs_for_sweep(self, sweep_id: str) -> list[RunOut]:
        """Get all runs belonging to a sweep, ordered by run_number."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE sweep_id = ? ORDER BY run_number ASC",
                (sweep_id,),
            ).fetchall()
            return [self._row_to_run_out(row) for row in rows]

    def list_runs_for_optimization(self, optimization_id: str) -> list[RunOut]:
        """Get all runs belonging to an optimization, ordered by run_number."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE optimization_id = ? ORDER BY run_number ASC",
                (optimization_id,),
            ).fetchall()
            return [self._row_to_run_out(row) for row in rows]

    def list_active_runs(self) -> list[RunSummary]:
        """List all runs with status pending or running."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_SUMMARY_COLUMNS} FROM runs "
                "WHERE status IN ('pending', 'running', 'queued') "
                "ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_summary(row) for row in rows]

    @staticmethod
    def _recent_runs_where(
        status: str | None,
        session_id: str | None,
        q: str | None,
        favorite: bool | None = None,
        standalone: bool | None = None,
    ) -> tuple[str, list]:
        """Build the shared WHERE clause for recent-run list + count.

        Returns ``(where_sql, params)`` so ``list_recent_runs`` and
        ``count_recent_runs`` filter identically (no drift between page +
        total). Referenced aliases: ``r`` = runs, ``s`` = sessions.
        """
        where: list[str] = []
        params: list = []
        if status is not None:
            where.append("r.status = ?")
            params.append(status)
        if session_id is not None:
            where.append("r.session_id = ?")
            params.append(session_id)
        if q:
            where.append("(s.name LIKE ? OR r.label LIKE ?)")
            params.extend([f"%{q}%", f"%{q}%"])
        # L14: shortlist filter — favorite=True restricts to favorited runs.
        if favorite:
            where.append("r.favorite = 1")
        # standalone=True leaves out sweep and optimization runs (shown behind them).
        if standalone:
            where.append("r.sweep_id IS NULL AND r.optimization_id IS NULL")
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        return where_sql, params

    def count_recent_runs(
        self,
        *,
        status: str | None = None,
        session_id: str | None = None,
        q: str | None = None,
        favorite: bool | None = None,
        standalone: bool | None = None,
    ) -> int:
        """Count recent runs matching the filters (ignores limit/offset).

        Used for the ``{items, total}`` pagination contract (X12) so the UI can
        render an accurate total without fetching every row.
        """
        where_sql, params = self._recent_runs_where(status, session_id, q, favorite, standalone)
        sql = (
            "SELECT COUNT(*) FROM runs r "
            "JOIN sessions s ON s.id = r.session_id "
            f"{where_sql}"
        )
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return int(row[0]) if row else 0

    def list_recent_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        sort: str = "created_at",
        order: str = "desc",
        status: str | None = None,
        session_id: str | None = None,
        q: str | None = None,
        favorite: bool | None = None,
        standalone: bool | None = None,
    ) -> list[RunListItem]:
        """List runs across all sessions, newest-first by default.

        Joins the owning session for its name. Supports whitelisted sorting
        (including by metric values via json_extract), status/session/text/
        favorite (shortlist) filtering, and pagination.
        """
        sort_expr = _SORT_EXPRESSIONS.get(sort, _SORT_EXPRESSIONS["created_at"])
        direction = "ASC" if str(order).lower() == "asc" else "DESC"

        where_sql, params = self._recent_runs_where(status, session_id, q, favorite, standalone)

        # Column-scoped to summary fields (+ joined session name); never the
        # result_data/portfolio_config blobs.
        select_cols = (
            ", ".join(f"r.{c.strip()}" for c in _SUMMARY_COLUMNS.split(","))
            + ", s.name AS session_name"
        )

        sql = (
            f"SELECT {select_cols} "
            "FROM runs r JOIN sessions s ON s.id = r.session_id "
            f"{where_sql} "
            f"ORDER BY {sort_expr} {direction} NULLS LAST "
            "LIMIT ? OFFSET ?"
        )
        query_params = [*params, limit, offset]
        with self._lock:
            try:
                rows = self._conn.execute(sql, query_params).fetchall()
            except sqlite3.OperationalError:
                # Older SQLite builds lack NULLS LAST; emulate it.
                fallback_sql = (
                    f"SELECT {select_cols} "
                    "FROM runs r JOIN sessions s ON s.id = r.session_id "
                    f"{where_sql} "
                    f"ORDER BY ({sort_expr}) IS NULL, {sort_expr} {direction} "
                    "LIMIT ? OFFSET ?"
                )
                rows = self._conn.execute(fallback_sql, query_params).fetchall()
        return [self._row_to_list_item(row) for row in rows]

    def complete_run(
        self,
        run_id: str,
        metrics: dict,
        equity_series: dict,
        trades: list[dict],
        duration_ms: int,
        logs: list[dict] | None = None,
        receipt: dict | None = None,
        entry_signal_matches: int | None = None,
        target: dict | None = None,
        benchmark_metrics: dict | None = None,
        strategy_data: dict | None = None,
        rts: dict | None = None,
    ) -> bool:
        """``rts`` is an RTS run's {kind, tables, files, warnings}; files carry content_b64."""
        stored_metrics = dict(metrics)
        if target is not None:
            # Keep compact counts beside the metrics so summary queries can
            # report target activity without selecting the large result_data.
            fill_count, episode_count = _target_summary_counts(target)
            stored_metrics.update({
                "_target_fill_count": fill_count,
                "_target_episode_count": episode_count,
            })
        result_data = json.dumps({
            "equity_series": equity_series,
            "trades": trades,
            "entry_signal_matches": entry_signal_matches,
            "target": target,
            "benchmark_metrics": benchmark_metrics,
            # strategy_metrics, strategy_metric_states, exposure, positions_count
            **(strategy_data or {}),
            **({"rts": rts} if rts is not None else {}),
        })
        # L4: keep the denormalized indexed metric columns in sync so Recent-Runs
        # sort never has to scan the metrics JSON blob.
        m_sharpe = _metric_real(metrics, "Sharpe")
        m_cagr = _metric_real(metrics, "CAGR")
        m_max_dd = _metric_real(metrics, "MaxDD")
        with self._lock:
            cur = self._conn.execute(
                """UPDATE runs
                   SET status = 'completed', metrics = ?, result_data = ?,
                       duration_ms = ?, logs = ?,
                       metric_sharpe = ?, metric_cagr = ?, metric_max_dd = ?,
                       receipt = ?, finished_at = ?
                   WHERE id = ? AND status IN ('pending', 'queued', 'running')""",
                (_json_dumps(stored_metrics), result_data, duration_ms,
                 _json_dumps(logs), m_sharpe, m_cagr, m_max_dd,
                 _json_dumps(receipt), _now_iso(), run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def rts_bindings(self, run_id: str) -> dict[str, str]:
        """The files an RTS run was given for paths its script names, without loading its result."""
        with self._lock:
            row = self._conn.execute(
                "SELECT json_extract(result_data, '$.rts.bindings') FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else {}

    def get_source(self, run_id: str) -> dict | None:
        """The run's kept script and resolved config (script fields None before v5)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, session_id, run_number, label, source_text, source_format, "
                "source_kind, portfolio_config FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["portfolio_config"] = _json_loads(out["portfolio_config"])
        return out

    def get_file(self, run_id: str, name: str) -> bytes | None:
        """Bytes of a file an RTS run wrote, or None when the run has no such file."""
        import base64

        with self._lock:
            row = self._conn.execute(
                "SELECT result_data FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        data = _json_loads(row["result_data"]) if row else None
        rts = data.get("rts") if isinstance(data, dict) else None
        for item in (rts or {}).get("files") or []:
            if item.get("name") == name:
                return base64.b64decode(item["content_b64"])
        return None

    def get_strategy_data(self, run_id: str) -> dict:
        """The engine's per-strategy output saved with a run.

        Returns ``strategy_metrics``, ``strategy_metric_states``, ``exposure``,
        ``positions_count``, ``pnl_attribution`` and ``refused_entries``; each is
        None for runs saved before they were kept, for runs that did not ask for
        the last two (engine options), and for sweep or optimization trials.
        ``leftover_cash`` is there only when the account held money no strategy owns: its value per bar.
        """
        from photontest.result_helpers import LEFTOVER_CASH, result_row_kind

        with self._lock:
            row = self._conn.execute(
                "SELECT result_data FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        data = _json_loads(row["result_data"]) if row else None
        data = data if isinstance(data, dict) else {}
        found = {**{key: data.get(key) for key in _STRATEGY_DATA_KEYS}, "exposure": (data.get("equity_series") or {}).get("exposure") or data.get("exposure")}
        for key in ("strategy_metrics", "strategy_metric_states"):
            if found[key]:
                found[key] = [row for row in found[key] if result_row_kind(row) != "leftover_cash"]
            # One strategy: older runs saved its numbers under the file's name, its curve under its own.
            curves = [name for name in (data.get("equity_series") or {}).get("curves") or {} if name.startswith("Strategy: ")]
            if len(found[key] or ()) == 1 == len(curves):
                found[key] = [{**found[key][0], "name": curves[0].removeprefix("Strategy: ").removesuffix(" [alloc]")}]
        leftover = data.get("leftover_cash") or (  # older runs: one more strategy curve
            (data.get("equity_series") or {}).get("curves") or {}).get(strategy_curve_key(LEFTOVER_CASH))
        return {**found, "leftover_cash": leftover} if leftover else found

    def mark_running(self, run_id: str) -> bool:
        """CAS a queued/pending run into running."""
        with self._lock:
            cur = self._conn.execute(
                """UPDATE runs SET status = 'running', started_at = ?
                   WHERE id = ? AND status IN ('pending', 'queued')""",
                (_now_iso(), run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def recover_interrupted_runs(self) -> int:
        """Classify work left non-terminal by a previous process as orphaned."""
        with self._lock:
            cur = self._conn.execute(
                """UPDATE runs SET status = 'orphaned', finished_at = ?,
                   error_message = COALESCE(error_message, 'Interrupted by application restart')
                   WHERE status IN ('pending', 'queued', 'running')""",
                (_now_iso(),),
            )
            self._conn.commit()
            return cur.rowcount

    def estimated_database_bytes(self) -> int:
        """Return allocated live SQLite pages, excluding reusable free pages."""
        with self._lock:
            page_size = int(self._conn.execute("PRAGMA page_size").fetchone()[0])
            page_count = int(self._conn.execute("PRAGMA page_count").fetchone()[0])
            free_pages = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
        return max(0, page_count - free_pages) * page_size

    def reclaim_terminal_runs(
        self, *, keep_latest: int = 1000, dry_run: bool = False
    ) -> dict[str, int]:
        """Reclaim old disposable runs while preserving user and workflow evidence.

        Eligible rows are terminal, unstarred, standalone runs with no journal,
        annotation, or analysis references. ``keep_latest`` retains that many of
        the eligible rows, newest first. Protected rows are deliberately outside
        the deletion set rather than being counted toward the limit.

        The newest Test of each script history version is never deleted: it
        keeps its row (metrics, script and version) as the version's summary and
        loses only its result payload (equity, trades, logs).
        """
        keep_latest = max(0, int(keep_latest))
        eligible = """
            r.status NOT IN ('pending', 'queued', 'running')
            AND COALESCE(r.favorite, 0) = 0
            AND COALESCE(trim(r.label), '') = ''
            AND COALESCE(trim(r.notes), '') = ''
            AND json_array_length(COALESCE(r.tags, '[]')) = 0
            AND NOT EXISTS (
                SELECT 1 FROM saved_comparisons c, json_each(c.state, '$.runs') cr
                WHERE json_extract(cr.value, '$.runId') = r.id
            )
            AND r.sweep_id IS NULL
            AND r.optimization_id IS NULL
            AND NOT EXISTS (SELECT 1 FROM journal_entries j WHERE j.run_id = r.id)
            AND NOT EXISTS (SELECT 1 FROM trade_annotations a WHERE a.run_id = r.id)
            AND NOT EXISTS (SELECT 1 FROM analysis_jobs x WHERE x.run_id = r.id)
        """
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT r.id,
                           COALESCE(length(r.portfolio_config), 0)
                         + COALESCE(length(r.metrics), 0)
                         + COALESCE(length(r.result_data), 0)
                         + COALESCE(length(r.logs), 0)
                         + COALESCE(length(r.receipt), 0)
                         + COALESCE(length(r.source_text), 0) AS payload_bytes
                    FROM runs r
                   WHERE {eligible}
                   ORDER BY r.created_at DESC, r.id DESC
                   LIMIT -1 OFFSET ?""",
                (keep_latest,),
            ).fetchall()
            summaries = {
                str(row[0]) for row in self._conn.execute(
                    """SELECT (SELECT r2.id FROM runs r2
                                WHERE r2.script_commit = c.script_commit
                                  AND r2.status = 'completed' AND r2.kind = 'rts_test'
                                ORDER BY r2.finished_at DESC, r2.id DESC LIMIT 1)
                         FROM (SELECT DISTINCT script_commit FROM runs
                                WHERE script_commit IS NOT NULL) c"""
                ).fetchall()
            }
            ids = [str(row["id"]) for row in rows if str(row["id"]) not in summaries]
            slim = [str(row["id"]) for row in rows if str(row["id"]) in summaries]
            payload_bytes = sum(int(row["payload_bytes"] or 0) for row in rows if str(row["id"]) not in summaries)
            if (ids or slim) and not dry_run:
                if ids:
                    placeholders = ",".join("?" for _ in ids)
                    self._conn.execute(
                        f"DELETE FROM runs WHERE id IN ({placeholders})", ids
                    )
                if slim:
                    placeholders = ",".join("?" for _ in slim)
                    self._conn.execute(
                        f"UPDATE runs SET result_data = NULL, logs = '[]' "
                        f"WHERE id IN ({placeholders}) AND result_data IS NOT NULL", slim
                    )
                self._conn.commit()
            protected = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM runs r WHERE NOT ({eligible})"
                ).fetchone()[0]
            )
        return {
            "reclaimed_runs": 0 if dry_run else len(ids),
            "reclaimable_runs": len(ids),
            "estimated_payload_bytes": payload_bytes,
            "protected_runs": protected,
            "keep_latest": keep_latest,
        }

    def latest_script_runs(self, commits: list[str], *, edited: bool) -> dict[str, dict]:
        """The newest completed Test per script version: of its exact text, or
        (``edited``) of an unsaved edit of it. {commit: {id, run_number, metrics...}}."""
        if not commits:
            return {}
        column = "script_base_commit" if edited else "script_commit"
        placeholders = ",".join("?" for _ in commits)
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT id, session_id, run_number, finished_at, metric_cagr, metric_max_dd,
                           metric_sharpe, {column} AS commit_id
                      FROM runs
                     WHERE {column} IN ({placeholders})
                       AND status = 'completed' AND kind = 'rts_test'
                     ORDER BY finished_at DESC, id DESC""",
                commits,
            ).fetchall()
        out: dict[str, dict] = {}
        for row in rows:
            out.setdefault(row["commit_id"], {
                "id": row["id"], "session_id": row["session_id"], "run_number": row["run_number"],
                "finished_at": row["finished_at"], "cagr": row["metric_cagr"],
                "max_dd": row["metric_max_dd"], "sharpe": row["metric_sharpe"],
            })
        return out

    def delete_run(self, run_id: str) -> bool:
        """Delete a run by ID. Returns True if a row was deleted."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def fail_run(
        self, run_id: str, error_message: str, duration_ms: int | None = None,
        logs: list[dict] | None = None,
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                """UPDATE runs
                   SET status = 'failed', error_message = ?, duration_ms = ?, logs = ?,
                       finished_at = ?
                   WHERE id = ? AND status IN ('pending', 'queued', 'running')""",
                (error_message, duration_ms, _json_dumps(logs), _now_iso(), run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def cancel_run(self, run_id: str) -> bool:
        """Mark a non-terminal run as 'cancelled'. Returns True if it flipped.

        Only pending/queued/running runs are cancellable; completed/failed/
        already-cancelled runs are left untouched and return False.
        """
        with self._lock:
            cur = self._conn.execute(
                """UPDATE runs SET status = 'cancelled', finished_at = ?
                   WHERE id = ? AND status IN ('pending', 'queued', 'running')""",
                (_now_iso(), run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def cancel_pending_runs_for_sweep(self, sweep_id: str) -> int:
        """Cancel every non-terminal child of a sweep. Returns the count flipped.

        §2.4.e: cancelling a sweep must CASCADE to its children — the parallel
        path creates all child runs up-front, so an un-recorded combo would
        otherwise stay 'pending' forever after the sweep is cancelled. Only
        pending/queued/running children are touched; completed/failed/already-
        cancelled runs are left untouched.
        """
        with self._lock:
            cur = self._conn.execute(
                """UPDATE runs SET status = 'cancelled'
                   WHERE sweep_id = ?
                     AND status IN ('pending', 'queued', 'running')""",
                (sweep_id,),
            )
            self._conn.commit()
            return cur.rowcount

    def set_run_favorite(self, run_id: str, favorite: bool) -> bool:
        """Promote/demote a run for the shortlist (L14). Returns True if updated."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE runs SET favorite = ? WHERE id = ?",
                (1 if favorite else 0, run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def set_run_tags(self, run_id: str, tags: list[str]) -> bool:
        """Replace a run's tag list wholesale (L14). Returns True if updated.

        Tags are trimmed and de-duplicated (order-preserving) so the stored
        list is clean; blank tags are dropped.
        """
        cleaned: list[str] = []
        seen: set[str] = set()
        for tag in tags:
            t = str(tag).strip()
            if t and t not in seen:
                seen.add(t)
                cleaned.append(t)
        with self._lock:
            cur = self._conn.execute(
                "UPDATE runs SET tags = ? WHERE id = ?",
                (json.dumps(cleaned), run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def set_run_label(self, run_id: str, *, label: str | None, notes: str | None) -> bool:
        """Set a run's label and/or notes; ``None`` leaves a field unchanged."""
        assignments: list[str] = []
        params: list[str | None] = []
        if label is not None:
            assignments.append("label = ?")
            params.append(label.strip() or None)
        if notes is not None:
            assignments.append("notes = ?")
            params.append(notes)
        with self._lock:
            if not assignments:
                return self._conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is not None
            cur = self._conn.execute(
                f"UPDATE runs SET {', '.join(assignments)} WHERE id = ?",
                (*params, run_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_text(row: sqlite3.Row, key: str) -> str | None:
        try:
            return row[key]
        except (IndexError, KeyError):
            return None

    @staticmethod
    def _row_favorite(row: sqlite3.Row) -> bool:
        try:
            return bool(row["favorite"])
        except (IndexError, KeyError):
            return False

    @staticmethod
    def _row_tags(row: sqlite3.Row) -> list[str]:
        try:
            raw = row["tags"]
        except (IndexError, KeyError):
            return []
        parsed = _json_loads(raw)
        return parsed if isinstance(parsed, list) else []

    def _row_to_run_out(self, row: sqlite3.Row) -> RunOut:
        result_data = _json_loads(row["result_data"])
        portfolio_config = _json_loads(row["portfolio_config"])
        receipt = _json_loads(row["receipt"])
        equity_series = None
        trades = None
        if result_data:
            equity_series = result_data.get("equity_series")
            trades = result_data.get("trades")
            if trades and "exit_price" in trades[0] and "slippage_cost" not in trades[0]:
                trades = [_older_trade(trade) for trade in trades]
        benchmark_metrics = (
            result_data.get("benchmark_metrics") if result_data else None
        )
        if benchmark_metrics is None:
            benchmark_metrics = _legacy_benchmark_metrics(
                equity_series,
                portfolio_config=portfolio_config,
                receipt=receipt,
            )
        metrics = _json_loads(row["metrics"])
        if isinstance(metrics, dict):
            metrics = {key: value for key, value in metrics.items() if key not in _TARGET_SUMMARY_KEYS}
        return RunOut(
            id=row["id"],
            session_id=row["session_id"],
            run_number=row["run_number"],
            portfolio_config=portfolio_config,
            data_source=row["data_source"],
            status=row["status"],
            error_message=row["error_message"],
            metrics=metrics,
            benchmark_metrics=benchmark_metrics,
            equity_series=_with_returns(_without_leftover_cash(equity_series), metrics),
            trades=trades,
            entry_signal_matches=(
                result_data.get("entry_signal_matches") if result_data else None
            ),
            target=(result_data.get("target") if result_data else None),
            trade_facts=_trade_facts(trades, result_data.get("target") if result_data else None),
            duration_ms=row["duration_ms"],
            created_at=row["created_at"],
            logs=_json_loads(row["logs"]),
            optimization_id=self._row_optimization_id(row),
            optimization_trial_id=self._row_optimization_trial_id(row),
            favorite=self._row_favorite(row),
            tags=self._row_tags(row),
            label=self._row_text(row, "label"),
            notes=self._row_text(row, "notes") or "",
            receipt=receipt,
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            source_kind=self._row_text(row, "source_kind"),
            kind=self._row_text(row, "kind"),
            rts=_rts_view(result_data.get("rts") if result_data else None),
        )

    @staticmethod
    def _row_optimization_id(row: sqlite3.Row) -> str | None:
        try:
            return row["optimization_id"]
        except (IndexError, KeyError):
            return None

    @staticmethod
    def _row_optimization_trial_id(row: sqlite3.Row) -> int | None:
        try:
            value = row["optimization_trial_id"]
        except (IndexError, KeyError):
            return None
        return int(value) if value is not None else None

    def _row_to_summary(self, row: sqlite3.Row) -> RunSummary:
        metrics = _json_loads(row["metrics"]) or {}
        trades = metrics.get("Trades")
        logs = _json_loads(row["logs"]) or []
        wc = sum(1 for entry in logs if isinstance(entry, dict) and entry.get("level") in ("warning", "error"))
        return RunSummary(
            id=row["id"],
            session_id=row["session_id"],
            run_number=row["run_number"],
            status=row["status"],
            sharpe=metrics.get("Sharpe"),
            cagr=metrics.get("CAGR"),
            max_dd=metrics.get("MaxDD"),
            trades=int(trades) if isinstance(trades, (int, float)) else None,
            target_fill_count=metrics.get("_target_fill_count"),
            target_episode_count=metrics.get("_target_episode_count"),
            error_message=row["error_message"],
            created_at=row["created_at"],
            duration_ms=row["duration_ms"],
            kind=self._row_text(row, "kind"),
            warning_count=wc,
            favorite=self._row_favorite(row),
            tags=self._row_tags(row),
            label=self._row_text(row, "label"),
            notes=self._row_text(row, "notes") or "",
            sweep_id=self._row_text(row, "sweep_id"),
            optimization_id=self._row_text(row, "optimization_id"),
            source_kind=self._row_text(row, "source_kind"),
        )

    def _row_to_list_item(self, row: sqlite3.Row) -> RunListItem:
        metrics = _json_loads(row["metrics"]) or {}
        sharpe = metrics.get("Sharpe")
        cagr = metrics.get("CAGR")
        max_dd = metrics.get("MaxDD")
        trades = metrics.get("Trades")
        win_rate = metrics.get("PctWins")
        profit_factor = metrics.get("ProfitFactor")

        cagr_mdd = None
        if cagr is not None and max_dd not in (None, 0):
            try:
                cagr_mdd = cagr * 100 / abs(max_dd)
            except (TypeError, ZeroDivisionError):
                cagr_mdd = None

        logs = _json_loads(row["logs"]) or []
        wc = sum(
            1
            for entry in logs
            if isinstance(entry, dict) and entry.get("level") in ("warning", "error")
        )
        return RunListItem(
            id=row["id"],
            session_id=row["session_id"],
            session_name=row["session_name"],
            run_number=row["run_number"],
            status=row["status"],
            created_at=row["created_at"],
            duration_ms=row["duration_ms"],
            sharpe=sharpe,
            cagr=cagr,
            max_dd=max_dd,
            cagr_mdd=cagr_mdd,
            trades=int(trades) if trades is not None else None,
            target_fill_count=metrics.get("_target_fill_count"),
            target_episode_count=metrics.get("_target_episode_count"),
            win_rate=win_rate,
            profit_factor=profit_factor,
            warning_count=wc,
            favorite=self._row_favorite(row),
            tags=self._row_tags(row),
            label=self._row_text(row, "label"),
            notes=self._row_text(row, "notes") or "",
            sweep_id=self._row_text(row, "sweep_id"),
            optimization_id=self._row_text(row, "optimization_id"),
            source_kind=self._row_text(row, "source_kind"),
        )
