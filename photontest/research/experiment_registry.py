"""Cross-run experiment leaderboard + diff (§4.f full, P2) — the PhotonDesk EXPERIMENT registry.

Content-addressed so re-recording the same ``(strategy_hash, config, data_fingerprint)`` is idempotent
(one row, stable id). Surfaces a ranked leaderboard with IS/OOS metric pairs (§5.1) plus DSR/PBO, and a
pairwise diff of config + metric deltas.

This is DELIBERATELY a separate module from the honest-N ``trial_registry.TrialRegistry`` (Core P0).
There is no shared ``registry.py``: ``trial_registry`` owns the gate's multiple-testing N; this module
owns the cross-run leaderboard/diff. They are split so the seams line up across the core / PhotonDesk
plans.

The store is injected (dependency-light): any object exposing ``upsert(key, row)``, ``all()`` and
``get(eid)`` works — a dict stub for headless use, or the SQLite-backed PhotonDesk ``experiment_store``.
Per spec §422 the persisted row carries ``param_space_hash`` and ``objective`` (so related sweeps group
and the leaderboard can filter by objective) alongside ``strategy_hash`` / ``config_json`` /
``data_fingerprint`` / ``is_metrics`` / ``oos_metrics`` / ``dsr`` / ``pbo`` / ``n_trials``.

Headless: stdlib + the in-package ``reporting`` helper only; no GUI import.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from .reporting import sample_metrics, _jsonable

# Metrics where a larger value is better (sorted descending); everything else (pbo, maxdd, ...)
# sorts ascending. ``sort_by`` may name either a top-level field (dsr/pbo) or a metric (sharpe).
_DESC_KEYS = {"dsr", "sharpe", "car_mdd", "cagr", "sortino", "calmar", "return"}


def _canonical(obj: Any) -> str:
    """Canonical JSON encoding (sorted keys, stable separators) for content addressing."""
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def experiment_hash(strategy_hash: str, config: Any, data_fingerprint: str) -> str:
    """sha256 (short, 16 hex chars) of the canonical-JSON dedupe tuple.

    Stable across processes for the same ``(strategy_hash, config, data_fingerprint)`` content, so it
    doubles as both the store dedupe key and the experiment id."""
    payload = _canonical([strategy_hash, config, data_fingerprint]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def record_experiment(
    store,
    *,
    strategy_hash: str,
    config: dict,
    is_metrics: dict | None = None,
    oos_metrics: dict | None = None,
    full_metrics: dict | None = None,
    data_fingerprint: str,
    param_space_hash: Optional[str] = None,
    objective: Optional[str] = None,
    dsr: Optional[float] = None,
    pbo: Optional[float] = None,
    n_trials: Optional[int] = None,
    provenance: Optional[dict] = None,
) -> str:
    """Record (idempotently) one experiment and return its content-addressed id.

    The id IS the dedupe key (:func:`experiment_hash` of strategy/config/data), so re-recording the
    same content upserts the same row and returns the same id — one row per distinct experiment."""
    eid = experiment_hash(strategy_hash, config, data_fingerprint)
    row = {
        "id": eid,
        "strategy_hash": strategy_hash,
        "config_json": _canonical(config),
        "config": dict(config or {}),
        "data_fingerprint": data_fingerprint,
        "full_metrics": dict(full_metrics or {}),
        "is_metrics": dict(is_metrics or {}),
        "oos_metrics": dict(oos_metrics or {}),
        "param_space_hash": param_space_hash,
        "objective": objective,
        "dsr": dsr,
        "pbo": pbo,
        "n_trials": n_trials,
        "provenance": provenance,
    }
    store.upsert(eid, row)
    return eid


def _sort_value(row: dict, sort_by: str, *, descending: bool):
    """Resolve ``sort_by`` to a comparable number, preferring a top-level field then a metric.

    A metric key reads the OOS side first, then an explicitly full sample, then IS, so a row with
    a missing/None key sorts last under the desc/asc convention rather than raising."""
    if sort_by in row and isinstance(row.get(sort_by), (int, float)):
        v = row.get(sort_by)
    else:
        metrics = row.get("metrics") or {}
        pair = metrics.get(sort_by) or {}
        v = pair.get("oos")
        if v is None:
            v = pair.get("full")
        if v is None:
            v = pair.get("is")
    if isinstance(v, (int, float)):
        return v
    return float("-inf") if descending else float("inf")  # RES-05: missing sorts last


def leaderboard(store, *, sort_by: str = "dsr", filters: Optional[dict] = None) -> list[dict]:
    """Ranked leaderboard rows, each with §5.1 IS/OOS-grouped ``metrics`` plus DSR/PBO.

    ``filters`` (optional) is an equality filter over top-level row fields (e.g. ``{"objective": ...}``)
    so a strategy's related sweeps can be scoped. Sorting is descending for reward-like keys
    (dsr/sharpe/car_mdd/...) and ascending otherwise (pbo/maxdd)."""
    rows = list(store.all())
    if filters:
        rows = [r for r in rows if all(r.get(k) == v for k, v in filters.items())]
    out = []
    for r in rows:
        metrics = sample_metrics(
            r.get("full_metrics"), r.get("is_metrics"), r.get("oos_metrics")
        )
        out.append({
            "id": r.get("id"),
            "strategy_hash": r.get("strategy_hash"),
            "config": r.get("config") or {},
            "data_fingerprint": r.get("data_fingerprint"),
            "param_space_hash": r.get("param_space_hash"),
            "objective": r.get("objective"),
            "metrics": metrics,
            "dsr": _jsonable(r.get("dsr")),
            "pbo": _jsonable(r.get("pbo")),
            "n_trials": r.get("n_trials"),
            "experiment_type": r.get("experiment_type", "optimize"),
            "workflow_id": r.get("workflow_id"),
            "trial_runs": r.get("trial_runs") or [],
            "promotion_notes": r.get("promotion_notes"),
        })
    descending = sort_by in _DESC_KEYS
    out.sort(key=lambda r: _sort_value(r, sort_by, descending=descending), reverse=descending)
    return out


def diff_experiments(store, a_id: str, b_id: str) -> dict:
    """Pairwise diff of two recorded experiments by id.

    ``config`` lists every param that differs as ``{param: {"a": .., "b": ..}}``. ``metrics`` covers the
    union of IS and OOS metrics keyed ``{metric}_{side}`` (e.g. ``sharpe_oos``) with the per-side
    ``{"a": .., "b": .., "delta": b - a}`` (None when either side is missing/non-numeric)."""
    a = store.get(a_id)
    b = store.get(b_id)
    if a is None or b is None:
        missing = a_id if a is None else b_id
        raise KeyError(f"experiment id not found: {missing}")

    a_cfg = a.get("config") or {}
    b_cfg = b.get("config") or {}
    config_diff = {
        k: {"a": a_cfg.get(k), "b": b_cfg.get(k)}
        for k in (set(a_cfg) | set(b_cfg))
        if a_cfg.get(k) != b_cfg.get(k)
    }

    metric_diff: dict = {}
    for side in ("full", "is", "oos"):
        a_m = a.get(f"{side}_metrics") or {}
        b_m = b.get(f"{side}_metrics") or {}
        for m in (list(a_m.keys()) + [k for k in b_m if k not in a_m]):
            av = _jsonable(a_m.get(m))
            bv = _jsonable(b_m.get(m))
            delta = (bv - av) if isinstance(av, (int, float)) and isinstance(bv, (int, float)) else None
            metric_diff[f"{m}_{side}"] = {"a": av, "b": bv, "delta": delta}

    return {"config": config_diff, "metrics": metric_diff}


class ExperimentRegistry:
    """Thin facade binding a ``store`` so callers do ``ExperimentRegistry(store).record(...)`` etc.

    Delegates to the module functions; this is the named export the PhotonDesk + agent layers reference.
    DISTINCT from Core P0's ``trial_registry.TrialRegistry`` (honest-N), which lives in its own module."""

    def __init__(self, store) -> None:
        self.store = store

    def record(self, **kwargs) -> str:
        return record_experiment(self.store, **kwargs)

    def leaderboard(self, *, sort_by: str = "dsr", filters: Optional[dict] = None) -> list[dict]:
        return leaderboard(self.store, sort_by=sort_by, filters=filters)

    def diff(self, a_id: str, b_id: str) -> dict:
        return diff_experiments(self.store, a_id, b_id)


__all__ = [
    "experiment_hash",
    "record_experiment",
    "leaderboard",
    "diff_experiments",
    "ExperimentRegistry",
]
