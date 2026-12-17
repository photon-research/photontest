"""Canonical selector snapshot builder for snapshot -> freeze -> execute flows.

High-level invariants:
- Selector artifacts and frozen output matrices must be deterministic from the
    declared selector contract, aligned market matrices, and feature-provider
    identity.
- Snapshot metadata is the audit boundary shared into engine results, so it
    must contain stable identities rather than UI-only convenience fields.

Gotchas:
- Freeze timestamps can resolve before regular-hours open for premarket flows.
- `selection_hash` must be computed from the frozen selector decision state so
    downstream surfaces can compare or reference the exact shortlist without
    re-running selector logic.
- Previous-session carry is derived from authoritative frozen outputs only;
    it must fail closed on missing prior-trading-session authority instead of
    silently walking back to older state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# NOTE: `photontest.engine.compiler` is imported lazily inside the two functions that
# use it, not here. `photontest.engine.__init__` eagerly imports `.run`, and `run.py`
# imports `photontest.selectors` — so a module-level import here closes a cycle
# (selectors -> engine.compiler -> engine.__init__ -> run -> selectors) and breaks
# `import photontest.selectors` with a partially-initialised-module ImportError.
#
# The cycle has always existed; it used to be masked because `photontest/__init__.py`
# eagerly imported the engine before anything could reach selectors first. Making that
# top-level import lazy removed the mask, so the real cycle is broken here instead of
# restoring the mask.
from photontest.equity_session_model import build_equity_session_partitions, compute_equity_segment_bounds, resolve_equity_freeze_rows
from photontest.expr_ast import Variable, walk
from photontest.expr_parser import parse_expression
from photontest.opening_session_features import (
    OPENING_SESSION_FEATURE_NAMES,
    OpeningSessionFeatureError,
    _TIMEFRAME_MINUTES,
    _bars_required,
    build_opening_session_feature_pack,
)
from photontest.premarket_features import (
    PREMARKET_FEATURE_NAMES,
    PREMARKET_FREEZE_TIME,
    PremarketFeatureError,
    build_premarket_feature_pack,
)
from photontest.selectors.artifacts import SelectorArtifactRow, SelectorCarryArtifactRow, SelectorSnapshotResult
from photontest.selectors.contracts import SELECTOR_EXPRESSION_KEYS, NormalizedSelectorSpec
from photontest.timeframe import make_timeframe_config

SELECTOR_SNAPSHOT_FEATURE_NAMES: tuple[str, ...] = PREMARKET_FEATURE_NAMES + OPENING_SESSION_FEATURE_NAMES + ("vwap_distance",)

_INTERNAL_OPENING_DOLLAR_NAMES = {
    5: "_selector_open_5m_dollar_vol",
    15: "_selector_open_15m_dollar_vol",
}

class SelectorBuildError(RuntimeError):
    pass


def opening_window_minutes() -> dict[str, int]:
    """Selector inputs that need a completed opening window, by that window's length in minutes."""
    return {
        name: minutes
        for minutes in (5, 15)
        for name in (f"open_{minutes}m_return", f"open_{minutes}m_dollar_vol", f"same_clock_rvol_{minutes}m",
                     f"or{minutes}_range_atr", _INTERNAL_OPENING_DOLLAR_NAMES[minutes])
    }


def _refuse_unfinished_freeze(spec: NormalizedSelectorSpec, freeze_rows: np.ndarray, starts: np.ndarray,
                              ends: np.ndarray, timeframe: str) -> None:
    """A selection frozen before one of its inputs is complete would rank on prices from after the freeze."""
    from photontest.engine.compiler import normalize_compile_ast

    contract = spec.to_dict()
    names = {
        node.name.lower()
        for key in SELECTOR_EXPRESSION_KEYS if contract.get(key)
        for node in walk(normalize_compile_ast(parse_expression(contract[key])))
        if isinstance(node, Variable)
    }
    if names.intersection(PREMARKET_FEATURE_NAMES) and spec.freeze_time < PREMARKET_FREEZE_TIME:
        raise SelectorBuildError(f"selector freezes at {spec.freeze_time} before the premarket features are complete")
    windows = opening_window_minutes()
    base_minutes = int(_TIMEFRAME_MINUTES.get(str(timeframe).strip().lower()) or 0)
    for name in sorted(names):
        if minutes := windows.get(name):
            bars = _bars_required(minutes, base_minutes)
            if bars is not None:
                terminal = starts + bars - 1
                if np.any((freeze_rows >= 0) & (starts >= 0) & (terminal < ends) & (freeze_rows < terminal)):
                    raise SelectorBuildError(
                        f"selector freezes at {spec.freeze_time} before the {minutes}-minute opening window is "
                        f"complete ({name}); use a later freeze_time")
        elif name in OPENING_SESSION_FEATURE_NAMES and np.any((freeze_rows >= 0) & (starts >= 0) & (freeze_rows < starts)):
            raise SelectorBuildError(f"selector freezes at {spec.freeze_time} before {name!r} is available")


def _stable_identity_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def _coerce_selector_spec(selector: NormalizedSelectorSpec | Mapping[str, Any]) -> NormalizedSelectorSpec:
    if isinstance(selector, NormalizedSelectorSpec):
        return selector
    if isinstance(selector, Mapping):
        return NormalizedSelectorSpec(**dict(selector))
    raise TypeError(f"Unsupported selector contract type: {type(selector)!r}")


def _collect_matrix_variable_names(expr: str | None) -> set[str]:
    from photontest.engine.compiler import normalize_compile_ast

    if expr is None or not str(expr).strip():
        return set()
    ast = normalize_compile_ast(parse_expression(expr))
    return {
        node.name
        for node in walk(ast)
        if isinstance(node, Variable)
    }


def _matrix_lookup(matrices: Mapping[str, Any]) -> dict[str, np.ndarray]:
    lookup: dict[str, np.ndarray] = {}
    for key, value in (matrices or {}).items():
        if isinstance(value, np.ndarray) and value.ndim == 2:
            lookup[str(key)] = value
            lookup.setdefault(str(key).lower(), value)
    return lookup


def _missing_inputs_for_symbol(
    variable_names: set[str],
    *,
    row: int,
    col: int,
    matrix_lookup: Mapping[str, np.ndarray],
) -> list[str]:
    missing: list[str] = []
    for name in sorted(variable_names):
        arr = matrix_lookup.get(name)
        if arr is None:
            arr = matrix_lookup.get(name.lower())
        if arr is None:
            continue
        value = arr[row, col]
        if isinstance(value, np.bool_ | bool):
            continue
        if not np.isfinite(float(value)):
            missing.append(name)
    return missing


def _compile_matrix_expr(expr: str, *, field_name: str, matrices: Mapping[str, Any]) -> np.ndarray:
    from photontest.engine.compiler import compile_expression

    compiled = compile_expression(expr, runtime_vars=(), matrices=dict(matrices), field_name=field_name)
    if compiled.kind != "matrix" or compiled.matrix is None:
        raise SelectorBuildError(f"{field_name} must resolve to a matrix expression")
    return np.asarray(compiled.matrix)


def _boolify_matrix(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == bool:
        return arr
    cast = np.asarray(arr, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        cast = np.where(np.isfinite(cast), cast, 0.0)
    return np.asarray(cast, dtype=bool)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        scalar = float(value)
    except Exception:
        return None
    if not np.isfinite(scalar):
        return None
    return scalar


def _safe_bool(value: Any) -> bool:
    if isinstance(value, np.bool_ | bool):
        return bool(value)
    numeric = _safe_float(value)
    return bool(numeric) if numeric is not None else False


def _extract_required_ohlcv(matrices: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        open_mat = np.asarray(matrices["O"], dtype=np.float64)
        high_mat = np.asarray(matrices["H"], dtype=np.float64)
        low_mat = np.asarray(matrices["L"], dtype=np.float64)
        close_mat = np.asarray(matrices["C"], dtype=np.float64)
        volume_mat = np.asarray(matrices["V"], dtype=np.float64)
    except KeyError as exc:
        raise SelectorBuildError(f"selector snapshots require OHLCV matrix '{exc.args[0]}'") from exc
    return open_mat, high_mat, low_mat, close_mat, volume_mat


def _normalize_feature_provider_identity(feature_provider_identity: Any) -> dict[str, Any] | None:
    if not feature_provider_identity:
        return None
    if isinstance(feature_provider_identity, Mapping):
        payload = dict(feature_provider_identity)
    else:
        payload = {"providers": list(feature_provider_identity)}
    payload.setdefault("identity_hash", _stable_identity_hash(payload))
    return payload


def _candidate_universe_identity(spec: NormalizedSelectorSpec) -> dict[str, Any]:
    mode = "union_plus_membership" if spec.universe.strip().lower() == "is_in_universe" else "expression"
    payload = {
        "mode": mode,
        "expression": spec.universe,
    }
    payload["identity_hash"] = _stable_identity_hash(payload)
    return payload


def _snapshot_feature_payload(feature_values: Mapping[str, np.ndarray], session_idx: int, col: int) -> dict[str, float | None]:
    return {
        name: _safe_float(values[session_idx, col])
        for name, values in feature_values.items()
    }


def _selection_hash(
    *,
    spec: NormalizedSelectorSpec,
    artifacts: Sequence[SelectorArtifactRow],
    candidate_universe_identity: Mapping[str, Any],
    feature_provider_identity: Mapping[str, Any] | None,
) -> str:
    return _stable_identity_hash(
        _selection_hash_payload(
            spec=spec,
            artifacts=artifacts,
            candidate_universe_identity=candidate_universe_identity,
            feature_provider_identity=feature_provider_identity,
        )
    )


def _selection_hash_payload(
    *,
    spec: NormalizedSelectorSpec,
    artifacts: Sequence[SelectorArtifactRow],
    candidate_universe_identity: Mapping[str, Any],
    feature_provider_identity: Mapping[str, Any] | None,
) -> dict[str, Any]:
    artifact_payloads = sorted(
        (artifact.to_dict() for artifact in artifacts),
        key=lambda artifact: (
            str(artifact.get("session_date") or ""),
            str(artifact.get("symbol") or ""),
            str(artifact.get("selector_scope") or ""),
            str(artifact.get("freeze_timestamp") or ""),
        ),
    )
    return {
        "scope_id": spec.scope_id,
        "scope_kind": spec.scope_kind,
        "freeze_time": spec.freeze_time,
        "top_n": spec.top_n,
        "partial_input_policy": spec.partial_input_policy,
        "candidate_universe_identity": dict(candidate_universe_identity),
        "feature_provider_identity": dict(feature_provider_identity) if feature_provider_identity else None,
        "artifacts": artifact_payloads,
    }


def _session_selection_hashes(
    *,
    spec: NormalizedSelectorSpec,
    session_dates: Sequence[str],
    symbol_count: int,
    artifacts: Sequence[SelectorArtifactRow],
    candidate_universe_identity: Mapping[str, Any],
    feature_provider_identity: Mapping[str, Any] | None,
) -> list[str]:
    hashes: list[str] = []
    for session_idx, session_date in enumerate(session_dates):
        start = session_idx * symbol_count
        end = start + symbol_count
        session_artifacts = list(artifacts[start:end])
        payload = _selection_hash_payload(
            spec=spec,
            artifacts=session_artifacts,
            candidate_universe_identity=candidate_universe_identity,
            feature_provider_identity=feature_provider_identity,
        )
        payload["session_date"] = session_date
        hashes.append(_stable_identity_hash(payload))
    return hashes


def _session_date_string(session_id: int) -> str:
    raw = str(int(session_id))
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"


def _carry_reason_for_calendar_gap(source_session_date: str, target_session_date: str) -> str | None:
    day_gap = (pd.Timestamp(target_session_date) - pd.Timestamp(source_session_date)).days
    return "calendar_gap_previous_valid_session" if day_gap > 1 else None


def _session_has_symbol_data(close_mat: np.ndarray, start: int, end: int, col: int) -> bool:
    if end <= start:
        return False
    return bool(np.isfinite(np.asarray(close_mat[start:end, col], dtype=np.float64)).any())


def _project_previous_session_carry(
    *,
    spec: NormalizedSelectorSpec,
    starts: np.ndarray,
    ends: np.ndarray,
    session_dates: Sequence[str],
    symbols: Sequence[str],
    freeze_rows: np.ndarray,
    freeze_timestamps: Sequence[str | None],
    eligible_today_by_session: np.ndarray,
    selection_score_by_session: np.ndarray,
    selection_rank_by_session: np.ndarray,
    selected_today_by_session: np.ndarray,
    artifacts: Sequence[SelectorArtifactRow],
    session_selection_hashes: Sequence[str],
    out_shape: tuple[int, int],
    out_dtype: np.dtype[Any],
    close_mat: np.ndarray,
) -> tuple[dict[str, np.ndarray], list[SelectorCarryArtifactRow]]:
    symbol_count = len(symbols)
    carry_output_matrices = {
        "eligible_prev_session": np.zeros(out_shape, dtype=bool),
        "selection_score_prev_session": np.full(out_shape, np.nan, dtype=out_dtype),
        "selection_rank_prev_session": np.full(out_shape, np.nan, dtype=out_dtype),
        "selected_prev_session": np.zeros(out_shape, dtype=bool),
    }
    carry_artifacts: list[SelectorCarryArtifactRow] = []

    def _artifact_for(session_idx: int, col: int) -> SelectorArtifactRow:
        return artifacts[(session_idx * symbol_count) + col]

    for target_session_idx, (start, end) in enumerate(zip(starts, ends, strict=False)):
        target_session_date = session_dates[target_session_idx]
        target_rows = slice(int(start), int(end))

        if target_session_idx == 0:
            for symbol in symbols:
                carry_artifacts.append(
                    SelectorCarryArtifactRow(
                        source_session_date=None,
                        target_session_date=target_session_date,
                        symbol=str(symbol),
                        selector_scope=spec.scope_id,
                        source_selection_hash=None,
                        source_freeze_timestamp=None,
                        selected_prev_session=False,
                        eligible_prev_session=False,
                        selection_rank_prev_session=None,
                        selection_score_prev_session=None,
                        carry_status="invalid",
                        carry_reason="no_previous_valid_session",
                    )
                )
            continue

        source_session_idx = target_session_idx - 1
        source_session_date = session_dates[source_session_idx]
        source_freeze_timestamp = freeze_timestamps[source_session_idx]
        source_selection_hash = str(session_selection_hashes[source_session_idx]) if source_session_idx < len(session_selection_hashes) else None
        calendar_gap_reason = _carry_reason_for_calendar_gap(source_session_date, target_session_date)
        source_session_missing = int(freeze_rows[source_session_idx]) < 0 or source_freeze_timestamp is None

        for col, symbol in enumerate(symbols):
            selected_prev_session = False
            eligible_prev_session = False
            selection_rank_prev_session: int | None = None
            selection_score_prev_session: float | None = None
            carry_status = "invalid"
            carry_reason: str | None

            if source_session_missing:
                carry_reason = "prior_trading_session_missing_snapshot"
            else:
                source_artifact = _artifact_for(source_session_idx, col)
                source_has_symbol_data = _session_has_symbol_data(
                    close_mat,
                    int(starts[source_session_idx]),
                    int(ends[source_session_idx]),
                    col,
                )
                target_has_symbol_data = _session_has_symbol_data(close_mat, int(start), int(end), col)
                if not source_has_symbol_data:
                    carry_reason = "source_symbol_gap"
                elif not target_has_symbol_data:
                    carry_reason = "target_symbol_continuity_break"
                elif source_artifact.exclusion_reason == "partial_input":
                    carry_reason = "source_partial_input"
                elif source_artifact.exclusion_reason == "out_of_universe":
                    carry_reason = "source_out_of_universe"
                elif source_artifact.exclusion_reason not in {None, "ineligible", "ranked_out"}:
                    carry_reason = "source_state_ambiguous"
                else:
                    carry_status = "authoritative"
                    carry_reason = calendar_gap_reason
                    selected_prev_session = bool(selected_today_by_session[source_session_idx, col])
                    eligible_prev_session = bool(eligible_today_by_session[source_session_idx, col])
                    score_value = selection_score_by_session[source_session_idx, col]
                    rank_value = selection_rank_by_session[source_session_idx, col]
                    if np.isfinite(float(score_value)):
                        selection_score_prev_session = float(score_value)
                    if np.isfinite(float(rank_value)):
                        selection_rank_prev_session = int(rank_value)

            carry_output_matrices["selected_prev_session"][target_rows, col] = selected_prev_session
            carry_output_matrices["eligible_prev_session"][target_rows, col] = eligible_prev_session
            if selection_score_prev_session is not None:
                carry_output_matrices["selection_score_prev_session"][target_rows, col] = selection_score_prev_session
            if selection_rank_prev_session is not None:
                carry_output_matrices["selection_rank_prev_session"][target_rows, col] = float(selection_rank_prev_session)

            carry_artifacts.append(
                SelectorCarryArtifactRow(
                    source_session_date=source_session_date,
                    target_session_date=target_session_date,
                    symbol=str(symbol),
                    selector_scope=spec.scope_id,
                    source_selection_hash=source_selection_hash,
                    source_freeze_timestamp=source_freeze_timestamp,
                    selected_prev_session=selected_prev_session,
                    eligible_prev_session=eligible_prev_session,
                    selection_rank_prev_session=selection_rank_prev_session,
                    selection_score_prev_session=selection_score_prev_session,
                    carry_status=carry_status,
                    carry_reason=carry_reason,
                )
            )

    return carry_output_matrices, carry_artifacts

def build_selector_snapshot(
    selector: NormalizedSelectorSpec | Mapping[str, Any],
    *,
    all_dates: Any,
    symbols: Sequence[str],
    matrices: Mapping[str, Any],
    timeframe: str,
    market: str = "equity",
    bars_per_session: int | None = None,
    session_boundary_time: str | None = None,
    feature_provider_identity: Any = None,
) -> SelectorSnapshotResult:
    spec = _coerce_selector_spec(selector)
    tf_config = make_timeframe_config(timeframe=timeframe, market=market, bars_per_session=bars_per_session)
    if not tf_config.is_intraday:
        raise SelectorBuildError("selector snapshots currently require intraday data")
    freeze_code = int(spec.freeze_time.replace(":", ""))

    open_mat, high_mat, low_mat, close_mat, volume_mat = _extract_required_ohlcv(matrices)
    dates = pd.to_datetime(all_dates)
    if close_mat.shape[0] != len(dates):
        raise SelectorBuildError("selector snapshots require matrices aligned with all_dates")
    if close_mat.shape[1] != len(symbols):
        raise SelectorBuildError("selector snapshots require matrices aligned with symbols")

    try:
        opening_feature_pack = build_opening_session_feature_pack(
            all_dates=dates,
            matrices=matrices,
            timeframe=tf_config.timeframe,
            market=market,
            bars_per_session=bars_per_session,
            session_boundary_time=session_boundary_time,
        )
    except OpeningSessionFeatureError as exc:
        raise SelectorBuildError(str(exc)) from exc

    premarket_feature_pack = None
    equity_partitions = None
    premarket_starts = None
    rth_starts = None
    rth_ends = None
    if str(market or "equity").strip().lower() == "equity":
        equity_partitions = build_equity_session_partitions(dates)
        premarket_starts, _premarket_ends = compute_equity_segment_bounds(
            equity_partitions.premarket_mask,
            equity_partitions.trading_day_starts,
            equity_partitions.trading_day_ends,
        )
        rth_starts, rth_ends = compute_equity_segment_bounds(
            equity_partitions.rth_mask,
            equity_partitions.trading_day_starts,
            equity_partitions.trading_day_ends,
        )
        try:
            premarket_feature_pack = build_premarket_feature_pack(
                all_dates=dates,
                matrices=matrices,
                timeframe=tf_config.timeframe,
                market=market,
                bars_per_session=bars_per_session,
                freeze_time=PREMARKET_FREEZE_TIME,
            )
        except PremarketFeatureError as exc:
            raise SelectorBuildError(str(exc)) from exc

    session_id = opening_feature_pack.session_ids
    bar_time = opening_feature_pack.bar_time
    starts = opening_feature_pack.session_starts
    ends = opening_feature_pack.session_ends
    session_count = len(starts)
    symbol_count = len(symbols)
    out_dtype = np.float32 if close_mat.dtype == np.float32 else np.float64
    freeze_rows = np.full(session_count, -1, dtype=np.int64)
    freeze_timestamps: list[str | None] = [None] * session_count

    if equity_partitions is not None and freeze_code < equity_partitions.rth_open_code:
        freeze_rows = resolve_equity_freeze_rows(equity_partitions, freeze_time=spec.freeze_time)
        for session_idx, freeze_idx in enumerate(freeze_rows):
            if int(freeze_idx) >= 0:
                freeze_timestamps[session_idx] = pd.Timestamp(dates[int(freeze_idx)]).isoformat()
    else:
        for session_idx, (start, end) in enumerate(zip(starts, ends, strict=False)):
            freeze_rel = np.flatnonzero(bar_time[int(start):int(end)] == freeze_code)
            if freeze_rel.size:
                freeze_idx = int(start) + int(freeze_rel[0])
                freeze_rows[session_idx] = freeze_idx
                freeze_timestamps[session_idx] = pd.Timestamp(dates[freeze_idx]).isoformat()

    _refuse_unfinished_freeze(spec, freeze_rows, starts if rth_starts is None else rth_starts,
                              ends if rth_ends is None else rth_ends, tf_config.timeframe)

    vwap_distance = np.full((session_count, len(symbols)), np.nan, dtype=np.float64)
    vwap_matrix = None if equity_partitions is not None else next(
        (
            np.asarray(value, dtype=np.float64)
            for key in ("vwap", "VWAP")
            for value in (matrices.get(key),)
            if isinstance(value, np.ndarray) and value.ndim == 2
        ),
        None,
    )
    for session_idx, (start, end) in enumerate(zip(starts, ends, strict=False)):
        freeze_idx = int(freeze_rows[session_idx])
        if freeze_idx < 0:
            continue
        if vwap_matrix is not None:
            vwap_at_freeze = vwap_matrix[freeze_idx]
        else:
            window_start = int(start)
            if equity_partitions is not None and premarket_starts is not None and rth_starts is not None:
                rth_start = int(rth_starts[session_idx])
                if rth_start >= 0 and freeze_idx >= rth_start:
                    window_start = rth_start
                else:
                    premarket_start = int(premarket_starts[session_idx])
                    if premarket_start >= 0 and freeze_idx >= premarket_start:
                        window_start = premarket_start
            session_window = slice(window_start, freeze_idx + 1)
            cumulative_dollar = np.nansum(close_mat[session_window] * volume_mat[session_window], axis=0)
            cumulative_volume = np.nansum(volume_mat[session_window], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                vwap_at_freeze = np.where(cumulative_volume != 0.0, cumulative_dollar / cumulative_volume, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            vwap_distance[session_idx] = np.where(
                np.isfinite(vwap_at_freeze) & np.isfinite(close_mat[freeze_idx]) & (vwap_at_freeze != 0.0),
                (close_mat[freeze_idx] / vwap_at_freeze) - 1.0,
                np.nan,
            )

    session_feature_values = {}
    if premarket_feature_pack is not None:
        session_feature_values.update(
            {
                name: premarket_feature_pack.session_feature_values[name]
                for name in PREMARKET_FEATURE_NAMES
            }
        )
    session_feature_values.update(
        {
            name: opening_feature_pack.session_feature_values[name]
            for name in OPENING_SESSION_FEATURE_NAMES
        }
    )
    session_feature_values["vwap_distance"] = vwap_distance
    internal_feature_values = dict(session_feature_values)
    internal_feature_values[_INTERNAL_OPENING_DOLLAR_NAMES[5]] = opening_feature_pack.session_feature_values["open_5m_dollar_vol"]
    internal_feature_values[_INTERNAL_OPENING_DOLLAR_NAMES[15]] = opening_feature_pack.session_feature_values["open_15m_dollar_vol"]

    feature_matrices: dict[str, np.ndarray] = {}
    if premarket_feature_pack is not None:
        feature_matrices.update(
            {
                name: np.asarray(premarket_feature_pack.feature_matrices[name])
                for name in PREMARKET_FEATURE_NAMES
            }
        )
    for name, values in internal_feature_values.items():
        feature_matrix = np.full(close_mat.shape, np.nan, dtype=out_dtype)
        for session_idx, (start, end) in enumerate(zip(starts, ends, strict=False)):
            freeze_idx = int(freeze_rows[session_idx])
            if freeze_idx < 0:
                continue
            feature_matrix[freeze_idx:int(end), :] = values[session_idx].astype(out_dtype, copy=False)
        feature_matrices[name] = feature_matrix

    selector_context = dict(matrices)
    selector_context.update(feature_matrices)
    universe_matrix = _boolify_matrix(_compile_matrix_expr(spec.universe, field_name="selector.universe", matrices=selector_context))
    eligible_matrix = (
        np.ones(close_mat.shape, dtype=bool)
        if spec.eligible is None
        else _boolify_matrix(_compile_matrix_expr(spec.eligible, field_name="selector.eligible", matrices=selector_context))
    )
    score_matrix = np.asarray(_compile_matrix_expr(spec.score, field_name="selector.score", matrices=selector_context), dtype=np.float64)

    matrix_name_lookup = _matrix_lookup(selector_context)
    universe_vars = _collect_matrix_variable_names(spec.universe)
    eligible_vars = _collect_matrix_variable_names(spec.eligible)
    score_vars = _collect_matrix_variable_names(spec.score)
    provider_identity = _normalize_feature_provider_identity(feature_provider_identity)
    candidate_universe_identity = _candidate_universe_identity(spec)
    public_feature_matrices = {
        name: feature_matrices[name]
        for name in SELECTOR_SNAPSHOT_FEATURE_NAMES
    }
    session_dates = [_session_date_string(int(session_sid)) for session_sid in session_id[starts]]
    eligible_today_by_session = np.zeros((session_count, symbol_count), dtype=bool)
    selection_score_by_session = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    selection_rank_by_session = np.full((session_count, symbol_count), np.nan, dtype=np.float64)
    selected_today_by_session = np.zeros((session_count, symbol_count), dtype=bool)

    artifacts: list[SelectorArtifactRow] = []
    fail_closed_reasons: list[str] = []
    for session_idx, session_date in enumerate(session_dates):
        freeze_idx = int(freeze_rows[session_idx])
        eligible_for_ranking: list[tuple[int, int, float, str]] = []
        for col, symbol in enumerate(symbols):
            snapshot_features = _snapshot_feature_payload(session_feature_values, session_idx, col)
            if freeze_idx < 0:
                exclusion_reason = "freeze_bar_missing"
                if spec.partial_input_policy == "fail_closed_run":
                    fail_closed_reasons.append(f"{session_date}:{symbol}:freeze_bar_missing")
                artifacts.append(
                    SelectorArtifactRow(
                        session_date=session_date,
                        symbol=str(symbol),
                        selector_scope=spec.scope_id,
                        candidate_in_universe=False,
                        eligible_pre_freeze=False,
                        selection_score=None,
                        selection_rank=None,
                        selected_today=False,
                        freeze_timestamp=None,
                        candidate_universe_identity=candidate_universe_identity,
                        feature_provider_identity=provider_identity,
                        partial_input_policy=spec.partial_input_policy,
                        exclusion_reason=exclusion_reason,
                        snapshot_features=snapshot_features,
                    )
                )
                continue

            missing_inputs = _missing_inputs_for_symbol(
                universe_vars,
                row=freeze_idx,
                col=col,
                matrix_lookup=matrix_name_lookup,
            )
            candidate_in_universe = _safe_bool(universe_matrix[freeze_idx, col])
            eligible_pre_freeze = False
            score_value: float | None = None
            exclusion_reason: str | None = None
            if missing_inputs:
                exclusion_reason = "partial_input"
            elif not candidate_in_universe:
                exclusion_reason = "out_of_universe"
            else:
                missing_inputs = _missing_inputs_for_symbol(
                    eligible_vars,
                    row=freeze_idx,
                    col=col,
                    matrix_lookup=matrix_name_lookup,
                )
                if missing_inputs:
                    exclusion_reason = "partial_input"
                else:
                    eligible_pre_freeze = _safe_bool(eligible_matrix[freeze_idx, col])
                    if not eligible_pre_freeze:
                        exclusion_reason = "ineligible"
                    else:
                        missing_inputs = _missing_inputs_for_symbol(
                            score_vars,
                            row=freeze_idx,
                            col=col,
                            matrix_lookup=matrix_name_lookup,
                        )
                        score_value = _safe_float(score_matrix[freeze_idx, col])
                        if missing_inputs or score_value is None:
                            exclusion_reason = "partial_input"
                            score_value = None

            if exclusion_reason == "partial_input" and spec.partial_input_policy == "fail_closed_run":
                detail = ",".join(missing_inputs) or "nonfinite_score"
                fail_closed_reasons.append(f"{session_date}:{symbol}:{detail}")

            artifact_idx = len(artifacts)
            artifacts.append(
                SelectorArtifactRow(
                    session_date=session_date,
                    symbol=str(symbol),
                    selector_scope=spec.scope_id,
                    candidate_in_universe=candidate_in_universe,
                    eligible_pre_freeze=eligible_pre_freeze,
                    selection_score=score_value,
                    selection_rank=None,
                    selected_today=False,
                    freeze_timestamp=freeze_timestamps[session_idx],
                    candidate_universe_identity=candidate_universe_identity,
                    feature_provider_identity=provider_identity,
                    partial_input_policy=spec.partial_input_policy,
                    exclusion_reason=exclusion_reason,
                    snapshot_features=snapshot_features,
                )
            )
            if exclusion_reason is None and score_value is not None:
                eligible_for_ranking.append((artifact_idx, col, float(score_value), str(symbol)))

            if exclusion_reason is None:
                eligible_today_by_session[session_idx, col] = True
                selection_score_by_session[session_idx, col] = float(score_value)

        eligible_for_ranking.sort(key=lambda item: (-item[2], item[3]))
        for rank, (artifact_idx, col, _score_value, _symbol) in enumerate(eligible_for_ranking, start=1):
            artifact = artifacts[artifact_idx]
            selection_rank_by_session[session_idx, col] = float(rank)
            selected_today_by_session[session_idx, col] = rank <= spec.top_n
            artifacts[artifact_idx] = replace(
                artifact,
                selection_rank=rank,
                selected_today=(rank <= spec.top_n),
                exclusion_reason=(None if rank <= spec.top_n else "ranked_out"),
            )

    frozen_output_matrices = {
        "eligible_today": np.zeros(close_mat.shape, dtype=bool),
        "selection_score": np.full(close_mat.shape, np.nan, dtype=out_dtype),
        "selection_rank": np.full(close_mat.shape, np.nan, dtype=out_dtype),
        "selected_today": np.zeros(close_mat.shape, dtype=bool),
    }
    for session_idx, (start, end) in enumerate(zip(starts, ends, strict=False)):
        freeze_idx = int(freeze_rows[session_idx])
        if freeze_idx < 0:
            continue
        end_i = int(end)
        frozen_output_matrices["eligible_today"][freeze_idx:end_i, :] = eligible_today_by_session[session_idx]
        frozen_output_matrices["selection_score"][freeze_idx:end_i, :] = selection_score_by_session[session_idx].astype(out_dtype, copy=False)
        frozen_output_matrices["selection_rank"][freeze_idx:end_i, :] = selection_rank_by_session[session_idx].astype(out_dtype, copy=False)
        frozen_output_matrices["selected_today"][freeze_idx:end_i, :] = selected_today_by_session[session_idx]

    if fail_closed_reasons:
        preview = "; ".join(fail_closed_reasons[:8])
        if len(fail_closed_reasons) > 8:
            preview += f"; +{len(fail_closed_reasons) - 8} more"
        raise SelectorBuildError(
            f"selector scope {spec.scope_id} failed closed because required snapshot inputs were missing: {preview}"
        )

    session_selection_hashes = _session_selection_hashes(
        spec=spec,
        session_dates=session_dates,
        symbol_count=symbol_count,
        artifacts=artifacts,
        candidate_universe_identity=candidate_universe_identity,
        feature_provider_identity=provider_identity,
    )

    carry_output_matrices, carry_artifacts = _project_previous_session_carry(
        spec=spec,
        starts=starts,
        ends=ends,
        session_dates=session_dates,
        symbols=symbols,
        freeze_rows=freeze_rows,
        freeze_timestamps=freeze_timestamps,
        eligible_today_by_session=eligible_today_by_session,
        selection_score_by_session=selection_score_by_session,
        selection_rank_by_session=selection_rank_by_session,
        selected_today_by_session=selected_today_by_session,
        artifacts=artifacts,
        session_selection_hashes=session_selection_hashes,
        out_shape=close_mat.shape,
        out_dtype=np.dtype(out_dtype),
        close_mat=close_mat,
    )

    selection_hash = _selection_hash(
        spec=spec,
        artifacts=artifacts,
        candidate_universe_identity=candidate_universe_identity,
        feature_provider_identity=provider_identity,
    )

    metadata = {
        "scope_id": spec.scope_id,
        "scope_kind": spec.scope_kind,
        "freeze_time": spec.freeze_time,
        "top_n": spec.top_n,
        "feature_names": list(SELECTOR_SNAPSHOT_FEATURE_NAMES),
        "artifact_count": len(artifacts),
        "carry_artifact_count": len(carry_artifacts),
        "session_count": int(session_count),
        "candidate_universe_identity": candidate_universe_identity,
        "feature_provider_identity": provider_identity,
        "partial_input_policy": spec.partial_input_policy,
        "selection_hash": selection_hash,
    }
    return SelectorSnapshotResult(
        scope_id=spec.scope_id,
        scope_kind=spec.scope_kind,
        freeze_time=spec.freeze_time,
        top_n=spec.top_n,
        feature_names=SELECTOR_SNAPSHOT_FEATURE_NAMES,
        feature_matrices=public_feature_matrices,
        frozen_output_matrices=frozen_output_matrices,
        artifacts=artifacts,
        metadata=metadata,
        carry_output_matrices=carry_output_matrices,
        carry_artifacts=carry_artifacts,
    )


def build_selector_snapshots(
    strategies: Sequence[Any],
    *,
    all_dates: Any,
    symbols: Sequence[str],
    matrices: Mapping[str, Any],
    timeframe: str,
    market: str = "equity",
    bars_per_session: int | None = None,
    session_boundary_time: str | None = None,
    feature_provider_identity: Any = None,
) -> dict[str, SelectorSnapshotResult]:
    snapshots: dict[str, SelectorSnapshotResult] = {}
    seen_contracts: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        contract = getattr(strategy, "_selector_contract", None)
        if contract is None:
            continue
        spec = _coerce_selector_spec(contract)
        current_contract = spec.to_dict()
        previous = seen_contracts.get(spec.scope_id)
        if previous is not None and previous != current_contract:
            raise SelectorBuildError(f"selector scope {spec.scope_id} resolved to conflicting contracts")
        if spec.scope_id in snapshots:
            continue
        seen_contracts[spec.scope_id] = current_contract
        snapshots[spec.scope_id] = build_selector_snapshot(
            spec,
            all_dates=all_dates,
            symbols=symbols,
            matrices=matrices,
            timeframe=timeframe,
            market=market,
            bars_per_session=bars_per_session,
            session_boundary_time=session_boundary_time,
            feature_provider_identity=feature_provider_identity,
        )
    return snapshots


__all__ = [
    "SELECTOR_SNAPSHOT_FEATURE_NAMES",
    "SelectorBuildError",
    "build_selector_snapshot",
    "build_selector_snapshots",
]
