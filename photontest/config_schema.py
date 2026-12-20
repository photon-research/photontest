"""Portfolio dict validation and coercion (no GUI dependency).

Unknown keys are warned (or errors in strict mode). Required DSL fields and
numeric ranges are enforced. Notes use ConfigNote for uniform handling.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any

from photontest.selectors.contracts import (
    SELECTOR_INTERNAL_PORTFOLIO_KEY,
    SELECTOR_INTERNAL_STRATEGY_KEY,
    SELECTOR_PUBLIC_KEYS,
    SelectorContractError,
    build_shared_selector_scope_id,
    build_strategy_selector_scope_id,
    normalize_selector_spec,
    selector_public_dict,
)

PORTFOLIO_SCHEMA_VERSION = "photontest.portfolio.v2"
LEGACY_PORTFOLIO_SCHEMA_VERSION = "photontest.portfolio.v1"
SUPPORTED_PORTFOLIO_SCHEMA_VERSIONS = frozenset(
    {LEGACY_PORTFOLIO_SCHEMA_VERSION, PORTFOLIO_SCHEMA_VERSION}
)

_AMBIGUOUS_V1_EXPOSURE_KEYS = frozenset(
    {"max_net_exposure", "cap_long", "cap_short", "cap_net", "cap_gross"}
)

_PORTFOLIO_KEYS = frozenset(
    {
        "schema_version",
        "name",
        "description",
        "strategies",
        "initial_capital",
        "account_model",
        "data_source",
        "data_provenance",
        "start_date",
        "end_date",
        "benchmark_source",
        "engine_options",
        "library",
        "data_definitions",
        "sessions",
        "include_lists",
        "parameters",
        "groups",
        "reporting_groups",
        "live_hints",
        "realtest_source",
        "datasets",
        "selectors",
        "created_at",
        "updated_at",
        "tags",
    }
)
_STRATEGY_KEYS = frozenset(
    {
        "name",
        "position_mode",
        "side",
        "entry_setup",
        "exit_rule",
        "daily_setup",
        "setup_score",
        "max_positions",
        "max_setups",
        "qty_type",
        "quantity",
        "qty_price",
        "qty_round",
        "price_round",
        "allow_missing_bar",
        "allow_no_volume",
        "slippage",
        "open_slip", "close_slip", "limit_slip", "stop_slip", "ignore_dividends", "owner_fees_in_out", "owner_cash_in_out",
        "commission",
        "futures_margin", "roll_cost",
        "commission_fixed",
        "commission_rate",
        "entry_commission_rate",
        "exit_commission_rate",
        "indicators",
        "symbols",
        "group",
        "entry_limit",
        "entry_stop",
        "entry_order_tif",
        "bar_size",
        "decision_timeframe",
        "session",
        "category",
        "max_same_cat",
        "entry_time",
        "exit_limit",
        "exit_stop",
        "exit_limit_tif",
        "exit_stop_tif",
        "exit_time",
        "exit_limit_time",
        "exit_stop_time",
        "limit_extra",
        "quantity_expr",
        "target_events",
        "exit_qty",
        "exit_limit_qty",
        "exit_stop_qty",
        "entry_score",
        "qty_final",
        "setup_skip",
        "entry_skip",
        "entry_skip_each_bar",
        "entry_trade_value", "exit_trade_value",
        "max_per_turn",
        "strategy_score",
        "reduce",
        "exclude_from_core_pnl",
        "is_tracker",
        "allocation",
        "allocation_basis",
        "allocation_scale",
        "realtest_compounded",
        "realtest_drawdown_compounded",
        "vars",
        "selector",
        "selector_ref",
        "strategy_type",
        "python_class",
        "python_strategy_id",
        "python_parameters",
        "exec",
    }
)
_PORTFOLIO_INTERNAL_KEYS = frozenset({SELECTOR_INTERNAL_PORTFOLIO_KEY})
_STRATEGY_INTERNAL_KEYS = frozenset(
    {
        SELECTOR_INTERNAL_STRATEGY_KEY,
    }
)


@dataclass(frozen=True)
class ConfigNote:
    level: str
    path: str
    message: str
    original: str = ""
    source: str = ""


@dataclass(frozen=True)
class LoadResult:
    raw: dict[str, Any]
    notes: list[ConfigNote]
    source_format: str
    source_path: str | None = None


@dataclass(frozen=True)
class UpgradeChange:
    action: str
    path: str
    before: Any
    after: Any
    message: str


@dataclass(frozen=True)
class UpgradeResult:
    upgraded: dict[str, Any]
    changes: tuple[UpgradeChange, ...]
    notes: tuple[ConfigNote, ...]
    source_version: str
    target_version: str = PORTFOLIO_SCHEMA_VERSION

    @property
    def can_save(self) -> bool:
        return not has_errors(list(self.notes))


class ConfigError(ValueError):
    """Raised when a config has error-level validation notes.

    Thrown by loader.load() and loader.load_with_notes() to enforce
    the "errors mean stop" contract — invalid configs must not execute silently.
    """
    pass


def require_supported_portfolio_schema(payload: dict[str, Any]) -> None:
    """Reject explicitly versioned portfolio documents this build cannot read.

    Unversioned documents are the supported legacy shape. Writers emit the
    current version, while readers retain the long-standing additive defaults.
    """
    version = payload.get("schema_version")
    if version is None:
        return
    if version not in SUPPORTED_PORTFOLIO_SCHEMA_VERSIONS:
        raise ConfigError(
            f"Unsupported portfolio schema version {version!r}; "
            f"this build supports {sorted(SUPPORTED_PORTFOLIO_SCHEMA_VERSIONS)!r} "
            "and unversioned legacy documents"
        )


def _ambiguous_legacy_exposure_keys(payload: dict[str, Any]) -> list[str]:
    options = payload.get("engine_options")
    if not isinstance(options, dict):
        return []
    return sorted(_AMBIGUOUS_V1_EXPOSURE_KEYS.intersection(options))


def has_errors(notes: list[ConfigNote]) -> bool:
    return any(n.level == "error" for n in notes)


def parse_numeric(raw: Any) -> int | float | str:
    if isinstance(raw, bool):
        return str(raw)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if raw.is_integer() else raw
    t = str(raw).strip()
    if not t:
        return t
    try:
        f = float(t)
        if f.is_integer():
            return int(f)
        return f
    except Exception:
        return t


def _note(
    level: str,
    path: str,
    message: str,
    *,
    original: str = "",
    source: str,
) -> ConfigNote:
    return ConfigNote(level=level, path=path, message=message, original=original, source=source)


def _unknown_key_message(key: str, allowed: frozenset[str], scope: str) -> str:
    suggestion = get_close_matches(key, sorted(allowed), n=1, cutoff=0.65)
    suffix = f"; did you mean {suggestion[0]!r}?" if suggestion else ""
    return f"unknown {scope} key {key!r}{suffix}"


_LEGACY_PORTFOLIO_ALIASES = {
    "initialCapital": "initial_capital",
    "dataSource": "data_source",
    "startDate": "start_date",
    "endDate": "end_date",
    "benchmarkSource": "benchmark_source",
    "engineOptions": "engine_options",
}
_LEGACY_STRATEGY_ALIASES = {
    "entrySetup": "entry_setup",
    "exitRule": "exit_rule",
    "setupScore": "setup_score",
    "maxPositions": "max_positions",
    "positionMode": "position_mode",
    "maxSetups": "max_setups",
    "qtyType": "qty_type",
    "qtyPrice": "qty_price",
    "qtyRound": "qty_round",
    "priceRound": "price_round",
    "allowMissingBar": "allow_missing_bar",
    "allowNoVolume": "allow_no_volume",
    "quantityExpr": "quantity_expr",
}
_LEGACY_PORTFOLIO_DEFAULTS = {
    "description": "",
    "initial_capital": 100_000.0,
    "account_model": "usd_cash_equities",
    "data_source": "demo_etf",
}


def _apply_upgrade_aliases(
    target: dict[str, Any],
    aliases: dict[str, str],
    *,
    prefix: str,
    changes: list[UpgradeChange],
    notes: list[ConfigNote],
) -> None:
    for legacy, canonical in aliases.items():
        if legacy not in target:
            continue
        path = f"{prefix}.{legacy}" if prefix else legacy
        canonical_path = f"{prefix}.{canonical}" if prefix else canonical
        if canonical in target and target[canonical] != target[legacy]:
            notes.append(
                _note(
                    "error",
                    path,
                    f"conflicting legacy alias {legacy!r} and canonical key {canonical!r}; choose one value explicitly",
                    original=str(target[legacy]),
                    source="legacy_upgrade",
                )
            )
            continue
        before = target.pop(legacy)
        target.setdefault(canonical, before)
        changes.append(
            UpgradeChange(
                action="alias",
                path=canonical_path,
                before=before,
                after=target[canonical],
                message=f"renamed {legacy!r} to {canonical!r}",
            )
        )


def upgrade_legacy_portfolio(payload: dict[str, Any]) -> UpgradeResult:
    """Preview an explicit, deterministic upgrade of an unversioned portfolio.

    The input object is never mutated. Missing entry/exit rules and ambiguous
    aliases remain errors; the upgrader never invents trading behavior.
    """
    if not isinstance(payload, dict):
        raise ConfigError("legacy portfolio root must be an object")
    explicit_version = payload.get("schema_version")
    if explicit_version is not None:
        require_supported_portfolio_schema(payload)
        source_version = str(explicit_version)
    else:
        source_version = "unversioned"
    upgraded = copy.deepcopy(payload)
    changes: list[UpgradeChange] = []
    notes: list[ConfigNote] = []
    ambiguous_exposure_keys = _ambiguous_legacy_exposure_keys(payload)
    if explicit_version != PORTFOLIO_SCHEMA_VERSION and ambiguous_exposure_keys:
        notes.append(
            _note(
                "error",
                "engine_options",
                "legacy exposure bounds have ambiguous signed meaning; restate them "
                "explicitly under portfolio v2: " + ", ".join(ambiguous_exposure_keys),
                source="legacy_upgrade",
            )
        )
    _apply_upgrade_aliases(
        upgraded,
        _LEGACY_PORTFOLIO_ALIASES,
        prefix="",
        changes=changes,
        notes=notes,
    )
    strategies = upgraded.get("strategies")
    if isinstance(strategies, list):
        for index, strategy in enumerate(strategies):
            if not isinstance(strategy, dict):
                continue
            _apply_upgrade_aliases(
                strategy,
                _LEGACY_STRATEGY_ALIASES,
                prefix=f"strategies[{index}]",
                changes=changes,
                notes=notes,
            )
            if "python_class" in strategy and "python_strategy_id" not in strategy:
                notes.append(
                    _note(
                        "error",
                        f"strategies[{index}].python_class",
                        "python_class cannot be upgraded automatically; register the trusted local strategy and set python_strategy_id",
                        original=str(strategy.get("python_class")),
                        source="legacy_upgrade",
                    )
                )
            elif "python_class" in strategy:
                before = strategy.pop("python_class")
                changes.append(
                    UpgradeChange(
                        action="remove",
                        path=f"strategies[{index}].python_class",
                        before=before,
                        after=None,
                        message="removed retired python_class after explicit python_strategy_id",
                    )
                )
    for key, value in _LEGACY_PORTFOLIO_DEFAULTS.items():
        if key in upgraded:
            continue
        upgraded[key] = copy.deepcopy(value)
        changes.append(
            UpgradeChange(
                action="default",
                path=key,
                before=None,
                after=value,
                message="materialized the existing legacy default",
            )
        )
    if explicit_version != PORTFOLIO_SCHEMA_VERSION:
        before_version = explicit_version
        upgraded["schema_version"] = PORTFOLIO_SCHEMA_VERSION
        changes.append(
            UpgradeChange(
                action="version",
                path="schema_version",
                before=before_version,
                after=PORTFOLIO_SCHEMA_VERSION,
                message="declared the current portfolio schema",
            )
        )
    _, validation_notes = validate_portfolio_dict(
        upgraded, strict=True, source="legacy_upgrade"
    )
    notes.extend(validation_notes)
    return UpgradeResult(
        upgraded=upgraded,
        changes=tuple(changes),
        notes=tuple(notes),
        source_version=source_version,
    )


def validate_portfolio_dict(
    d: dict[str, Any],
    *,
    strict: bool = False,
    source: str = "unknown",
) -> tuple[dict[str, Any], list[ConfigNote]]:
    notes: list[ConfigNote] = []
    if not isinstance(d, dict):
        notes.append(_note("error", "", "portfolio root must be a dict", source=source))
        return {}, notes
    out = copy.deepcopy(d)
    try:
        require_supported_portfolio_schema(out)
    except ConfigError as exc:
        notes.append(
            _note(
                "error",
                "schema_version",
                str(exc),
                original=str(out.get("schema_version")),
                source=source,
            )
        )
    legacy_persisted = (
        out.get("schema_version") == LEGACY_PORTFOLIO_SCHEMA_VERSION
        or (
            out.get("schema_version") is None
            and source in {"json", "save", "legacy_upgrade"}
        )
    )
    ambiguous_exposure_keys = _ambiguous_legacy_exposure_keys(out)
    if legacy_persisted and ambiguous_exposure_keys:
        notes.append(
            _note(
                "error",
                "engine_options",
                "legacy exposure bounds have ambiguous signed meaning; migrate to "
                "portfolio v2 and restate signed min/max bounds explicitly: "
                + ", ".join(ambiguous_exposure_keys),
                source=source,
            )
        )
    unknown_portfolio_keys: list[str] = []
    for k in d.keys():
        if k in _PORTFOLIO_INTERNAL_KEYS:
            continue
        if k not in _PORTFOLIO_KEYS:
            msg = _unknown_key_message(k, _PORTFOLIO_KEYS, "portfolio")
            notes.append(
                _note("error" if strict else "warning", k, msg, original=str(k), source=source)
            )
            if strict:
                unknown_portfolio_keys.append(k)
    for k in unknown_portfolio_keys:
        out.pop(k, None)
    name = out.get("name")
    if not name or not str(name).strip():
        notes.append(_note("error", "name", "missing or empty portfolio name", source=source))
    strategies = out.get("strategies")
    if strategies is None:
        notes.append(_note("error", "strategies", "missing strategies list", source=source))
        return out, notes
    if not isinstance(strategies, list):
        notes.append(_note("error", "strategies", "strategies must be a list", source=source))
        return out, notes
    if len(strategies) == 0:
        notes.append(_note("error", "strategies", "strategies list must be non-empty", source=source))
    if "initial_capital" in out:
        ic = parse_numeric(out["initial_capital"])
        if isinstance(ic, (int, float)) and not isinstance(ic, bool):
            out["initial_capital"] = float(ic)
            if not float(ic) > 0:
                notes.append(
                    _note(
                        "error",
                        "initial_capital",
                        "initial_capital must be > 0",
                        original=str(out["initial_capital"]),
                        source=source,
                    )
                )
        else:
            notes.append(
                _note(
                    "error",
                    "initial_capital",
                    f"could not parse initial_capital: {out['initial_capital']!r}",
                    original=str(out["initial_capital"]),
                    source=source,
                )
            )
    engine_options = out.get("engine_options")
    if isinstance(out.get("realtest_source"), dict) and out["realtest_source"]:
        # Saved imports predate the explicit cost option. Normalize their source
        # provenance before option defaults are filled; an authored False wins.
        if engine_options is None:
            engine_options = out["engine_options"] = {}
        if isinstance(engine_options, dict):
            engine_options.setdefault("realtest_cost_semantics", True)
    if isinstance(engine_options, dict) and "beta_policy" in engine_options:
        try:
            from photontest.engine.beta_policy import beta_policy_dict

            out["engine_options"]["beta_policy"] = beta_policy_dict(
                engine_options["beta_policy"]
            )
        except (TypeError, ValueError) as exc:
            notes.append(
                _note(
                    "error",
                    "engine_options.beta_policy",
                    str(exc),
                    source=source,
                )
            )
    if "data_definitions" in out and out["data_definitions"] is not None:
        from photontest.app_services.services.engine_options_schema import (
            normalize_data_definitions,
        )

        normalized_data_definitions, definition_errors = normalize_data_definitions(
            out["data_definitions"]
        )
        for message in definition_errors:
            notes.append(_note("error", "data_definitions", message, source=source))
        if not definition_errors:
            out["data_definitions"] = normalized_data_definitions

    normalized_include_lists: dict[str, list[str]] | None = None
    if "include_lists" in out and out["include_lists"] is not None:
        from photontest.realtest_source_models import normalize_include_lists

        normalized_include_lists, include_list_errors = normalize_include_lists(
            out["include_lists"], field_name="include_lists"
        )
        for message in include_list_errors:
            notes.append(_note("error", "include_lists", message, source=source))
        if not include_list_errors:
            out["include_lists"] = normalized_include_lists

    declared_session_names: set[str] | None = None
    if "sessions" in out and out["sessions"] is not None:
        from photontest.realtest_source_models import (
            normalize_session_definitions,
            parse_named_session,
        )

        normalized_sessions, session_errors = normalize_session_definitions(out["sessions"])
        for message in session_errors:
            notes.append(_note("error", "sessions", message, source=source))
        if normalized_sessions is not None:
            out["sessions"] = normalized_sessions
            declared_session_names = {name.casefold() for name in normalized_sessions}
            available_lists = {
                name.casefold() for name in (normalized_include_lists or {})
            }
            for session_name, declaration in normalized_sessions.items():
                try:
                    windows = parse_named_session(declaration)
                except ValueError:
                    continue
                missing_lists = sorted(
                    {
                        window.list_name
                        for window in windows
                        if window.list_name is not None
                        and window.list_name.casefold() not in available_lists
                    }
                )
                if missing_lists:
                    notes.append(
                        _note(
                            "error",
                            f"sessions.{session_name}",
                            "named Session requires membership for include list(s): "
                            + ", ".join(missing_lists),
                            source=source,
                        )
                    )
    normalized_selectors: dict[str, dict[str, Any]] = {}
    selectors_raw = out.get("selectors")
    if selectors_raw is not None:
        if not isinstance(selectors_raw, dict):
            notes.append(_note("error", "selectors", "selectors must be a dict", source=source))
        else:
            normalized_public_selectors: dict[str, dict[str, Any]] = {}
            seen_scope_ids: dict[str, str] = {}
            for selector_name, selector_cfg in selectors_raw.items():
                selector_path = f"selectors.{selector_name}"
                selector_name_str = str(selector_name or "").strip()
                if not selector_name_str:
                    notes.append(_note("error", selector_path, "selector name must be non-empty", source=source))
                    continue
                if not isinstance(selector_cfg, dict):
                    notes.append(_note("error", selector_path, "selector definition must be a dict", source=source))
                    continue
                for selector_key in selector_cfg.keys():
                    if selector_key not in SELECTOR_PUBLIC_KEYS:
                        notes.append(
                            _note(
                                "error" if strict else "warning",
                                f"{selector_path}.{selector_key}",
                                f"unknown selector key {selector_key!r}",
                                original=str(selector_key),
                                source=source,
                            )
                        )
                scope_id = build_shared_selector_scope_id(selector_name_str)
                previous_name = seen_scope_ids.get(scope_id)
                if previous_name is not None and previous_name != selector_name_str:
                    notes.append(
                        _note(
                            "error",
                            selector_path,
                            f"selector scope collision with {previous_name!r}; rename one of the selectors",
                            source=source,
                        )
                    )
                    continue
                seen_scope_ids[scope_id] = selector_name_str
                try:
                    normalized_spec = normalize_selector_spec(
                        selector_cfg,
                        scope_id=scope_id,
                        scope_kind="shared",
                        path=selector_path,
                        selector_ref=selector_name_str,
                    )
                except SelectorContractError as exc:
                    notes.append(_note("error", exc.path or selector_path, exc.message, source=source))
                    continue
                normalized_selectors[selector_name_str] = normalized_spec.to_dict()
                normalized_public_selectors[selector_name_str] = selector_public_dict(normalized_spec)
            out["selectors"] = normalized_public_selectors
            if normalized_selectors:
                out[SELECTOR_INTERNAL_PORTFOLIO_KEY] = copy.deepcopy(normalized_selectors)
    for i, strat in enumerate(strategies):
        sp = f"strategies[{i}]"
        if not isinstance(strat, dict):
            notes.append(_note("error", sp, "strategy entry must be a dict", source=source))
            continue
        sname = strat.get("name", f"<index {i}>")
        prefix = f"{sname}" if isinstance(sname, str) and sname.strip() else sp
        unknown_strat_keys: list[str] = []
        for sk in strat.keys():
            if sk in _STRATEGY_INTERNAL_KEYS:
                continue
            if sk == "dynamic_sizing":
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.dynamic_sizing",
                        "dynamic_sizing was retired; use position_mode='target' with an explicit quantity_expr",
                        source=source,
                    )
                )
                unknown_strat_keys.append(sk)
            elif sk not in _STRATEGY_KEYS:
                msg = _unknown_key_message(sk, _STRATEGY_KEYS, "strategy")
                path = f"{prefix}.{sk}"
                notes.append(
                    _note("error" if strict else "warning", path, msg, original=str(sk), source=source)
                )
                if strict:
                    unknown_strat_keys.append(sk)
        for sk in unknown_strat_keys:
            out["strategies"][i].pop(sk, None)
        from photontest.engine.strategy_clock import normalize_strategy_bar_size, normalize_decision_timeframe

        try:
            strategy_bar_size = normalize_strategy_bar_size(strat.get("bar_size"))
        except ValueError as exc:
            strategy_bar_size = None
            notes.append(
                _note(
                    "error",
                    f"{prefix}.bar_size",
                    str(exc),
                    original=str(strat.get("bar_size")),
                    source=source,
                )
            )
        try:
            decision_timeframe = normalize_decision_timeframe(
                strat.get("decision_timeframe"), bar_size=strategy_bar_size
            )
            # bar_size daily is the Daily clock, written as decision_timeframe 1d (normalize_strategy_clock)
            if strategy_bar_size == "daily":
                strategy_bar_size, decision_timeframe = None, "1d"
            if strategy_bar_size is None:
                out["strategies"][i].pop("bar_size", None)
            else:
                out["strategies"][i]["bar_size"] = strategy_bar_size
            if decision_timeframe is None:
                out["strategies"][i].pop("decision_timeframe", None)
            else:
                out["strategies"][i]["decision_timeframe"] = decision_timeframe
                if str(strat.get("strategy_type", "")).lower() == "python":
                    notes.append(_note(
                        "error", f"{prefix}.decision_timeframe",
                        "explicit decision clocks require the V3 declarative strategy path",
                        source=source,
                    ))
        except ValueError as exc:
            notes.append(_note(
                "error", f"{prefix}.decision_timeframe", str(exc),
                original=str(strat.get("decision_timeframe")), source=source,
            ))
        if "session" in strat:
            raw_session = strat.get("session")
            if raw_session is None or not isinstance(raw_session, str) or not raw_session.strip():
                notes.append(_note(
                    "error", f"{prefix}.session",
                    "session must be a non-empty named-session reference",
                    original=str(raw_session), source=source,
                ))
            else:
                out["strategies"][i]["session"] = raw_session.strip()
                if (
                    declared_session_names is not None
                    and raw_session.strip().casefold() not in declared_session_names
                ):
                    notes.append(_note(
                        "error",
                        f"{prefix}.session",
                        f"unknown named-session reference {raw_session.strip()!r}",
                        original=raw_session.strip(),
                        source=source,
                    ))
        from photontest.order_timing import normalize_order_tif

        for tif_field in ("entry_order_tif", "exit_limit_tif", "exit_stop_tif"):
            if tif_field not in strat:
                continue
            try:
                normalized_tif = normalize_order_tif(
                    strat.get(tif_field), field_name=f"{prefix}.{tif_field}"
                )
            except (TypeError, ValueError) as exc:
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.{tif_field}",
                        str(exc),
                        original=str(strat.get(tif_field)),
                        source=source,
                    )
                )
                continue
            if normalized_tif in {None, "bar"}:
                out["strategies"][i].pop(tif_field, None)
            else:
                out["strategies"][i][tif_field] = normalized_tif
        if strat.get("exec") is not None and str(strat.get("strategy_type") or "dsl").lower() == "python":
            notes.append(_note("error", f"{prefix}.exec",
                               "exec rides declarative strategies only; a python strategy cannot carry it",
                               original=str(strat["exec"]), source=source))
        elif strat.get("exec") is not None:
            from photontest.order_timing import normalize_entry_time, normalize_order_exec

            try:
                entry_time = normalize_entry_time(strat.get("entry_time"))
            except (TypeError, ValueError):
                entry_time = None  # reported on its own field
            try:
                out["strategies"][i]["exec"] = normalize_order_exec(
                    strat["exec"], entry_stop=strat.get("entry_stop"), entry_time=entry_time)
            except ValueError as exc:
                notes.append(_note("error", f"{prefix}.exec", str(exc), original=str(strat["exec"]), source=source))
        if strategy_bar_size in {"weekly", "monthly"}:
            blocked_clock_fields = [
                field
                for field in ("entry_limit", "entry_stop", "exit_limit", "exit_stop")
                if strat.get(field) not in {None, ""}
                and not (
                    strategy_bar_size == "weekly" and field in {"exit_limit", "exit_stop"}
                    and strat.get(field + "_time") in {"this_close", "next_close"}
                )
            ]
            if blocked_clock_fields:
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.bar_size",
                        "non-daily strategy clocks support market orders only; remove "
                        + ", ".join(blocked_clock_fields),
                        source=source,
                    )
                )
            for timing_field in ("entry_time", "exit_time"):
                timing_value = strat.get(timing_field)
                weekly_close_exit = (
                    strategy_bar_size == "weekly" and timing_field == "exit_time"
                    and str(strat.get("position_mode") or "orders").lower() != "target"
                    and timing_value == "next_close"
                )
                if timing_value not in {None, "", "this_close", "next_open"} and not weekly_close_exit:
                    notes.append(
                        _note(
                            "error",
                            f"{prefix}.{timing_field}",
                            "non-daily strategy clocks support this_close or next_open only",
                            original=str(timing_value),
                            source=source,
                        )
                    )
        position_mode = str(strat.get("position_mode") or "orders").strip().lower()
        if position_mode not in {"orders", "target"}:
            notes.append(
                _note(
                    "error",
                    f"{prefix}.position_mode",
                    "position_mode must be 'orders' or 'target'",
                    original=str(strat.get("position_mode")),
                    source=source,
                )
            )
            position_mode = "orders"
        if position_mode != "orders" or "position_mode" in strat:
            out["strategies"][i]["position_mode"] = position_mode
        stype = str(strat.get("strategy_type") or "dsl").lower()
        if stype == "python":
            strategy_id = strat.get("python_strategy_id")
            if not strategy_id or not str(strategy_id).strip():
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.python_strategy_id",
                        "python strategy requires a locally registered python_strategy_id",
                        source=source,
                    )
                )
            if strat.get("python_class") and not strategy_id:
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.python_class",
                        "dotted python_class execution is retired; register trusted local code and use python_strategy_id",
                        source=source,
                    )
                )
            if not isinstance(strat.get("python_parameters", {}), dict):
                notes.append(
                    _note("error", f"{prefix}.python_parameters", "must be a dictionary", source=source)
                )
        elif position_mode != "target":
            es = strat.get("entry_setup")
            er = strat.get("exit_rule")
            if es is None or not str(es).strip():
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.entry_setup",
                        "dsl strategy requires non-empty entry_setup",
                        original=str(es or ""),
                        source=source,
                    )
                )
            if er is None or not str(er).strip():
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.exit_rule",
                        "dsl strategy requires non-empty exit_rule",
                        original=str(er or ""),
                        source=source,
                    )
                )
        if strat.get("target_events") is not None:
            from photontest.advanced_strategy import target_events_error

            events_error = target_events_error(
                strat.get("target_events"), position_mode=position_mode, quantity_expr=strat.get("quantity_expr"),
                entry_time=strat.get("entry_time"), exit_time=strat.get("exit_time"))
            if stype == "python":
                events_error = "target_events is not supported on a registered Python strategy"
            if events_error:
                notes.append(_note("error", f"{prefix}.target_events", events_error, source=source))
        if position_mode == "target":
            events = strat.get("target_events") is not None
            if not events and stype == "dsl" and not str(strat.get("quantity_expr") or "").strip():
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.quantity_expr",
                        "target DSL strategy requires explicit quantity_expr",
                        source=source,
                    )
                )
            entry_time = str(strat.get("entry_time") or "next_open").strip().lower()
            exit_time = str(strat.get("exit_time") or "next_open").strip().lower()
            if not events and entry_time != exit_time:
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.exit_time",
                        "target entry_time and exit_time must match",
                        source=source,
                    )
                )
            always_disallowed = {"side", "max_positions"}
            configured_disallowed = {
                "entry_setup", "entry_limit", "entry_stop", "entry_score",
                "exit_rule", "exit_qty", "exit_limit", "exit_limit_qty",
                "exit_stop", "exit_stop_qty", "max_same_cat", "max_setups",
            }
            for field_name in sorted(always_disallowed.intersection(strat)):
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.{field_name}",
                        f"{field_name} is not valid in target mode",
                        source=source,
                    )
                )
            for field_name in sorted(configured_disallowed):
                if strat.get(field_name) not in {None, "", False}:
                    notes.append(
                        _note(
                            "error",
                            f"{prefix}.{field_name}",
                            f"{field_name} is not valid in target mode",
                            source=source,
                        )
                    )
        selector_block = strat.get("selector")
        selector_ref = strat.get("selector_ref")
        if selector_block is not None and selector_ref is not None:
            notes.append(
                _note(
                    "error",
                    f"{prefix}.selector",
                    "strategy cannot define both selector and selector_ref",
                    source=source,
                )
            )
        elif selector_ref is not None:
            selector_ref_name = str(selector_ref or "").strip()
            if not selector_ref_name:
                notes.append(_note("error", f"{prefix}.selector_ref", "selector_ref must be non-empty", source=source))
            elif selector_ref_name not in normalized_selectors:
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.selector_ref",
                        f"selector_ref {selector_ref_name!r} does not match any portfolio selectors entry",
                        source=source,
                    )
                )
            else:
                out["strategies"][i]["selector_ref"] = selector_ref_name
                out["strategies"][i][SELECTOR_INTERNAL_STRATEGY_KEY] = copy.deepcopy(normalized_selectors[selector_ref_name])
        elif selector_block is not None:
            selector_path = f"{prefix}.selector"
            if not isinstance(selector_block, dict):
                notes.append(_note("error", selector_path, "selector must be a dict", source=source))
            else:
                for selector_key in selector_block.keys():
                    if selector_key not in SELECTOR_PUBLIC_KEYS:
                        notes.append(
                            _note(
                                "error" if strict else "warning",
                                f"{selector_path}.{selector_key}",
                                f"unknown selector key {selector_key!r}",
                                original=str(selector_key),
                                source=source,
                            )
                        )
                try:
                    normalized_spec = normalize_selector_spec(
                        selector_block,
                        scope_id=build_strategy_selector_scope_id(prefix, i),
                        scope_kind="strategy_local",
                        path=selector_path,
                    )
                except SelectorContractError as exc:
                    notes.append(_note("error", exc.path or selector_path, exc.message, source=source))
                else:
                    out["strategies"][i]["selector"] = selector_public_dict(normalized_spec)
                    out["strategies"][i][SELECTOR_INTERNAL_STRATEGY_KEY] = normalized_spec.to_dict()
        if "indicators" in strat:
            ind_val = strat.get("indicators")
            if isinstance(ind_val, list) and len(ind_val) > 0:
                notes.append(
                    _note(
                        "deprecation",
                        f"{prefix}.indicators",
                        "explicit non-empty indicators list is deprecated; the engine auto-derives indicators from expressions",
                        original=str(ind_val),
                        source=source,
                    )
                )
        if "max_positions" in strat:
            mp = parse_numeric(strat["max_positions"])
            if isinstance(mp, (int, float)) and not isinstance(mp, bool):
                mp_i = int(mp)
                out["strategies"][i]["max_positions"] = mp_i
                if mp_i != mp:
                    notes.append(
                        _note(
                            "error",
                            f"{prefix}.max_positions",
                            "max_positions must be a whole number",
                            original=str(strat["max_positions"]),
                            source=source,
                        )
                    )
                elif mp_i < 0:
                    notes.append(
                        _note(
                            "error",
                            f"{prefix}.max_positions",
                            "max_positions must be >= 0",
                            original=str(strat["max_positions"]),
                            source=source,
                        )
                    )
            else:
                notes.append(
                    _note(
                        "error",
                        f"{prefix}.max_positions",
                        f"could not coerce max_positions: {strat['max_positions']!r}",
                        original=str(strat["max_positions"]),
                        source=source,
                    )
                )
        if "quantity" in strat:
            q = parse_numeric(strat["quantity"])
            if isinstance(q, (int, float)) and not isinstance(q, bool):
                out["strategies"][i]["quantity"] = float(q)
                qt = str(strat.get("qty_type") or "percent").lower()
                # Imported scripts may disable a family with a zero weight.
                # Preserve this through JSON save/reload without changing ordinary configs.
                imported_zero = (
                    float(q) == 0.0
                    and str(strat.get("position_mode") or "orders").strip().lower() == "orders"
                    and isinstance(out.get("realtest_source"), dict)
                    and bool(out["realtest_source"])
                )
                if qt in ("percent", "fraction") and float(q) <= 0 and not imported_zero:
                    notes.append(
                        _note(
                            "error",
                            f"{prefix}.quantity",
                            f"quantity must be > 0 for qty_type {qt!r}",
                            original=str(strat["quantity"]),
                            source=source,
                        )
                    )
            else:
                notes.append(
                    _note(
                        "warning",
                        f"{prefix}.quantity",
                        f"could not coerce quantity, leaving as-is: {strat['quantity']!r}",
                        original=str(strat["quantity"]),
                        source=source,
                    )
                )
        if "side" in strat and strat["side"] is not None:
            out["strategies"][i]["side"] = str(strat["side"]).lower()
        if "qty_type" in strat and strat["qty_type"] is not None:
            out["strategies"][i]["qty_type"] = str(strat["qty_type"]).lower()
    # Cross-check: parameter/library key collision
    params = out.get("parameters") or {}
    lib = out.get("library") or {}
    if isinstance(params, dict) and isinstance(lib, dict):
        for k in sorted(set(params) & set(lib)):
            notes.append(_note(
                "warning", f"parameters.{k}",
                f"Key '{k}' appears in both parameters and library (different substitution mechanisms)",
                source=source,
            ))
    groups = out.get("groups")
    if groups is not None:
        if not isinstance(groups, list):
            notes.append(_note("error", "groups", "groups must be a list", source=source))
        else:
            for gi, g in enumerate(groups):
                gpath = f"groups[{gi}]"
                if not isinstance(g, dict):
                    notes.append(_note("error", gpath, "group entry must be a dict", source=source))
                    continue
                gid = g.get("id") or g.get("name")
                if not gid or not str(gid).strip():
                    notes.append(_note("warning", gpath, "group missing 'id' or 'name'", source=source))
                elif "id" not in g and "name" in g:
                    out["groups"][gi]["id"] = g["name"]
                members = g.get("members")
                if members is not None and not isinstance(members, list):
                    notes.append(_note("warning", f"{gpath}.members", "members should be a list of strings", source=source))
                mss = g.get("max_same_symbol")
                if mss is not None:
                    try:
                        mss_int = int(mss)
                        if mss_int < 1:
                            notes.append(_note("warning", f"{gpath}.max_same_symbol", "max_same_symbol should be >= 1", source=source))
                    except (TypeError, ValueError):
                        notes.append(_note("warning", f"{gpath}.max_same_symbol", f"max_same_symbol not a valid integer: {mss!r}", source=source))
                msc = g.get("max_same_category")
                if msc is not None:
                    try:
                        msc_int = int(msc)
                        if msc_int < 0 or float(msc_int) != float(msc):
                            raise ValueError
                    except (TypeError, ValueError, OverflowError):
                        notes.append(_note(
                            "error",
                            f"{gpath}.max_same_category",
                            f"max_same_category must be a non-negative integer: {msc!r}",
                            source=source,
                        ))
    return out, notes
