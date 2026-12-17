"""Write portfolio dictionaries to PhotonTest .pts text.

Module invariants:
- Output is deterministic (stable field order) for review-friendly diffs.
- Writers preserve semantics, not comments/formatting from original source.
- Input can be a raw dict or an object exposing ``to_dict()``.

Gotchas:
- Canonical percent format: ``qty_type=percent`` + ``quantity=0.25`` => ``Quantity: 25%``.
- ``Vars`` is emitted as a nested strategy block (8-space indent).
- Templates are flattened on export (each strategy has all resolved fields inline).
- Data/Library distinction is lost: both are emitted as Library.
- Engine options round-trip through Settings: known names in CamelCase, other schema
  options under their own key. Structured schema options (per-symbol instrument
  metadata and the like) are written as JSON, one top-level entry per line.
"""

from __future__ import annotations

from pathlib import Path
import json
from typing import Any

from photontest.order_timing import render_timing_value
from photontest.realtest_source_models import (
    normalize_include_lists,
    parse_named_session,
)


_LEGACY_ENGINE_KEYS = {"engine", "allocator_mode", "price_on_market", "shared_cash"}

# Reverse map: engine_options key -> DSL Settings name
# Keys starting with "_" need special handling (UseArrays, EntryOnSameBar)
_SETTINGS_REVERSE_MAP: dict[str, str] = {
    "timeframe": "Timeframe",
    "market": "Market",
    "bar_offset_minutes": "BarOffsetMinutes",
    "capital_factor": "CapitalFactor",
    "fixed_sizing_capital": "FixedSizingCapital",
    "bars_per_session": "BarsPerSession",
    "trading_days_per_year": "TradingDaysPerYear",
    "time_index_guard": "TimeIndexGuard",
    "flexdata_universe": "Universe",
    "dtype": "Dtype",
    "analysis_start": "AnalysisStart",
    "symbols_include": "SymbolsInclude",
    "symbols_exclude": "SymbolsExclude",
    "max_workers": "ParallelWorkers",
    "flexdata_kwargs": "FlexdataKwargs",
    # Commission / fees
    "commission_rate": "CommissionRate",
    "entry_fee_rate": "EntryFeeRate",
    "exit_fee_rate": "ExitFeeRate",
    "commission_fixed": "CommissionFixed",
    "fee_model": "FeeModel",
    # Ambiguity
    "ambiguity_mode": "Ambiguity",
    # Exposure limits
    "min_net_exposure": "MinNetExposure",
    "max_net_exposure": "MaxNetExposure",
    "max_gross_exposure": "MaxGrossExposure",
    "max_symbol_exposure": "MaxSymbolExposure",
    "allow_opposite_same_sym": "AllowOppositeSameSym",
    # Same-symbol limits
    "max_same_symbol_limit": "MaxSameSymbol",
    "max_same_symbol_side_aware": "MaxSameSymbolSideAware",
    # Entry gating
    "entry_require_flat_prev_close": "EntryRequireFlatPrevClose",
    # Also in _LEGACY_ENGINE_KEYS; kept here for documentation
    "price_on_market": "PriceOnMarket",
    "shared_cash": "SharedCash",
    "allocator_mode": "AllocatorMode",
    "engine": "Engine",
}


def _fmt_number(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    return repr(float(v))


def _fmt_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return _fmt_number(float(v))
    # The parser joins continuation lines with one space; a raw newline would
    # put the rest of the value at column 0, where it is dropped.
    return " ".join(part.strip() for part in str(v).splitlines() if part.strip())


def _fmt_quantity(quantity: float, qty_type: str | None) -> str:
    q = float(quantity)
    if (qty_type or "").lower() == "percent":
        # The parser reads N% as N / 100: write the shortest N that reads back as q.
        for digits in range(1, 18):
            points = float(f"{q * 100:.{digits}g}")
            if points / 100.0 == q:
                return f"{_fmt_number(points)}%"
        return f"{_fmt_number(q * 100)}%"
    return _fmt_number(q)


def _structured_option_keys() -> frozenset[str]:
    """Schema engine options whose value is a dict or list (written as JSON)."""
    from photontest.app_services.services.engine_options_schema import ENGINE_OPTIONS_SCHEMA

    keys = set()
    for key, spec in ENGINE_OPTIONS_SCHEMA.items():
        types = spec.type if isinstance(spec.type, tuple) else (spec.type,)
        if any(t in (dict, list) for t in types):
            keys.add(key)
    return frozenset(keys)


def _json_setting_lines(key: str, value: Any) -> list[str]:
    """One Settings entry as JSON; a dict spreads one top-level entry per line."""
    if not isinstance(value, dict) or len(value) <= 1:
        return [f"    {key}: {json.dumps(value, sort_keys=True, allow_nan=False)}"]
    items = sorted(value.items())
    lines = [f"    {key}: {{"]
    for n, (k, v) in enumerate(items):
        comma = "," if n < len(items) - 1 else ""
        lines.append(f"        {json.dumps(str(k))}: {json.dumps(v, sort_keys=True, allow_nan=False)}{comma}")
    lines.append("        }")
    return lines


# Strategy fields the named PTS keys below already write.
_NAMED_STRATEGY_FIELDS = frozenset({
    "name", "is_tracker", "position_mode", "side", "symbols", "entry_setup", "daily_setup",
    "bar_size", "decision_timeframe", "session", "exit_rule", "entry_limit", "entry_stop",
    "entry_order_tif", "entry_time", "exit_limit", "exit_stop", "exit_limit_tif",
    "exit_stop_tif", "exit_time", "exit_limit_time", "exit_stop_time", "exit_qty",
    "exit_limit_qty", "exit_stop_qty", "limit_extra", "setup_score", "entry_score",
    "setup_skip", "entry_skip", "max_positions", "max_setups", "qty_type", "quantity",
    "quantity_expr", "qty_final", "slippage", "commission", "group", "strategy_type",
    "python_class", "python_strategy_id", "indicators", "vars", "python_parameters",
})


def _other_strategy_fields(s: dict[str, Any]) -> list[tuple[str, Any]]:
    """Strategy settings without a PTS name, under their own key when not default."""
    import dataclasses

    from photontest.app_services.domain.portfolio_config import StrategyConfig

    out = []
    for f in dataclasses.fields(StrategyConfig):
        key = f.name
        if key.startswith("_") or key in _NAMED_STRATEGY_FIELDS or s.get(key) is None:
            continue
        default = f.default if f.default is not dataclasses.MISSING else None
        if f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        if s[key] == default:
            continue
        out.append((key, s[key]))
    return out


def _ensure_exportable_controls(config: dict[str, Any]) -> None:
    for key in ("groups", "reporting_groups", "live_hints", "data_definitions", "selectors", "realtest_source",
                "datasets"):
        if config.get(key):
            raise ValueError(
                f"PTS export cannot represent configured {key}; export is refused"
            )

    engine_options = config.get("engine_options") or {}
    if not isinstance(engine_options, dict):
        raise ValueError("PTS export cannot represent non-dict engine_options")
    structured = _structured_option_keys()
    for key, value in engine_options.items():
        if key in structured:
            continue
        if isinstance(value, dict) and key not in {"target_policy", "beta_policy", "tf_data", "flexdata_kwargs"}:
            raise ValueError(
                f"PTS export cannot represent structured engine option {key!r}"
            )
        if isinstance(value, (list, tuple, set)) and key not in _SETTINGS_REVERSE_MAP:
            raise ValueError(
                f"PTS export cannot represent list-valued engine option {key!r}"
            )


def write_pts(config: dict[str, Any] | Any) -> str:
    """Serialize a portfolio config dict/object into .pts text."""
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    d = dict(config or {})

    _ensure_exportable_controls(d)

    name = str(d.get("name") or "").strip()
    if not name:
        raise ValueError("Portfolio config requires non-empty 'name'")

    lines: list[str] = ["# Generated by PhotonTest"]
    lines.append("")
    lines.append(f"Portfolio: {name}")

    portfolio_fields: list[tuple[str, Any]] = []
    if d.get("description"):
        portfolio_fields.append(("Description", d["description"]))
    if d.get("initial_capital") is not None:
        portfolio_fields.append(("Capital", d["initial_capital"]))
    if d.get("data_source"):
        portfolio_fields.append(("Data", d["data_source"]))
    if d.get("benchmark_source"):
        portfolio_fields.append(("Benchmark", d["benchmark_source"]))
    if d.get("start_date"):
        portfolio_fields.append(("StartDate", d["start_date"]))
    if d.get("end_date"):
        portfolio_fields.append(("EndDate", d["end_date"]))
    if d.get("account_model"):
        portfolio_fields.append(("AccountModel", d["account_model"]))

    engine_options = d.get("engine_options") or {}
    if isinstance(engine_options, dict):
        # Legacy keys go in Portfolio block
        if "engine" in engine_options:
            portfolio_fields.append(("Engine", engine_options["engine"]))
        if "allocator_mode" in engine_options:
            portfolio_fields.append(("AllocatorMode", engine_options["allocator_mode"]))
        if "price_on_market" in engine_options:
            portfolio_fields.append(("PriceOnMarket", engine_options["price_on_market"]))
        if "shared_cash" in engine_options:
            portfolio_fields.append(("SharedCash", engine_options["shared_cash"]))

    tags = d.get("tags")
    if isinstance(tags, list) and tags:
        portfolio_fields.append(("Tags", ", ".join(str(x) for x in tags)))

    for key, val in portfolio_fields:
        lines.append(f"    {key}: {_fmt_value(val)}")

    sessions = d.get("sessions")
    if sessions is not None:
        if not isinstance(sessions, dict) or any(
            not isinstance(name, str) or not isinstance(value, str)
            for name, value in sessions.items()
        ):
            raise ValueError("PTS export requires sessions to be a mapping of strings to declarations")
        lines.append("")
        lines.append("Sessions:")
        for name, declaration in sessions.items():
            try:
                parse_named_session(declaration)
            except ValueError as exc:
                raise ValueError(f"Sessions.{name}: {exc}") from exc
            lines.append(f"    {name}: {_fmt_value(declaration)}")

    include_lists = d.get("include_lists")
    if include_lists is not None:
        normalized_include_lists, include_list_errors = normalize_include_lists(
            include_lists, field_name="include_lists"
        )
        if include_list_errors:
            raise ValueError("; ".join(include_list_errors))
        lines.append("")
        lines.append("IncludeLists:")
        for name, symbols in (normalized_include_lists or {}).items():
            lines.append(f"    {name}: {', '.join(symbols)}")

    # Settings block: non-legacy engine_options
    settings_lines: list[str] = []
    if isinstance(engine_options, dict):
        eo = dict(engine_options)
        for lk in _LEGACY_ENGINE_KEYS:
            eo.pop(lk, None)
        if "ambiguity" in eo and "ambiguity_mode" not in eo:
            eo["ambiguity_mode"] = eo.pop("ambiguity")
        else:
            eo.pop("ambiguity", None)
        if "tf_data" in eo:
            from photontest.pts_parser import _parse_timeframe_sources
            sources = _parse_timeframe_sources(json.dumps(eo.pop("tf_data"), allow_nan=False))
            settings_lines.append("    TfData: " + json.dumps(sources, sort_keys=True, allow_nan=False))
        target_policy = eo.pop("target_policy", None)
        if isinstance(target_policy, dict):
            if target_policy.get("min_delta_weight") is not None:
                settings_lines.append(
                    f"    TargetMinDeltaWeight: {_fmt_value(target_policy['min_delta_weight'])}"
                )
            if target_policy.get("min_trade_value") is not None:
                settings_lines.append(
                    f"    TargetMinTradeValue: {_fmt_value(target_policy['min_trade_value'])}"
                )
            if target_policy.get("drift_band") is not None:
                settings_lines.append(
                    f"    TargetDriftBand: {_fmt_value(target_policy['drift_band'])}"
                )
        beta_policy = eo.pop("beta_policy", None)
        if isinstance(beta_policy, dict):
            beta_names = (
                ("benchmark", "BetaBenchmark"),
                ("lookback", "BetaLookback"),
                ("min_periods", "BetaMinPeriods"),
                ("min_net_beta_exposure", "MinNetBetaExposure"),
                ("max_net_beta_exposure", "MaxNetBetaExposure"),
                ("max_gross_beta_exposure", "MaxGrossBetaExposure"),
            )
            for key, name in beta_names:
                if beta_policy.get(key) is not None:
                    settings_lines.append(
                        f"    {name}: {_fmt_value(beta_policy[key])}"
                    )
            overrides = beta_policy.get("overrides")
            if isinstance(overrides, dict) and overrides:
                rendered = ", ".join(
                    f"{symbol}={_fmt_value(value)}"
                    for symbol, value in sorted(overrides.items())
                )
                settings_lines.append(f"    BetaOverrides: {rendered}")
        # UseArrays: emit single key if both are same
        arr_s = eo.pop("use_arrays_single", None)
        arr_m = eo.pop("use_arrays_multi", None)
        if arr_s is not None and arr_m is not None and arr_s == arr_m:
            settings_lines.append(f"    UseArrays: {_fmt_value(arr_s)}")
        else:
            if arr_s is not None:
                settings_lines.append(f"    UseArraysSingle: {_fmt_value(arr_s)}")
            if arr_m is not None:
                settings_lines.append(f"    UseArraysMulti: {_fmt_value(arr_m)}")
        # EntryOnSameBar (inverted from use_prev_bar_for_entries)
        prev_bar = eo.pop("use_prev_bar_for_entries", None)
        if prev_bar is not None:
            settings_lines.append(f"    EntryOnSameBar: {_fmt_value(not prev_bar)}")
        # Known settings keys
        for eng_key, dsl_name in sorted(_SETTINGS_REVERSE_MAP.items()):
            if eng_key in eo:
                val = eo.pop(eng_key)
                if isinstance(val, list):
                    settings_lines.append(f"    {dsl_name}: {', '.join(str(x) for x in val)}")
                elif isinstance(val, dict):
                    settings_lines.append(f"    {dsl_name}: {json.dumps(val, sort_keys=True, allow_nan=False)}")
                else:
                    settings_lines.append(f"    {dsl_name}: {_fmt_value(val)}")
        # Remaining engine_options under their own key: scalars as-is, schema
        # options with a dict or list value as JSON.
        structured = _structured_option_keys()
        for k, v in sorted(eo.items()):
            if isinstance(v, (dict, list)):
                if k in structured:
                    settings_lines.extend(_json_setting_lines(k, v))
            else:
                settings_lines.append(f"    {k}: {_fmt_value(v)}")
    if settings_lines:
        lines.append("")
        lines.append("Settings:")
        lines.extend(settings_lines)

    parameters = d.get("parameters")
    if isinstance(parameters, dict) and parameters:
        lines.append("")
        lines.append("Parameters:")
        for k in sorted(parameters):
            lines.append(f"    {k}: {_fmt_value(parameters[k])}")

    library = d.get("library")
    if isinstance(library, dict) and library:
        lines.append("")
        lines.append("Library:")
        for k in sorted(library):
            lines.append(f"    {k}: {_fmt_value(library[k])}")

    strategies = d.get("strategies") or []
    for strat in strategies:
        s = strat.to_dict() if hasattr(strat, "to_dict") else dict(strat or {})
        sname = str(s.get("name") or "").strip()
        if not sname:
            continue
        lines.append("")
        lines.append(f"Strategy: {sname}")

        ordered_fields: list[tuple[str, Any]] = []
        if s.get("is_tracker", False):
            ordered_fields.append(("IsTracker", "True"))
        position_mode = str(s.get("position_mode") or "orders").strip().lower()
        if position_mode != "orders":
            ordered_fields.append(("PositionMode", position_mode.capitalize()))
        if s.get("side") and position_mode != "target":
            ordered_fields.append(("Side", str(s["side"]).capitalize()))
        symbols = s.get("symbols")
        if isinstance(symbols, (list, tuple)) and symbols:
            ordered_fields.append(("Symbols", ", ".join(str(x) for x in symbols)))
        if s.get("entry_setup"):
            ordered_fields.append(("EntrySetup", s["entry_setup"]))
        if s.get("daily_setup"):
            ordered_fields.append(("DailySetup", s["daily_setup"]))
        if s.get("bar_size"):
            ordered_fields.append(("BarSize", s["bar_size"]))
        if s.get("decision_timeframe"):
            ordered_fields.append(("DecisionTimeframe", s["decision_timeframe"]))
        if s.get("session"):
            ordered_fields.append(("Session", s["session"]))
        if s.get("exit_rule"):
            ordered_fields.append(("ExitRule", s["exit_rule"]))
        if s.get("entry_limit"):
            ordered_fields.append(("EntryLimit", s["entry_limit"]))
        if s.get("entry_stop"):
            ordered_fields.append(("EntryStop", s["entry_stop"]))
        if str(s.get("entry_order_tif") or "").lower() == "day":
            ordered_fields.append(("EntryOrderTIF", "Day"))
        if s.get("entry_time"):
            ordered_fields.append(("EntryTime", render_timing_value(s["entry_time"])))
        if s.get("exit_limit"):
            ordered_fields.append(("ExitLimit", s["exit_limit"]))
        if s.get("exit_stop"):
            ordered_fields.append(("ExitStop", s["exit_stop"]))
        if str(s.get("exit_limit_tif") or "").lower() == "day":
            ordered_fields.append(("ExitLimitTIF", "Day"))
        if str(s.get("exit_stop_tif") or "").lower() == "day":
            ordered_fields.append(("ExitStopTIF", "Day"))
        if s.get("exit_time"):
            ordered_fields.append(("ExitTime", render_timing_value(s["exit_time"])))
        if s.get("exit_limit_time"):
            ordered_fields.append(("ExitLimitTime", render_timing_value(s["exit_limit_time"])))
        if s.get("exit_stop_time"):
            ordered_fields.append(("ExitStopTime", render_timing_value(s["exit_stop_time"])))
        if s.get("exit_qty"):
            ordered_fields.append(("ExitQty", s["exit_qty"]))
        if s.get("exit_limit_qty"):
            ordered_fields.append(("ExitLimitQty", s["exit_limit_qty"]))
        if s.get("exit_stop_qty"):
            ordered_fields.append(("ExitStopQty", s["exit_stop_qty"]))
        if s.get("limit_extra"):
            ordered_fields.append(("LimitExtra", s["limit_extra"]))
        if s.get("setup_score"):
            ordered_fields.append(("SetupScore", s["setup_score"]))
        if s.get("entry_score"):
            ordered_fields.append(("EntryScore", s["entry_score"]))
        if s.get("setup_skip"):
            ordered_fields.append(("SetupSkip", s["setup_skip"]))
        if s.get("entry_skip"):
            ordered_fields.append(("EntrySkip", s["entry_skip"]))
        if s.get("max_positions") is not None and position_mode != "target":
            ordered_fields.append(("MaxPositions", s["max_positions"]))
        if s.get("max_setups") is not None:
            ordered_fields.append(("MaxSetups", s["max_setups"]))

        qty_type = str(s.get("qty_type") or "").lower()
        has_quantity = s.get("quantity") is not None and position_mode != "target"
        # A percent Quantity carries its type in the % suffix.
        if qty_type and not (has_quantity and qty_type == "percent"):
            ordered_fields.append(("QtyType", qty_type.capitalize()))
        if has_quantity:
            ordered_fields.append(("Quantity", _fmt_quantity(float(s["quantity"]), qty_type)))
        if s.get("quantity_expr"):
            ordered_fields.append(("QuantityExpr", s["quantity_expr"]))
        if s.get("qty_final"):
            ordered_fields.append(("QtyFinal", s["qty_final"]))

        if s.get("slippage"):
            ordered_fields.append(("Slippage", s["slippage"]))
        if s.get("commission"):
            ordered_fields.append(("Commission", s["commission"]))
        if s.get("group"):
            ordered_fields.append(("Group", s["group"]))
        if s.get("strategy_type") and str(s["strategy_type"]).lower() != "dsl":
            ordered_fields.append(("StrategyType", s["strategy_type"]))
        if s.get("python_class"):
            ordered_fields.append(("PythonClass", s["python_class"]))
        if s.get("python_strategy_id"):
            ordered_fields.append(("PythonStrategyId", s["python_strategy_id"]))

        indicators = s.get("indicators")
        if isinstance(indicators, list) and indicators:
            ordered_fields.append(("Indicators", ", ".join(str(x) for x in indicators)))

        for key, val in ordered_fields:
            lines.append(f"    {key}: {_fmt_value(val)}")
        for key, val in _other_strategy_fields(s):
            if isinstance(val, (dict, list)):
                lines.append(f"    {key}: {json.dumps(val, sort_keys=True, allow_nan=False)}")
            else:
                lines.append(f"    {key}: {_fmt_value(val)}")

        vars_block = s.get("vars")
        if isinstance(vars_block, dict) and vars_block:
            lines.append("    Vars:")
            for k in sorted(vars_block):
                lines.append(f"        {k}: {_fmt_value(vars_block[k])}")
        python_parameters = s.get("python_parameters")
        if isinstance(python_parameters, dict) and python_parameters:
            lines.append("    PythonParameters:")
            for k in sorted(python_parameters):
                lines.append(f"        {k}: {_fmt_value(python_parameters[k])}")

    return "\n".join(lines) + "\n"


def write_pts_file(config: dict[str, Any] | Any, path: str | Path) -> None:
    """Write .pts text to disk."""
    Path(path).write_text(write_pts(config), encoding="utf-8")
