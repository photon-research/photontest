"""Parse PhotonTest .pts files into portfolio dictionaries.

Module invariants:
- Structure parsing is intentionally simple (section + indented key/value blocks).
- Expression strings are treated as opaque text; this module never evaluates them.
- Parsed strategies always include ``indicators=[]`` unless explicitly provided.

Gotchas:
- ``Vars:`` is a nested block inside a strategy block (one indent step deeper than strategy keys).
- ``QtyType: Percent`` with ``Quantity: 25`` is interpreted as 25% -> 0.25.
- Unknown sections/fields emit warnings (forward-compatible) instead of hard failing.
"""

from __future__ import annotations

from pathlib import Path
import json
import re
from typing import Any, Callable

from photontest.config_schema import ConfigNote, parse_numeric
from photontest.offset_bars import validate_bar_offset
from photontest.order_timing import (
    normalize_entry_time,
    normalize_exit_order_time,
    normalize_exit_rule_time,
    normalize_order_tif,
)
from photontest.realtest_normalize import _CROSS_AGG_NAMES
from photontest.realtest_source_models import (
    normalize_include_lists,
    parse_named_session,
)


_RX_SECTION = re.compile(r"^([A-Za-z_]\w*)\s*:\s*(.*?)\s*$")
_RX_KEYVAL = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*(.*?)\s*$")
_RX_AGG_LINE = re.compile(r"^#([A-Za-z_]\w*)")
_RX_INT_LITERAL = re.compile(r"^[+-]?\d+$")
_RX_FLOAT_LITERAL = re.compile(
    r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$"
)

_VALID_SECTIONS = {
    "portfolio",
    "parameters",
    "library",
    "template",
    "strategy",
    "settings",
    "data",
    "sessions",
    "includelists",
}


class PtsParseError(ValueError):
    """Raised for fatal .pts parsing problems."""


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_section_header(line: str) -> bool:
    if _indent(line) != 0:
        return False
    return bool(_RX_SECTION.match(line))


def _is_skippable_full_line_comment(line: str) -> bool:
    s = line.lstrip()
    if not s.startswith("#"):
        return False
    m = _RX_AGG_LINE.match(s)
    return not (m and m.group(1).lower() in _CROSS_AGG_NAMES)


def _detect_block_indent(lines: list[str], start_idx: int) -> int:
    """Scan forward from *start_idx* to find the indent of the first non-empty
    indented line before the next section header.  Falls back to 4."""
    for j in range(start_idx, len(lines)):
        ln = lines[j]
        if not ln.strip():
            continue
        if _is_section_header(ln):
            break
        ind = _indent(ln)
        if ind > 0:
            return ind
    return 4


def _normalize_parts(parts: list[str]) -> str:
    return " ".join(p.strip() for p in parts if p.strip())


def _parse_bool(raw: str) -> bool:
    token = raw.strip().lower()
    if token in {"1", "true", "yes", "on"}:
        return True
    if token in {"0", "false", "no", "off"}:
        return False
    raise PtsParseError(
        f"invalid boolean token {raw!r}; expected true/false"
    )


def _parse_timeframe_sources(raw: str) -> dict[str, Any]:
    """PTS carries managed history descriptors as one explicit JSON setting."""
    try:
        value = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise PtsParseError("TfData requires a JSON object") from exc
    if not isinstance(value, dict):
        raise PtsParseError("TfData requires a JSON object")
    from photontest.app_services.services.engine_options_schema import sanitize_engine_options
    clean, _, errors = sanitize_engine_options({"tf_data": value}, fill_defaults=False)
    if errors:
        raise PtsParseError("; ".join(str(error) for error in errors))
    return clean["tf_data"]


def _parse_json_object(raw: str, field_name: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise PtsParseError(f"{field_name} requires a JSON object") from exc
    if not isinstance(value, dict):
        raise PtsParseError(f"{field_name} requires a JSON object")
    return value


def _schema_option_types(key: str) -> tuple[type, ...] | None:
    """The engine-option schema types for *key*, or None for a key the schema lacks."""
    from photontest.app_services.services.engine_options_schema import ENGINE_OPTIONS_SCHEMA

    spec = ENGINE_OPTIONS_SCHEMA.get(key)
    if spec is None:
        return None
    return spec.type if isinstance(spec.type, tuple) else (spec.type,)


def _parse_unknown_scalar(raw: str) -> int | float | bool | str:
    """Parse an unknown Settings value without inventing structured syntax."""
    text = str(raw).strip()
    token = text.lower()
    if token == "true":
        return True
    if token == "false":
        return False
    if _RX_INT_LITERAL.fullmatch(text):
        return int(text)
    if _RX_FLOAT_LITERAL.fullmatch(text):
        return float(text)
    return text


def _read_block(
    lines: list[str], start_idx: int, base_indent: int, nest_step: int
) -> tuple[dict[str, Any], int]:
    out: dict[str, Any] = {}
    i = start_idx
    cur_key: str | None = None
    cur_indent: int | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_key, buf
        if cur_key is None:
            buf = []
            return
        out[cur_key] = _normalize_parts(buf)
        cur_key = None
        buf = []

    while i < len(lines):
        raw = lines[i]
        if not raw.strip():
            i += 1
            continue
        indent = _indent(raw)
        if indent < base_indent:
            break
        if _is_section_header(raw):
            break
        m = _RX_KEYVAL.match(raw)
        if m and indent == base_indent:
            _flush()
            key = m.group(1).strip()
            val = m.group(2).strip()
            # Nested strategy dictionaries.
            if key.lower() in {"vars", "pythonparameters"} and val == "":
                nested, j = _read_block(lines, i + 1, base_indent + nest_step, nest_step)
                out[key] = nested
                i = j
                continue
            cur_key = key
            cur_indent = indent
            buf = [val] if val else []
            i += 1
            continue
        if cur_key is not None and cur_indent is not None and indent > cur_indent:
            buf.append(raw.strip())
            i += 1
            continue
        if cur_key is not None:
            buf.append(raw.strip())
            i += 1
            continue
        i += 1
    _flush()
    return out, i


def _map_fields(
    fields: dict[str, Any],
    mapping: dict[str, tuple[str, Callable[[str], Any]]],
    *,
    section_label: str,
    ignore_keys: set[str] | None = None,
    notes: list[ConfigNote] | None = None,
    other: dict[str, Callable[[str], Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ignored = {k.lower() for k in (ignore_keys or set())}
    for raw_key, raw_val in fields.items():
        key_l = raw_key.lower()
        if key_l in ignored:
            continue
        if key_l not in mapping:
            if other is not None and raw_key in other:
                out[raw_key] = other[raw_key](raw_val)
                continue
            if notes is not None:
                notes.append(ConfigNote(level="warning", path=section_label, message=f"Unknown field '{raw_key}' in {section_label}; ignoring", source="pts_parser"))
            continue
        target, conv = mapping[key_l]
        try:
            out[target] = conv(raw_val)
        except (ValueError, TypeError) as exc:
            raise PtsParseError(f"{section_label}.{raw_key}: {exc}") from exc
    return out


_PORTFOLIO_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "description": ("description", str),
    "capital": ("initial_capital", float),
    "data": ("data_source", str),
    "benchmark": ("benchmark_source", str),
    "startdate": ("start_date", str),
    "enddate": ("end_date", str),
    "accountmodel": ("account_model", lambda v: str(v).strip()),
    "tags": ("tags", lambda v: [x.strip() for x in str(v).split(",") if x.strip()]),
}

_ENGINE_OPTION_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "engine": ("engine", str),
    "allocatormode": ("allocator_mode", str),
    "priceonmarket": ("price_on_market", str),
    "sharedcash": ("shared_cash", _parse_bool),
}

_SETTINGS_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "timeframe": ("timeframe", str),
    "tfdata": ("tf_data", _parse_timeframe_sources),
    "market": ("market", str),
    "baroffsetminutes": (
        "bar_offset_minutes",
        lambda v: validate_bar_offset(int(str(v).strip())),
    ),
    "capitalfactor": ("capital_factor", lambda v: float(str(v).strip())),
    "fixedsizingcapital": (
        "fixed_sizing_capital",
        lambda v: float(str(v).strip()),
    ),
    "barspersession": ("bars_per_session", lambda v: int(float(str(v).strip()))),
    "tradingdaysperyear": ("trading_days_per_year", lambda v: int(float(str(v).strip()))),
    "timeindexguard": ("time_index_guard", str),
    "universe": ("flexdata_universe", str),
    "priceonmarket": ("price_on_market", str),
    "gapawareexits": ("gap_aware_exits", _parse_bool),
    "usearrays": ("_use_arrays", _parse_bool),
    "usearrayssingle": ("use_arrays_single", _parse_bool),
    "usearraysmulti": ("use_arrays_multi", _parse_bool),
    "dtype": ("dtype", str),
    "analysisstart": ("analysis_start", str),
    "symbolsinclude": ("symbols_include", lambda v: [x.strip() for x in str(v).split(",") if x.strip()]),
    "symbolsexclude": ("symbols_exclude", lambda v: [x.strip() for x in str(v).split(",") if x.strip()]),
    "entryonsamebar": ("_entry_on_same_bar", _parse_bool),
    "sharedcash": ("shared_cash", _parse_bool),
    "allocatormode": ("allocator_mode", str),
    "engine": ("engine", str),
    "parallelworkers": ("max_workers", lambda v: int(float(str(v).strip()))),
    "flexdatakwargs": ("flexdata_kwargs", lambda v: _parse_json_object(v, "FlexdataKwargs")),
    # Commission / fees
    "commissionrate": ("commission_rate", lambda v: float(str(v).strip())),
    "entryfeerate": ("entry_fee_rate", lambda v: float(str(v).strip())),
    "exitfeerate": ("exit_fee_rate", lambda v: float(str(v).strip())),
    "commissionfixed": ("commission_fixed", lambda v: float(str(v).strip())),
    "feemodel": ("fee_model", str),
    # Ambiguity (intrabar stop/limit resolution)
    "ambiguity": ("ambiguity_mode", lambda v: str(v).strip().lower()),
    # Exposure limits
    "minnetexposure": ("min_net_exposure", lambda v: float(str(v).strip())),
    "maxnetexposure": ("max_net_exposure", lambda v: float(str(v).strip())),
    "maxgrossexposure": ("max_gross_exposure", lambda v: float(str(v).strip())),
    "maxsymbolexposure": ("max_symbol_exposure", lambda v: float(str(v).strip())),
    "targetmindeltaweight": ("_target_min_delta_weight", lambda v: float(str(v).strip())),
    "targetmintradevalue": ("_target_min_trade_value", lambda v: float(str(v).strip())),
    "targetdriftband": ("_target_drift_band", lambda v: float(str(v).strip())),
    "betabenchmark": ("_beta_benchmark", str),
    "betalookback": ("_beta_lookback", lambda v: int(str(v).strip())),
    "betaminperiods": ("_beta_min_periods", lambda v: int(str(v).strip())),
    "minnetbetaexposure": ("_beta_min_net", lambda v: float(str(v).strip())),
    "maxnetbetaexposure": ("_beta_max_net", lambda v: float(str(v).strip())),
    "maxgrossbetaexposure": ("_beta_max_gross", lambda v: float(str(v).strip())),
    "betaoverrides": ("_beta_overrides", str),
    "allowoppositesamesym": ("allow_opposite_same_sym", _parse_bool),
    # Same-symbol limits
    "maxsamesymbol": ("max_same_symbol_limit", lambda v: int(float(str(v).strip()))),
    "maxsamesymbolsideaware": ("max_same_symbol_side_aware", _parse_bool),
    # Entry gating
    "entryrequireflatprevclose": ("entry_require_flat_prev_close", _parse_bool),
}


def _map_settings_fields(
    fields: dict[str, Any], notes: list[ConfigNote]
) -> dict[str, Any]:
    """Map known Settings; other engine options keep their own key.

    A key the engine-option schema knows is taken silently (a dict or list option
    as JSON, as the writer emits it); any other key is preserved with a warning.
    """
    out = _map_fields(
        fields,
        _SETTINGS_FIELDS,
        section_label="Settings",
    )
    for raw_key, raw_val in fields.items():
        if raw_key.lower() in _SETTINGS_FIELDS:
            continue
        types = _schema_option_types(raw_key)
        if types is not None and (dict in types or list in types) and str(raw_val).strip().startswith(("{", "[")):
            try:
                out[raw_key] = json.loads(str(raw_val))
            except ValueError as exc:
                raise PtsParseError(f"Settings.{raw_key}: invalid JSON ({exc})") from exc
            continue
        out[raw_key] = _parse_unknown_scalar(raw_val)
        if types is not None:
            continue
        notes.append(
            ConfigNote(
                level="warning",
                path="Settings",
                message=(
                    f"Unknown field '{raw_key}' in Settings; preserving as engine option"
                ),
                source="pts_parser",
            )
        )
    return out

_STRATEGY_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "istracker": ("is_tracker", _parse_bool),
    "decisiontimeframe": ("decision_timeframe", str),
    "barsize": ("bar_size", lambda v: str(v).strip().lower()),
    "session": ("session", lambda v: str(v).strip()),
    "positionmode": ("position_mode", lambda v: str(v).strip().lower()),
    "side": ("side", lambda v: str(v).lower()),
    "entrysetup": ("entry_setup", str),
    "exitrule": ("exit_rule", str),
    "dailysetup": ("daily_setup", str),
    "entrylimit": ("entry_limit", str),
    "entrystop": ("entry_stop", str),
    "entryordertif": (
        "entry_order_tif",
        lambda v: _normalize_pts_order_tif(v, field_name="entry_order_tif"),
    ),
    "entrytime": ("entry_time", lambda v: normalize_entry_time(v, default=None)),
    "exitlimit": ("exit_limit", str),
    "exitstop": ("exit_stop", str),
    "exitlimittif": (
        "exit_limit_tif",
        lambda v: _normalize_pts_order_tif(v, field_name="exit_limit_tif"),
    ),
    "exitstoptif": (
        "exit_stop_tif",
        lambda v: _normalize_pts_order_tif(v, field_name="exit_stop_tif"),
    ),
    "exittime": ("exit_time", lambda v: normalize_exit_rule_time(v, default=None)),
    "exitlimittime": ("exit_limit_time", lambda v: normalize_exit_order_time(v, default=None, field_name="exit_limit_time")),
    "exitstoptime": ("exit_stop_time", lambda v: normalize_exit_order_time(v, default=None, field_name="exit_stop_time")),
    "exitqty": ("exit_qty", str),
    "exitlimitqty": ("exit_limit_qty", str),
    "exitstopqty": ("exit_stop_qty", str),
    "limitextra": ("limit_extra", str),
    "setupscore": ("setup_score", str),
    "entryscore": ("entry_score", str),
    "maxpositions": ("max_positions", lambda v: int(float(str(v).strip()))),
    "maxsetups": ("max_setups", parse_numeric),
    # RealTest's QtyType Value is a money amount.
    "qtytype": ("qty_type", lambda v: "money" if str(v).strip().lower() == "value" else str(v).lower()),
    "quantity": ("_quantity_raw", str),
    "quantityexpr": ("quantity_expr", str),
    "qtyfinal": ("qty_final", str),
    "slippage": ("slippage", str),
    "commission": ("commission", str),
    "setupskip": ("setup_skip", str),
    "entryskip": ("entry_skip", str),
    "group": ("group", str),
    "using": ("_using", str),
    "indicators": ("indicators", lambda v: [x.strip() for x in str(v).split(",") if x.strip()]),
    "symbols": ("symbols", lambda v: [x.strip() for x in str(v).split(",") if x.strip()]),
    "strategytype": ("strategy_type", lambda v: str(v).lower()),
    "pythonclass": ("python_class", str),
    "pythonstrategyid": ("python_strategy_id", str),
}


def _strategy_field_parsers() -> dict[str, Callable[[str], Any]]:
    """StrategyConfig fields without a PTS name, written by pts_writer under their own key."""
    import dataclasses

    from photontest.app_services.domain.portfolio_config import StrategyConfig

    def parse(annotation: str) -> Callable[[str], Any]:
        def conv(raw: str) -> Any:
            text = str(raw).strip()
            if text.startswith(("{", "[")) and ("dict" in annotation or "list" in annotation):
                try:
                    return json.loads(text)
                except ValueError as exc:
                    raise PtsParseError(f"invalid JSON ({exc})") from exc
            numeric = _RX_INT_LITERAL.fullmatch(text) or _RX_FLOAT_LITERAL.fullmatch(text)
            if "str" in annotation and not (numeric and ("float" in annotation or "int" in annotation)):
                return text
            return _parse_unknown_scalar(text)
        return conv

    return {
        f.name: parse(str(f.type))
        for f in dataclasses.fields(StrategyConfig)
        if not f.name.startswith("_") and f.name.lower() not in _STRATEGY_FIELDS
    }


def _normalize_pts_order_tif(raw: str, *, field_name: str) -> str | None:
    try:
        return normalize_order_tif(raw, field_name=field_name)
    except (TypeError, ValueError) as exc:
        raise PtsParseError(str(exc)) from exc


def _parse_quantity(raw: str) -> tuple[float, str | None]:
    text = str(raw).strip()
    if not text:
        raise PtsParseError("Quantity cannot be empty")
    if text.endswith("%"):
        return float(text[:-1].strip()) / 100.0, "percent"
    return float(text), None


def _post_process_settings(opts: dict[str, Any]) -> dict[str, Any]:
    """Expand sentinel keys from Settings mapping."""
    if "_use_arrays" in opts:
        val = opts.pop("_use_arrays")
        opts.setdefault("use_arrays_single", val)
        opts.setdefault("use_arrays_multi", val)
    if "_entry_on_same_bar" in opts:
        val = opts.pop("_entry_on_same_bar")
        opts.setdefault("use_prev_bar_for_entries", not val)
    target_policy: dict[str, float] = {}
    if "_target_min_delta_weight" in opts:
        target_policy["min_delta_weight"] = float(opts.pop("_target_min_delta_weight"))
    if "_target_min_trade_value" in opts:
        target_policy["min_trade_value"] = float(opts.pop("_target_min_trade_value"))
    if "_target_drift_band" in opts:
        target_policy["drift_band"] = float(opts.pop("_target_drift_band"))
    if target_policy:
        opts["target_policy"] = target_policy
    beta_sentinels = {
        "benchmark": "_beta_benchmark",
        "lookback": "_beta_lookback",
        "min_periods": "_beta_min_periods",
        "min_net_beta_exposure": "_beta_min_net",
        "max_net_beta_exposure": "_beta_max_net",
        "max_gross_beta_exposure": "_beta_max_gross",
    }
    beta_policy = {
        key: opts.pop(sentinel)
        for key, sentinel in beta_sentinels.items()
        if sentinel in opts
    }
    if "_beta_overrides" in opts:
        overrides: dict[str, float] = {}
        for item in str(opts.pop("_beta_overrides")).split(","):
            if not item.strip() or "=" not in item:
                raise PtsParseError("BetaOverrides must use SYMBOL=number entries")
            symbol, raw_value = item.split("=", 1)
            normalized_symbol = symbol.strip().upper()
            if not normalized_symbol or normalized_symbol in overrides:
                raise PtsParseError(
                    f"BetaOverrides contains an empty or duplicate symbol {normalized_symbol!r}"
                )
            overrides[normalized_symbol] = float(raw_value.strip())
        beta_policy["overrides"] = overrides
    if beta_policy:
        from photontest.engine.beta_policy import beta_policy_dict

        beta_policy = beta_policy_dict(beta_policy)
        opts["beta_policy"] = beta_policy
    return opts


def _overlay_raw(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """Overlay child raw fields on base. Vars: are dict-merged, everything else replaced."""
    base = dict(base)
    child = {k: v for k, v in child.items() if k.lower() != "using"}
    parent_vars: dict[str, Any] = {}
    child_vars: dict[str, Any] = {}
    for k in list(base):
        if k.lower() == "vars" and isinstance(base[k], dict):
            parent_vars = base.pop(k)
    for k in list(child):
        if k.lower() == "vars" and isinstance(child[k], dict):
            child_vars = child.pop(k)
    base.update(child)
    merged = {**parent_vars, **child_vars}
    if merged:
        base["Vars"] = merged
    return base


def _resolve_chain(
    name: str,
    registry: dict[str, dict[str, Any]],
    seen: list[str] | None = None,
) -> dict[str, Any]:
    """Walk Using: chain, return merged RAW fields (ancestor-first, child overrides)."""
    if seen is None:
        seen = []
    if name in seen:
        raise PtsParseError(f"Circular inheritance: {' -> '.join(seen)} -> {name}")
    if name not in registry:
        raise PtsParseError(f"Using: references unknown template/strategy '{name}'")
    raw = dict(registry[name])
    using = None
    for k in list(raw):
        if k.lower() == "using":
            using = str(raw.pop(k)).strip()
            break
    if not using:
        return raw
    targets = [t.strip() for t in using.split(",") if t.strip()]
    base: dict[str, Any] = {}
    for t in targets:
        resolved = _resolve_chain(t, registry, seen + [name])
        base = _overlay_raw(base, resolved)
    return _overlay_raw(base, raw)


def _get_fallback_template(
    registry: dict[str, dict[str, Any]],
    template_names: set[str],
    notes: list[ConfigNote],
    strategy_name: str,
) -> dict[str, Any] | None:
    """Fallback for strategies without Using:. Returns resolved template fields or None."""
    target = None
    if "_default" in template_names:
        target = "_default"
    elif len(template_names) == 1:
        target = next(iter(template_names))
        notes.append(ConfigNote(
            level="info", path=f"Strategy:{strategy_name}",
            message=(f"Strategy '{strategy_name}' has no Using: and takes the only template "
                     f"'{target}' declared above it; add Using: {target} to make this explicit"),
            source="pts_parser",
        ))
    if target is None:
        return None
    try:
        return _resolve_chain(target, registry)
    except PtsParseError as e:
        notes.append(ConfigNote(
            level="warning", path=f"Template:{target}",
            message=f"Could not resolve fallback template: {e}",
            source="pts_parser",
        ))
        return None


def _normalize_import_defaults(d: dict[str, Any]) -> dict[str, Any]:
    for s in d.get("strategies", []):
        s.setdefault("indicators", [])
    return d


def parse_pts(text: str) -> tuple[dict[str, Any], list[ConfigNote]]:
    """Parse .pts text into a raw portfolio dict and structured notes."""
    lines = [ln.rstrip("\n").expandtabs(4) for ln in text.splitlines()]
    lines = [ln for ln in lines if not _is_skippable_full_line_comment(ln)]
    notes: list[ConfigNote] = []

    portfolio_header: str | None = None
    portfolio_fields: dict[str, Any] = {}
    settings_fields: dict[str, Any] | None = None
    data_entries: dict[str, str] | None = None
    library: dict[str, str] | None = None
    parameters: dict[str, int | float | str] | None = None
    sessions: dict[str, str] | None = None
    include_lists: dict[str, list[str]] | None = None
    registry: dict[str, dict[str, Any]] = {}
    template_names: set[str] = set()
    strategies: list[dict[str, Any]] = []
    seen_strategy_names: set[str] = set()

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if _indent(line) != 0:
            notes.append(ConfigNote(level="warning", path="", message=f"Ignoring unexpected indented line at top level: {line!r}", source="pts_parser"))
            i += 1
            continue
        m = _RX_SECTION.match(line)
        if not m:
            notes.append(ConfigNote(level="warning", path="", message=f"Ignoring malformed top-level line: {line!r}", source="pts_parser"))
            i += 1
            continue
        section = m.group(1).strip()
        rest = m.group(2).strip()
        section_l = section.lower()
        if section_l not in _VALID_SECTIONS:
            notes.append(ConfigNote(level="warning", path=section, message=f"Unknown section '{section}', ignoring", source="pts_parser"))
            step = _detect_block_indent(lines, i + 1)
            _, j = _read_block(lines, i + 1, step, step)
            i = j
            continue
        step = _detect_block_indent(lines, i + 1)
        block, j = _read_block(lines, i + 1, step, step)

        if section_l == "portfolio":
            if portfolio_header is not None:
                raise PtsParseError("Multiple Portfolio sections found")
            portfolio_header = rest
            portfolio_fields = block

        elif section_l == "settings":
            if settings_fields is not None:
                raise PtsParseError("Multiple Settings sections found")
            settings_fields = block

        elif section_l == "data":
            if data_entries is not None:
                raise PtsParseError("Multiple Data sections found")
            data_entries = {k: str(v) for k, v in block.items()}

        elif section_l == "template":
            tpl_name = rest.strip() if rest else "_default"
            if tpl_name in registry:
                notes.append(ConfigNote(
                    level="warning", path=f"Template:{tpl_name}",
                    message=f"Duplicate template name '{tpl_name}', overwriting previous",
                    source="pts_parser",
                ))
            registry[tpl_name] = dict(block)
            template_names.add(tpl_name)

        elif section_l == "library":
            if library is not None:
                raise PtsParseError("Multiple Library sections found")
            library = {k: str(v) for k, v in block.items()}

        elif section_l == "parameters":
            if parameters is not None:
                raise PtsParseError("Multiple Parameters sections found")
            parameters = {k: parse_numeric(v) for k, v in block.items()}

        elif section_l == "sessions":
            if sessions is not None:
                raise PtsParseError("Multiple Sessions sections found")
            sessions = {}
            seen_session_names: dict[str, str] = {}
            for name, declaration in block.items():
                session_name = str(name).strip()
                session_declaration = str(declaration).strip()
                if not session_name:
                    raise PtsParseError("Sessions contains an empty session name")
                folded_name = session_name.casefold()
                if folded_name in seen_session_names:
                    raise PtsParseError(
                        f"Duplicate named session name: {session_name!r} "
                        f"(matches {seen_session_names[folded_name]!r})"
                    )
                try:
                    parse_named_session(session_declaration)
                except ValueError as exc:
                    raise PtsParseError(
                        f"Sessions.{session_name}: {exc}"
                    ) from exc
                sessions[session_name] = session_declaration
                seen_session_names[folded_name] = session_name

        elif section_l == "includelists":
            if include_lists is not None:
                raise PtsParseError("Multiple IncludeLists sections found")
            raw_lists = {
                str(name).strip(): [
                    symbol.strip()
                    for symbol in str(value).split(",")
                    if symbol.strip()
                ]
                for name, value in block.items()
            }
            include_lists, include_list_errors = normalize_include_lists(
                raw_lists, field_name="include_lists"
            )
            if include_list_errors:
                raise PtsParseError("; ".join(include_list_errors))

        elif section_l == "strategy":
            if not rest:
                raise PtsParseError("Strategy section must have a name")
            if rest in seen_strategy_names:
                raise PtsParseError(f"Duplicate Strategy name: {rest!r}")
            seen_strategy_names.add(rest)

            # Warn if strategy shadows a template/strategy in registry
            if rest in registry:
                notes.append(ConfigNote(
                    level="warning", path=f"Strategy:{rest}",
                    message=f"Strategy '{rest}' shadows existing template/strategy in registry",
                    source="pts_parser",
                ))
                template_names.discard(rest)
            # Store raw block (enables strategy-to-strategy inheritance)
            registry[rest] = dict(block)

            # Determine base fields via Using: or fallback
            using_key = next((k for k in block if k.lower() == "using"), None)
            using_target = str(block[using_key]).strip() if using_key else None

            if using_target:
                # Multi-Using resolved inside _resolve_chain (comma-split)
                targets = [t.strip() for t in using_target.split(",") if t.strip()]
                base: dict[str, Any] = {}
                for t in targets:
                    base = _overlay_raw(base, _resolve_chain(t, registry))
            else:
                base = _get_fallback_template(registry, template_names, notes, rest) or {}
            raw_merged = _overlay_raw(base, block)

            strat = _map_fields(
                raw_merged, _STRATEGY_FIELDS,
                section_label=f"Strategy:{rest}",
                ignore_keys={"vars", "pythonparameters"},
                notes=notes,
                other=_strategy_field_parsers(),
            )
            strat["name"] = rest
            strat.setdefault("strategy_type", "dsl")
            strat.pop("_using", None)
            if not isinstance(strat.get("indicators"), list):
                strat["indicators"] = []

            # Handle Vars from merged result
            vars_key = next((k for k in raw_merged if k.lower() == "vars"), None)
            if vars_key and isinstance(raw_merged.get(vars_key), dict):
                strat["vars"] = {k: str(v) for k, v in raw_merged[vars_key].items()}
            py_params_key = next((k for k in raw_merged if k.lower() == "pythonparameters"), None)
            if py_params_key and isinstance(raw_merged.get(py_params_key), dict):
                strat["python_parameters"] = {
                    k: parse_numeric(v) for k, v in raw_merged[py_params_key].items()
                }

            # Quantity normalization
            qty_raw = str(strat.pop("_quantity_raw", "")).strip() if "_quantity_raw" in strat else ""
            if qty_raw and "quantity_expr" in strat:
                # A numeric Quantity beside QuantityExpr is kept (writer round trip);
                # a non-numeric one stays ignored, as before.
                try:
                    _parse_quantity(qty_raw)
                except (PtsParseError, ValueError):
                    qty_raw = ""
            if qty_raw:
                try:
                    qty_val, qty_type_from_percent = _parse_quantity(qty_raw)
                except ValueError as exc:
                    raise PtsParseError(f"Strategy:{rest}.Quantity: {exc}") from exc
                # A bare percent above 1 is percentage points; up to 1 it stays a fraction.
                if strat.get("qty_type") == "percent" and qty_type_from_percent is None and qty_val > 1.0:
                    notes.append(ConfigNote(level="warning", path=f"Strategy:{rest}", message=f"Strategy '{rest}': QtyType=percent with Quantity={qty_val}; interpreting as {qty_val/100.0}", source="pts_parser"))
                    qty_val = qty_val / 100.0
                strat["quantity"] = qty_val
                if qty_type_from_percent:
                    strat["qty_type"] = qty_type_from_percent

            # Validation
            if strat.get("strategy_type") == "python" and not (
                str(strat.get("python_strategy_id") or "").strip()
                or str(strat.get("python_class") or "").strip()
            ):
                raise PtsParseError(
                    f"Strategy '{rest}' has strategy_type=python but missing PythonStrategyId"
                )
            position_mode = str(strat.get("position_mode") or "orders").strip().lower()
            if position_mode not in {"orders", "target"}:
                raise PtsParseError(
                    f"Strategy '{rest}' PositionMode must be Orders or Target"
                )
            if position_mode == "target":
                # event-timed targets (target_events) replace QuantityExpr and the timing; config_schema checks them
                if strat.get("target_events") is None and not str(strat.get("quantity_expr") or "").strip():
                    raise PtsParseError(
                        f"Strategy '{rest}' target mode requires QuantityExpr"
                    )
                entry_time = str(strat.get("entry_time") or "next_open")
                exit_time = str(strat.get("exit_time") or "next_open")
                if entry_time != exit_time and strat.get("target_events") is None:
                    raise PtsParseError(
                        f"Strategy '{rest}' target EntryTime and ExitTime must match"
                    )
            elif str(strat.get("strategy_type") or "dsl").lower() == "dsl":
                if not str(strat.get("entry_setup") or "").strip():
                    raise PtsParseError(f"Strategy '{rest}' missing EntrySetup")
                if not str(strat.get("exit_rule") or "").strip():
                    raise PtsParseError(f"Strategy '{rest}' missing ExitRule")
            strategies.append(strat)
        i = j

    if not portfolio_header:
        raise PtsParseError("Missing required Portfolio section")
    if not strategies:
        raise PtsParseError("At least one Strategy section is required")

    result: dict[str, Any] = {"name": portfolio_header, "strategies": strategies}
    p_fields = _map_fields(
        portfolio_fields, _PORTFOLIO_FIELDS,
        section_label="Portfolio",
        ignore_keys=set(_ENGINE_OPTION_FIELDS),
        notes=notes,
    )
    result.update(p_fields)
    engine_opts = _map_fields(
        portfolio_fields, _ENGINE_OPTION_FIELDS,
        section_label="Portfolio",
        ignore_keys=set(_PORTFOLIO_FIELDS),
        notes=notes,
    )
    # Merge Settings section into engine_options (Settings wins over Portfolio-level legacy keys)
    if settings_fields is not None:
        settings_opts = _map_settings_fields(settings_fields, notes)
        settings_opts = _post_process_settings(settings_opts)
        for k, v in settings_opts.items():
            if k in engine_opts:
                notes.append(ConfigNote(
                    level="warning", path="Settings",
                    message=f"Settings overrides Portfolio-level '{k}'",
                    source="pts_parser",
                ))
            engine_opts[k] = v
    if engine_opts:
        result["engine_options"] = engine_opts
    # Merge Data + Library
    merged_library: dict[str, str] = {}
    if data_entries is not None:
        merged_library.update(data_entries)
    if library is not None:
        for k, v in library.items():
            if k in merged_library:
                notes.append(ConfigNote(
                    level="warning", path="Library",
                    message=f"Library key '{k}' overrides Data key with same name",
                    source="pts_parser",
                ))
            merged_library[k] = v
    if merged_library:
        result["library"] = merged_library
    if parameters is not None:
        result["parameters"] = parameters
    if sessions is not None:
        result["sessions"] = sessions
    if include_lists is not None:
        result["include_lists"] = include_lists
    return _normalize_import_defaults(result), notes


def parse_pts_file(path: str | Path) -> tuple[dict[str, Any], list[ConfigNote]]:
    """Parse a .pts file from disk."""
    p = Path(path)
    return parse_pts(p.read_text(encoding="utf-8"))
