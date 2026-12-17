"""Typed RealTest source/workflow metadata models.

These objects are parser-level contracts. They describe RealTest source sections
without implying that a corresponding Photon runtime workflow is implemented.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
import re
from typing import Any, Literal


SupportClass = Literal[
    "runtime-supported",
    "artifact-only",
    "preserved-metadata",
    "first-class",
    "translated",
    "recipe-required",
    "live-rejected",
    "unsupported",
    "partial",
]

OutputFormulaSection = Literal["Results", "Trades", "Graphs", "TestScan"]
ProfileFindingCode = Literal[
    "duplicate_profile_row",
    "missing_coverage",
    "non_finite_export",
    "zero_extra",
    "rank_direction_mismatch",
    "can_trade_mismatch",
    "universe_mismatch",
]
ProfileRankDirection = Literal["ascending", "descending", "none", "unknown"]
TradeListInputKind = Literal["unknown", "round_trip", "transaction"]

_SUPPORT_CLASSES = {
    "runtime-supported",
    "artifact-only",
    "preserved-metadata",
    "first-class",
    "translated",
    "recipe-required",
    "live-rejected",
    "unsupported",
    "partial",
}
_OUTPUT_SECTIONS = {"Results", "Trades", "Graphs", "TestScan"}
_PROFILE_FINDING_CODES = {
    "duplicate_profile_row",
    "missing_coverage",
    "non_finite_export",
    "zero_extra",
    "rank_direction_mismatch",
    "can_trade_mismatch",
    "universe_mismatch",
}
_PROFILE_RANK_DIRECTIONS = {"ascending", "descending", "none", "unknown"}
_TRADE_LIST_INPUT_KINDS = {"unknown", "round_trip", "transaction"}


def _require_text(value: str | None, *, field_name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty")
    return text


def _bool_or_none(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes", "1", "y"}:
        return True
    if text in {"false", "no", "0", "n"}:
        return False
    raise ValueError(f"cannot coerce boolean value {value!r}")


def _date_value(value: str | date | datetime | None, *, field_name: str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = _require_text(str(value) if value is not None else None, field_name=field_name)
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO date") from exc
    return text


def _timestamp_value(value: str | date | datetime | None, *, field_name: str) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = _require_text(str(value) if value is not None else None, field_name=field_name)
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            date.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be an ISO date or timestamp") from exc
    return text


def _nonnegative_int(value: int | float | str, *, field_name: str) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative integer") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{field_name} must be a non-negative integer")
    if out < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return out


def _int_or_none(value: int | float | str | None, *, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{field_name} must be an integer")
    return out


def _ordered_symbol_key(value: str) -> str:
    return str(value).replace(" ", "_").upper()


_WEEKDAY_NAMES = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}
_CLOCK_RE = re.compile(r"^(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?$")
_WINDOW_RE = re.compile(
    r"(?P<start>\d{1,2}(?::\d{2})?)\s*(?:-|–|—)\s*"
    r"(?P<end>\d{1,2}(?::\d{2})?)"
)


@dataclass(frozen=True)
class SessionWindow:
    """One authored local-clock window in a named RealTest session.

    ``start_minute`` and ``end_minute`` are minutes after local midnight.  An
    equal pair denotes an overnight window.  ``weekdays`` qualifies the
    starting weekday (Monday is 0); ``None`` means every weekday. ``symbol``
    is an exact-symbol qualifier and ``list_name`` is a quoted/list qualifier.
    Runtime calendar expansion belongs to ``bar_context``.
    """

    start_minute: int
    end_minute: int
    weekdays: tuple[int, ...] | None = None
    symbol: str | None = None
    list_name: str | None = None

    def __post_init__(self) -> None:
        start = _coerce_session_minute(self.start_minute, field_name="start_minute")
        end = _coerce_session_minute(self.end_minute, field_name="end_minute")
        if start >= 1440:
            raise ValueError("start_minute must be before midnight")
        weekdays = (
            None
            if self.weekdays is None
            else tuple(sorted(set(int(day) for day in self.weekdays)))
        )
        if weekdays is not None and any(day < 0 or day > 6 for day in weekdays):
            raise ValueError("weekdays must contain values from 0 (Monday) through 6 (Sunday)")
        symbol = _clean_session_symbol(self.symbol)
        list_name = _clean_session_symbol(self.list_name)
        if symbol is not None and list_name is not None:
            raise ValueError("symbol and list_name qualifiers are mutually exclusive")
        object.__setattr__(self, "start_minute", start)
        object.__setattr__(self, "end_minute", end)
        object.__setattr__(self, "weekdays", weekdays)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "list_name", list_name)


def _coerce_session_minute(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer minute")
    try:
        minute = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer minute") from exc
    if minute != value or minute < 0 or minute > 1440:
        raise ValueError(f"{field_name} must be between 0 and 1440")
    return minute


def _clean_session_symbol(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'").strip()
    return text or None


def _split_session_parts(raw: str) -> list[str]:
    """Split comma-separated windows without splitting quoted/list symbols."""
    parts: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    for index, char in enumerate(raw):
        if quote:
            if char == quote and (index == 0 or raw[index - 1] != "\\"):
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced session qualifier brackets")
        elif char == "," and depth == 0:
            part = raw[start:index].strip()
            if not part:
                raise ValueError("session declaration contains an empty window")
            parts.append(part)
            start = index + 1
    if quote or depth:
        raise ValueError("unterminated session qualifier")
    part = raw[start:].strip()
    if not part:
        raise ValueError("session declaration contains an empty window")
    parts.append(part)
    return parts


def _parse_session_clock(raw: str, *, field_name: str) -> int:
    match = _CLOCK_RE.fullmatch(str(raw).strip())
    if not match:
        raise ValueError(f"{field_name} must be H:MM or HH:MM")
    hour = int(match.group("hour"))
    minute = int(match.group("minute") or 0)
    if minute > 59 or hour > 24 or (hour == 24 and minute != 0):
        raise ValueError(f"invalid {field_name} {raw!r}")
    return hour * 60 + minute


def _parse_session_qualifiers(text: str) -> tuple[tuple[int, ...] | None, str | None, str | None]:
    """Native prefix grammar: optional weekday range, then symbol or quoted list."""
    text = text.strip()
    weekdays = None
    match = re.match(r"([A-Za-z]+)(?:\s*-\s*([A-Za-z]+))?(?=\s|$)", text)
    if match and match.group(1).lower() in _WEEKDAY_NAMES:
        first = match.group(1).lower()
        last = (match.group(2) or first).lower()
        if last not in _WEEKDAY_NAMES:
            raise ValueError("invalid weekday range in Session")
        a, b = _WEEKDAY_NAMES[first], _WEEKDAY_NAMES[last]
        weekdays = tuple((a + offset) % 7 for offset in range((b - a) % 7 + 1))
        text = text[match.end():].strip()
    if not text:
        return weekdays, None, None
    if text.startswith('"'):
        match = re.fullmatch(r'"([^"\n]+)"', text)
        if not match:
            raise ValueError("invalid quoted include-list name in Session")
        return weekdays, None, match.group(1)
    if not re.fullmatch(r"\$?[A-Za-z0-9_.^/-]+", text):
        raise ValueError(f"invalid Session symbol qualifier {text!r}")
    return weekdays, text.removeprefix("$"), None


def parse_named_session(raw: str) -> tuple[SessionWindow, ...]:
    """Parse one named-session declaration into immutable local-clock windows.

    The function performs syntax/type validation only.  It does not resolve
    dates, timezones, exchange calendars, or symbol precedence.  Empty,
    quarterly/yearly, and otherwise unsupported declarations raise ``ValueError``.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("session declaration must be a non-empty string")
    windows: list[SessionWindow] = []
    for part in _split_session_parts(raw):
        match = _WINDOW_RE.search(part)
        if not match:
            raise ValueError(f"invalid session window {part!r}; expected 'H:MM - H:MM'")
        start = _parse_session_clock(match.group("start"), field_name="session start")
        end = _parse_session_clock(match.group("end"), field_name="session end")
        prefix = part[: match.start()].strip()
        if part[match.end():].strip():
            raise ValueError("Session qualifiers must precede the time window")
        weekdays, symbol, list_name = _parse_session_qualifiers(prefix)
        windows.append(
            SessionWindow(
                start_minute=start,
                end_minute=end,
                weekdays=weekdays,
                symbol=symbol,
                list_name=list_name,
            )
        )
    return tuple(windows)


def normalize_session_definitions(
    raw: Any,
    *,
    field_name: str = "sessions",
) -> tuple[dict[str, str] | None, list[str]]:
    """Validate a JSON-safe name-to-raw-declaration mapping."""
    if raw is None:
        return None, []
    if not isinstance(raw, dict):
        return None, [f"'{field_name}' must be a mapping of names to declarations"]
    normalized: dict[str, str] = {}
    seen_names: dict[str, str] = {}
    errors: list[str] = []
    for name, declaration in raw.items():
        path = f"{field_name}.{name}"
        if not isinstance(name, str) or not name.strip():
            errors.append(f"'{path}' name must be a non-empty string")
            continue
        display_name = name.strip()
        folded_name = display_name.casefold()
        if folded_name in seen_names:
            errors.append(
                f"'{path}' duplicates session name '{seen_names[folded_name]}' (names are case-insensitive)"
            )
            continue
        if not isinstance(declaration, str) or not declaration.strip():
            errors.append(f"'{path}' must be a non-empty string declaration")
            continue
        try:
            parse_named_session(declaration)
        except ValueError as exc:
            errors.append(f"'{path}' {exc}")
            continue
        normalized[display_name] = declaration.strip()
        seen_names[folded_name] = display_name
    return (normalized if not errors else None), errors


def normalize_include_lists(
    raw: Any,
    *,
    field_name: str = "include_lists",
) -> tuple[dict[str, list[str]] | None, list[str]]:
    """Validate a JSON-safe include-list membership mapping.

    Include lists are deliberately transport-only metadata: each case-insensitive
    list name maps to a non-empty list of non-empty symbol strings.  Provider,
    file, and watch-list references belong to the source importer and must be
    resolved there before they reach this mapping.
    """
    if raw is None:
        return None, []
    if not isinstance(raw, dict):
        return None, [f"'{field_name}' must be a mapping of names to symbol lists"]
    normalized: dict[str, list[str]] = {}
    seen_names: dict[str, str] = {}
    errors: list[str] = []
    for raw_name, raw_symbols in raw.items():
        path = f"{field_name}.{raw_name}"
        if not isinstance(raw_name, str) or not raw_name.strip():
            errors.append(f"'{path}' name must be a non-empty string")
            continue
        name = raw_name.strip()
        folded_name = name.casefold()
        if folded_name in seen_names:
            errors.append(
                f"'{path}' duplicates include-list name '{seen_names[folded_name]}' "
                "(names are case-insensitive)"
            )
            continue
        if not isinstance(raw_symbols, list) or not raw_symbols:
            errors.append(f"'{path}' must be a non-empty list of symbols")
            continue
        symbols: list[str] = []
        seen_symbols: set[str] = set()
        symbol_error = False
        for index, raw_symbol in enumerate(raw_symbols):
            symbol_path = f"{path}[{index}]"
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                errors.append(f"'{symbol_path}' must be a non-empty symbol string")
                symbol_error = True
                continue
            symbol = raw_symbol.strip()
            folded_symbol = symbol.casefold()
            if folded_symbol in seen_symbols:
                errors.append(f"'{symbol_path}' duplicates symbol {symbol!r}")
                symbol_error = True
                continue
            seen_symbols.add(folded_symbol)
            symbols.append(symbol)
        if symbol_error:
            continue
        normalized[name] = symbols
        seen_names[folded_name] = name
    return (normalized if not errors else None), errors


@dataclass(frozen=True)
class RealTestOrderedIncludeList:
    """One IncludeList occurrence with its authored order and membership."""

    symbols: list[str] = field(default_factory=list)
    name: str | None = None

    def __post_init__(self) -> None:
        symbols = [str(symbol).strip() for symbol in self.symbols]
        if any(not symbol for symbol in symbols):
            raise ValueError("ordered include-list symbols must be non-empty")
        name = str(self.name).strip() if self.name is not None else None
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "name", name or None)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RealTestOrderedIncludeList":
        return cls(
            name=payload.get("name"),
            symbols=list(payload.get("symbols") or []),
        )


@dataclass(frozen=True)
class RealTestImportSettings:
    data_file: str | None = None
    # Local CSV import recipe metadata.  The fixture-bound execution path uses
    # the manifest's data file as its authority, but retains these declarations
    # so native RTS intent is inspectable and BarTimes/BarSize can be applied.
    data_source: str | None = None
    csv_fields: str | None = None
    csv_file: str | None = None
    bar_times: str | None = None
    save_as: str | None = None
    always_import: bool = False
    bar_size: str | None = None
    classification: str | None = None
    sym_info_file: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    date_input: str | None = None
    date_display: str | None = None
    date_sym: str | None = None
    num_bars: str | None = None
    use_available_bars: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "always_import", bool(_bool_or_none(self.always_import)))
        object.__setattr__(self, "use_available_bars", _bool_or_none(self.use_available_bars))

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestImportSettings":
        return cls(**(payload or {}))


@dataclass(frozen=True)
class RealTestDataValueFileSpec:
    path: str
    date_column: str | None
    symbol_column: str | None
    field_column: str
    value_column: str
    asof_column: str | None = None
    currency_column: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _require_text(self.path, field_name="path"))
        date_column = str(self.date_column or "").strip() or None
        asof_column = str(self.asof_column or "").strip() or None
        if not date_column and not asof_column:
            raise ValueError("date_column or asof_column must be non-empty")
        object.__setattr__(self, "date_column", date_column)
        object.__setattr__(self, "asof_column", asof_column)
        object.__setattr__(self, "field_column", _require_text(self.field_column, field_name="field_column"))
        object.__setattr__(self, "value_column", _require_text(self.value_column, field_name="value_column"))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RealTestDataValueFileSpec":
        return cls(**payload)


@dataclass(frozen=True)
class RealTestEventListSpec:
    path: str
    date_column: str
    symbol_column: str | None = None
    event_column: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _require_text(self.path, field_name="path"))
        object.__setattr__(
            self,
            "date_column",
            _require_text(self.date_column, field_name="date_column"),
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RealTestEventListSpec":
        return cls(**payload)


@dataclass(frozen=True)
class RealTestOutputFormulaSpec:
    section: OutputFormulaSection
    name: str
    formula: str
    affects_engine: bool = False

    def __post_init__(self) -> None:
        if self.section not in _OUTPUT_SECTIONS:
            raise ValueError(f"output formula section must be one of {sorted(_OUTPUT_SECTIONS)}")
        object.__setattr__(self, "name", _require_text(self.name, field_name="name"))
        object.__setattr__(self, "formula", _require_text(self.formula, field_name="formula"))
        object.__setattr__(self, "affects_engine", bool(self.affects_engine))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RealTestOutputFormulaSpec":
        return cls(**payload)


@dataclass(frozen=True)
class RealTestOrderGenerationSettings:
    orders_mode: str | None = None
    order_clerk_folder: str | None = None
    orders_file: str | None = None
    orders_template: str | None = None
    orders_net_liq: str | None = None
    orders_live_data: bool | None = None
    orders_comment: str | None = None
    holiday_list: str | None = None
    exchange_map: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "orders_live_data", _bool_or_none(self.orders_live_data))

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestOrderGenerationSettings":
        return cls(**(payload or {}))


@dataclass(frozen=True)
class RealTestExecutionSettings:
    raw_fields: dict[str, str] = field(default_factory=dict)
    # raw_fields contains effective direct-test settings in source order.
    # Authored mode blocks are also preserved separately; inactive modes do not apply.
    mode_fields: dict[str, dict[str, str]] = field(default_factory=dict)
    account_size: str | None = None
    bar_size: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    data_file: str | None = None
    save_test_list_as: str | None = None
    save_trades_as: str | None = None
    save_stats_as: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_fields",
            {str(k): str(v) for k, v in dict(self.raw_fields or {}).items()},
        )
        for name in (
            "account_size",
            "bar_size",
            "start_date",
            "end_date",
            "data_file",
            "save_test_list_as",
            "save_trades_as",
            "save_stats_as",
        ):
            value = getattr(self, name)
            object.__setattr__(self, name, str(value).strip() if value else None)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestExecutionSettings":
        return cls(**(payload or {}))

    def has_content(self) -> bool:
        return bool(
            self.raw_fields
            or self.mode_fields
            or self.account_size
            or self.bar_size
            or self.start_date
            or self.end_date
            or self.data_file
            or self.save_test_list_as
            or self.save_trades_as
            or self.save_stats_as
        )


@dataclass(frozen=True)
class RealTestOptimizationSpec:
    parameters: dict[str, str] = field(default_factory=dict)
    optimize_settings: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestOptimizationSpec":
        payload = payload or {}
        return cls(
            parameters={str(k): str(v) for k, v in dict(payload.get("parameters") or {}).items()},
            optimize_settings={str(k): str(v) for k, v in dict(payload.get("optimize_settings") or {}).items()},
        )


@dataclass(frozen=True)
class RealTestTradeListSettings:
    raw_fields: dict[str, str] = field(default_factory=dict)
    tl_fields: dict[str, str] = field(default_factory=dict)
    tl_adjusted: bool | None = None
    tl_time_shift: int | None = None
    tl_strat_name: str | None = None
    tl_end_date: str | None = None
    input_kind: TradeListInputKind = "unknown"

    def __post_init__(self) -> None:
        input_kind = str(self.input_kind or "unknown")
        if input_kind not in _TRADE_LIST_INPUT_KINDS:
            raise ValueError(f"trade list input_kind must be one of {sorted(_TRADE_LIST_INPUT_KINDS)}")
        object.__setattr__(
            self,
            "raw_fields",
            {str(k): str(v) for k, v in dict(self.raw_fields or {}).items()},
        )
        object.__setattr__(
            self,
            "tl_fields",
            {str(k): str(v) for k, v in dict(self.tl_fields or {}).items()},
        )
        object.__setattr__(self, "tl_adjusted", _bool_or_none(self.tl_adjusted))
        object.__setattr__(self, "tl_time_shift", _int_or_none(self.tl_time_shift, field_name="tl_time_shift"))
        object.__setattr__(self, "tl_strat_name", str(self.tl_strat_name).strip() if self.tl_strat_name else None)
        object.__setattr__(self, "tl_end_date", str(self.tl_end_date).strip() if self.tl_end_date else None)
        object.__setattr__(self, "input_kind", input_kind)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestTradeListSettings":
        return cls(**(payload or {}))


@dataclass(frozen=True)
class RealTestWorkflowSpec:
    scan_fields: dict[str, str] = field(default_factory=dict)
    trade_list_fields: dict[str, str] = field(default_factory=dict)
    trade_list: RealTestTradeListSettings = field(default_factory=RealTestTradeListSettings)
    benchmark_strategies: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestWorkflowSpec":
        payload = payload or {}
        return cls(
            scan_fields={str(k): str(v) for k, v in dict(payload.get("scan_fields") or {}).items()},
            trade_list_fields={str(k): str(v) for k, v in dict(payload.get("trade_list_fields") or {}).items()},
            trade_list=RealTestTradeListSettings.from_dict(payload.get("trade_list")),
            benchmark_strategies=[str(v) for v in list(payload.get("benchmark_strategies") or [])],
        )


@dataclass(frozen=True)
class RealTestPyramidingSpec:
    raw_fields: dict[str, str] = field(default_factory=dict)
    support_class: SupportClass = "recipe-required"
    same_strategy_multiple_entries: str = "supported_blended_position"
    lot_accounting: str = "blended_cost_basis"
    full_realtest_lot_exit_parity: str = "unsupported"

    def __post_init__(self) -> None:
        if self.support_class not in _SUPPORT_CLASSES:
            raise ValueError(f"pyramiding support class must be one of {sorted(_SUPPORT_CLASSES)}")
        object.__setattr__(
            self,
            "raw_fields",
            {str(k): str(v) for k, v in dict(self.raw_fields or {}).items()},
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestPyramidingSpec":
        return cls(**(payload or {}))


@dataclass(frozen=True)
class RealTestSourceModel:
    import_settings: RealTestImportSettings = field(default_factory=RealTestImportSettings)
    # Ordered raw Import recipes.  Each mapping is one DataSource block and
    # keeps authored field names/values for a later source-data resolver.
    import_sources: list[dict[str, str | list[str]]] = field(default_factory=list)
    # List/path declarations accumulate rather than replacing earlier occurrences.
    import_list_items: list[tuple[str, str]] = field(default_factory=list)
    # Raw named-session declarations are retained for the P6 resolver.  The
    # parser validates their local-clock syntax; date/calendar expansion is a
    # runtime concern and is deliberately not performed here.
    sessions: dict[str, str] = field(default_factory=dict)
    test_data: dict[str, str] = field(default_factory=dict)
    strat_data: dict[str, str] = field(default_factory=dict)
    include_lists: dict[str, list[str]] = field(default_factory=dict)
    ordered_include_lists: list[RealTestOrderedIncludeList] = field(default_factory=list)
    data_value_files: list[RealTestDataValueFileSpec] = field(default_factory=list)
    event_lists: list[RealTestEventListSpec] = field(default_factory=list)
    output_formulas: list[RealTestOutputFormulaSpec] = field(default_factory=list)
    order_settings: RealTestOrderGenerationSettings = field(default_factory=RealTestOrderGenerationSettings)
    execution_settings: RealTestExecutionSettings = field(default_factory=RealTestExecutionSettings)
    optimization: RealTestOptimizationSpec = field(default_factory=RealTestOptimizationSpec)
    workflows: RealTestWorkflowSpec = field(default_factory=RealTestWorkflowSpec)
    pyramiding: RealTestPyramidingSpec = field(default_factory=RealTestPyramidingSpec)
    support_classes: dict[str, SupportClass] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bad = sorted({str(v) for v in self.support_classes.values() if v not in _SUPPORT_CLASSES})
        if bad:
            raise ValueError(f"unsupported support class value(s): {bad}")
        sessions: dict[str, str] = {}
        seen_session_names: dict[str, str] = {}
        for raw_name, raw_declaration in dict(self.sessions or {}).items():
            name = _require_text(str(raw_name), field_name="session name")
            declaration = _require_text(str(raw_declaration), field_name=f"sessions.{name}")
            folded_name = name.casefold()
            if folded_name in seen_session_names:
                raise ValueError(
                    f"session name {name!r} duplicates {seen_session_names[folded_name]!r}"
                )
            parse_named_session(declaration)
            sessions[name] = declaration
            seen_session_names[folded_name] = name
        object.__setattr__(self, "sessions", sessions)
        import_sources: list[dict[str, str | list[str]]] = []
        for index, raw_source in enumerate(self.import_sources or []):
            if not isinstance(raw_source, dict):
                raise ValueError(f"import_sources[{index}] must be a field mapping")
            source = {}
            for key, value in raw_source.items():
                if str(key).casefold() in {"includelist", "excludelist", "datapath", "syminfo", "syminfofile", "eventlistfile"}:
                    source[str(key)] = [str(item) for item in value] if isinstance(value, list) else [str(value)]
                else:
                    source[str(key)] = str(value)
            import_sources.append(source)
        object.__setattr__(self, "import_sources", import_sources)
        object.__setattr__(self, "import_list_items", [
            (str(key), str(value)) for key, value in self.import_list_items
        ])
        normalized_lists, list_errors = normalize_include_lists(
            self.include_lists, field_name="include_lists"
        )
        if list_errors:
            raise ValueError("; ".join(list_errors))
        object.__setattr__(self, "include_lists", normalized_lists or {})
        ordered_lists = [
            item if isinstance(item, RealTestOrderedIncludeList)
            else RealTestOrderedIncludeList(**dict(item))
            for item in self.ordered_include_lists
        ]
        object.__setattr__(self, "ordered_include_lists", ordered_lists)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Keep existing source snapshots/identities unchanged when these sections
        # were not authored. Presence of an empty TestData is in support_classes.
        if not self.test_data:
            payload.pop("test_data")
        if not self.strat_data:
            payload.pop("strat_data")
        if not self.import_list_items:
            payload.pop("import_list_items")
        if not self.ordered_include_lists:
            payload.pop("ordered_include_lists")
        if not self.execution_settings.mode_fields:
            payload["execution_settings"].pop("mode_fields")
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RealTestSourceModel":
        payload = payload or {}
        return cls(
            import_settings=RealTestImportSettings.from_dict(payload.get("import_settings")),
            import_sources=list(payload.get("import_sources") or []),
            import_list_items=list(payload.get("import_list_items") or []),
            sessions={str(k): str(v) for k, v in dict(payload.get("sessions") or {}).items()},
            test_data={str(k): str(v) for k, v in dict(payload.get("test_data") or {}).items()},
            strat_data={str(k): str(v) for k, v in dict(payload.get("strat_data") or {}).items()},
            include_lists={
                str(name): [str(symbol) for symbol in symbols]
                for name, symbols in dict(payload.get("include_lists") or {}).items()
            },
            ordered_include_lists=[
                RealTestOrderedIncludeList.from_dict(item)
                for item in list(payload.get("ordered_include_lists") or [])
            ],
            data_value_files=[
                RealTestDataValueFileSpec.from_dict(item)
                for item in list(payload.get("data_value_files") or [])
            ],
            event_lists=[
                RealTestEventListSpec.from_dict(item)
                for item in list(payload.get("event_lists") or [])
            ],
            output_formulas=[
                RealTestOutputFormulaSpec.from_dict(item)
                for item in list(payload.get("output_formulas") or [])
            ],
            order_settings=RealTestOrderGenerationSettings.from_dict(payload.get("order_settings")),
            execution_settings=RealTestExecutionSettings.from_dict(payload.get("execution_settings")),
            optimization=RealTestOptimizationSpec.from_dict(payload.get("optimization")),
            workflows=RealTestWorkflowSpec.from_dict(payload.get("workflows")),
            pyramiding=RealTestPyramidingSpec.from_dict(payload.get("pyramiding")),
            support_classes=dict(payload.get("support_classes") or {}),
        )

    def first_list_number(self, symbol: str) -> int:
        """Return the one-based first IncludeList occurrence containing symbol."""
        key = _ordered_symbol_key(symbol)
        if not key:
            return 0
        for number, include_list in enumerate(self.ordered_include_lists, start=1):
            if any(_ordered_symbol_key(item) == key for item in include_list.symbols):
                return number
        return 0

    def is_in_list(self, symbol: str, list_reference: int | str) -> bool:
        """Check ordinal membership or the union for a case-insensitive list name."""
        key = _ordered_symbol_key(symbol)
        if not key:
            return False
        if isinstance(list_reference, int) and not isinstance(list_reference, bool):
            if list_reference < 1 or list_reference > len(self.ordered_include_lists):
                return False
            return any(
                _ordered_symbol_key(item) == key
                for item in self.ordered_include_lists[list_reference - 1].symbols
            )
        if isinstance(list_reference, str):
            folded_name = list_reference.strip().casefold()
            return bool(folded_name) and any(
                _ordered_symbol_key(item) == key
                for include_list in self.ordered_include_lists
                if include_list.name is not None and include_list.name.casefold() == folded_name
                for item in include_list.symbols
            )
        return False

    def has_content(self) -> bool:
        return self.to_dict() != RealTestSourceModel().to_dict()
