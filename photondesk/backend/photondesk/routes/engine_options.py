"""Engine-options schema for the session popover, generated from the engine's own schema."""

from __future__ import annotations

from fastapi import APIRouter

from photontest.app_services.services.engine_options_schema import (
    ENGINE_OPTIONS_SCHEMA,
    ENGINES,
    OptionSpec,
)

router = APIRouter(prefix="/api/engine-options", tags=["engine-options"])

COMMON_KEYS = (
    "engine",
    "allocator_mode",
    "price_on_market",
    "use_prev_bar_for_entries",
    "shared_cash",
    "symbols_include",
    "symbols_exclude",
    "analysis_start",
    "timeframe",
    "market",
)

# Options left out of the popover (reserved options are left out as well).
HIDDEN_KEYS = {
    # The adapter always sets it from the strategy count (_build_engine_call_options).
    "return_portfolio",
    # Provenance the RTS import sets from the script's dataset binding (StoreValue, Prices:); editing them selects
    # nothing. Not ``reserved``: run_spec_builder strips reserved keys, and the close-only timing reads these.
    "dataset_columns",
    "dataset_prices",
    # MinOrder: specs reads specs columns only the RTS import binds; set it with the script's Settings line.
    "min_order",
}


def _control(spec: OptionSpec) -> str:
    types = spec.type if isinstance(spec.type, tuple) else (spec.type,)
    if spec.enum:
        return "select"
    if any(t in (dict, list) for t in types):
        return "json"
    if bool in types:
        return "toggle"
    if any(t in (int, float) for t in types):
        return "number"
    return "text"


def _json_safe(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


@router.get("/schema")
def get_engine_options_schema():
    """Editable engine options in schema order with their popover control and section."""
    options = []
    for key, spec in ENGINE_OPTIONS_SCHEMA.items():
        if spec.reserved or key in HIDDEN_KEYS:
            continue
        control = _control(spec)
        choices = None
        if control == "select":
            choices = list(ENGINES) if key == "engine" else [v for v in spec.enum if v is not None]
        options.append({
            "key": key,
            "control": control,
            "default": _json_safe(spec.default),
            "options": choices,
            "description": spec.description,
            "section": "common" if key in COMMON_KEYS else "advanced",
        })
    return {"options": options}
