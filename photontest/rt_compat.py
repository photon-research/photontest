"""Base-name lookup with the legacy ``*_rt`` alias names (library data-block mode copies base names there)."""

from __future__ import annotations

from typing import Any, Mapping


HELPER_BASE_TO_RT: dict[str, str] = {
    "quantity_multiplier": "quantity_multiplier_rt",
    "max_positions_multiplier": "max_positions_multiplier_rt",
    "basemaxexposure": "basemaxexposure_rt",
    "maxlongnetexposure": "maxlongnetexposure_rt",
    "maxshortnetexposure": "maxshortnetexposure_rt",
}

def get_compat_matrix(source: Mapping[str, Any] | None, base_name: str) -> Any | None:
    """Return a helper matrix by base name, falling back to the legacy `_rt` alias."""
    if not source:
        return None
    if base_name in source:
        return source[base_name]
    rt_name = HELPER_BASE_TO_RT.get(base_name)
    if rt_name is None:
        return None
    return source.get(rt_name)
