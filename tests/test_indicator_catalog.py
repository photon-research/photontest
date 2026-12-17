"""The indicator catalog must describe DSL surface that actually exists.

The catalog is hand-written reference content (description, syntax, parameters, worked
example, return type) and nothing generates it, so without a test it can drift into
documenting indicators the DSL does not implement â€” or keep documenting ones that were
renamed. These tests bind it to the validator's real resolution surface.
"""
from __future__ import annotations

import pytest

from photontest.app_services.domain.indicator_catalog import (
    INDICATOR_CATALOG,
    IndicatorInfo,
    get_indicators_by_category,
)
from photontest.app_services.services import expression_validator as ev


def _known_names() -> set[str]:
    """Every identifier the DSL validator recognises, lowercased.

    Indicators and functions are the bulk; calendar/position identifiers matter because
    several catalogued entries (``PeriodSelected``, ``BarsLeft``) are bare identifiers
    rather than callables, and would otherwise look absent.
    """
    names: set[str] = set()
    for source in (
        ev.VALID_INDICATORS,
        ev.VALID_FUNCTIONS,
        ev.AGGREGATE_FUNCTIONS,
        ev.CALENDAR_IDENTIFIERS,
        ev.POSITION_IDENTIFIERS,
        ev.RUNTIME_IDENTIFIERS,
    ):
        names.update(str(key).lower() for key in source)
    return names


def test_catalog_is_not_empty() -> None:
    assert len(INDICATOR_CATALOG) > 100, "catalog looks truncated"
    assert all(isinstance(entry, IndicatorInfo) for entry in INDICATOR_CATALOG)


def test_every_catalogued_indicator_resolves_in_the_dsl() -> None:
    """A catalogued name must resolve, either directly or via the alias resolver."""
    known = _known_names()
    unresolved = []
    for entry in INDICATOR_CATALOG:
        name = entry.name
        if name.lower() in known:
            continue
        if ev._resolve_function_name(name) is not None:
            continue
        unresolved.append(name)

    # Report the whole set: fixing these one failure per run is needlessly slow.
    assert not unresolved, (
        f"{len(unresolved)} catalogued indicator(s) do not resolve in the DSL: "
        f"{sorted(unresolved)}"
    )


def test_catalog_has_no_duplicate_names() -> None:
    seen: dict[str, int] = {}
    for entry in INDICATOR_CATALOG:
        seen[entry.name] = seen.get(entry.name, 0) + 1
    duplicates = {name: count for name, count in seen.items() if count > 1}
    assert not duplicates, f"duplicate catalog entries: {duplicates}"


@pytest.mark.parametrize("field", ["name", "category", "description", "syntax", "example", "returns"])
def test_catalog_entries_have_content(field: str) -> None:
    """The catalog's whole reason for existing is that it is richer than a name list."""
    blank = [entry.name for entry in INDICATOR_CATALOG if not str(getattr(entry, field)).strip()]
    assert not blank, f"entries with empty {field!r}: {blank}"


def test_grouping_preserves_every_entry() -> None:
    grouped = get_indicators_by_category()
    assert sum(len(v) for v in grouped.values()) == len(INDICATOR_CATALOG)
    assert all(grouped.values()), "a category group came back empty"


def test_catalog_module_imports_no_ui_framework() -> None:
    """The catalog is content: it must not depend on any UI stack.

    This lets PhotonDesk's HTTP API serve the catalog without coupling the
    canonical domain module to any UI framework. Checked against the module's own imports rather than ``sys.modules``,
    which would depend on whatever else the test session already imported.
    """
    import ast
    from pathlib import Path

    import photontest.app_services.domain.indicator_catalog as catalog

    tree = ast.parse(Path(catalog.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])

    forbidden = {"nicegui", "fastapi", "flask", "streamlit"}
    assert not (imported & forbidden), (
        f"catalog must stay UI-agnostic but imports {sorted(imported & forbidden)}"
    )

